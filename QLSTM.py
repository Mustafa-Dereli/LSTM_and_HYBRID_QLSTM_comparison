import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import random
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score, precision_score, f1_score
import torch as th
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchquantum as tq
import torchquantum.functional as tqf
kisitli_veri_orani = 0.10
seed = 1
random.seed(seed)
np.random.seed(seed)
th.manual_seed(seed)
if th.cuda.is_available():
    th.cuda.manual_seed(seed)

class sensor:
    def __init__(self, s_res, s_range):
        self.s_res = s_res
        self.s_range = s_range
        self.s_conv = (2 * s_range) / (2 ** s_res)

adxl345 = sensor(13,16)
itg3200 = sensor(16,2000)
mma8451q = sensor(14,8)

features = ['a1x', 'a1y', 'a1z', 'g1x', 'g1y', 'g1z', 'a2x', 'a2y', 'a2z', 'a1m', 'g1m', 'a2m']

def read(file_path):
    try:
        data = pd.read_csv(
            file_path, 
            header=None, 
            sep=',', 
            skiprows=1, 
            dtype=str, 
            engine='python',
            on_bad_lines='skip'
        )
        data = data.iloc[:, :9]
        for col in data.columns:
            data[col] = data[col].str.replace(';', '', regex=False)
        data = data.apply(pd.to_numeric, errors="coerce")
        data = data.dropna()

        data.columns = ['a1x', 'a1y', 'a1z', 'g1x', 'g1y', 'g1z', 'a2x', 'a2y', 'a2z']

        data[['a1x', 'a1y', 'a1z']] *= adxl345.s_conv
        data[['g1x', 'g1y', 'g1z']] *= itg3200.s_conv
        data[['a2x', 'a2y', 'a2z']] *= mma8451q.s_conv

        data['a1m'] = np.sqrt(data['a1x']**2 + data['a1y']**2 + data['a1z']**2)
        data['g1m'] = np.sqrt(data['g1x']**2 + data['g1y']**2 + data['g1z']**2)
        data['a2m'] = np.sqrt(data['a2x']**2 + data['a2y']**2 + data['a2z']**2)

        return data[features]

    except Exception as e:
        return None

def create_windows(data, label, window_size=80, step=40):
    X = []
    y = []
    data_np = data.values

    for i in range(0, len(data_np) - window_size, step):
        window = data_np[i : i + window_size, :]
        X.append(window)
        y.append(label)

    return np.array(X), np.array(y)

def load_sisfall(root_dir):
    X_all, y_all = [], []
    files = []

    if not os.path.exists(root_dir):
        print(f"Directory not found: {root_dir}")
        return np.empty((0,0,0)), np.empty((0))

    for root, _, fs in os.walk(root_dir):
        for f in fs:
            if f.endswith('.txt'):
                files.append(os.path.join(root, f))

    falls = [f for f in files if os.path.basename(f).startswith('F')]
    adls  = [f for f in files if os.path.basename(f).startswith('D')]

    n = min(len(falls), len(adls))
    if n > 0:
        random.shuffle(falls)
        random.shuffle(adls)
        selected_files = falls[:n] + adls[:n]
        random.shuffle(selected_files)
    else:
        selected_files = files

    pbar = tqdm(selected_files, desc=f"Loading {root_dir}")
    valid_files_count = 0

    for path in pbar:
        label = 1 if os.path.basename(path).startswith('F') else 0
        df = read(path)

        if df is not None:
            X_win, y_win = create_windows(df, label, window_size=80, step=40)
            if len(X_win) > 0:
                X_all.append(X_win)
                y_all.append(y_win)
                valid_files_count += 1

    pbar.close()
    print(f"Successfully loaded data from {valid_files_count} files.")

    if len(X_all) == 0:
        return np.empty((0, 80, 12)), np.empty((0))

    return np.vstack(X_all), np.hstack(y_all)

print("Training data loading...")
X_train, y_train = load_sisfall("sisfall_train")

print("Test data loading...")
X_test, y_test = load_sisfall("sisfall_test")

if len(X_train) == 0 or len(X_test) == 0:
    print("No data was loaded")
else:

    limit_train = int(len(X_train) * kisitli_veri_orani)
    limit_test = int(len(X_test) * kisitli_veri_orani)

    X_train = X_train[:limit_train]
    y_train = y_train[:limit_train]
    X_test = X_test[:limit_test]
    y_test = y_test[:limit_test]

    scaler = StandardScaler()
    N_train, T, F = X_train.shape
    N_test = X_test.shape[0]

    print(f"Data Loaded: Train Shape {X_train.shape}, Test Shape {X_test.shape}")

    X_train_scaled = scaler.fit_transform(X_train.reshape(-1, F)).reshape(N_train, T, F)
    X_test_scaled  = scaler.transform(X_test.reshape(-1, F)).reshape(N_test, T, F)

    # 3. PyTorch Dataset & Loader
    class FallDataset(Dataset):
        def __init__(self, X, y):
            self.X = th.tensor(X, dtype=th.float32)
            self.y = th.tensor(y, dtype=th.long)
        def __len__(self): return len(self.y)
        def __getitem__(self, idx): return self.X[idx], self.y[idx]

    train_loader = DataLoader(FallDataset(X_train_scaled, y_train), batch_size=64, shuffle=True)
    test_loader = DataLoader(FallDataset(X_test_scaled, y_test), batch_size=64, shuffle=False)

    class QLSTMCell(nn.Module):
        def __init__(self, input_size, hidden_size, n_qubits=4):
            super().__init__()
            self.hidden_size = hidden_size
            self.n_qubits = n_qubits
            
            self.pre_q_linear = nn.Linear(input_size + hidden_size, n_qubits)
            
            self.q_device = tq.QuantumDevice(n_wires=n_qubits)
            

            self.vqc_params = nn.Parameter(th.rand(2, n_qubits, 3))
            

            self.measure = tq.MeasureAll(tq.PauliZ)
            

            self.post_q_linear = nn.Linear(n_qubits, 4 * hidden_size)

        def forward(self, x, h_c):
            h_prev, c_prev = h_c
            

            combined = th.cat((x, h_prev), 1)
            
            q_in = self.pre_q_linear(combined)
            q_in = th.tanh(q_in) * np.pi 
            
            bsz = q_in.shape[0]
            self.q_device.reset_states(bsz)
            
            for k in range(self.n_qubits):
                tqf.ry(self.q_device, wires=k, params=q_in[:, k].unsqueeze(1))
            

            for k in range(self.n_qubits):
                params_expanded = self.vqc_params[0, k].unsqueeze(0).repeat(bsz, 1)
                tqf.u3(self.q_device, wires=k, params=params_expanded)
            
            for k in range(self.n_qubits):
                tqf.cnot(self.q_device, wires=[k, (k + 1) % self.n_qubits])
                
            for k in range(self.n_qubits):
                params_expanded = self.vqc_params[1, k].unsqueeze(0).repeat(bsz, 1)
                tqf.u3(self.q_device, wires=k, params=params_expanded)

            q_out = self.measure(self.q_device)
            

            
            gates = self.post_q_linear(q_out)
            ingate, forgetgate, cellgate, outgate = gates.chunk(4, 1)

            ingate = th.sigmoid(ingate)
            forgetgate = th.sigmoid(forgetgate)
            cellgate = th.tanh(cellgate)
            outgate = th.sigmoid(outgate)

            c_next = (forgetgate * c_prev) + (ingate * cellgate)
            h_next = outgate * th.tanh(c_next)

            return h_next, c_next

    class QLSTMNet(nn.Module):
        def __init__(self, input_dim, hidden_dim=16, n_qubits=4):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.qlstm_cell = QLSTMCell(input_dim, hidden_dim, n_qubits)
            self.fc = nn.Linear(hidden_dim, 2)

        def forward(self, x):
            batch_size, seq_len, _ = x.size()
            h_t = th.zeros(batch_size, self.hidden_dim).to(x.device)
            c_t = th.zeros(batch_size, self.hidden_dim).to(x.device)
            
            for t in range(seq_len):
                h_t, c_t = self.qlstm_cell(x[:, t, :], (h_t, c_t))
            
            return self.fc(h_t)

    device = "cpu" if th.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    n_qubits = 4 
    model = QLSTMNet(input_dim=F, hidden_dim=16, n_qubits=n_qubits).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 15
    print("\nStarting QLSTM Training (Note: This is slower than classical)...")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=True)
        
        for xb, yb in pbar:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
            
            pbar.set_postfix({'Loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / len(train_loader)
        train_acc = correct / total
        print(f"Epoch {epoch+1}/{epochs} Result | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.4f}")

    print("\nEvaluating...")
    model.eval()
    y_true_list, y_pred_list = [], []

    with th.no_grad():
        for xb, yb in tqdm(test_loader, desc="Testing"):
            xb = xb.to(device)
            preds = model(xb).argmax(dim=1).cpu().numpy()
            y_pred_list.extend(preds)
            y_true_list.extend(yb.numpy())

    print("\n--- QLSTM Results ---")
    print(f"Accuracy: {accuracy_score(y_true_list, y_pred_list):.4f}")
    print(f"Recall: {recall_score(y_true_list, y_pred_list):.4f}")
    print(f"Precision: {precision_score(y_true_list, y_pred_list):.4f}")
    print(f"F1 Score: {f1_score(y_true_list, y_pred_list):.4f}")
    print("Confusion matrix:\n", confusion_matrix(y_true_list, y_pred_list))
