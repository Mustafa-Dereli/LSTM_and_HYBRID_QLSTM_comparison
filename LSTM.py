import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import random
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix,  recall_score, precision_score, f1_score
import torch as th
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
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
adxl345 = sensor(13, 16)
itg3200 = sensor(16, 2000)
mma8451q = sensor(14, 8)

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

        if len(data) < 256:
            return None

        data.columns = [
            'a1x', 'a1y', 'a1z',
            'g1x', 'g1y', 'g1z',
            'a2x', 'a2y', 'a2z'
        ]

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
            X_win, y_win = create_windows(df, label, window_size=256, step=128)
            if len(X_win) > 0:
                X_all.append(X_win)
                y_all.append(y_win)
                valid_files_count += 1

    pbar.close()
    print(f"Successfully loaded data from {valid_files_count} files out of {len(selected_files)}.")

    if len(X_all) == 0:

        return np.empty((0, 256, 12)), np.empty((0))

    return np.vstack(X_all), np.hstack(y_all)

print("Loading Training Data...")
X_train, y_train = load_sisfall("sisfall_train")

print("Loading Test Data...")
X_test, y_test = load_sisfall("sisfall_test")


if len(X_train) == 0 or len(X_test) == 0:
    pass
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

    class FallDataset(Dataset):
        def __init__(self, X, y):
            self.X = th.tensor(X, dtype=th.float32)
            self.y = th.tensor(y, dtype=th.long)

        def __len__(self):
            return len(self.y)

        def __getitem__(self, idx):
            return self.X[idx], self.y[idx]

    train_loader = DataLoader(FallDataset(X_train_scaled, y_train), batch_size=32, shuffle=True)
    test_loader = DataLoader(FallDataset(X_test_scaled, y_test), batch_size=32, shuffle=False)

    class LSTMNet(nn.Module):
        def __init__(self, input_dim, hidden_dim=64):
            super().__init__()
            self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, num_layers=2, dropout=0.2)
            self.fc = nn.Linear(hidden_dim, 2)

        def forward(self, x):
            _, (h_n, _) = self.lstm(x)
            return self.fc(h_n[-1])

    device = "cuda" if th.cuda.is_available() else "cpu"
    print(f"{device},used")

    model = LSTMNet(input_dim=X_train.shape[2]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    epochs = 15
    print("\ntraining starting...")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for xb, yb in train_loader:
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

        avg_loss = total_loss / len(train_loader)
        train_acc = correct / total
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.4f}")

    model.eval()
    y_true_list, y_pred_list = [], []

    with th.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            preds = model(xb).argmax(dim=1).cpu().numpy()
            y_pred_list.extend(preds)
            y_true_list.extend(yb.numpy())

    print("\n--- Results ---")
    print(f"Accuracy: {accuracy_score(y_true_list, y_pred_list):.4f}")
    print(f"Recall: {recall_score(y_true_list, y_pred_list):.4f}")
    print(f"Precision: {precision_score(y_true_list, y_pred_list):.4f}")
    print(f"F1 Score: {f1_score(y_true_list, y_pred_list):.4f}")
    print("Confusion matrix:\n", confusion_matrix(y_true_list, y_pred_list))
