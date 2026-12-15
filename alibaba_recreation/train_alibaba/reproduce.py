import argparse, json, time, os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import MinMaxScaler
from datacentertracesdatasets import loadtraces

torch.set_num_threads(2)


# ---------------------------------------------------------------- dữ liệu
def load_series(stride, target):
    df = loadtraces.get_trace("alibaba2018", "machine_usage", stride_seconds=stride)
    return df[target].to_numpy(dtype=np.float32)


def make_windows(series, T):
    X = np.stack([series[i:i + T] for i in range(len(series) - T)])
    y = series[T:]
    return X, y


def prepare(series, T, split=0.8):
    n_train = int(len(series) * split)
    scaler = MinMaxScaler()                       # chỉ fit trên tập train -> không rò rỉ
    scaler.fit(series[:n_train].reshape(-1, 1))
    s = scaler.transform(series.reshape(-1, 1)).ravel().astype(np.float32)
    X, y = make_windows(s, T)
    cut = n_train - T                             # mẫu đầu tiên có y thuộc tập test
    return X[:cut], y[:cut], X[cut:], y[cut:], scaler


# ---------------------------------------------------------------- mô hình mạng
class RNNReg(nn.Module):
    def __init__(self, hidden=64, cell="rnn"):
        super().__init__()
        core = nn.RNN if cell == "rnn" else nn.LSTM
        kw = {"nonlinearity": "tanh"} if cell == "rnn" else {}
        self.rnn = core(1, hidden, batch_first=True, **kw)
        self.out = nn.Linear(hidden, 1)          # y' = Wy h_T + by

    def forward(self, x):
        h, _ = self.rnn(x.unsqueeze(-1))
        return self.out(h[:, -1, :]).squeeze(-1)


class MLPReg(nn.Module):
    def __init__(self, T, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(T, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden // 2), nn.ReLU(),
                                 nn.Linear(hidden // 2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_torch(model, Xtr, ytr, Xte, epochs, lr, batch, seed):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    g = torch.Generator().manual_seed(seed)
    hist = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        hist.append(tot / len(Xt))
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(Xte)).numpy()
    return pred, hist


# ---------------------------------------------------------------- chạy
def metrics(y, p):
    return float(np.mean(np.abs(y - p))), float(np.sqrt(np.mean((y - p) ** 2)))


def run(stride, target, T, seeds, epochs, out):
    os.makedirs(out, exist_ok=True)
    series = load_series(stride, target)
    Xtr, ytr, Xte, yte, scaler = prepare(series, T)
    print(f"[{target} @ {stride}s] n={len(series)} train={len(ytr)} test={len(yte)} T={T}")
    rows, losses, preds = [], {}, {}
    batch = 32 if stride == 300 else 256

    for seed in seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)
        models = {
            "Naive": None,
            "SVR": SVR(kernel="rbf", C=1.0, epsilon=0.01),
            "DTR": DecisionTreeRegressor(max_depth=8, random_state=seed),
            "MLP": MLPReg(T),
            "LSTM": RNNReg(64, "lstm"),
            "RNN": RNNReg(64, "rnn"),
        }
        for name, m in models.items():
            t0 = time.time()
            hist = None
            if name == "Naive":
                p = Xte[:, -1]
            elif name in ("SVR", "DTR"):
                m.fit(Xtr, ytr)
                p = m.predict(Xte).astype(np.float32)
            else:
                p, hist = train_torch(m, Xtr, ytr, Xte, epochs, 1e-3, batch, seed)
            rt = time.time() - t0
            mae, rmse = metrics(yte, p)
            # sai số trên thang đo gốc (điểm %)
            inv = lambda a: scaler.inverse_transform(a.reshape(-1, 1)).ravel()
            mae_pct, rmse_pct = metrics(inv(yte), inv(p))
            rows.append(dict(target=target, stride_s=stride, seed=seed, model=name,
                             MAE=mae, RMSE=rmse, MAE_pct=mae_pct, RMSE_pct=rmse_pct,
                             final_train_loss=hist[-1] if hist else None, runtime_s=rt))
            if hist:
                losses[f"{name}_seed{seed}"] = hist
            if seed == seeds[0]:
                preds[name] = p.tolist()
            print(f"  seed {seed} {name:5s} MAE={mae:.4f} RMSE={rmse:.4f} ({rt:.1f}s)")

    tag = f"{target}_{stride}s"
    pd.DataFrame(rows).to_csv(f"{out}/runs_{tag}.csv", index=False)
    json.dump({"y_test": yte.tolist(), "preds": preds, "losses": losses,
               "scaler_min": float(scaler.data_min_[0]), "scaler_max": float(scaler.data_max_[0])},
              open(f"{out}/detail_{tag}.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=300)
    ap.add_argument("--target", default="cpu_util_percent")
    ap.add_argument("--T", type=int, default=12)          # 12 x 5 phút = 1 giờ lịch sử
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    run(a.stride, a.target, a.T, a.seeds, a.epochs, a.out)
