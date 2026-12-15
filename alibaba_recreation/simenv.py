import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

torch.set_num_threads(2)


# ------------------------------------------------------------------ dữ liệu
def generate(n=2880, seed=0, daily_amp=15.0, weekly_amp=5.0, ar_phi=0.9, ar_sigma=3.0, osc_r=0.0, osc_period=8.0,
             spike_rate=0.01, spike_amp=25.0, spike_decay=0.7, noise_sigma=10.0, noise_df=0, vol_sigma=0.0, vol_phi=0.99, amp_growth=0.0, surge_scale=1.0, surge_start=0.8,
             base=50.0, clip=(0.0, 100.0)):
    """Chuỗi CPU% 5 phút/bước: chu kỳ ngày + tuần + AR(1) + đỉnh đột biến + nhiễu, cắt về [0,100]."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = base + daily_amp * np.sin(2 * np.pi * t / 288) + weekly_amp * np.sin(2 * np.pi * t / 2016)
    ar = np.zeros(n)
    # AR(2) dao động ngắn hạn (osc_r>0): x_t = 2r cos(w) x_{t-1} - r^2 x_{t-2} + e_t
    a1, a2 = (2 * osc_r * np.cos(2 * np.pi / osc_period), -osc_r ** 2) if osc_r > 0 else (ar_phi, 0.0)
    for i in range(2, n):
        ar[i] = a1 * ar[i - 1] + a2 * ar[i - 2] + rng.normal(0, ar_sigma)
    spikes = np.zeros(n)
    s = 0.0
    for i in range(n):
        s = s * spike_decay + (spike_amp * rng.uniform(0.5, 1.5) if rng.random() < spike_rate else 0)
        spikes[i] = s
    noise = (rng.standard_t(noise_df, n) * np.sqrt((noise_df - 2) / noise_df) if noise_df > 2
             else rng.normal(0, 1, n)) * noise_sigma   # noise_df>2: nhiễu đuôi dày Student-t
    # vol_sigma>0: phương sai nhiễu thay đổi theo thời gian (giai đoạn yên/ồn), làm đuôi sai số dày hơn
    v = np.zeros(n)
    for i in range(1, n):
        v[i] = vol_phi * v[i - 1] + rng.normal(0, vol_sigma * np.sqrt(1 - vol_phi ** 2))
    noise = noise * np.exp(v - vol_sigma ** 2)
    # amp_growth>0: biên độ dao động/nhiễu tăng dần theo thời gian (tải tăng trưởng),
    # nên tập test (20% cuối) biến động mạnh hơn khoảng min-max của tập train
    grow = 1 + amp_growth * t / n
    # surge_scale>1: từ surge_start (mặc định = điểm cắt 80:20) chuỗi vào giai đoạn biến động mạnh
    grow = grow * np.where(t >= surge_start * n, surge_scale, 1.0)
    y = x + (ar + spikes + noise) * grow
    return np.clip(y, *clip).astype(np.float32)


def prepare(series, T, split=0.8):
    n_train = int(len(series) * split)
    lo, hi = series[:n_train].min(), series[:n_train].max()
    s = ((series - lo) / (hi - lo)).astype(np.float32)
    X = np.stack([s[i:i + T] for i in range(len(s) - T)])
    y = s[T:]
    cut = n_train - T
    return X[:cut], y[:cut], X[cut:], y[cut:]


# ------------------------------------------------------------------ mô hình
class SeqReg(nn.Module):
    def __init__(self, cell, hidden):
        super().__init__()
        self.rnn = (nn.RNN if cell == "rnn" else nn.LSTM)(1, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.rnn(x.unsqueeze(-1))
        return self.out(h[:, -1]).squeeze(-1)


class MLP(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_torch(model, Xtr, ytr, Xte, epochs, lr, opt_name, batch, seed):
    torch.manual_seed(seed)
    opt = (torch.optim.SGD if opt_name == "sgd" else torch.optim.Adam)(model.parameters(), lr=lr)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    g = torch.Generator().manual_seed(seed)
    hist = []
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = ((model(Xt[idx]) - yt[idx]) ** 2).mean()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        hist.append(tot / len(Xt))
    with torch.no_grad():
        return model(torch.from_numpy(Xte)).numpy(), hist


def run_models(data_cfg, model_cfg, seed, models=("SVR", "DTR", "MLP", "LSTM", "RNN"), data_seed=0, return_preds=False, series=None):
    # một bộ dữ liệu cố định (data_seed) như bài báo; seed chỉ thay đổi khởi tạo/thứ tự huấn luyện
    # series: truyền chuỗi có sẵn (ví dụ đọc từ CSV) thay vì sinh mới
    if series is None:
        series = generate(seed=data_seed, **data_cfg)
    series = np.asarray(series, dtype=np.float32)
    T = model_cfg["T"]
    Xtr, ytr, Xte, yte = prepare(series, T)
    out = {}
    for m in models:
        c = model_cfg[m]
        # mô hình "tĩnh" chỉ thấy k bước cuối (bài báo: MLP/SVR/DTR không mô hình hoá chuỗi)
        k = c.get("last_k", T)
        A, B = Xtr[:, -k:], Xte[:, -k:]
        torch.manual_seed(seed); np.random.seed(seed)
        t0 = time.time()
        if m == "SVR":
            p = SVR(kernel=c["kernel"], C=c["C"], epsilon=c["epsilon"], gamma=c.get("gamma", "scale")).fit(A, ytr).predict(B)
        elif m == "DTR":
            p = DecisionTreeRegressor(max_depth=c["max_depth"], random_state=seed).fit(A, ytr).predict(B)
        elif m == "MLP":
            p, _ = train_torch(MLP(k, c["hidden"]), A, ytr, B, c["epochs"], c["lr"], c["opt"], c["batch"], seed)
        else:
            p, h = train_torch(SeqReg(m.lower(), c["hidden"]), A, ytr, B, c["epochs"], c["lr"], c["opt"], c["batch"], seed)
            out[m + "_loss"] = h
        p = np.asarray(p, dtype=np.float32)
        out[m + "_time"] = time.time() - t0
        if return_preds:
            out[m + "_pred"] = p
        out[m] = (float(np.mean(np.abs(yte - p))), float(np.sqrt(np.mean((yte - p) ** 2))))
    if return_preds:
        out["y_test"] = yte
        out["series"] = series
    return out
