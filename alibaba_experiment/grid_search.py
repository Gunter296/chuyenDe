"""
Lưới các thiết lập bài báo KHÔNG nêu, chạy trên dữ liệu Alibaba v2018 thật (chuỗi gộp theo cụm).
  - biến dự báo: cpu, mem (bài báo nói "CPU và bộ nhớ"); net_in, net_out, disk_io (tham khảo)
  - bước thời gian: 30 s, 5 phút, 15 phút, 30 phút, 1 giờ
  - chuẩn hoá Min-Max: fit trên tập train (không rò rỉ) hoặc trên toàn chuỗi ("All data are normalized")
Giai đoạn 1: 1 seed, 30 epoch cho mọi thiết lập. Giai đoạn 2: chạy lại 3 thiết lập gần bài báo nhất với 3 seed, 200 epoch.
Mọi kết quả đều được lưu (results/grid_*.csv), không chỉ thiết lập tốt nhất.
"""
import itertools, time, sys
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.stats import spearmanr
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from datacentertracesdatasets import loadtraces
torch.set_num_threads(2)

PAPER = {"SVR": 0.285, "DTR": 0.270, "MLP": 0.240, "LSTM": 0.210, "RNN": 0.190}
M = list(PAPER)
VARS = {"cpu": "cpu_util_percent", "mem": "mem_util_percent", "net_in": "net_in",
        "net_out": "net_out", "disk_io": "disk_io_percent"}
STEPS = {"30s": (30, 1), "5min": (300, 1), "15min": (300, 3), "30min": (300, 6), "1h": (300, 12)}
T = 12

_cache = {}
def series(var, step):
    stride, k = STEPS[step]
    if stride not in _cache:
        _cache[stride] = loadtraces.get_trace("alibaba2018", "machine_usage", stride_seconds=stride)
    s = _cache[stride][VARS[var]].to_numpy(np.float64)
    if k > 1:
        s = s[:len(s) // k * k].reshape(-1, k).mean(1)
    return s.astype(np.float32)

class Seq(nn.Module):
    def __init__(s, cell): super().__init__(); s.r = (nn.RNN if cell == "rnn" else nn.LSTM)(1, 64, batch_first=True); s.o = nn.Linear(64, 1)
    def forward(s, x): h, _ = s.r(x.unsqueeze(-1)); return s.o(h[:, -1]).squeeze(-1)
class MLP(nn.Module):
    def __init__(s): super().__init__(); s.n = nn.Sequential(nn.Linear(T, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(s, x): return s.n(x).squeeze(-1)

def train(m, Xtr, ytr, Xte, seed, epochs):
    torch.manual_seed(seed); opt = torch.optim.Adam(m.parameters(), 1e-3)
    X, Y = torch.from_numpy(Xtr), torch.from_numpy(ytr); g = torch.Generator().manual_seed(seed)
    bs = 32 if len(X) < 5000 else 256
    for _ in range(epochs):
        p = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), bs):
            j = p[i:i + bs]; opt.zero_grad(); ((m(X[j]) - Y[j]) ** 2).mean().backward(); opt.step()
    with torch.no_grad(): return m(torch.from_numpy(Xte)).numpy()

def run(var, step, norm, seeds, epochs):
    s = series(var, step); n = len(s); ntr = int(n * .8)
    ref = s[:ntr] if norm == "train" else s
    lo, hi = ref.min(), ref.max(); z = ((s - lo) / (hi - lo)).astype(np.float32)
    X = np.stack([z[i:i + T] for i in range(n - T)]); y = z[T:]; c = ntr - T
    Xtr, ytr, Xte, yte = X[:c], y[:c], X[c:], y[c:]
    mae = lambda p: float(np.mean(np.abs(yte - np.asarray(p, dtype=np.float32))))
    rmse = lambda p: float(np.sqrt(np.mean((yte - np.asarray(p, dtype=np.float32)) ** 2)))
    # SVR O(n^2): với chuỗi dài, train trên 6000 mẫu cuối của tập train
    sv = slice(-6000, None)
    preds = {"Naive": Xte[:, -1],
             "SVR": SVR(C=1, epsilon=0.01).fit(Xtr[sv], ytr[sv]).predict(Xte),
             "DTR": DecisionTreeRegressor(max_depth=8, random_state=0).fit(Xtr, ytr).predict(Xte)}
    r = dict(var=var, step=step, norm=norm, n_train=len(ytr), n_test=len(yte),
             Naive=mae(preds["Naive"]), SVR=mae(preds["SVR"]), DTR=mae(preds["DTR"]),
             SVR_rmse=rmse(preds["SVR"]), DTR_rmse=rmse(preds["DTR"]))
    for nm, mk in [("MLP", MLP), ("LSTM", lambda: Seq("lstm")), ("RNN", lambda: Seq("rnn"))]:
        ps = [train(mk(), Xtr, ytr, Xte, sd, epochs) for sd in seeds]
        r[nm] = float(np.mean([mae(p) for p in ps])); r[nm + "_rmse"] = float(np.mean([rmse(p) for p in ps]))
        r[nm + "_std"] = float(np.std([mae(p) for p in ps]))
    got = np.array([r[m] for m in M]); want = np.array([PAPER[m] for m in M])
    r["mean_abs_gap"] = float(np.mean(np.abs(got - want)))            # lệch MAE trung bình so với bài báo
    r["RNN_gap"] = r["RNN"] - PAPER["RNN"]
    r["rank_spearman"] = float(spearmanr(got, want).statistic)        # 1 = thứ hạng trùng bài báo
    r["RNN_best"] = bool(r["RNN"] == min(r[m] for m in M))
    r["beats_naive"] = bool(r["RNN"] < r["Naive"])
    return r

if __name__ == "__main__":
    t0 = time.time(); rows = []
    for var, step, norm in itertools.product(VARS, STEPS, ["train", "full"]):
        r = run(var, step, norm, seeds=[0], epochs=30); rows.append(r)
        print(f"{var:7s} {step:5s} {norm:5s} RNN={r['RNN']:.3f} LSTM={r['LSTM']:.3f} SVR={r['SVR']:.3f} "
              f"gap={r['mean_abs_gap']:.3f} rho={r['rank_spearman']:+.2f} ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rows).round(4).to_csv("results/grid_stage1.csv", index=False)
    df = pd.DataFrame(rows)
    top = df[df["var"].isin(["cpu", "mem"])].sort_values("mean_abs_gap").head(3)
    rows2 = []
    for _, t in top.iterrows():
        r = run(t["var"], t["step"], t["norm"], seeds=[0, 1, 2], epochs=200); rows2.append(r)
        print("STAGE2", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(rows2).round(4).to_csv("results/grid_stage2.csv", index=False)
    print("XONG", f"{time.time()-t0:.0f}s")
