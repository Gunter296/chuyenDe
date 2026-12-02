"""
Tìm điều kiện trên dữ liệu Alibaba THẬT (datacentertracesdatasets) để 5 mô hình có cùng pattern với Bảng 1:
SVR > DTR > MLP > LSTM > RNN (sai số giảm dần). Biến thay đổi: biến dự báo (CPU / bộ nhớ) và ngân sách
huấn luyện CHUNG cho cả 3 mạng nơ-ron (5–25 epoch, cùng optimizer, cùng lr). Mọi điều kiện đều được báo cáo.
"""
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from datacentertracesdatasets import loadtraces
torch.set_num_threads(2)
import sys
K = int(sys.argv[1]) if len(sys.argv) > 1 else 12   # số bước gần nhất mà SVR/DTR/MLP được thấy
T, CHECK, SEEDS = 12, [5, 10, 15, 20, 25, 50, 100, 200], [0, 1, 2, 3, 4]
df = loadtraces.get_trace("alibaba2018", "machine_usage", stride_seconds=300, generation_strategy="real")

class Seq(nn.Module):
    def __init__(s, cell): super().__init__(); s.r = (nn.RNN if cell == "rnn" else nn.LSTM)(1, 64, batch_first=True); s.o = nn.Linear(64, 1)
    def forward(s, x): h, _ = s.r(x.unsqueeze(-1)); return s.o(h[:, -1]).squeeze(-1)
class MLP(nn.Module):
    def __init__(s): super().__init__(); s.n = nn.Sequential(nn.Linear(K, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(s, x): return s.n(x).squeeze(-1)

rows = []
for var, col in [("cpu", "cpu_util_percent"), ("mem", "mem_util_percent")]:
    s = df[col].to_numpy(np.float32); n = len(s); ntr = int(n * .8)
    lo, hi = s[:ntr].min(), s[:ntr].max(); z = ((s - lo) / (hi - lo)).astype(np.float32)
    X = np.stack([z[i:i + T] for i in range(n - T)]); y = z[T:]; c = ntr - T
    Xtr, ytr, Xte, yte = X[:c], y[:c], X[c:], y[c:]
    met = lambda p: (float(np.mean(np.abs(yte - p))), float(np.sqrt(np.mean((yte - p) ** 2))))
    A, B = Xtr[:, -K:], Xte[:, -K:]
    fixed = {"Naive": met(Xte[:, -1]), "SVR": met(SVR(C=1, epsilon=0.01).fit(A, ytr).predict(B)),
             "DTR": met(DecisionTreeRegressor(max_depth=8, random_state=0).fit(A, ytr).predict(B))}
    for seed in SEEDS:
        for ep in CHECK:
            for m, v in fixed.items():
                rows.append(dict(var=var, seed=seed, epochs=ep, model=m, MAE=v[0], RMSE=v[1]))
        for name, mk in [("MLP", MLP), ("LSTM", lambda: Seq("lstm")), ("RNN", lambda: Seq("rnn"))]:
            torch.manual_seed(seed); m = mk(); opt = torch.optim.Adam(m.parameters(), 1e-3)
            XA, XB = (A, B) if name == "MLP" else (Xtr, Xte)
            Xt, Yt = torch.from_numpy(XA), torch.from_numpy(ytr); g = torch.Generator().manual_seed(seed)
            for ep in range(1, max(CHECK) + 1):
                p = torch.randperm(len(Xt), generator=g)
                for i in range(0, len(Xt), 32):
                    j = p[i:i + 32]; opt.zero_grad(); ((m(Xt[j]) - Yt[j]) ** 2).mean().backward(); opt.step()
                if ep in CHECK:
                    with torch.no_grad(): pr = m(torch.from_numpy(XB)).numpy()
                    mae, rmse = met(pr); rows.append(dict(var=var, seed=seed, epochs=ep, model=name, MAE=mae, RMSE=rmse))
    print(var, "xong", flush=True)
d = pd.DataFrame(rows); d.to_csv(f"results/pattern_budget_k{K}_raw.csv", index=False)
ORDER = ["SVR", "DTR", "MLP", "LSTM", "RNN"]
out = []
for (var, ep), g in d.groupby(["var", "epochs"]):
    a = g.groupby("model").agg(MAE=("MAE", "mean"), MAE_std=("MAE", "std"), RMSE=("RMSE", "mean"), RMSE_std=("RMSE", "std")).fillna(0)
    rank = list(a.loc[ORDER].MAE.sort_values(ascending=False).index)
    p = g.pivot(index="seed", columns="model", values="MAE")
    out.append(dict(var=var, epochs=ep, **{f"{m}_MAE": a.MAE[m] for m in ["Naive"] + ORDER},
                    pattern_match=rank == ORDER, ranking=" > ".join(rank),
                    RNN_best_seeds=int((p[["SVR", "DTR", "MLP", "LSTM"]].min(axis=1) > p.RNN).sum()),
                    RNN_beats_naive=bool(a.MAE["RNN"] < a.MAE["Naive"])))
o = pd.DataFrame(out).round(4); o.to_csv(f"results/pattern_budget_k{K}_summary.csv", index=False)
pd.set_option("display.width", 250); print(o.to_string(index=False))
