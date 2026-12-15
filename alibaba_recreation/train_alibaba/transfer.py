import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from datacentertracesdatasets import loadtraces
torch.set_num_threads(2); T, EP, SEEDS = 12, 20, [0, 1, 2, 3, 4]
ORDER = ["SVR", "DTR", "MLP", "LSTM", "RNN"]

def series(name, col):
    d = loadtraces.get_trace(name, "machine_usage", stride_seconds=300, generation_strategy="real")
    s = d[col].to_numpy(np.float32); n = len(s); ntr = int(n * .8)
    lo, hi = s[:ntr].min(), s[:ntr].max(); z = ((s - lo) / (hi - lo)).astype(np.float32)
    X = np.stack([z[i:i + T] for i in range(n - T)]); y = z[T:]; c = ntr - T
    return X[:c], y[:c], X[c:], y[c:]

class Seq(nn.Module):
    def __init__(s, cell): super().__init__(); s.r = (nn.RNN if cell == "rnn" else nn.LSTM)(1, 64, batch_first=True); s.o = nn.Linear(64, 1)
    def forward(s, x): h, _ = s.r(x.unsqueeze(-1)); return s.o(h[:, -1]).squeeze(-1)
class MLP(nn.Module):
    def __init__(s): super().__init__(); s.n = nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(s, x): return s.n(x).squeeze(-1)
def fit(m, X, y, seed):
    opt = torch.optim.Adam(m.parameters(), 1e-3); X, Y = torch.from_numpy(X), torch.from_numpy(y); g = torch.Generator().manual_seed(seed)
    for _ in range(EP):
        p = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 32):
            j = p[i:i + 32]; opt.zero_grad(); ((m(X[j]) - Y[j]) ** 2).mean().backward(); opt.step()
    return m
def pred(m, X):
    with torch.no_grad(): return m(torch.from_numpy(X)).numpy()
mae = lambda y, p: float(np.mean(np.abs(y - p)))

def train_all(Xtr, ytr):
    A = Xtr[:, -1:]; v = int(len(A) * .9)
    C, e = min(((C, e) for C in [0.1, 1, 10, 100] for e in [0.001, 0.01, 0.05, 0.1]),
               key=lambda ce: mae(ytr[v:], SVR(C=ce[0], epsilon=ce[1]).fit(A[:v], ytr[:v]).predict(A[v:])))
    d = min([2, 3, 4, 5, 6, 8, 10, None], key=lambda d: mae(ytr[v:], DecisionTreeRegressor(max_depth=d, random_state=0).fit(A[:v], ytr[:v]).predict(A[v:])))
    fixed = {"SVR": SVR(C=C, epsilon=e).fit(A, ytr), "DTR": DecisionTreeRegressor(max_depth=d, random_state=0).fit(A, ytr)}
    nets = {}
    for s in SEEDS:
        torch.manual_seed(s); mlp = fit(MLP(), A, ytr, s)
        torch.manual_seed(s); lstm = fit(Seq("lstm"), Xtr, ytr, s)
        torch.manual_seed(s); rnn = fit(Seq("rnn"), Xtr, ytr, s)
        nets[s] = {"MLP": mlp, "LSTM": lstm, "RNN": rnn}
    return fixed, nets

def evaluate(models, Xte, yte, tag, src, tgt, var, rows):
    fixed, nets = models; B = Xte[:, -1:]
    for s in SEEDS:
        P = {"Naive": Xte[:, -1], "SVR": fixed["SVR"].predict(B), "DTR": fixed["DTR"].predict(B),
             "MLP": pred(nets[s]["MLP"], B), "LSTM": pred(nets[s]["LSTM"], Xte), "RNN": pred(nets[s]["RNN"], Xte)}
        for m, p in P.items():
            p = np.asarray(p, np.float32)
            rows.append(dict(setting=tag, train_on=src, test_on=tgt, var=var, seed=s, model=m,
                             MAE=mae(yte, p), RMSE=float(np.sqrt(np.mean((yte - p) ** 2)))))

rows = []
jobs = [("mem", ("alibaba2018", "mem_util_percent"), [("google2019", "mem_util_percent"), ("azure_v2", "assigned_mem")]),
        ("cpu", ("alibaba2018", "cpu_util_percent"), [("google2019", "cpu_util_percent"), ("azure_v2", "cpu_usage")])]
for var, (src, scol), targets in jobs:
    Xs, ys, Xse, yse = series(src, scol); ali = train_all(Xs, ys)
    evaluate(ali, Xse, yse, "in-domain", src, src, var, rows)
    for tgt, tcol in targets:
        Xt, yt, Xte, yte = series(tgt, tcol)
        evaluate(ali, Xte, yte, "transfer", src, tgt, var, rows)                       # train Alibaba -> test đích
        evaluate(train_all(Xt, yt), Xte, yte, "in-domain", tgt, tgt, var, rows)        # đối chứng: train trên chính đích
        print(var, tgt, "xong", flush=True)
d = pd.DataFrame(rows); d.to_csv("results/transfer_runs.csv", index=False)
out = []
for (st, tr, te, var), g in d.groupby(["setting", "train_on", "test_on", "var"]):
    a = g.groupby("model").agg(MAE=("MAE", "mean"), MAE_std=("MAE", "std"), RMSE=("RMSE", "mean"))
    p = g.pivot(index="seed", columns="model", values="MAE")
    rank = list(a.loc[ORDER].MAE.sort_values(ascending=False).index)
    out.append(dict(setting=st, train_on=tr, test_on=te, var=var, **{f"{m}_MAE": a.MAE[m] for m in ["Naive"] + ORDER},
                    RNN_RMSE=a.RMSE["RNN"], ranking=" > ".join(rank), pattern_match=rank == ORDER,
                    RNN_best_seeds=int((p[["SVR", "DTR", "MLP", "LSTM"]].min(axis=1) > p.RNN).sum()),
                    RNN_beats_naive=bool(a.MAE["RNN"] < a.MAE["Naive"])))
o = pd.DataFrame(out).round(4); o.to_csv("results/transfer_summary.csv", index=False)
pd.set_option("display.width", 300); print(o.to_string(index=False))
