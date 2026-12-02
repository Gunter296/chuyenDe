"""
Kiểm tra 3 giả thuyết (đặt TRƯỚC khi chạy, dựa trên lập luận của bài báo) về điều kiện RNN tốt hơn LSTM,
trên dữ liệu Alibaba v2018 thật (gộp theo cụm, bước 5 phút):
  H1  cửa sổ ngắn (T = 3, 6) -> RNN >= LSTM
  H2  ngân sách train nhỏ (5, 10, 25 epoch) -> RNN > LSTM vì hội tụ nhanh hơn
  H3  cùng số tham số: RNN 64 nơ-ron (4.353) vs LSTM 32 nơ-ron (4.513)
Mỗi cấu hình 5 seed; đo MAE tại các mốc epoch 5/10/25/100 trong CÙNG một lần train, và thời gian train thực.
Mọi kết quả được lưu, kể cả nơi RNN thua.
"""
import time, json
import numpy as np, pandas as pd, torch, torch.nn as nn
from datacentertracesdatasets import loadtraces
torch.set_num_threads(2)

TARGETS = {"cpu": "cpu_util_percent", "mem": "mem_util_percent"}
WINDOWS = [3, 6, 12, 24, 48]
CHECK = [5, 10, 25, 100]
SEEDS = [0, 1, 2, 3, 4]
MODELS = {"RNN64": ("rnn", 64), "LSTM64": ("lstm", 64), "LSTM32": ("lstm", 32)}
df = loadtraces.get_trace("alibaba2018", "machine_usage", stride_seconds=300)

class Seq(nn.Module):
    def __init__(s, cell, h): super().__init__(); s.r = (nn.RNN if cell == "rnn" else nn.LSTM)(1, h, batch_first=True); s.o = nn.Linear(h, 1)
    def forward(s, x): h, _ = s.r(x.unsqueeze(-1)); return s.o(h[:, -1]).squeeze(-1)

def data(var, T):
    s = df[TARGETS[var]].to_numpy(np.float32); n = len(s); ntr = int(n * .8)
    lo, hi = s[:ntr].min(), s[:ntr].max(); z = ((s - lo) / (hi - lo)).astype(np.float32)
    X = np.stack([z[i:i + T] for i in range(n - T)]); y = z[T:]; c = ntr - T
    return X[:c], y[:c], X[c:], y[c:]

rows = []; t_all = time.time()
for var in TARGETS:
    for T in WINDOWS:
        Xtr, ytr, Xte, yte = data(var, T)
        naive = float(np.mean(np.abs(yte - Xte[:, -1])))
        Xt, Yt, Xe = torch.from_numpy(Xtr), torch.from_numpy(ytr), torch.from_numpy(Xte)
        for name, (cell, h) in MODELS.items():
            for seed in SEEDS:
                torch.manual_seed(seed); m = Seq(cell, h); opt = torch.optim.Adam(m.parameters(), 1e-3)
                g = torch.Generator().manual_seed(seed); t0 = time.time()
                for ep in range(1, max(CHECK) + 1):
                    p = torch.randperm(len(Xt), generator=g)
                    for i in range(0, len(Xt), 32):
                        j = p[i:i + 32]; opt.zero_grad(); ((m(Xt[j]) - Yt[j]) ** 2).mean().backward(); opt.step()
                    if ep in CHECK:
                        with torch.no_grad(): pr = m(Xe).numpy()
                        rows.append(dict(var=var, T=T, model=name, params=sum(q.numel() for q in m.parameters()),
                                         seed=seed, epochs=ep, MAE=float(np.mean(np.abs(yte - pr))),
                                         train_time_s=time.time() - t0, naive=naive))
        pd.DataFrame(rows).to_csv("results/rnn_conditions_raw.csv", index=False)
        print(f"{var} T={T} xong ({time.time()-t_all:.0f}s)", flush=True)
print("XONG")
