"""Phân tích kết quả rnn_conditions.py: RNN thắng LSTM ở điều kiện nào, có ổn định không."""
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv("results/rnn_conditions_raw.csv")
rows = []
for (var, T, ep), g in d.groupby(["var", "T", "epochs"]):
    p = g.pivot(index="seed", columns="model", values="MAE")
    tt = g.groupby("model").train_time_s.mean()
    r = dict(var=var, T=T, epochs=ep, naive=g.naive.iloc[0],
             RNN64=p.RNN64.mean(), LSTM64=p.LSTM64.mean(), LSTM32=p.LSTM32.mean(),
             RNN_std=p.RNN64.std(), LSTM64_std=p.LSTM64.std(),
             win_vs_LSTM64=int((p.RNN64 < p.LSTM64).sum()), win_vs_LSTM32=int((p.RNN64 < p.LSTM32).sum()),
             gap_vs_LSTM64=p.LSTM64.mean() - p.RNN64.mean(),
             p_vs_LSTM64=ttest_rel(p.RNN64, p.LSTM64).pvalue,
             p_vs_LSTM32=ttest_rel(p.RNN64, p.LSTM32).pvalue,
             time_RNN64=tt.RNN64, time_LSTM64=tt.LSTM64, time_LSTM32=tt.LSTM32,
             RNN_beats_naive=bool(p.RNN64.mean() < g.naive.iloc[0]))
    rows.append(r)
s = pd.DataFrame(rows)
s["RNN_best_robust"] = (s.win_vs_LSTM64 == 5) & (s.win_vs_LSTM32 == 5) & (s.p_vs_LSTM64 < .05) & s.RNN_beats_naive
s.round(4).to_csv("results/rnn_conditions_summary.csv", index=False)
pd.set_option("display.width", 220)
print(s[["var", "T", "epochs", "naive", "RNN64", "LSTM64", "LSTM32", "win_vs_LSTM64", "win_vs_LSTM32",
         "p_vs_LSTM64", "time_RNN64", "time_LSTM64", "RNN_best_robust"]].round(4).to_string(index=False))
print("\nSố điều kiện RNN thắng chắc chắn (5/5 seed vs cả 2 LSTM, p<0.05, thắng naive):",
      int(s.RNN_best_robust.sum()), "/", len(s))

# Hình: số seed RNN thắng LSTM64 theo T và epoch
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, var in zip(axes, ["cpu", "mem"]):
    m = s[s["var"] == var].pivot(index="epochs", columns="T", values="win_vs_LSTM64")
    im = ax.imshow(m.values, cmap="RdBu", vmin=0, vmax=5, aspect="auto")
    ax.set_xticks(range(len(m.columns)), m.columns); ax.set_yticks(range(len(m.index)), m.index)
    ax.set_xlabel("Cửa sổ T (bước 5 phút)"); ax.set_title(f"{var.upper()}: số seed RNN thắng LSTM-64 (/5)")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, int(m.values[i, j]), ha="center", va="center", fontsize=10)
axes[0].set_ylabel("Số epoch train")
fig.tight_layout(); fig.savefig("results/fig_rnn_conditions.png", dpi=160)
