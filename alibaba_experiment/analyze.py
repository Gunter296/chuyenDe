"""Tổng hợp kết quả: bảng trung bình ± độ lệch chuẩn, biểu đồ, file Excel,
và mô phỏng co giãn chủ động (phần mở rộng, không có trong bài báo)."""
import json, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results"
PAPER = {"SVR": (0.285, 0.350), "DTR": (0.270, 0.335), "MLP": (0.240, 0.310),
         "LSTM": (0.210, 0.275), "RNN": (0.190, 0.250)}
ORDER = ["Naive", "SVR", "DTR", "MLP", "LSTM", "RNN"]

runs = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/runs_*.csv"))])
summ = (runs.groupby(["target", "stride_s", "model"])
        .agg(MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
             RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
             MAE_pct=("MAE_pct", "mean"), RMSE_pct=("RMSE_pct", "mean"),
             runtime_s=("runtime_s", "mean"))
        .reset_index())
summ["order"] = summ["model"].map(ORDER.index)
summ = summ.sort_values(["target", "stride_s", "order"]).drop(columns="order")
summ["rank_MAE"] = summ.groupby(["target", "stride_s"])["MAE_mean"].rank().astype(int)
summ["paper_MAE"] = summ["model"].map(lambda m: PAPER.get(m, (None, None))[0])
summ["paper_RMSE"] = summ["model"].map(lambda m: PAPER.get(m, (None, None))[1])
print(summ.round(4).to_string())

# RNN vs LSTM theo cặp seed
pair = runs.pivot_table(index=["target", "stride_s", "seed"], columns="model", values="MAE").reset_index()
pair["RNN_minus_LSTM"] = pair["RNN"] - pair["LSTM"]
pair["RNN_beats_LSTM"] = pair["RNN_minus_LSTM"] < 0
pair["RNN_beats_SVR"] = pair["RNN"] < pair["SVR"]
print(pair.groupby(["target", "stride_s"])[["RNN_minus_LSTM", "RNN_beats_LSTM", "RNN_beats_SVR"]]
      .agg(["mean", "sum"]).round(4))

# ------------------------------------------------ biểu đồ
d = json.load(open(f"{R}/detail_cpu_util_percent_300s.json"))
lo, hi = d["scaler_min"], d["scaler_max"]
inv = lambda a: np.asarray(a) * (hi - lo) + lo

fig, ax = plt.subplots(figsize=(9, 3.6))
y = inv(d["y_test"]); n = 288  # 1 ngày
ax.plot(y[:n], color="#222", lw=1.4, label="Thực tế")
for m, c in [("RNN", "#d62728"), ("LSTM", "#1f77b4"), ("SVR", "#2ca02c")]:
    ax.plot(inv(d["preds"][m])[:n], lw=1, color=c, label=m)
ax.set_xlabel("Bước thời gian (5 phút) – 24 giờ đầu của tập test")
ax.set_ylabel("CPU trung bình cụm (%)")
ax.legend(ncol=4, frameon=False); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{R}/fig_pred_cpu.png", dpi=160)

fig, ax = plt.subplots(figsize=(6.5, 3.6))
for m, c in [("RNN", "#d62728"), ("LSTM", "#1f77b4"), ("MLP", "#ff7f0e")]:
    ax.plot(d["losses"][f"{m}_seed0"], color=c, label=m)
ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_ylabel("MSE huấn luyện (log)")
ax.legend(frameon=False); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{R}/fig_loss.png", dpi=160)

s = summ[(summ.target == "cpu_util_percent") & (summ.stride_s == 300)].set_index("model")
fig, ax = plt.subplots(figsize=(7, 3.6))
x = np.arange(5); mods = ORDER[1:]
ax.bar(x - .2, [PAPER[m][0] for m in mods], .4, label="Bài báo", color="#999")
ax.bar(x + .2, s.loc[mods, "MAE_mean"], .4, yerr=s.loc[mods, "MAE_std"], label="Tái tạo (5 seed)", color="#d62728")
ax.axhline(s.loc["Naive", "MAE_mean"], ls="--", color="k", lw=1, label="Naive (tái tạo)")
ax.set_xticks(x, mods); ax.set_ylabel("MAE (dữ liệu chuẩn hoá [0,1])")
ax.legend(frameon=False); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(f"{R}/fig_mae_vs_paper.png", dpi=160)

# ------------------------------------------------ mô phỏng co giãn chủ động
# Cấp phát cho bước t+1 = dự báo * (1 + headroom). Đo:
#  - SLA violation: % bước có tải thực > dung lượng cấp
#  - Over-provision: dung lượng thừa trung bình (điểm %)
auto = []
for h in [0.0, 0.05, 0.10, 0.20]:
    for m in ["Naive", "SVR", "LSTM", "RNN"]:
        p = inv(d["preds"][m]) if m != "Naive" else np.r_[y[0], y[:-1]]
        cap = p * (1 + h)
        auto.append(dict(headroom=h, model=m,
                         sla_violation_pct=100 * np.mean(y > cap),
                         over_prov_pct_points=np.mean(np.clip(cap - y, 0, None)),
                         under_prov_pct_points=np.mean(np.clip(y - cap, 0, None))))
auto.append(dict(headroom="static", model="Static (max train)",
                 sla_violation_pct=100 * np.mean(y > hi),
                 over_prov_pct_points=np.mean(np.clip(hi - y, 0, None)),
                 under_prov_pct_points=np.mean(np.clip(y - hi, 0, None))))
auto = pd.DataFrame(auto)
# So sánh công bằng: với mỗi mô hình, tìm headroom nhỏ nhất đạt vi phạm SLA <= 5%,
# rồi đo lượng tài nguyên dư thừa ở mức đó.
fair = []
for m in ["Naive", "SVR", "LSTM", "RNN"]:
    p = inv(d["preds"][m]) if m != "Naive" else np.r_[y[0], y[:-1]]
    for h in np.arange(0, 0.6, 0.0025):
        cap = p * (1 + h)
        if np.mean(y > cap) <= 0.05:
            fair.append(dict(model=m, headroom_needed=round(h, 4),
                             sla_violation_pct=100 * np.mean(y > cap),
                             over_prov_pct_points=np.mean(np.clip(cap - y, 0, None))))
            break
fair.append(dict(model="Static (max train)", headroom_needed=None,
                 sla_violation_pct=100 * np.mean(y > hi), over_prov_pct_points=np.mean(np.clip(hi - y, 0, None))))
fair = pd.DataFrame(fair); print(fair.round(3).to_string())
print(auto.round(3).to_string())

with pd.ExcelWriter(f"{R}/RNN_reproduction_alibaba2018.xlsx") as w:
    summ.round(5).to_excel(w, sheet_name="Summary", index=False)
    pair.round(5).to_excel(w, sheet_name="RNN_vs_LSTM_pairs", index=False)
    runs.round(5).to_excel(w, sheet_name="Raw_runs", index=False)
    auto.round(4).to_excel(w, sheet_name="Autoscaling_sim", index=False)
    fair.round(4).to_excel(w, sheet_name="Autoscaling_SLA5", index=False)
summ.to_csv(f"{R}/summary.csv", index=False); auto.to_csv(f"{R}/autoscaling.csv", index=False); fair.to_csv(f"{R}/autoscaling_sla5.csv", index=False)
