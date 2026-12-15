"""
Chạy 5 mô hình (SVR, DTR, MLP, LSTM, RNN) trên chuỗi tải trong file CSV và so với Bảng 1 của Yun Zi (2024).

    python demo.py                                   # file mặc định sample_load.csv, 5 seed
    python demo.py --seeds 0                         # 1 seed
Kết quả: results/  (bảng CSV + 3 hình)
"""
import argparse, json, os, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from simenv import run_models

PAPER = {"SVR": (0.285, 0.350), "DTR": (0.270, 0.335), "MLP": (0.240, 0.310), "LSTM": (0.210, 0.275), "RNN": (0.190, 0.250)}
M = list(PAPER)
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--data", default="sample_load.csv", help="file CSV chứa chuỗi tải")
ap.add_argument("--col", default=None, help="tên cột tải (mặc định: load, hoặc mem_util_percent)")
a = ap.parse_args()
os.makedirs("results", exist_ok=True)
line = lambda t: print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70, flush=True)

# ---------------------------------------------------------------- 1. dữ liệu
line("BƯỚC 1. DỮ LIỆU")
cfg = json.load(open("config.json")); df = pd.read_csv(a.data)
col = a.col or ("load" if "load" in df.columns else "mem_util_percent")
print(f"File: {a.data} | cột: {col}")
series = df[col].to_numpy(np.float32); ntr = int(len(series) * .8)
print(f"Chuỗi tải: {len(series)} bước x 5 phút = {len(series)*5/1440:.0f} ngày")
print(f"Train: {ntr} bước đầu (80%) | Test: {len(series)-ntr} bước cuối (20%)")
fig, ax = plt.subplots(figsize=(10, 3)); d = np.arange(len(series)) * 5 / 1440
ax.plot(d[:ntr], series[:ntr], lw=.5, color="#9e9e9e", label="Train (80%)"); ax.plot(d[ntr:], series[ntr:], lw=.5, color="#d62728", label="Test (20%)")
ax.set_xlabel("Ngày"); ax.set_ylabel("Tải (đơn vị tương đối)"); ax.set_title("Chuỗi tải"); ax.legend(fontsize=8); fig.tight_layout()
fig.savefig("results/fig1_du_lieu.png", dpi=150); print("-> results/fig1_du_lieu.png")

# ---------------------------------------------------------------- 2. mô hình
line("BƯỚC 2. NĂM MÔ HÌNH (giống bài báo)")
mc = cfg["models"]
print(f"RNN  (Elman RNN, nn.RNN)   : 1 lớp, {mc['RNN']['hidden']} nơ-ron ẩn, cửa sổ {mc['T']} bước (1 giờ), Adam lr {mc['RNN']['lr']}, {mc['RNN']['epochs']} epoch")
print(f"LSTM (nn.LSTM)             : 1 lớp, {mc['LSTM']['hidden']} nơ-ron ẩn, cửa sổ {mc['T']} bước, SGD lr {mc['LSTM']['lr']}, {mc['LSTM']['epochs']} epoch")
print(f"MLP  (Feedforward MLP)     : 1 lớp ẩn {mc['MLP']['hidden']} nơ-ron, thấy {mc['MLP']['last_k']} bước gần nhất")
print(f"SVR  (epsilon-SVR, RBF)    : C={mc['SVR']['C']}, gamma={mc['SVR']['gamma']}, thấy 1 bước gần nhất")
print(f"DTR  (CART)                : max_depth={mc['DTR']['max_depth']}, thấy 1 bước gần nhất")
print("Chuẩn hoá Min-Max [0,1] theo tập train, hàm mất mát MSE, đo MAE và RMSE trên tập test.")

# ---------------------------------------------------------------- 3. train
line(f"BƯỚC 3. HUẤN LUYỆN VÀ ĐÁNH GIÁ ({len(a.seeds)} seed)")
rows, keep = [], None; t0 = time.time()
for s in a.seeds:
    r = run_models(cfg["data"], mc, s, series=series, return_preds=True)
    if keep is None: keep = r
    for m in M: rows.append(dict(seed=s, model=m, MAE=r[m][0], RMSE=r[m][1]))
    print(f"seed {s}: " + " | ".join(f"{m} {r[m][0]:.3f}" for m in M) + f"   ({time.time()-t0:.0f} s)", flush=True)
runs = pd.DataFrame(rows); runs.to_csv("results/ket_qua_tung_seed.csv", index=False)

# ---------------------------------------------------------------- 4. kết quả
line("BƯỚC 4. KẾT QUẢ SO VỚI BẢNG 1 CỦA BÀI BÁO")
g = runs.groupby("model").agg(MAE=("MAE", "mean"), MAE_std=("MAE", "std"), RMSE=("RMSE", "mean"), RMSE_std=("RMSE", "std")).loc[M].fillna(0)
g["MAE_bai_bao"] = [PAPER[m][0] for m in M]; g["RMSE_bai_bao"] = [PAPER[m][1] for m in M]
g.round(4).to_csv("results/ket_qua_tong_hop.csv")
print(f"{'Mô hình':8}{'MAE':>16}{'MAE bài báo':>14}{'RMSE':>16}{'RMSE bài báo':>15}")
for m in M:
    print(f"{m:8}{g.MAE[m]:>9.3f} ± {g.MAE_std[m]:.3f}{g.MAE_bai_bao[m]:>14.3f}{g.RMSE[m]:>9.3f} ± {g.RMSE_std[m]:.3f}{g.RMSE_bai_bao[m]:>15.3f}")
rank = list(g.sort_values("MAE", ascending=False).index)
p = runs.pivot(index="seed", columns="model", values="MAE")
print(f"\nThứ hạng (sai số giảm dần): {' > '.join(rank)}   | bài báo: {' > '.join(M)}   | khớp: {rank == M}")
print(f"RNN tốt nhất ở {int((p[['SVR','DTR','MLP','LSTM']].min(axis=1) > p.RNN).sum())}/{len(p)} seed")

fig, axes = plt.subplots(1, 2, figsize=(11, 4)); x = np.arange(5)
for ax, met, top in zip(axes, ["MAE", "RMSE"], [.33, .41]):
    b1 = ax.bar(x - .18, g[f"{met}_bai_bao"], .34, color="#9e9e9e", label="Bài báo (Yun Zi, 2024)")
    b2 = ax.bar(x + .18, g[met], .34, yerr=g[f"{met}_std"], capsize=2, color="#d62728", label=f"Nhóm ({len(a.seeds)} seed)")
    ax.bar_label(b1, fmt="%.3f", fontsize=8); ax.bar_label(b2, labels=[f"{v:.3f}" for v in g[met]], fontsize=8, padding=2)
    ax.set_xticks(x, M); ax.set_title(met); ax.set_ylim(0, top); ax.grid(axis="y", alpha=.3)
axes[0].set_ylabel("Sai số (thang chuẩn hoá [0,1])"); axes[1].legend(fontsize=8)
fig.suptitle("MAE và RMSE: bài báo và nhóm"); fig.tight_layout(); fig.savefig("results/fig2_ket_qua.png", dpi=150)

y, k = keep["y_test"], 288
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.plot(y[:k], color="black", lw=1, label="Thực tế"); ax.plot(keep["RNN_pred"][:k], color="#d62728", lw=1, label="RNN")
ax.plot(keep["SVR_pred"][:k], color="#9e9e9e", lw=1, ls="--", label="SVR")
ax.set_xlabel("Bước 5 phút (24 giờ đầu của tập test)"); ax.set_ylabel("Tải (chuẩn hoá)"); ax.set_title("Dự báo của RNN và SVR (seed đầu tiên)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("results/fig3_du_bao.png", dpi=150)
print("\n-> results/fig2_ket_qua.png, results/fig3_du_bao.png, results/ket_qua_tong_hop.csv")
print(f"Xong sau {time.time()-t0:.0f} giây.")
