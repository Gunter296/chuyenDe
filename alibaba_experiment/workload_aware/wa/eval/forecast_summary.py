"""Tổng hợp kết quả forecasting từ `predictions.npz` ra CSV trong `results/forecast/summary/`.

Gồm `per_machine_mae`, `pooled`, `mase`, `mae_new`, `overload`, `mean200`, `tests`, `latency`
(Spec §4.7).
Chỉ đánh giá trên đoạn test: origin `k` thỏa `cal_end <= k` và `k + hmax < n_bins`, điểm hợp lệ khi
`mask_k * mask_{k+h} = 1`. Dự báo ở thang % gốc đã clip [0, 100] (Spec §4.3).

Mỗi bảng theo seed có thêm dòng `seed = "mean"` (trung bình các seed hiện có).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wa.eval.forecast_metrics import mase, overload_scores, per_machine_mae, pooled_errors
from wa.eval.stats import dm_test, holm, wilcoxon_hl
from wa.graph.dataset import valid_origins
from wa.runner import DONE_NAME
from wa.train.predict import ForecastContext, measure_latency, seeds_for

logger = logging.getLogger(__name__)

_ALPHA = 0.05  # mức ý nghĩa của Holm và kết luận (Spec §4.7, kiểm định 4)
_REF_MODEL = "rnn_paper"  # model gốc của family F-A
_MAIN_MODEL = "gnn_gru"
# F-A: mỗi model mới so với RNN-paper; F-B: GNN+GRU so với từng ablation (Spec §4.7).
_FAMILY_A = ["gru_multi", "gnn_gru", "gnn_gru_level", "gnn_gru_no_inst", "gnn_gru_no_cont",
             "gnn_gru_app"]  # fmt: skip
_FAMILY_B = ["gnn_gru_level", "gnn_gru_no_inst", "gnn_gru_no_cont", "gnn_gru_app"]
_AVG_MODELS = ["naive", "rnn_paper", "gnn_gru"]  # model per-machine được lấy trung bình 200 máy
_MEAN_MODEL = "rnn_paper_mean200"


class _Eval:
    """Truth, mask và dự báo (đoạn test) của mọi run đã xong."""

    def __init__(self, cfg: dict[str, Any], models: list[str]) -> None:
        ctx = ForecastContext(cfg)
        self.cfg = cfg
        self.hs = ctx.hs
        self.horizons = ctx.horizons
        self.machines = list(ctx.store.machines)
        # Origin test: k >= cal_end và k + hmax < n_bins (Spec §3.2)
        self.ks = np.array(valid_origins(ctx.splits["test"], ctx.t_win, ctx.hmax))
        if len(self.ks) == 0:
            raise ValueError("Không có origin test hợp lệ")
        t = self.ks[:, None] + self.hs[None, :]
        # y: (K, M, H, 2); valid: (K, M, H) = mask_k * mask_{k+h}
        self.y = ctx.y_raw[:, t, :].transpose(1, 0, 2, 3)
        self.valid = ctx.mask[:, self.ks].T[:, :, None] * ctx.mask[:, t].transpose(1, 0, 2)
        # n_new tại bin origin k: số instance bắt đầu trong bin k (đã biết tại cuối bin k).
        self.new = (ctx.store._new["n_new"][:, self.ks].T > 0)[:, :, None] & (self.valid > 0)
        self.theta = [float(x) for x in cfg["theta_metric"]]
        self.preds: dict[str, dict[int, np.ndarray]] = {}
        results = Path(cfg["results_dir"]) / "forecast"
        for name in models:
            for seed in seeds_for(name, cfg):
                run = results / name / f"seed{seed}"
                if not (run / DONE_NAME).exists():
                    continue
                z = np.load(run / "predictions.npz")
                idx = self.ks - int(z["origins"][0])
                if idx.min() < 0 or idx.max() >= len(z["origins"]):
                    raise ValueError(f"{run}: origin không phủ đoạn test")
                self.preds.setdefault(name, {})[seed] = z["y_hat"][idx].astype(np.float64)
            if name not in self.preds:
                logger.warning("Bỏ qua %s: chưa có run nào hoàn tất", name)

    def per_machine(self, name: str) -> bool:
        """Có phải model per-machine (không tính mean200) không."""
        return name != _MEAN_MODEL

    def _runs(self, name: str, seeds: list[int] | None) -> list[np.ndarray]:
        """Dự báo của `name` theo các seed được chọn (mặc định mọi seed hiện có)."""
        by_seed = self.preds[name]
        return [by_seed[s] for s in (sorted(by_seed) if seeds is None else seeds)]

    def abs_err_mean(self, name: str, seeds: list[int] | None = None) -> np.ndarray:
        """|y_hat - y| trung bình qua seed, `(K, M, H, 2)`."""
        return np.mean([np.abs(p - self.y) for p in self._runs(name, seeds)], axis=0)

    def mae_machine_mean(self, name: str, seeds: list[int] | None = None) -> np.ndarray:
        """MAE từng máy (gộp qua origin), trung bình qua seed, `(M, H, 2)` (Spec §4.7, Wilcoxon)."""
        return np.mean(
            [per_machine_mae(self.y, p, self.valid) for p in self._runs(name, seeds)], axis=0
        )


def _add_mean(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Thêm dòng `seed = "mean"`: trung bình số theo `keys` trên mọi seed."""
    num = [c for c in df.columns if c not in keys and c != "seed" and df[c].dtype.kind in "fi"]
    mean = df.groupby(keys, sort=False)[num].mean().reset_index()
    mean["seed"] = "mean"
    return pd.concat([df.astype({"seed": object}), mean[df.columns]], ignore_index=True)


def _pooled_table(ev: _Eval) -> pd.DataFrame:
    """MAE/RMSE pooled theo (model, seed, h, c) (Spec §4.7)."""
    rows = []
    for name, by_seed in ev.preds.items():
        if not ev.per_machine(name):
            continue
        for seed, yh in by_seed.items():
            df = pooled_errors(ev.y, yh, ev.valid)
            df.insert(0, "seed", seed)
            df.insert(0, "model", name)
            df["horizon_bins"] = ev.hs[df["h"].to_numpy()]
            rows.append(df)
    return _add_mean(pd.concat(rows, ignore_index=True), ["model", "h", "c", "horizon_bins"])


def _mae_new_table(ev: _Eval) -> pd.DataFrame:
    """MAE-new: MAE chỉ trên (m, k) có n_new > 0 tại bin origin k (Spec §4.7).

    Công thức: MAE_new = (1/n) * sum |y - y_hat| trên điểm có valid = 1 và n_new_{m,k} > 0, với
    n_new_{m,k} là số instance bắt đầu trong bin origin k. Ô (h, c) không có điểm nào bị bỏ.
    """
    rows = []
    for name, by_seed in ev.preds.items():
        if not ev.per_machine(name):
            continue
        for seed, yh in by_seed.items():
            for j, hb in enumerate(ev.hs):
                sel = ev.new[:, :, j]
                n = int(sel.sum())
                if n == 0:
                    continue
                for c in range(2):
                    ae = np.abs(yh[:, :, j, c] - ev.y[:, :, j, c])[sel]
                    rows.append(
                        {"model": name, "seed": seed, "h": j, "horizon_bins": int(hb), "c": c,
                         "mae_new": float(ae.mean()), "n": n}
                    )  # fmt: skip
    if not rows:
        raise ValueError("Không có điểm test nào có n_new > 0 để tính MAE-new")
    return _add_mean(pd.DataFrame(rows), ["model", "h", "c", "horizon_bins"])


def _per_machine_table(ev: _Eval) -> pd.DataFrame:
    """MAE từng máy theo (model, seed, machine, h, c) (Spec §4.7)."""
    rows = []
    n_m, n_h = len(ev.machines), len(ev.hs)
    mm, hh, cc = np.meshgrid(np.arange(n_m), np.arange(n_h), np.arange(2), indexing="ij")
    for name, by_seed in ev.preds.items():
        if not ev.per_machine(name):
            continue
        for seed, yh in by_seed.items():
            mae = per_machine_mae(ev.y, yh, ev.valid)
            rows.append(
                pd.DataFrame(
                    {
                        "model": name,
                        "seed": seed,
                        "machine": np.array(ev.machines)[mm.ravel()],
                        "h": hh.ravel(),
                        "c": cc.ravel(),
                        "mae": mae.ravel(),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def _mase_table(ev: _Eval, pooled: pd.DataFrame) -> pd.DataFrame:
    """MASE pooled = MAE_model / MAE_naive theo (model, seed, h, c) (Spec §4.7)."""
    keys = ["h", "c"]
    naive = pooled[(pooled["model"] == "naive") & (pooled["seed"].astype(str) == "mean")]
    if naive.empty:
        raise ValueError("Cần run Naive để tính MASE")
    naive = naive.set_index(keys)["mae"]
    out = pooled[pooled["seed"].astype(str) != "mean"].copy()
    ref = naive.reindex(pd.MultiIndex.from_frame(out[keys])).to_numpy()
    out["mae_naive"] = ref
    out["mase"] = mase(out["mae"].to_numpy(), ref)
    out = out[["model", "seed", "h", "c", "horizon_bins", "mae", "mae_naive", "mase"]]
    return _add_mean(out, ["model", "h", "c", "horizon_bins"])


def _overload_table(ev: _Eval) -> pd.DataFrame:
    """Precision/recall/F1/AP phát hiện overload CPU theo (model, seed, theta, h) (Spec §4.7)."""
    rows = []
    for name, by_seed in ev.preds.items():
        if not ev.per_machine(name):
            continue
        for seed, yh in by_seed.items():
            for theta in ev.theta:
                for j, hb in enumerate(ev.hs):
                    sc = overload_scores(
                        ev.y[:, :, j, 0], yh[:, :, j, 0], theta, ev.valid[:, :, j] > 0
                    )
                    rows.append(
                        {"model": name, "seed": seed, "theta": theta, "h": j,
                         "horizon_bins": int(hb), **sc}
                    )  # fmt: skip
    return _add_mean(pd.DataFrame(rows), ["model", "theta", "h", "horizon_bins"])


def _mean200_table(ev: _Eval) -> pd.DataFrame:
    """So sánh (3) Spec §4.7: chấm trên chuỗi trung bình 200 máy.

    Truth: ybar_{k+h} = sum_m M y / sum_m M (M = mask_k * mask_{k+h}). Phương pháp (a): lấy
    trung bình dự báo per-machine cùng tập máy; phương pháp (b): RNN-paper dự báo thẳng chuỗi
    trung bình. MAE/RMSE pooled trên các (k, h) còn ít nhất một máy hợp lệ.
    """
    cnt = ev.valid.sum(axis=1)  # (K, H)
    ok = cnt > 0
    ybar = (ev.y * ev.valid[..., None]).sum(axis=1) / np.maximum(cnt, 1)[..., None]  # (K, H, 2)
    rows = []

    def add(method: str, seed: int, ybar_hat: np.ndarray) -> None:
        for j, hb in enumerate(ev.hs):
            for c in range(2):
                e = (ybar_hat[:, j, c] - ybar[:, j, c])[ok[:, j]]
                rows.append(
                    {"method": method, "seed": seed, "h": j, "horizon_bins": int(hb), "c": c,
                     "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e**2).mean())),
                     "n": int(e.size)}
                )  # fmt: skip

    for name in _AVG_MODELS:
        for seed, yh in ev.preds.get(name, {}).items():
            avg = (yh * ev.valid[..., None]).sum(axis=1) / np.maximum(cnt, 1)[..., None]
            add(f"{name}_avg200", seed, avg)
    for seed, yh in ev.preds.get(_MEAN_MODEL, {}).items():
        add(f"{_MEAN_MODEL}_direct", seed, yh[:, 0])
    if not rows:
        raise ValueError("Không có run nào cho so sánh trên chuỗi trung bình")
    return _add_mean(pd.DataFrame(rows), ["method", "h", "c", "horizon_bins"])


def _family_rows(ev: _Eval, family: str, pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """Wilcoxon + HL-CI + DM cho các cặp (A, B) x h x c của một family (Spec §4.7, mục 1-2).

    Mỗi cặp chỉ dùng **giao các seed** của A và B (ví dụ GNN+GRU seed 0-4 so với ablation seed
    0-2 thì dùng seed 0-2), nên hai bên trung bình cùng số seed; cột `seeds` ghi các seed đã dùng.
    """
    rows: list[dict[str, Any]] = []
    for a, b in pairs:
        if a not in ev.preds or b not in ev.preds:
            logger.warning("Bỏ cặp %s vs %s (%s): thiếu run", a, b, family)
            continue
        # Chỉ so trên seed chung của A và B: cùng số seed trung bình, không lệch phương sai.
        common = sorted(set(ev.preds[a]) & set(ev.preds[b]))
        if not common:
            logger.warning("Bỏ cặp %s vs %s (%s): không có seed chung", a, b, family)
            continue
        mae_a, mae_b = ev.mae_machine_mean(a, common), ev.mae_machine_mean(b, common)
        ae_a, ae_b = ev.abs_err_mean(a, common), ev.abs_err_mean(b, common)
        for j, hb in enumerate(ev.hs):
            for c in range(2):
                ma, mb = mae_a[:, j, c], mae_b[:, j, c]
                fin = np.isfinite(ma) & np.isfinite(mb)  # máy không có điểm hợp lệ: NaN, loại
                if not fin.any():
                    continue
                p_w, lo, hi = wilcoxon_hl(ma[fin], mb[fin])
                # d_k = (1/n_k) sum_m (|e^A_{m,k}| - |e^B_{m,k}|) trên máy hợp lệ tại (k, h)
                v = ev.valid[:, :, j]
                n_k = v.sum(axis=1)
                has = n_k > 0
                d = ((ae_a[:, :, j, c] - ae_b[:, :, j, c]) * v).sum(axis=1)[has] / n_k[has]
                p_dm = dm_test(d, int(hb))
                rows.append(
                    {"family": family, "a": a, "b": b, "h": j, "horizon_bins": int(hb), "c": c,
                     "seeds": ",".join(map(str, common)),
                     "n_machines": int(fin.sum()), "mae_a": float(ma[fin].mean()),
                     "mae_b": float(mb[fin].mean()), "wilcoxon_p": p_w, "hl_low": lo,
                     "hl_high": hi, "dm_p": p_dm}
                )  # fmt: skip
    return rows


def _tests_table(ev: _Eval) -> pd.DataFrame:
    """Hai family kiểm định đã khai báo trước, Holm trong từng family (Spec §4.7, D17).

    Kết luận "A tốt hơn B" khi p_Holm(Wilcoxon) < 0.05, p_Holm(DM) < 0.05 và HL-CI (của
    median MAE_A - MAE_B) nằm hẳn dưới 0.
    """
    parts = []
    for fam, pairs in (
        ("F-A", [(m, _REF_MODEL) for m in _FAMILY_A]),
        ("F-B", [(_MAIN_MODEL, m) for m in _FAMILY_B]),
    ):
        df = pd.DataFrame(_family_rows(ev, fam, pairs))
        if df.empty:
            continue
        df["holm_wilcoxon"] = holm(df["wilcoxon_p"].tolist())
        df["holm_dm"] = holm(df["dm_p"].tolist())
        better = (df["holm_wilcoxon"] < _ALPHA) & (df["holm_dm"] < _ALPHA) & (df["hl_high"] < 0)
        df["conclusion"] = np.where(better, "A tốt hơn B", "không đủ bằng chứng A tốt hơn B")
        parts.append(df)
    if not parts:
        raise ValueError("Không cặp nào đủ run để kiểm định (cần rnn_paper và model mới)")
    return pd.concat(parts, ignore_index=True)


def build_summary(cfg: dict[str, Any], models: list[str]) -> Path:
    """Ghi `per_machine_mae`, `pooled`, `mase`, `overload`, `mean200`, `tests` (Spec §4.7).

    Chỉ dùng run đã có `DONE`; model chưa có run nào bị bỏ qua kèm cảnh báo.

    Args:
        cfg: Cấu hình đầy đủ (`cache_dir`, `results_dir`, ...).
        models: Các khoá registry cần tổng hợp.

    Returns:
        Thư mục `results/forecast/summary`.

    Raises:
        ValueError: Thiếu Naive (cho MASE) hoặc không có cặp nào để kiểm định.
    """
    ev = _Eval(cfg, models)
    out = Path(cfg["results_dir"]) / "forecast" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    pooled = _pooled_table(ev)
    tables = {
        "pooled": pooled,
        "per_machine_mae": _per_machine_table(ev),
        "mase": _mase_table(ev, pooled),
        "mae_new": _mae_new_table(ev),
        "overload": _overload_table(ev),
        "mean200": _mean200_table(ev),
        "tests": _tests_table(ev),
    }
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    logger.info("Ghi summary vào %s", out)
    return out


def build_latency(cfg: dict[str, Any], models: list[str]) -> Path:
    """Ghi `latency.csv`: p50/p99 (ms) cho một lần dự báo cả machine, seed đầu của mỗi model.

    Args:
        cfg: Cấu hình đầy đủ.
        models: Các khoá registry; model chưa có run `DONE` bị bỏ qua.

    Returns:
        Đường dẫn `latency.csv`.
    """
    rows = []
    for name in models:
        seed = seeds_for(name, cfg)[0]
        if not (Path(cfg["results_dir"]) / "forecast" / name / f"seed{seed}" / DONE_NAME).exists():
            logger.warning("Bỏ qua latency %s: chưa có run", name)
            continue
        rows.append({"model": name, "seed": seed, **measure_latency(name, seed, cfg)})
    out = Path(cfg["results_dir"]) / "forecast" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "latency.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    return path
