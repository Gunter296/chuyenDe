"""Registry model, train + dự báo ghi `predictions.npz`, vector residual cho OR (Spec §4.3-§4.7).

Mỗi run nằm ở `results/forecast/{model}/seed{s}/` gồm `model.pt` (trừ Naive), `predictions.npz`
và `DONE`; được bọc bởi `wa.runner.run_once` nên tắt máy giữa chừng rồi chạy lại là an toàn
(Review Focus #4).

Quy ước dữ liệu:
  * `y_raw` `(M, K, 2)`: CPU%, MEM% thang % gốc; `mask` `(M, K)`: 1 nếu bin hợp lệ (Spec §4.1).
  * `predictions.npz`: `y_hat` float32 `(K_origin, M, H, 2)`; phần tử `y_hat[i, m, j, c]` là dự
    báo tạo tại cuối bin `origins[i]` cho bin `origins[i] + horizons[j]`, thang % gốc, đã clip
    vào [0, 100]; `origins` int32 `(K_origin,)`; `machines` str `(M,)`.
  * Origin phủ `k` thuộc `[fit_end - 1, n_bins - 2]` (mọi origin cần cho val/cal/test).
Chống leakage: scaler (Min-Max, Delta mu/sigma) chỉ fit trên bin `< fit_end`.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from wa.config import split_bounds
from wa.data.scaling import DeltaScaler, FeatureScaler
from wa.env import get_device
from wa.graph.dataset import BlockDataset, valid_origins
from wa.graph.snapshot import FEATURES, CacheStore, load_scalers, raw_snapshot
from wa.models.baselines import GRUMulti, PaperRNN, naive_predict
from wa.models.hetero_gnn_gru import HeteroGNNGRU
from wa.runner import run_once
from wa.train.trainer import (
    gnn_block_step,
    masked_mse,
    reconstruct_delta,
    set_seed,
    train_loop,
)

logger = logging.getLogger(__name__)

_PCT_MIN, _PCT_MAX = 0.0, 100.0  # biên thang % (Spec §4.3: mọi model clip vào [0, 100])
_N_CH = 2  # số resource: CPU (0), MEM (1)
_MEAN200 = "mean200"  # tên "machine" duy nhất của model train trên chuỗi trung bình


@dataclass(frozen=True)
class ModelSpec:
    """Mô tả một model trong registry (Spec §4.6).

    Attributes:
        kind: `naive`, `rnn`, `lstm`, `rnn_mean200`, `gru_multi` hoặc `gnn`.
        edge_set: Khoá của `EDGE_SETS` (chỉ `gnn`); `None` với các model khác.
        target: `delta` (Delta z-score), `level` (Min-Max) hoặc `None` (Naive).
        seeds_key: Khoá trong `cfg["seeds"]` quy định danh sách seed (Spec §3.4, §12.1).
    """

    kind: str
    edge_set: str | None
    target: str | None
    seeds_key: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    # Model chính (seed 0-4)
    "naive": ModelSpec("naive", None, None, "forecast_main"),
    "rnn_paper": ModelSpec("rnn", None, "level", "forecast_main"),
    "lstm_paper": ModelSpec("lstm", None, "level", "forecast_main"),
    "gru_multi": ModelSpec("gru_multi", None, "delta", "forecast_main"),
    "gnn_gru": ModelSpec("gnn", "full", "delta", "forecast_main"),
    # RNN-paper train trên chuỗi trung bình 200 máy: so sánh thứ (3) ở Spec §4.7
    "rnn_paper_mean200": ModelSpec("rnn_mean200", None, "level", "forecast_main"),
    # Ablation (seed 0-2)
    "gnn_gru_level": ModelSpec("gnn", "full", "level", "forecast_ablation"),
    "gnn_gru_no_inst": ModelSpec("gnn", "no_inst", "delta", "forecast_ablation"),
    "gnn_gru_no_cont": ModelSpec("gnn", "no_cont", "delta", "forecast_ablation"),
    "gnn_gru_app": ModelSpec("gnn", "app", "delta", "forecast_ablation"),
}


def seeds_for(name: str, cfg: dict[str, Any]) -> list[int]:
    """Danh sách seed cần chạy của một model (Spec §12.1).

    Args:
        name: Khoá của `MODEL_REGISTRY`.
        cfg: Cấu hình (cần `seeds`).

    Returns:
        Seed theo `spec.seeds_key`; Naive không train nên chỉ một lượt (seed đầu tiên).

    Raises:
        ValueError: `name` không có trong registry.
    """
    spec = _spec(name)
    seeds = [int(s) for s in cfg["seeds"][spec.seeds_key]]
    return seeds[:1] if spec.kind == "naive" else seeds


def _spec(name: str) -> ModelSpec:
    """Tra registry, báo lỗi rõ nếu tên lạ."""
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Model không có trong registry: {name!r}; chọn từ {sorted(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[name]


# ----------------------------------------------------------------------------- ngữ cảnh dữ liệu

_STORE_CACHE: dict[str, CacheStore] = {}
_FEAT_CACHE: dict[str, np.ndarray] = {}


def get_store(cache_dir: Path) -> CacheStore:
    """Nạp `CacheStore` một lần cho mỗi thư mục cache (tránh đọc parquet lại ở mỗi run).

    Args:
        cache_dir: Thư mục cache của Task 2-3.

    Returns:
        `CacheStore` dùng chung trong tiến trình.
    """
    key = str(Path(cache_dir).resolve())
    if key not in _STORE_CACHE:
        _STORE_CACHE[key] = CacheStore(Path(cache_dir))
    return _STORE_CACHE[key]


def fit_delta_scaler(
    y_raw: np.ndarray, mask: np.ndarray, fit_end: int, horizons: list[int]
) -> DeltaScaler:
    """Fit mu, sigma của Delta chỉ trên mẫu fit (Spec §4.3).

    Mẫu hợp lệ: `k + hmax < fit_end` và `M_{m,k,h} = mask_{m,k} * mask_{m,k+h} = 1`.
    Delta_{m,k,h} = y_{m,k+h} - y_{m,k} (thang %).

    Args:
        y_raw: `(M, K, 2)` thang %.
        mask: `(M, K)` 0/1.
        fit_end: Biên fit (bin, không gồm).
        horizons: Các horizon (bin).

    Returns:
        `DeltaScaler` đã fit; `mu`, `sigma` shape `(H, 2)`.

    Raises:
        ValueError: Không có mẫu fit nào cho một horizon.
    """
    hs = np.asarray(horizons, dtype=np.int64)
    ks = np.arange(0, fit_end - int(hs.max()))
    tgt = ks[:, None] + hs[None, :]  # (nk, H)
    delta = y_raw[:, tgt, :] - y_raw[:, ks, None, :]  # (M, nk, H, 2)
    valid = mask[:, ks, None] * mask[:, tgt]  # (M, nk, H)
    n_h = len(hs)
    return DeltaScaler().fit(delta.reshape(-1, n_h, _N_CH), valid.reshape(-1, n_h) > 0)


class ForecastContext:
    """Dữ liệu dùng chung của một run: cache, scaler (chỉ fit), split, device (Spec §3.2)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        """Nạp cache, scaler và mốc split từ `cfg`.

        Args:
            cfg: Cấu hình đầy đủ (`cache_dir`, `n_bins`, `T`, `horizons`, `hidden`, ...).

        Raises:
            ValueError: Số bin của cache khác `n_bins`, hoặc `fit_end` quá nhỏ cho T.
            FileNotFoundError: Thiếu `scalers.json` hoặc file cache.
        """
        cache = Path(cfg["cache_dir"])
        self.cfg = cfg
        self.cache = cache
        self.store = get_store(cache)
        n_bins = int(cfg["n_bins"])
        if self.store.n_bins != n_bins:
            raise ValueError(f"Cache có {self.store.n_bins} bin, cấu hình kỳ vọng {n_bins}")
        self.n_bins = n_bins
        self.splits = split_bounds(n_bins)
        self.t_win = int(cfg["T"])
        self.horizons = [int(h) for h in cfg["horizons"]]
        self.hs = np.asarray(self.horizons, dtype=np.int64)
        self.hmax = int(self.hs.max())
        self.n_h = len(self.horizons)
        self.hidden = int(cfg["hidden"])
        self.device = get_device(bool(cfg.get("prefer_gpu", True)))
        self.y_raw = self.store.y_raw
        self.mask = self.store.mask.astype(np.float64)
        self.scalers = load_scalers(cache / "scalers.json")
        fit_end = self.splits["fit"][1]
        # Origin phủ [fit_end - 1, n_bins - 2] (Spec §4.7: cần cho val/cal/test).
        self.pred_origins = np.arange(fit_end - 1, n_bins - 1)
        if fit_end - 1 < self.t_win - 1:
            raise ValueError(f"fit_end={fit_end} quá nhỏ cho T={self.t_win}")
        self._delta: DeltaScaler | None = None

    @property
    def delta_scaler(self) -> DeltaScaler:
        """Delta mu/sigma, fit trên đoạn fit (Spec §4.3)."""
        if self._delta is None:
            self._delta = fit_delta_scaler(
                self.y_raw, self.mask, self.splits["fit"][1], self.horizons
            )
        return self._delta

    @property
    def level_scaler(self) -> FeatureScaler:
        """Scaler Min-Max của node machine (cột cpu, mem), fit trên đoạn fit (Spec §3.3)."""
        return self.scalers["machine"]

    def level_bounds(
        self, y_in: np.ndarray, mask_in: np.ndarray, own_fit: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """`(lo, hi)` shape `(2,)` của Min-Max Level.

        `own_fit` (chuỗi trung bình) thì fit lại trên chính chuỗi đó, chỉ bin fit và mask = 1;
        ngược lại lấy từ scaler machine chung (cùng scaler với mọi model khác, Spec §4.6).
        """
        if own_fit:
            fit_end = self.splits["fit"][1]
            sel = mask_in[0, :fit_end] > 0
            ys = y_in[0, :fit_end][sel]
            return ys.min(axis=0), ys.max(axis=0)
        sc = self.level_scaler
        lo = np.array([sc.min["cpu"], sc.min["mem"]])
        hi = np.array([sc.max["cpu"], sc.max["mem"]])
        return lo, hi

    def machine_features(self) -> np.ndarray:
        """Feature hàng machine đã scale `(M, K, F)` float32 cho GRU-multi (Spec §4.2, §4.6)."""
        key = str(self.cache.resolve())
        if key not in _FEAT_CACHE:
            sc = self.level_scaler
            rows = []
            for k in range(self.n_bins):
                fr = raw_snapshot(self.store, k, "no_inst")[0]["machine"]
                rows.append(sc.transform(fr)[FEATURES["machine"]].to_numpy(np.float32))
            _FEAT_CACHE[key] = np.stack(rows, axis=1)
        return _FEAT_CACHE[key]

    def mean_series(self) -> tuple[np.ndarray, np.ndarray]:
        """Chuỗi trung bình qua các machine hợp lệ: `y (1, K, 2)` %, `mask (1, K)`.

        Công thức: ybar_k = sum_m mask_{m,k} y_{m,k} / sum_m mask_{m,k}; bin không còn machine
        hợp lệ thì mask = 0 (Spec §4.7 (3)).
        """
        cnt = self.mask.sum(axis=0)
        ybar = (self.y_raw * self.mask[..., None]).sum(axis=0) / np.maximum(cnt, 1.0)[:, None]
        return ybar[None], (cnt > 0).astype(np.float64)[None]


# --------------------------------------------------------------------------- RNN / LSTM (Level)


class _PerChannelRNN(nn.Module):
    """Hai `PaperRNN` độc lập, một cho CPU, một cho MEM (Spec §4.6)."""

    def __init__(self, cell: str, hidden: int, n_h: int) -> None:
        super().__init__()
        self.nets = nn.ModuleList([PaperRNN(cell, hidden, n_h) for _ in range(_N_CH)])  # type: ignore[arg-type]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`x (B, T, 2)` Min-Max -> `(B, H, 2)` Min-Max."""
        return torch.stack([net(x[..., c]) for c, net in enumerate(self.nets)], dim=-1)


def _windows(arr: np.ndarray, ks: np.ndarray, t_win: int) -> np.ndarray:
    """Cửa sổ lịch sử `arr[:, k-T+1..k]` -> `(len(ks) * M, T, C)`, thứ tự (k, m)."""
    idx = ks[:, None] + np.arange(-t_win + 1, 1)[None, :]
    w = arr[:, idx, :].transpose(1, 0, 2, 3)
    return w.reshape(-1, t_win, arr.shape[2])


def _targets(
    arr: np.ndarray, mask: np.ndarray, ks: np.ndarray, hs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Target `arr[:, k+h]` `(len(ks) * M, H, C)` và `valid = mask_k * mask_{k+h}` `(.., H)`."""
    t = ks[:, None] + hs[None, :]
    y = arr[:, t, :].transpose(1, 0, 2, 3).reshape(-1, len(hs), arr.shape[2])
    v = mask[:, ks].T[:, :, None] * mask[:, t].transpose(1, 0, 2)
    return y, v.reshape(-1, len(hs))


class _RNNData:
    """Chuỗi vào/ra cho nhóm RNN: chuỗi %, mask, Min-Max và cặp (lo, hi)."""

    def __init__(self, spec: ModelSpec, ctx: ForecastContext) -> None:
        if spec.kind == "rnn_mean200":
            self.y_in, self.m_in = ctx.mean_series()
        else:
            self.y_in, self.m_in = ctx.y_raw, ctx.mask
        self.lo, self.hi = ctx.level_bounds(self.y_in, self.m_in, spec.kind == "rnn_mean200")
        self.eps = ctx.level_scaler.eps
        # y~ = (y - min_fit) / (max_fit - min_fit + eps)  (Spec §3.3)
        self.ys = (self.y_in - self.lo) / (self.hi - self.lo + self.eps)

    def to_pct(self, pred: np.ndarray) -> np.ndarray:
        """Đưa Level Min-Max về %: y = y~ * (max - min + eps) + min, clip [0, 100] (Spec §4.3)."""
        return np.clip(pred * (self.hi - self.lo + self.eps) + self.lo, _PCT_MIN, _PCT_MAX)


def _rnn_forward(
    model: _PerChannelRNN, x: np.ndarray, device: torch.device, chunk: int
) -> np.ndarray:
    """Suy luận theo chunk -> `(N, H, 2)` Min-Max."""
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            xb = torch.from_numpy(x[i : i + chunk].astype(np.float32)).to(device)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out, axis=0)


def _write_json_atomic(path: Path, obj: Any) -> None:
    """Ghi JSON nguyên tử (`.tmp` rồi `os.replace`) để trang theo dõi không đọc file nửa chừng."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, path)


def _partial_writer(run_dir: Path, channel: int | None) -> Callable[[dict[str, Any]], None]:
    """Hàm `on_epoch` ghi `history_partial.json` (loss, val MAE theo epoch, channel đang train)."""

    def write(hist: dict[str, Any]) -> None:
        _write_json_atomic(
            run_dir / "history_partial.json",
            {"c": channel, "train_loss": hist["train_loss"], "val_mae": hist["val_mae"]},
        )

    return write


def has_resume_state(run_dir: Path) -> bool:
    """True nếu run dở trong `run_dir` có state hay channel đã xong để resume."""
    run_dir = Path(run_dir)
    names = ("state.pt", "state_c*.pt", "net_c*.pt")
    return any(next(run_dir.glob(n), None) is not None for n in names)


def _train_rnn(
    spec: ModelSpec,
    ctx: ForecastContext,
    model: _PerChannelRNN,
    seed: int,
    run_dir: Path,
    stop: Any | None = None,
) -> list[dict[str, Any]]:
    """Train từng channel riêng (Adam, batch `rnn_batch` = 32, Spec §4.6) rồi gộp `model.pt`.

    Resume: channel đã xong có `net_c{c}.pt` + `hist_c{c}.json` và được bỏ qua; channel dở có
    `state_c{c}.pt` (xem `train_loop`). Các file này bị xoá sau khi `model.pt` đã ghi.
    """
    cfg = ctx.cfg
    data = _RNNData(spec, ctx)
    ks_tr = np.array(valid_origins(ctx.splits["fit"], ctx.t_win, ctx.hmax))
    ks_va = np.array(valid_origins(ctx.splits["val"], ctx.t_win, ctx.hmax))
    if len(ks_tr) == 0 or len(ks_va) == 0:
        raise ValueError("Không có origin hợp lệ cho fit hoặc val")
    x_tr = _windows(data.ys, ks_tr, ctx.t_win)
    y_tr, v_tr = _targets(data.ys, data.m_in, ks_tr, ctx.hs)
    x_va = _windows(data.ys, ks_va, ctx.t_win)
    yraw_va, v_va = _targets(data.y_in, data.m_in, ks_va, ctx.hs)
    if v_va.sum() == 0:
        raise ValueError("Không có điểm val hợp lệ để early stopping")
    bs, chunk = int(cfg["train"]["rnn_batch"]), int(cfg["forecast"]["eval_chunk"])
    dev = ctx.device
    hist: list[dict[str, Any]] = []
    for c, net in enumerate(model.nets):
        net_pt, hist_json = run_dir / f"net_c{c}.pt", run_dir / f"hist_c{c}.json"
        if net_pt.is_file() and hist_json.is_file():
            net.load_state_dict(torch.load(net_pt, map_location=dev))
            hist.append(json.loads(hist_json.read_text(encoding="utf-8")))
            continue
        xt = torch.from_numpy(x_tr[:, :, c].astype(np.float32)).to(dev)
        yt = torch.from_numpy(y_tr[:, :, c].astype(np.float32)).to(dev)
        vt = torch.from_numpy(v_tr.astype(np.float32)).to(dev)

        def train_iter(xt=xt, yt=yt, vt=vt, net=net):
            perm = torch.randperm(len(xt))  # RNG toàn cục đã seed bởi train_loop
            for i in range(0, len(perm), bs):
                idx = perm[i : i + bs].to(dev)
                # Loss một channel = masked_mse với channel nhân đôi (mẫu số 2 * n triệt tiêu).
                pred = net(xt[idx]).unsqueeze(-1).expand(-1, -1, _N_CH)
                tgt = yt[idx].unsqueeze(-1).expand(-1, -1, _N_CH)
                yield masked_mse(pred, tgt, vt[idx])

        def val_mae(net_: nn.Module, c=c) -> float:
            out = []
            with torch.no_grad():
                for i in range(0, len(x_va), chunk):
                    xb = torch.from_numpy(x_va[i : i + chunk, :, c].astype(np.float32)).to(dev)
                    out.append(net_(xb).cpu().numpy())
            pct = np.clip(
                np.concatenate(out) * (data.hi[c] - data.lo[c] + data.eps) + data.lo[c],
                _PCT_MIN,
                _PCT_MAX,
            )
            # MAE = sum(valid * |y - y_hat|) / sum(valid), thang %
            return float((np.abs(pct - yraw_va[:, :, c]) * v_va).sum() / v_va.sum())

        h = train_loop(
            net, train_iter, val_mae, cfg, seed, run_dir / f"ckpt_c{c}.pt", dev,
            state_path=run_dir / f"state_c{c}.pt", stop=stop,
            on_epoch=_partial_writer(run_dir, c),
        )  # fmt: skip
        hist.append(h)
        (run_dir / f"ckpt_c{c}.pt").unlink()  # trọng số tốt đã nạp lại vào net
        _write_json_atomic(hist_json, h)
        torch.save(net.state_dict(), net_pt)
    model.to(dev)
    torch.save(model.state_dict(), run_dir / "model.pt")
    for tmp in (*run_dir.glob("net_c*.pt"), *run_dir.glob("hist_c*.json")):
        tmp.unlink()
    return hist


def _predict_rnn(
    spec: ModelSpec, ctx: ForecastContext, model: _PerChannelRNN, ks: np.ndarray
) -> np.ndarray:
    """Dự báo % `(len(ks), M', H, 2)` từ cửa sổ T bin kết thúc tại mỗi origin."""
    data = _RNNData(spec, ctx)
    chunk = int(ctx.cfg["forecast"]["eval_chunk"])
    x = _windows(data.ys, ks, ctx.t_win)
    pred = _rnn_forward(model.eval(), x, ctx.device, chunk)
    return data.to_pct(pred).reshape(len(ks), data.y_in.shape[0], ctx.n_h, _N_CH)


# ---------------------------------------------------------------------- GRU-multi và GNN+GRU


class _NoGraphBlocks(BlockDataset):
    """`BlockDataset` không đọc snapshot: dùng lại target/valid cho GRU-multi (Spec §4.6)."""

    def _load(self, k: int) -> Any:
        return None


def _block_dataset(spec: ModelSpec, ctx: ForecastContext, split: str) -> BlockDataset:
    """Dataset block cho origin hợp lệ của một đoạn split (Spec §3.2, §4.5)."""
    ks = valid_origins(ctx.splits[split], ctx.t_win, ctx.hmax)
    if not ks:
        raise ValueError(f"Không có origin hợp lệ trong đoạn {split}")
    is_delta = spec.target == "delta"
    cls = BlockDataset if spec.kind == "gnn" else _NoGraphBlocks
    return cls(
        ctx.cache / "snapshots" / (spec.edge_set or "full"),
        ks,
        int(ctx.cfg["train"]["block_bins"]),
        ctx.t_win,
        ctx.horizons,
        ctx.y_raw,
        ctx.mask,
        ctx.delta_scaler if is_delta else None,
        None if is_delta else ctx.level_scaler,
    )


def _to_pct(spec: ModelSpec, ctx: ForecastContext, pred: np.ndarray, y_k: np.ndarray) -> np.ndarray:
    """Đưa đầu ra model `(nb, M, H, 2)` về % (Spec §4.3).

    Delta: y_hat = y_k + sigma * d + mu (clip). Level: y_hat = y~ * (max - min + eps) + min (clip).
    """
    if spec.target == "delta":
        return reconstruct_delta(y_k[:, :, None, :], pred, ctx.delta_scaler)
    sc = ctx.level_scaler
    lo = np.array([sc.min["cpu"], sc.min["mem"]])
    hi = np.array([sc.max["cpu"], sc.max["mem"]])
    return np.clip(pred * (hi - lo + sc.eps) + lo, _PCT_MIN, _PCT_MAX)


def _gru_window(feat: torch.Tensor, ks: np.ndarray, t_win: int) -> torch.Tensor:
    """Cửa sổ feature `(nb * M, T, F)` cho các origin liên tiếp `ks`."""
    idx = torch.from_numpy(ks[:, None] + np.arange(-t_win + 1, 1)[None, :]).to(feat.device)
    w = feat[:, idx, :]  # (M, nb, T, F)
    return w.permute(1, 0, 2, 3).reshape(-1, t_win, feat.shape[2])


def _load_snapshots(snap_dir: Path, ks: range) -> list[Any]:
    """Nạp `G_k` từ đĩa."""
    out = []
    for k in ks:
        path = snap_dir / f"G_{k:04d}.pt"
        if not path.is_file():
            raise FileNotFoundError(
                f"Thiếu snapshot {path}; chạy scripts/02_precompute_snapshots.py"
            )
        out.append(torch.load(path, weights_only=False))
    return out


def _forward_block(
    spec: ModelSpec,
    ctx: ForecastContext,
    model: nn.Module,
    ks: np.ndarray,
    graphs: list[Any] | None,
    feat: torch.Tensor | None,
) -> torch.Tensor:
    """Đầu ra thô `(nb, M, H, 2)` của GRU-multi hoặc GNN+GRU cho block origin `ks`."""
    nb = len(ks)
    if spec.kind == "gnn":
        assert graphs is not None
        return model.forward_block([g.to(ctx.device) for g in graphs], nb, ctx.t_win)  # type: ignore[operator]
    assert feat is not None
    out = model(_gru_window(feat, ks, ctx.t_win))
    return out.view(nb, -1, ctx.n_h, _N_CH)


def _train_blocks(
    spec: ModelSpec,
    ctx: ForecastContext,
    model: nn.Module,
    seed: int,
    run_dir: Path,
    stop: Any | None = None,
) -> dict[str, Any]:
    """Train GRU-multi / GNN+GRU theo block origin, early stop theo MAE val (Spec §4.5, §12.2)."""
    ds_tr = _block_dataset(spec, ctx, "fit")
    ds_va = _block_dataset(spec, ctx, "val")
    feat = torch.from_numpy(ctx.machine_features()).to(ctx.device) if spec.kind != "gnn" else None
    dev = ctx.device

    def train_iter():
        # Thứ tự block xáo trộn mỗi epoch (Spec §12.2).
        for i in torch.randperm(len(ds_tr)).tolist():
            item = ds_tr[i]
            if spec.kind == "gnn":
                yield gnn_block_step(model, item, dev)  # type: ignore[arg-type]
            else:
                ks = item["origins"].numpy()
                pred = _forward_block(spec, ctx, model, ks, None, feat)
                yield masked_mse(pred, item["target"].to(dev), item["valid"].to(dev))

    def val_mae(model_: nn.Module) -> float:
        tot, cnt = 0.0, 0.0
        with torch.no_grad():
            for i in range(len(ds_va)):
                item = ds_va[i]
                ks = item["origins"].numpy()
                raw = _forward_block(spec, ctx, model_, ks, item["graphs"], feat).cpu().numpy()
                pct = _to_pct(spec, ctx, raw, item["y_k"].numpy().astype(np.float64))
                y_f = ctx.y_raw[:, ks[:, None] + ctx.hs[None, :], :].transpose(1, 0, 2, 3)
                v = item["valid"].numpy().astype(np.float64)
                # MAE = sum(valid * |y - y_hat|) / sum(valid), thang %; mask hai đầu (Spec §4.3)
                tot += float((np.abs(pct - y_f) * v[..., None]).sum())
                cnt += float(v.sum()) * _N_CH
        if cnt == 0:
            raise ValueError("Không có điểm val hợp lệ để early stopping")
        return tot / cnt

    return train_loop(
        model, train_iter, val_mae, ctx.cfg, seed, run_dir / "model.pt", dev,
        state_path=run_dir / "state.pt", stop=stop, on_epoch=_partial_writer(run_dir, None),
    )  # fmt: skip


def _predict_blocks(
    spec: ModelSpec, ctx: ForecastContext, model: nn.Module, ks: np.ndarray
) -> np.ndarray:
    """Dự báo % `(len(ks), M, H, 2)` cho GRU-multi / GNN+GRU, theo block origin liên tiếp."""
    block = int(ctx.cfg["train"]["block_bins"])
    snap = ctx.cache / "snapshots" / (spec.edge_set or "full")
    feat = torch.from_numpy(ctx.machine_features()).to(ctx.device) if spec.kind != "gnn" else None
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ks), block):
            kb = ks[i : i + block]
            graphs = None
            if spec.kind == "gnn":
                graphs = _load_snapshots(snap, range(int(kb[0]) - ctx.t_win + 1, int(kb[-1]) + 1))
            raw = _forward_block(spec, ctx, model, kb, graphs, feat).cpu().numpy()
            out.append(_to_pct(spec, ctx, raw, ctx.y_raw[:, kb, :].transpose(1, 0, 2)))
    return np.concatenate(out, axis=0)


# ------------------------------------------------------------------------------- điều phối


def _build_model(spec: ModelSpec, ctx: ForecastContext, seed: int) -> nn.Module | None:
    """Dựng model chưa train; `set_seed` trước để init phụ thuộc seed (Spec §3.4)."""
    set_seed(seed)
    if spec.kind == "naive":
        return None
    if spec.kind in ("rnn", "lstm", "rnn_mean200"):
        cell = "lstm" if spec.kind == "lstm" else "rnn"
        return _PerChannelRNN(cell, ctx.hidden, ctx.n_h).to(ctx.device)
    if spec.kind == "gru_multi":
        n_f = ctx.machine_features().shape[2]
        return GRUMulti(n_f, ctx.hidden, ctx.n_h).to(ctx.device)
    if spec.kind == "gnn":
        snap = ctx.cache / "snapshots" / str(spec.edge_set)
        g = _load_snapshots(snap, range(ctx.t_win - 1, ctx.t_win))[0]
        in_dims = {nt: int(g[nt].x.shape[1]) for nt in g.node_types}
        return HeteroGNNGRU(
            g.metadata(),
            in_dims,
            hidden=ctx.hidden,
            layers=int(ctx.cfg["gnn_layers"]),
            n_h=ctx.n_h,
        ).to(ctx.device)
    raise ValueError(f"kind không hợp lệ: {spec.kind!r}")


def _predict(
    spec: ModelSpec, ctx: ForecastContext, model: nn.Module | None, ks: np.ndarray
) -> np.ndarray:
    """Dự báo % `(len(ks), M', H, 2)` đã clip [0, 100] tại các origin `ks`."""
    if spec.kind == "naive":
        # y_hat[m, k+h] = y[m, k] (Spec §4.6)
        y = naive_predict(ctx.y_raw, ks, ctx.n_h)
        return np.clip(y, _PCT_MIN, _PCT_MAX)
    assert model is not None
    if spec.kind in ("rnn", "lstm", "rnn_mean200"):
        return _predict_rnn(spec, ctx, model, ks)  # type: ignore[arg-type]
    return _predict_blocks(spec, ctx, model, ks)


def _fit_and_save(
    name: str,
    spec: ModelSpec,
    seed: int,
    cfg: dict[str, Any],
    run_dir: Path,
    stop: Any | None = None,
) -> None:
    """Thân của một run: train, ghi `model.pt`, dự báo mọi origin, ghi `predictions.npz`."""
    ctx = ForecastContext(cfg)
    model = _build_model(spec, ctx, seed)
    hist: Any = None
    if spec.kind in ("rnn", "lstm", "rnn_mean200"):
        hist = _train_rnn(spec, ctx, model, seed, run_dir, stop)  # type: ignore[arg-type]
    elif spec.kind in ("gru_multi", "gnn"):
        assert model is not None
        hist = _train_blocks(spec, ctx, model, seed, run_dir, stop)
    if spec.target == "delta":
        (run_dir / "delta_scaler.json").write_text(ctx.delta_scaler.to_json(), encoding="utf-8")
    if hist is not None:
        (run_dir / "history.json").write_text(json.dumps(hist), encoding="utf-8")
        (run_dir / "history_partial.json").unlink(missing_ok=True)
    t0 = time.time()
    y_hat = _predict(spec, ctx, model, ctx.pred_origins)
    machines = [_MEAN200] if spec.kind == "rnn_mean200" else list(ctx.store.machines)
    np.savez(
        run_dir / "predictions.npz",
        y_hat=y_hat.astype(np.float32),
        origins=ctx.pred_origins.astype(np.int32),
        machines=np.array(machines, dtype=str),
        horizons=np.asarray(ctx.horizons, dtype=np.int32),
    )
    logger.info("%s seed%d: dự báo %s xong (%.1f s)", name, seed, y_hat.shape, time.time() - t0)


def train_and_predict(name: str, seed: int, cfg: dict[str, Any], stop: Any | None = None) -> Path:
    """Train (nếu cần) rồi ghi `results/forecast/{name}/seed{seed}/predictions.npz` (Spec §4.7).

    Run được bọc trong `run_once`: đã có `DONE` thì bỏ qua (không train lại, `model.pt` giữ
    nguyên), run dở bị xoá và chạy lại. `cfg` cần `cache_dir`, `results_dir`, `n_bins`, `T`,
    `horizons`, `hidden`, `gnn_layers`, `train`, `forecast`; khoá tuỳ chọn `prefer_gpu`.

    Args:
        name: Khoá của `MODEL_REGISTRY`.
        seed: Seed khởi tạo trọng số và thứ tự mẫu (Spec §3.4).
        cfg: Cấu hình đầy đủ (`wa.config.load_config`).
        stop: Đối tượng có `should_stop()` và `note_run()` (`wa.stop.StopCondition`). Dừng sạch
            cuối epoch bằng `StopRequested`; run dở giữ state để lần sau resume; mỗi run mới
            chạy xong gọi `stop.note_run()` (run đã `DONE` không tính).

    Returns:
        Đường dẫn `predictions.npz`: `y_hat` float32 `(K_origin, M, H, 2)` thang %,
        `origins` int32, `machines` str; origin phủ `[fit_end - 1, n_bins - 2]`.

    Raises:
        ValueError: `name` không có trong registry.
        FileNotFoundError: Thiếu cache hoặc snapshot (chạy script 01, 02 trước).
    """
    spec = _spec(name)
    run_dir = Path(cfg["results_dir"]) / "forecast" / name / f"seed{seed}"
    ran = run_once(
        run_dir,
        lambda d: _fit_and_save(name, spec, seed, cfg, d, stop),
        keep_partial=has_resume_state,
    )
    if ran and stop is not None:
        stop.note_run()
    return run_dir / "predictions.npz"


def residual_vectors(
    pred_path: Path,
    y_raw: np.ndarray,
    mask: np.ndarray,
    cal: tuple[int, int],
    horizons: list[int] | None = None,
) -> np.ndarray:
    """Vector residual CPU `(n, H)` của đoạn cal, đầu vào CDF/OR của MOMS (Spec §5.3, D10, D15).

    Residual `r_{m,k,h} = y_{m,k+h,cpu} - y_hat_{m,k+h,cpu}` (thang %), chỉ lấy origin `k` thuộc
    cal với `k + hmax < cal_end` (đích nằm trong cal; không dùng val/test). Chỉ giữ vector có đủ
    mọi horizon hợp lệ: `mask_{m,k} * mask_{m,k+h} = 1` với mọi h (không sinh residual giả).

    Args:
        pred_path: `predictions.npz` của một run.
        y_raw: `(M, K, 2)` thang %.
        mask: `(M, K)` 0/1.
        cal: `(cal_start, cal_end)` half-open theo bin.
        horizons: Horizon (bin); mặc định lấy khoá `horizons` trong npz (do `train_and_predict`
            ghi).

    Returns:
        Mảng `(n, H)` float64, đơn vị %, mỗi dòng là một cặp (machine, origin).

    Raises:
        ValueError: Không có horizons (không truyền và npz không có khoá `horizons`), số horizon
            của dự báo khác `horizons`, hoặc số machine khác `y_raw`.
    """
    z = np.load(pred_path)
    if horizons is None:
        if "horizons" not in z.files:
            raise ValueError(f"{pred_path} không có khoá horizons: truyền tham số `horizons`")
        horizons = [int(h) for h in z["horizons"]]
    hs = np.asarray(horizons, dtype=np.int64)
    y_hat, origins = z["y_hat"], z["origins"].astype(np.int64)
    if y_hat.shape[2] != len(hs) or y_hat.shape[1] != y_raw.shape[0]:
        raise ValueError(f"Shape dự báo {y_hat.shape} không khớp (M={y_raw.shape[0]}, H={len(hs)})")
    sel = (origins >= cal[0]) & (origins + int(hs.max()) < cal[1])
    ks = origins[sel]
    tgt = y_raw[:, ks[:, None] + hs[None, :], 0].transpose(1, 0, 2)  # (n_k, M, H)
    valid = mask[:, ks].T[:, :, None] * mask[:, ks[:, None] + hs[None, :]].transpose(1, 0, 2)
    res = tgt - y_hat[sel][..., 0].astype(np.float64)
    keep = (valid > 0).all(axis=2)  # (n_k, M): đủ mọi horizon
    return res[keep]


def measure_latency(name: str, seed: int, cfg: dict[str, Any]) -> dict[str, float]:
    """Đo latency một lần dự báo cả machine tại origin test đầu tiên (Spec §4.7).

    Nạp `model.pt` của run (đã có `DONE`), chạy `latency_warmup` lần khởi động rồi đo
    `latency_reps` lần (GNN: encode `T` snapshot đã nạp sẵn trong RAM + GRU; không tính đọc đĩa).

    Args:
        name: Khoá registry.
        seed: Seed của run đã train.
        cfg: Cấu hình đầy đủ.

    Returns:
        dict `p50_ms`, `p99_ms` (mili giây), `n_reps`, `n_machines`.

    Raises:
        FileNotFoundError: Run chưa xong (thiếu `model.pt`).
    """
    spec = _spec(name)
    ctx = ForecastContext(cfg)
    run_dir = Path(cfg["results_dir"]) / "forecast" / name / f"seed{seed}"
    model = _build_model(spec, ctx, seed)
    if model is not None:
        pt = run_dir / "model.pt"
        if not pt.is_file():
            raise FileNotFoundError(f"Thiếu {pt}: chạy train_and_predict trước")
        model.load_state_dict(torch.load(pt, map_location=ctx.device))
        model.eval()
    k0 = np.array([ctx.splits["test"][0]])
    graphs = None
    if spec.kind == "gnn":
        snap = ctx.cache / "snapshots" / str(spec.edge_set)
        graphs = [
            g.to(ctx.device)
            for g in _load_snapshots(snap, range(int(k0[0]) - ctx.t_win + 1, int(k0[0]) + 1))
        ]
    feat = (
        torch.from_numpy(ctx.machine_features()).to(ctx.device)
        if spec.kind == "gru_multi"
        else None
    )
    rnn_data = _RNNData(spec, ctx) if spec.kind in ("rnn", "lstm", "rnn_mean200") else None

    def once() -> None:
        with torch.no_grad():
            if spec.kind == "naive":
                naive_predict(ctx.y_raw, k0, ctx.n_h)
            elif rnn_data is not None:
                x = _windows(rnn_data.ys, k0, ctx.t_win)
                rnn_data.to_pct(_rnn_forward(model, x, ctx.device, len(x)))  # type: ignore[arg-type]
            else:
                raw = _forward_block(spec, ctx, model, k0, graphs, feat).cpu().numpy()  # type: ignore[arg-type]
                _to_pct(spec, ctx, raw, ctx.y_raw[:, k0, :].transpose(1, 0, 2))

    def sync() -> None:
        if ctx.device.type == "cuda":
            torch.cuda.synchronize()

    for _ in range(int(cfg["forecast"]["latency_warmup"])):
        once()
    n_reps = int(cfg["forecast"]["latency_reps"])
    times = []
    for _ in range(n_reps):
        sync()
        t0 = time.perf_counter()
        once()
        sync()
        times.append((time.perf_counter() - t0) * 1e3)  # giây -> mili giây
    p50, p99 = np.percentile(times, [50, 99])
    return {
        "p50_ms": float(p50),
        "p99_ms": float(p99),
        "n_reps": float(n_reps),
        "n_machines": float(1 if spec.kind == "rnn_mean200" else len(ctx.store.machines)),
    }


def benchmark_gnn_epoch(cfg: dict[str, Any]) -> dict[str, float]:
    """Đo thời gian 1 epoch GNN+GRU (train toàn đoạn fit + 1 lượt val), không ghi kết quả thật.

    Dùng cho benchmark (Spec §12.3): chạy `_train_blocks` với `max_epochs = 1` vào thư mục tạm,
    nên không tạo `DONE` hay file trong `results/`.

    Args:
        cfg: Cấu hình đầy đủ (như `train_and_predict`), cache và snapshot `full` đã có.

    Returns:
        dict `epoch_s` (giây), `n_blocks` (số block train mỗi epoch).

    Raises:
        FileNotFoundError: Thiếu cache hoặc snapshot (chạy script 01, 02 trước).
    """
    spec = _spec("gnn_gru")
    ctx = ForecastContext(cfg)
    ctx.cfg = {**cfg, "train": {**cfg["train"], "max_epochs": 1}}
    model = _build_model(spec, ctx, 0)
    assert model is not None
    n_blocks = len(_block_dataset(spec, ctx, "fit"))
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.time()
        _train_blocks(spec, ctx, model, 0, Path(tmp))
        if ctx.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - t0
    return {"epoch_s": elapsed, "n_blocks": float(n_blocks)}
