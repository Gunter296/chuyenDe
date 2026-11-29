"""Snapshot graph dị thể G_k tại cuối bin k và cache của chúng (Spec §4.2, §3.3).

G_k chỉ chứa thông tin quan sát được tại t_k^end = 300·(k+1) giây. Không feature nào dùng
cpu_avg, cpu_max, mem_avg, mem_max hay end_time của instance (chống leakage): file
`instances_200.parquet` chỉ được đọc các cột request/start/loại task.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected

from wa.config import get_config
from wa.data.scaling import FeatureScaler

logger = logging.getLogger(__name__)

# Tập cạnh (Spec §4.2): quyết định node nào có mặt. D4 (app) chỉ dùng cho ablation.
EDGE_SETS: dict[str, set[str]] = {
    "full": {"container", "instagg"},
    "no_inst": {"container"},
    "no_cont": {"instagg"},
    "app": {"container", "instagg", "app"},
}

_N_TYPES = int(get_config()["n_task_types"])  # task_type nhận giá trị 1..12 (Spec §4.2)
_ONEHOT = [f"type_{i}" for i in range(1, _N_TYPES + 1)]

# Tên feature theo thứ tự cột của ma trận x (Spec §4.2). Cột one-hot và mask không scale.
FEATURES: dict[str, list[str]] = {
    "machine": [
        "cpu", "mem", "net_in", "net_out", "disk_io", "mask", "sum_cr", "sum_ms",
        "n_new", "sum_r_cpu_new", "sum_r_mem_new",
    ],
    "container": ["cpu", "mem", "staleness", "mask", "cr", "ms"],
    "instagg": ["n_run", "n_new", "sum_r_cpu", "sum_r_mem", "mean_elapsed", *_ONEHOT],
    "task": ["r_cpu", "r_mem", "instance_num", *_ONEHOT],
    "app": ["n_container"],
}  # fmt: skip
# Cột đếm/tổng heavy-tailed: log(1+x) trước Min-Max (Spec §3.3).
LOG1P_COLS: dict[str, list[str]] = {
    "machine": ["n_new", "sum_r_cpu_new", "sum_r_mem_new"],
    "container": ["staleness"],
    "instagg": ["n_run", "n_new", "sum_r_cpu", "sum_r_mem"],
    "task": ["instance_num"],
    "app": ["n_container"],
}
# Cột không scale: mask và one-hot.
_PASSTHROUGH = {"mask", *_ONEHOT}
SCALED_COLS: dict[str, list[str]] = {
    nt: [c for c in cols if c not in _PASSTHROUGH] for nt, cols in FEATURES.items()
}

_USAGE_COLS = ["cpu", "mem", "net_in", "net_out", "disk_io"]
_KEYS = ["job_name", "task_name"]
# Chỉ đọc các cột này của instances_200 (không có end_time, cpu_avg, mem_avg: chống leakage).
_INSTANCE_COLS = [
    "machine_id", "job_name", "task_name", "task_type", "start_time", "r_cpu", "r_mem",
    "instance_num",
]  # fmt: skip


def _onehot(types: np.ndarray) -> np.ndarray:
    """One-hot task_type 1..12 thành ma trận `(n, 12)`; giá trị ngoài khoảng/NaN cho hàng 0."""
    t = np.nan_to_num(np.asarray(types, dtype=np.float64), nan=0.0).astype(np.int64)
    out = np.zeros((len(t), _N_TYPES), dtype=np.float64)
    ok = (t >= 1) & (t <= _N_TYPES)
    out[np.flatnonzero(ok), t[ok] - 1] = 1.0
    return out


def _read(cache: Path, name: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Đọc một file parquet của cache, báo lỗi rõ nếu thiếu."""
    path = cache / name
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu file cache {path}; chạy scripts/01_build_cache.py trước")
    return pd.read_parquet(path, columns=columns)


class CacheStore:
    """Nạp parquet của cache một lần và giữ dạng mảng numpy để dựng G_k nhanh (Spec §4.1–4.2).

    Attributes:
        machines: Danh sách machine_id theo thứ tự trong `machines.json` (cố định mọi bước).
        y_raw: Mảng `(M, K, 2)` float64, (CPU%, MEM%) thang % gốc; bin thiếu lưu 0.
        mask: Mảng `(M, K)` int8, 1 nếu quan sát hoặc forward-fill hợp lệ (Spec §4.1).
        n_bins: Số bin K của cache.
        usage: Mảng `(M, K, 5)` float64: cpu, mem, net_in, net_out, disk_io.
    """

    def __init__(self, cache_dir: Path) -> None:
        """Nạp cache từ `cache_dir`.

        Đọc `machines.json`, `machine_bins`, `container_bins`, `container_assign`,
        `instances_200` và `instagg`.

        Args:
            cache_dir: Thư mục cache (chứa các file parquet của Task 2–3).

        Raises:
            FileNotFoundError: Thiếu file cache.
            ValueError: Có InstAgg không khớp task nào trong `instances_200`.
        """
        cfg = get_config()
        cache = Path(cache_dir)
        self.bin_s = int(cfg["bin_s"])
        self.cpu_cores = float(cfg["cpu_cores"])
        mpath = cache / "machines.json"
        if not mpath.is_file():
            raise FileNotFoundError(f"Thiếu {mpath}")
        self.machines: list[str] = json.loads(mpath.read_text(encoding="utf-8"))
        m_index = pd.Index(self.machines)
        n_m = len(self.machines)

        mb = _read(cache, "machine_bins.parquet")
        self.n_bins = int(mb["k"].max()) + 1
        mi = m_index.get_indexer(mb["machine_id"])
        keep = mi >= 0
        mi, mk = mi[keep], mb["k"].to_numpy()[keep]
        self.usage = np.zeros((n_m, self.n_bins, len(_USAGE_COLS)))
        self.usage[mi, mk] = mb.loc[keep, _USAGE_COLS].to_numpy(np.float64)
        self.mask = np.zeros((n_m, self.n_bins), dtype=np.int8)
        self.mask[mi, mk] = mb.loc[keep, "mask"].to_numpy(np.int8)
        self.y_raw = np.ascontiguousarray(self.usage[:, :, :2])

        self._load_containers(cache, m_index)
        self._load_instances(cache, m_index)

    def _load_containers(self, cache: Path, m_index: pd.Index) -> None:
        """Dựng lưới usage `(C, K)` của container và các khoảng gán container -> machine."""
        n_k = self.n_bins
        cb = _read(cache, "container_bins.parquet")
        cid = pd.Index(np.sort(cb["container_id"].unique()))
        ci = cid.get_indexer(cb["container_id"])
        k = cb["k"].to_numpy()
        self._cgrid = {c: np.zeros((len(cid), n_k)) for c in ("cpu", "mem", "staleness", "mask")}
        for c, grid in self._cgrid.items():
            grid[ci, k] = cb[c].to_numpy(np.float64)

        a = _read(cache, "container_assign.parquet")
        a_m = m_index.get_indexer(a["machine_id"])
        a = a[a_m >= 0]
        self._a_m = a_m[a_m >= 0]
        self._a_ci = cid.get_indexer(a["container_id"])  # -1: container chưa từng có usage
        self._a_from = a["k_from"].to_numpy(np.int64)
        self._a_to = a["k_to"].to_numpy(np.int64)
        self._a_app = pd.factorize(a["app_du"])[0]  # -1 nếu thiếu app
        # cpu_request / 96 (Spec §4.2: CR/96); NaN coi như 0 (không có thông tin request).
        self._a_cr = np.nan_to_num(a["cpu_request"].to_numpy(np.float64)) / self.cpu_cores
        self._a_ms = np.nan_to_num(a["mem_size"].to_numpy(np.float64))

    def _load_instances(self, cache: Path, m_index: pd.Index) -> None:
        """Tính n_new/Σr của instance bắt đầu trong bin, bảng task và các dòng InstAgg."""
        n_m, n_k = len(m_index), self.n_bins
        inst = _read(cache, "instances_200.parquet", _INSTANCE_COLS)
        im = m_index.get_indexer(inst["machine_id"])
        ik = inst["start_time"].to_numpy(np.int64) // self.bin_s
        ok = (im >= 0) & (ik >= 0) & (ik < n_k)
        flat = im[ok] * n_k + ik[ok]
        size = n_m * n_k
        # Instance bắt đầu trong bin (kể cả end = start và censored): n_new, Σ r của chúng.
        self._new = {
            "n_new": np.bincount(flat, minlength=size).reshape(n_m, n_k).astype(np.float64),
            "sum_r_cpu_new": np.bincount(
                flat, weights=inst["r_cpu"].to_numpy(np.float64)[ok], minlength=size
            ).reshape(n_m, n_k),
            "sum_r_mem_new": np.bincount(
                flat, weights=inst["r_mem"].to_numpy(np.float64)[ok], minlength=size
            ).reshape(n_m, n_k),
        }

        tt = inst.drop_duplicates(_KEYS, keep="first").reset_index(drop=True)
        tt["tcode"] = np.arange(len(tt))
        self._task = tt[["r_cpu", "r_mem", "instance_num", "task_type"]].reset_index(drop=True)

        ig = _read(cache, "instagg.parquet").merge(
            tt[[*_KEYS, "tcode"]], on=_KEYS, how="left", validate="many_to_one"
        )
        if ig["tcode"].isna().any():
            raise ValueError("InstAgg có (job, task) không có trong instances_200")
        ig["m"] = m_index.get_indexer(ig["machine_id"])
        ig = ig[(ig["m"] >= 0) & (ig["k"] < n_k)].sort_values("k", kind="stable")
        self._ig = ig.reset_index(drop=True)
        self._ig_off = np.searchsorted(self._ig["k"].to_numpy(), np.arange(n_k + 1))

    def instagg_rows(self, k: int) -> pd.DataFrame:
        """Các dòng InstAgg của bin k (cột `m` là chỉ số machine, `tcode` là chỉ số task)."""
        return self._ig.iloc[self._ig_off[k] : self._ig_off[k + 1]]

    def active_containers(self, k: int) -> np.ndarray:
        """Chỉ số các dòng gán container có hiệu lực tại bin k (`k_from <= k < k_to`)."""
        return np.flatnonzero((self._a_from <= k) & (k < self._a_to))


def raw_snapshot(
    store: CacheStore, k: int, edge_set: str
) -> tuple[dict[str, pd.DataFrame], dict[tuple[str, str, str], np.ndarray]]:
    """Feature thô (thang gốc, chưa scale) và cạnh của G_k (Spec §4.2).

    Chỉ dùng thông tin quan sát được tại cuối bin k: InstAgg gồm instance bắt đầu trong bin k
    hoặc còn chạy ở cuối bin (đã được `build_instagg` lọc), không dùng end_time hay
    cpu_avg/mem_avg.

    Args:
        store: Cache đã nạp.
        k: Chỉ số bin, `0 <= k < store.n_bins`.
        edge_set: Khoá của `EDGE_SETS`.

    Returns:
        `(frames, edges)`: `frames[node_type]` là DataFrame một dòng mỗi node, cột theo
        `FEATURES[node_type]` (machine theo thứ tự `store.machines`); `edges[(src, rel, dst)]`
        là mảng int64 `(2, E)` chỉ số node cục bộ. Edge type luôn đủ dù rỗng.

    Raises:
        ValueError: `edge_set` lạ hoặc `k` ngoài `[0, n_bins)`.
    """
    if edge_set not in EDGE_SETS:
        raise ValueError(f"edge_set không hợp lệ: {edge_set!r}; chọn từ {sorted(EDGE_SETS)}")
    if not 0 <= k < store.n_bins:
        raise ValueError(f"k={k} ngoài [0, {store.n_bins})")
    use = EDGE_SETS[edge_set]
    use_cont = "container" in use
    n_m = len(store.machines)
    act = store.active_containers(k)

    mach = pd.DataFrame(store.usage[:, k, :], columns=_USAGE_COLS)
    mach["mask"] = store.mask[:, k].astype(np.float64)
    # ΣCR/96 và ΣMS của các container đang gán trên máy.
    mach["sum_cr"] = np.bincount(store._a_m[act], weights=store._a_cr[act], minlength=n_m)
    mach["sum_ms"] = np.bincount(store._a_m[act], weights=store._a_ms[act], minlength=n_m)
    for c, grid in store._new.items():
        mach[c] = grid[:, k]
    frames: dict[str, pd.DataFrame] = {"machine": mach[FEATURES["machine"]]}
    edges: dict[tuple[str, str, str], np.ndarray] = {}

    if use_cont:
        ci = store._a_ci[act]
        have = ci >= 0  # container chưa có mẫu usage nào: 0, mask = 0 (Spec §4.1)
        cont = pd.DataFrame(
            {
                c: np.where(have, store._cgrid[c][np.where(have, ci, 0), k], 0.0)
                for c in ("cpu", "mem", "staleness", "mask")
            }
        )
        cont["cr"] = store._a_cr[act]
        cont["ms"] = store._a_ms[act]
        frames["container"] = cont[FEATURES["container"]]
        edges[("container", "on", "machine")] = np.vstack(
            [np.arange(len(act)), store._a_m[act]]
        ).astype(np.int64)

    if "instagg" in use:
        rows = store.instagg_rows(k)
        ig = rows[["n_run", "n_new", "sum_r_cpu", "sum_r_mem", "mean_elapsed"]].astype(np.float64)
        ig = ig.reset_index(drop=True)
        ig[_ONEHOT] = _onehot(rows["task_type"].to_numpy())
        frames["instagg"] = ig[FEATURES["instagg"]]
        uniq, inv = np.unique(rows["tcode"].to_numpy(np.int64), return_inverse=True)
        task = store._task.iloc[uniq].reset_index(drop=True)
        tf = task[["r_cpu", "r_mem", "instance_num"]].astype(np.float64)
        tf[_ONEHOT] = _onehot(task["task_type"].to_numpy())
        frames["task"] = tf[FEATURES["task"]]
        edges[("instagg", "on", "machine")] = np.vstack(
            [np.arange(len(rows)), rows["m"].to_numpy(np.int64)]
        ).astype(np.int64)
        edges[("instagg", "of", "task")] = np.vstack([np.arange(len(rows)), inv]).astype(np.int64)

    if "app" in use:
        app = store._a_app[act]
        has_app = app >= 0
        uapp, ainv = np.unique(app[has_app], return_inverse=True)
        counts = np.bincount(ainv, minlength=len(uapp)).astype(np.float64)
        frames["app"] = pd.DataFrame({"n_container": counts})
        edges[("container", "in", "app")] = np.vstack([np.flatnonzero(has_app), ainv]).astype(
            np.int64
        )
    return frames, edges


def fit_scalers(store: CacheStore, fit_end: int) -> dict[str, FeatureScaler]:
    """Fit Min-Max toàn cục cho từng loại node, chỉ trên các bin `< fit_end` (Spec §3.3).

    Công thức: x~ = (x - min_fit) / (max_fit - min_fit + eps); cột đếm qua log(1+x) trước.
    Fit trên edge_set "app" (tập node đầy đủ nhất) nên cùng bộ scaler dùng cho mọi edge_set.

    Args:
        store: Cache đã nạp.
        fit_end: Ranh giới fit (bin, không gồm), ví dụ 1612.

    Returns:
        dict `node_type -> FeatureScaler` (cột là các feature trong `SCALED_COLS`).

    Raises:
        ValueError: `fit_end` ngoài `[1, n_bins]` hoặc một loại node không có dòng nào để fit.
    """
    if not 1 <= fit_end <= store.n_bins:
        raise ValueError(f"fit_end={fit_end} ngoài [1, {store.n_bins}]")
    parts: dict[str, list[pd.DataFrame]] = {nt: [] for nt in FEATURES}
    for k in range(fit_end):
        frames, _ = raw_snapshot(store, k, "app")
        for nt, df in frames.items():
            if len(df):
                parts[nt].append(df)
    out: dict[str, FeatureScaler] = {}
    for nt, dfs in parts.items():
        if not dfs:
            raise ValueError(f"Không có node {nt!r} nào trong các bin < {fit_end} để fit scaler")
        df = pd.concat(dfs, ignore_index=True)
        if "mask" in df:
            # Hàng mask = 0 mang giá trị 0 giả (Spec §4.1): không được kéo min về 0.
            df = df[df["mask"] > 0]
            if df.empty:
                raise ValueError(f"Node {nt!r} không có hàng mask = 1 trong bin < {fit_end}")
        out[nt] = FeatureScaler().fit(df, SCALED_COLS[nt], LOG1P_COLS[nt], np.ones(len(df), bool))
    return out


def save_scalers(path: Path, scalers: dict[str, FeatureScaler]) -> None:
    """Ghi scaler node vào mục `node` của `scalers.json` (giữ nguyên các mục khác nếu có)."""
    path = Path(path)
    doc: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    doc["node"] = {nt: json.loads(sc.to_json()) for nt, sc in scalers.items()}
    path.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")


def load_scalers(path: Path) -> dict[str, FeatureScaler]:
    """Đọc scaler node từ mục `node` của `scalers.json`.

    Raises:
        FileNotFoundError: Thiếu file.
        ValueError: File không có mục `node`.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if "node" not in doc:
        raise ValueError(f"{path} không có mục 'node'")
    return {nt: FeatureScaler.from_json(json.dumps(d)) for nt, d in doc["node"].items()}


def build_snapshot(
    store: CacheStore, k: int, edge_set: str, scalers: dict[str, FeatureScaler]
) -> HeteroData:
    """Dựng G_k dạng HeteroData tại cuối bin k (Spec §4.2).

    Node: `machine` (đúng thứ tự `store.machines`), `container`, `instagg`, `task`, thêm `app`
    khi edge_set là "app"; node type của edge set không dùng thì vắng mặt. Feature đếm qua
    log(1+x) rồi Min-Max bằng scaler fit trên đoạn fit; one-hot và mask giữ nguyên. Cạnh được
    thêm chiều ngược bằng `ToUndirected` (`rev_<rel>`). Edge type rỗng vẫn có mặt để schema
    không đổi giữa các bin.

    Args:
        store: Cache đã nạp.
        k: Chỉ số bin.
        edge_set: Khoá của `EDGE_SETS`.
        scalers: Kết quả `fit_scalers` (hoặc `load_scalers`).

    Returns:
        HeteroData; `data[nt].x` có shape `(n_nt, len(FEATURES[nt]))` float32,
        `data[nt].feature_names` là tên cột.

    Raises:
        ValueError: Thiếu scaler của một loại node, hoặc `edge_set`/`k` không hợp lệ.
    """
    frames, edges = raw_snapshot(store, k, edge_set)
    data = HeteroData()
    for nt, df in frames.items():
        if nt not in scalers:
            raise ValueError(f"Thiếu scaler cho node type {nt!r}")
        scaled = scalers[nt].transform(df)
        data[nt].x = torch.tensor(scaled[FEATURES[nt]].to_numpy(np.float32))
        data[nt].num_nodes = len(df)
        data[nt].feature_names = list(FEATURES[nt])
    for et, ei in edges.items():
        data[et].edge_index = torch.tensor(ei)
    data.k = int(k)
    data.edge_set = edge_set
    return ToUndirected()(data)


def precompute(
    store: CacheStore,
    edge_set: str,
    out_dir: Path,
    k_range: range,
    scalers: dict[str, FeatureScaler],
) -> None:
    """Ghi `G_{k:04d}.pt` cho mỗi k trong `k_range`, bỏ qua file đã có (Spec §4.2).

    Ghi qua file tạm rồi `os.replace` để tắt máy giữa chừng không để lại file dở.
    (Tham số `scalers` thêm so với brief vì `build_snapshot` cần nó.)

    Args:
        store: Cache đã nạp.
        edge_set: Khoá của `EDGE_SETS`.
        out_dir: Thư mục đích (tạo nếu chưa có).
        k_range: Các bin cần dựng.
        scalers: Scaler node đã fit trên đoạn fit.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Snapshot đã ghi phụ thuộc scaler: đổi scaler (hoặc edge_set) thì file cũ là stale.
    digest = hashlib.sha256(
        json.dumps(
            [edge_set, {nt: json.loads(sc.to_json()) for nt, sc in sorted(scalers.items())}],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    marker = out_dir / "SCALER_HASH"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() != digest:
        logger.warning("Scaler đổi: xoá snapshot cũ trong %s và dựng lại", out_dir)
        for old in [*out_dir.glob("G_*.pt"), *out_dir.glob("G_*.pt.tmp")]:
            old.unlink()
    elif not marker.is_file():
        # Chưa có marker (snapshot cũ không rõ nguồn gốc): coi là stale.
        for old in [*out_dir.glob("G_*.pt"), *out_dir.glob("G_*.pt.tmp")]:
            old.unlink()
    marker.write_text(digest, encoding="utf-8")
    n_done = 0
    for k in k_range:
        path = out_dir / f"G_{k:04d}.pt"
        if path.exists():
            continue
        tmp = path.with_suffix(".pt.tmp")
        torch.save(build_snapshot(store, k, edge_set, scalers), tmp)
        os.replace(tmp, path)
        n_done += 1
    logger.info("%s: ghi %d snapshot mới vào %s", edge_set, n_done, out_dir)
