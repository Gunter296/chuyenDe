"""Trạng thái cụm cho scheduler: tải instance kỳ vọng I_{m,h} và MEM đã cam kết (Spec §5.2, §5.3).

`ClusterState` chỉ dùng thông tin scheduler được biết (Spec §5.1): request, task_type, thời điểm
đặt và việc instance nào đã kết thúc; không đọc cpu_avg, mem_avg hay end_time. `OracleLoad` là
bản "tải thật" cùng luật cập nhật, chỉ dành cho Full Oracle (Spec §5.4), nhận cpu_avg và
duration thật từ simulator.

Luật cập nhật I cố định (cả hai lớp):
  1. Đầu bin k: tính lại toàn bộ I_{m,h} = Σ_{i ∈ running(m)} ρ_τi · r_cpu,i · c_{i,b_h} tại
     t = 300k, với b_h = (k − 1) + h.
  2. Khi đặt j: cộng `contrib` (tính tại thời điểm đặt t) vào I của máy, lưu lại theo j.
  3. Khi j kết thúc tại t_c (quyết định người dùng 2026-11-29, lệch rule 3 của plan, đúng
     §5.1/§5.4):
     - `ClusterState` (BF/LL/MOMS): thay phần đã lưu bằng phần đã chạy thật trong bin hiện
       tại, h = 1: ρ_τ · r_cpu · (t_c − max(300k, t_đặt)) / 300; h ≥ 2: 0.
     - `OracleLoad`: giữ nguyên I (phần đã lưu là ov thật), chỉ bỏ j khỏi running.

Đơn vị: tải theo điểm % CPU của machine; MEM theo % (machine mem_size = 100, Spec §2);
thời gian theo giây; H là số horizon (Spec D2).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numba import njit

from wa.config import get_config
from wa.data.survival import expected_overlap_ref
from wa.sched.objectives import expected_overlap

_CFG = get_config()
_S_FLOOR = float(_CFG["moms"]["s_floor"])  # Spec §5.2c: S(e) < s_floor thì tỉ số = 1
MEM_CAP = 100.0  # dung lượng MEM của machine theo thang % (machine_meta mem_size = 100, §2)
POOLED = -1  # key ρ pooled (như `wa.data.stats_fit.POOLED`)


# ------------------------------------------------------------------------------ kernel c_{i,b}


@njit(cache=True)
def instance_load(
    times: np.ndarray,
    surv: np.ndarray,
    lens: np.ndarray,
    rows: np.ndarray,
    elapsed: np.ndarray,
    r_eff: np.ndarray,
    t: float,
    b0s: np.ndarray,
    bin_s: float,
    s_floor: float = _S_FLOOR,
) -> np.ndarray:
    """Tải kỳ vọng của từng instance ở các bin đích (Spec §5.2c, §5.2d).

    Công thức: out[i, h] = ρ_τi · r_cpu,i · c_{i,b_h}, với c_{i,b} = (1/300) ∫_{max(t, 300b)}^{
    300(b+1)} S_τi(e_i + u − t) / S_τi(e_i) du (`expected_overlap`).

    Args:
        times: float64[G, L], mốc KM (giây), từ `fit_tables["km_times"]`.
        surv: float64[G, L], Ŝ tại các mốc.
        lens: int64[G], số mốc thật của mỗi hàng.
        rows: int64[n], hàng KM của từng instance (xem `km_rows`).
        elapsed: float64[n], e_i = t − thời điểm bắt đầu (giây); 0 với instance mới.
        r_eff: float64[n], ρ_τi · r_cpu,i (% CPU).
        t: Thời điểm tính (giây).
        b0s: float64[H], đầu các bin đích 300·b_h (giây).
        bin_s: Độ dài bin (giây).
        s_floor: Ngưỡng S(e) (mặc định `moms.s_floor`).

    Returns:
        float64[n, H], % CPU, ≥ 0.
    """
    n = rows.shape[0]
    n_h = b0s.shape[0]
    out = np.empty((n, n_h))
    for i in range(n):
        for h in range(n_h):
            c = expected_overlap(
                times, surv, lens, rows[i], elapsed[i], t, b0s[h], b0s[h] + bin_s, s_floor
            )
            out[i, h] = r_eff[i] * c
    return out


def instance_load_ref(
    times: np.ndarray,
    surv: np.ndarray,
    lens: np.ndarray,
    rows: np.ndarray,
    elapsed: np.ndarray,
    r_eff: np.ndarray,
    t: float,
    b0s: np.ndarray,
    bin_s: float,
    s_floor: float = _S_FLOOR,
) -> np.ndarray:
    """Bản numpy tham chiếu của `instance_load` (dùng `expected_overlap_ref`)."""
    out = np.empty((len(rows), len(b0s)))
    for i, row in enumerate(rows):
        n = int(lens[row])
        for h, b0 in enumerate(b0s):
            c = expected_overlap_ref(
                times[row, :n], surv[row, :n], elapsed[i], t, b0, b0 + bin_s, s_floor
            )
            out[i, h] = r_eff[i] * c
    return out


def true_load(
    cpu_eff: np.ndarray,
    s_eff: np.ndarray,
    e_eff: np.ndarray,
    t: float,
    b0s: np.ndarray,
    bin_s: float,
) -> np.ndarray:
    """Tải thật còn lại của instance ở các bin đích, cho Full Oracle (Spec §5.4, §6.2).

    Công thức: out[i, h] = cpu_avg_i/96 · |[max(t, s_i), e_i) ∩ [b0_h, b0_h + 300)| / 300 — bản
    "thật" của ρ r c_{i,b}: cùng cận dưới max(t, ·) như §5.2c, nhưng dùng end thật.

    Args:
        cpu_eff: float64[n], cpu_avg / cpu_cores (% CPU).
        s_eff: float64[n], thời điểm bắt đầu hiệu lực (giây, đã cộng thời gian chờ).
        e_eff: float64[n], thời điểm kết thúc hiệu lực (giây).
        t: Thời điểm tính (giây).
        b0s: float64[H], đầu các bin đích (giây).
        bin_s: Độ dài bin (giây).

    Returns:
        float64[n, H], % CPU, ≥ 0.
    """
    lo = np.maximum(np.maximum(s_eff, t)[:, None], b0s[None, :])
    hi = np.minimum(e_eff[:, None], (b0s + bin_s)[None, :])
    return cpu_eff[:, None] * np.maximum(hi - lo, 0.0) / bin_s


def km_rows(task_type: np.ndarray, n_rows: int) -> np.ndarray:
    """Hàng KM của từng task_type (Spec §5.2a).

    Hàng g < G − 1 là bảng của type g (bản sao pooled nếu type có < min_count mẫu, xem
    `KaplanMeier`); type ngoài khoảng đó (chưa thấy trong fit) dùng hàng pooled G − 1.

    Args:
        task_type: int[n].
        n_rows: G, số hàng của bảng KM.

    Returns:
        int64[n].
    """
    tt = np.asarray(task_type, dtype=np.int64)
    return np.where((tt >= 0) & (tt < n_rows - 1), tt, n_rows - 1).astype(np.int64)


def rho_of(task_type: np.ndarray, rho: dict[int, float]) -> np.ndarray:
    """ρ_τ của từng instance; type không có trong bảng dùng ρ pooled (key −1, Spec §5.2b)."""
    pooled = float(rho[POOLED])
    return np.array([rho.get(int(t), pooled) for t in np.asarray(task_type)], dtype=np.float64)


def container_mem_req_matrix(
    assign: pd.DataFrame, machine_ids: list[str], n_bins: int
) -> np.ndarray:
    """Σ MS_container của mỗi machine theo bin, phần container của MemReq_m (Spec §5.3).

    Args:
        assign: `container_assign.parquet` (Task 2), cần `machine_id, k_from, k_to`
            (bin, half-open) và `mem_size` (% MEM).
        machine_ids: Machine theo thứ tự hàng đầu ra (ví dụ sub-cluster).
        n_bins: Số bin K.

    Returns:
        float64[len(machine_ids), K], % MEM.
    """
    pos = {mid: i for i, mid in enumerate(machine_ids)}
    rows = assign[assign["machine_id"].isin(pos)]
    mi = rows["machine_id"].map(pos).to_numpy(np.int64)
    k_from = np.clip(rows["k_from"].to_numpy(np.int64), 0, n_bins)
    k_to = np.clip(rows["k_to"].to_numpy(np.int64), 0, n_bins)
    ms = rows["mem_size"].to_numpy(np.float64)
    # Mảng sai phân: +MS tại k_from, −MS tại k_to, rồi cộng dồn theo bin.
    diff = np.zeros((len(machine_ids), n_bins + 1))
    np.add.at(diff, (mi, k_from), ms)
    np.add.at(diff, (mi, k_to), -ms)
    return np.cumsum(diff, axis=1)[:, :n_bins]


# ------------------------------------------------------------------------------ trạng thái


class _LoadTracker:
    """Phần chung: ma trận I[N, H] theo luật cập nhật cố định và tập instance đang chạy.

    Lớp con cài `_batch_load(js, t, k)` (tải của các instance đang chạy tại t) và
    `new_load(j, t, k)` (tải của j nếu được đặt tại t).
    """

    def __init__(self, n_machines: int, n_inst: int, horizons: Any, bin_s: Any) -> None:
        self.n_machines = int(n_machines)
        hs = _CFG["horizons"] if horizons is None else horizons
        self.horizons = np.asarray(hs, dtype=np.int64)
        self.bin_s = float(_CFG["bin_s"] if bin_s is None else bin_s)
        n_h = len(self.horizons)
        self._I = np.zeros((self.n_machines, n_h))
        self._contrib = np.zeros((int(n_inst), n_h))  # phần đã cộng vào I của từng j
        self._t_place = np.full(int(n_inst), np.nan)  # thời điểm đặt (giây)
        self._running: dict[int, int] = {}  # j -> máy (cục bộ 0..N−1)
        self._k: int | None = None
        self._memo: tuple[int, float, int, np.ndarray] | None = None

    def target_starts(self, k: int) -> np.ndarray:
        """Đầu các bin đích 300·b_h, b_h = (k − 1) + h (giây), float64[H]."""
        return ((k - 1) + self.horizons).astype(np.float64) * self.bin_s

    @property
    def n_running(self) -> int:
        """Số instance đang chạy."""
        return len(self._running)

    def machine_of(self, j: int) -> int | None:
        """Máy đang chạy j, hoặc None nếu j không chạy."""
        return self._running.get(int(j))

    def begin_bin(self, k: int) -> None:
        """Luật 1: tính lại toàn bộ I tại t = 300k cho các instance đang chạy."""
        t = float(k) * self.bin_s
        self._I[:] = 0.0
        if self._running:
            js = np.fromiter(self._running.keys(), dtype=np.int64, count=len(self._running))
            ms = np.fromiter(self._running.values(), dtype=np.int64, count=len(self._running))
            load = self._batch_load(js, t, int(k))
            self._contrib[js] = load
            np.add.at(self._I, ms, load)
        self._k = int(k)
        self._memo = None

    def I(self, k: int) -> np.ndarray:  # noqa: N802, E743 - ký hiệu I của spec
        """I_{m,h} hiện tại (% CPU), float64[N, H], chỉ đọc.

        Nếu bin `k` chưa được mở bằng `begin_bin` thì mở (luật 1) trước khi trả.
        """
        if self._k != int(k):
            self.begin_bin(k)
        view = self._I.view()
        view.flags.writeable = False
        return view

    def place(self, j: int, m: int, t: float, contrib: np.ndarray) -> None:
        """Luật 2: đặt j lên máy m tại t, cộng `contrib` float64[H] vào I[m] và lưu lại.

        Raises:
            ValueError: j đang chạy, m ngoài [0, N), hoặc contrib sai shape/âm/không hữu hạn.
        """
        j, m = int(j), int(m)
        contrib = np.asarray(contrib, dtype=np.float64)
        if j in self._running:
            raise ValueError(f"Instance {j} đã được đặt")
        if not 0 <= m < self.n_machines:
            raise ValueError(f"Máy {m} ngoài [0, {self.n_machines})")
        if contrib.shape != (len(self.horizons),) or not np.isfinite(contrib).all():
            raise ValueError(f"contrib phải là float64[{len(self.horizons)}] hữu hạn")
        if (contrib < 0).any():
            raise ValueError("contrib âm: tải instance không được âm")
        self._I[m] += contrib
        self._contrib[j] = contrib
        self._t_place[j] = float(t)
        self._running[j] = m
        self._memo = None

    def complete(self, j: int, t: float) -> None:
        """Luật 3: j kết thúc tại t (giây); bỏ j khỏi running và cập nhật I theo lớp con.

        Raises:
            ValueError: j không chạy.
        """
        j = int(j)
        m = self._running.pop(j, None)
        if m is None:
            raise ValueError(f"Instance {j} không chạy, không thể kết thúc")
        self._finish(j, m, float(t))
        self._memo = None

    def _finish(self, j: int, m: int, t: float) -> None:
        raise NotImplementedError

    def new_load(self, j: int, t: float, k: int) -> np.ndarray:
        """Tải của j nếu được đặt tại t trong bin k, float64[H] (% CPU)."""
        memo = self._memo
        if memo is not None and memo[0] == j and memo[1] == t and memo[2] == k:
            return memo[3]
        out = self._new_load(int(j), float(t), int(k))
        out.flags.writeable = False
        self._memo = (int(j), float(t), int(k), out)
        return out

    def _new_load(self, j: int, t: float, k: int) -> np.ndarray:
        raise NotImplementedError

    def _batch_load(self, js: np.ndarray, t: float, k: int) -> np.ndarray:
        raise NotImplementedError


class ClusterState(_LoadTracker):
    """Trạng thái cụm scheduler nhìn thấy: I_{m,h} kỳ vọng và MemReq_m (Spec §5.2d, §5.3).

    Attributes:
        idx: int64[N], chỉ số machine (hàng của `machines.json`) của sub-cluster.
        r_eff: float64[J], ρ_τj · r_cpu,j (% CPU) của từng instance trong stream.
        n_machines: N.
        horizons: int64[H].
        bin_s: Độ dài bin (giây).
    """

    def __init__(
        self,
        idx: np.ndarray,
        container_mem_req: np.ndarray,
        fit_tables: dict[str, Any],
        *,
        task_type: np.ndarray | None = None,
        r_cpu: np.ndarray | None = None,
        r_mem: np.ndarray | None = None,
        horizons: np.ndarray | None = None,
        bin_s: int | None = None,
        s_floor: float | None = None,
    ) -> None:
        """Khởi tạo cụm rỗng.

        Args:
            idx: int[N], machine của sub-cluster.
            container_mem_req: float64[N, K], Σ MS_container theo bin (% MEM).
            fit_tables: Kết quả `load_fit_tables` (cần `km_times, km_surv, km_lens, rho`).
            task_type: int[J], task_type của các instance trong stream (biết lúc đến).
            r_cpu: float64[J], request CPU (%).
            r_mem: float64[J], request MEM (%).
            horizons: int[H]; None lấy từ config.
            bin_s: Độ dài bin (giây); None lấy từ config.
            s_floor: Ngưỡng S(e) của §5.2c; None lấy `moms.s_floor`.

        Raises:
            ValueError: Shape không khớp.
        """
        self.idx = np.asarray(idx, dtype=np.int64)
        self._mem_c = np.asarray(container_mem_req, dtype=np.float64)
        n = len(self.idx)
        if self._mem_c.ndim != 2 or self._mem_c.shape[0] != n:
            raise ValueError(f"container_mem_req phải có shape (N={n}, K)")
        tt = np.zeros(0, np.int64) if task_type is None else np.asarray(task_type, np.int64)
        rc = np.zeros(0) if r_cpu is None else np.asarray(r_cpu, dtype=np.float64)
        rm = np.zeros(0) if r_mem is None else np.asarray(r_mem, dtype=np.float64)
        if not len(tt) == len(rc) == len(rm):
            raise ValueError("task_type, r_cpu, r_mem phải cùng độ dài J")
        super().__init__(n, len(tt), horizons, bin_s)
        self._times = np.ascontiguousarray(fit_tables["km_times"], dtype=np.float64)
        self._surv = np.ascontiguousarray(fit_tables["km_surv"], dtype=np.float64)
        self._lens = np.ascontiguousarray(fit_tables["km_lens"], dtype=np.int64)
        self._s_floor = _S_FLOOR if s_floor is None else float(s_floor)
        self._rows = km_rows(tt, self._times.shape[0])
        # r_eff = ρ_τ · r_cpu (Spec §5.3): phần tải kỳ vọng nếu instance chạy cả bin.
        self.r_eff = rho_of(tt, fit_tables["rho"]) * rc
        self._r_mem = rm
        self._mem_inst = np.zeros(n)  # Σ r_mem của instance đang chạy (% MEM)

    def mem_req(self, k: int) -> np.ndarray:
        """MemReq_m = Σ MS_container + Σ r_mem,i của instance đang chạy (%), float64[N]."""
        return self._mem_c[:, int(k)] + self._mem_inst

    def begin_bin(self, k: int) -> None:
        """Luật 1 cho I; đồng thời tính lại Σ r_mem chính xác (tránh trôi số học)."""
        super().begin_bin(k)
        if self._running:
            js = np.fromiter(self._running.keys(), dtype=np.int64, count=len(self._running))
            ms = np.fromiter(self._running.values(), dtype=np.int64, count=len(self._running))
            self._mem_inst = np.bincount(ms, self._r_mem[js], minlength=self.n_machines)
        else:
            self._mem_inst = np.zeros(self.n_machines)

    def place(self, j: int, m: int, t: float, contrib: np.ndarray) -> None:
        """Luật 2 cho I, và cộng r_mem,j vào MemReq của máy m (xem `_LoadTracker.place`)."""
        super().place(j, m, t, contrib)
        self._mem_inst[int(m)] += self._r_mem[int(j)]

    def complete(self, j: int, t: float) -> None:
        """Luật 3 cho I (giữ phần đã chạy thật), và trả r_mem,j khỏi MemReq.

        Xem `_finish` cho cách cập nhật I.

        Args:
            j: Instance kết thúc.
            t: Thời điểm kết thúc t_c (giây), biết được khi completion xảy ra (§5.1).

        Raises:
            ValueError: j không chạy.
        """
        m = self.machine_of(j)
        super().complete(j, t)
        self._mem_inst[m] -= self._r_mem[int(j)]

    def _finish(self, j: int, m: int, t: float) -> None:
        """Thay phần đã lưu của j bằng phần tải kỳ vọng đã thực sự chạy trong bin hiện tại.

        Công thức (bin hiện tại k, t_c = t): realized_h = ρ_τj · r_cpu,j · |[max(t_đặt, 300·b_h),
        t_c) ∩ [300·b_h, 300(b_h + 1))| / 300; với h = 1 (b_1 = k) là
        ρ_τj · r_cpu,j · (t_c − max(300k, t_đặt)) / 300, với h ≥ 2 (bin tương lai) bằng 0.
        I[m] ← I[m] − contrib_j + realized. Lý do: phần j đã chạy trong bin k vẫn nằm trong
        U_{m,k} (§6.2), và thời điểm kết thúc là thông tin scheduler được biết khi completion
        xảy ra (§5.1), nên không leakage. Quyết định người dùng 2026-11-29, lệch rule 3 của
        plan, đúng §5.1/§5.4. Áp dụng như nhau cho mọi policy không phải oracle (BF/LL/MOMS).
        """
        k = self._k if self._k is not None else int(t // self.bin_s)
        b0s = self.target_starts(k)
        lo = np.maximum(self._t_place[j], b0s)
        hi = np.minimum(t, b0s + self.bin_s)
        realized = self.r_eff[j] * np.maximum(hi - lo, 0.0) / self.bin_s
        self._I[m] += realized - self._contrib[j]
        self._contrib[j] = 0.0

    def _new_load(self, j: int, t: float, k: int) -> np.ndarray:
        # Instance mới: e = 0 (mẫu số S(0⁻) = 1, quyết định người dùng 2026-11-29).
        return instance_load(
            self._times, self._surv, self._lens, self._rows[j : j + 1], np.zeros(1),
            self.r_eff[j : j + 1], t, self.target_starts(k), self.bin_s, self._s_floor,
        )[0]  # fmt: skip

    def _batch_load(self, js: np.ndarray, t: float, k: int) -> np.ndarray:
        # e_i = t − thời điểm đặt (thời gian đã chạy tới t).
        return instance_load(
            self._times, self._surv, self._lens, self._rows[js], t - self._t_place[js],
            self.r_eff[js], t, self.target_starts(k), self.bin_s, self._s_floor,
        )  # fmt: skip


class OracleLoad(_LoadTracker):
    """Tải instance **thật** cùng luật cập nhật của I, chỉ cho Full Oracle (Spec §5.4).

    Thay ρ r c_{i,b} bằng cpu_avg_i/96 · ov/300 thật (xem `true_load`). Đọc cpu_avg và
    duration thật nên chỉ simulator được tạo (ground truth); policy khác không thấy.
    """

    def __init__(
        self,
        n_machines: int,
        cpu_avg: np.ndarray,
        duration: np.ndarray,
        *,
        cpu_cores: float | None = None,
        horizons: np.ndarray | None = None,
        bin_s: int | None = None,
    ) -> None:
        """Khởi tạo.

        Args:
            n_machines: N.
            cpu_avg: float64[J], cpu_avg thật (1/100 core).
            duration: float64[J], end − start thật (giây; censored tính tới trace_end_s).
            cpu_cores: Số core; None lấy `cpu_cores` từ config.
            horizons: int[H]; None lấy từ config.
            bin_s: Độ dài bin (giây); None lấy từ config.

        Raises:
            ValueError: cpu_avg và duration khác độ dài.
        """
        cpu_avg = np.asarray(cpu_avg, dtype=np.float64)
        self._dur = np.asarray(duration, dtype=np.float64)
        if cpu_avg.shape != self._dur.shape:
            raise ValueError("cpu_avg và duration phải cùng độ dài J")
        super().__init__(n_machines, len(cpu_avg), horizons, bin_s)
        cores = float(_CFG["cpu_cores"] if cpu_cores is None else cpu_cores)
        self._cpu_eff = cpu_avg / cores  # % CPU của machine

    def _new_load(self, j: int, t: float, k: int) -> np.ndarray:
        sl = slice(j, j + 1)
        s = np.array([t])
        return true_load(
            self._cpu_eff[sl], s, s + self._dur[sl], t, self.target_starts(k), self.bin_s
        )[0]

    def _batch_load(self, js: np.ndarray, t: float, k: int) -> np.ndarray:
        s = self._t_place[js]
        return true_load(
            self._cpu_eff[js], s, s + self._dur[js], t, self.target_starts(k), self.bin_s
        )

    def _finish(self, j: int, m: int, t: float) -> None:
        """Luật 3 cho oracle: chỉ bỏ j khỏi running, **giữ nguyên** I.

        `true_load` đã dùng end thật, nên phần cpu_avg/96 · ov_{j,b}/300 đã lưu chính là phần
        j thực sự đóng góp vào U_{m,b} (§5.4, §6.2); completion không mang thông tin mới, trừ
        đi sẽ làm oracle quên tải thật và không còn là cận trên. `begin_bin` kế tiếp tự loại j
        (ov ở bin sau bằng 0). Quyết định người dùng 2026-11-29.
        """
        self._contrib[j] = 0.0
