# Workload-aware Forecasting + MOMS Scheduling — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> **Review bắt buộc:** cuối mỗi task, gọi skill `engineering:code-review` trên diff của task đó, sửa mọi finding mức Critical/High rồi mới commit. Task 15 là lượt review toàn nhánh.

**Goal:** Xây package `wa` làm 4 việc trên Alibaba Trace 2018:
1. Dự báo CPU/MEM từng machine bằng Heterogeneous GraphSAGE + GRU, kèm các baseline.
2. Chọn máy bằng MOMS trong trace-driven simulator.
3. Kiểm định thống kê.
4. Xuất `report.html`.

Toàn bộ pipeline chạy bằng một lệnh và resumable.

**Architecture:** pipeline theo stage:
1. CSV
2. → parquet cache (bin 300 s, 200 machine)
3. → snapshot `HeteroData`
4. → train/predict (Delta target, h = 1, 3, 6)
5. → forecast provider (chỉ dùng $G_{k-1}$)
6. → simulator (replay dồn tải)
7. → metric và kiểm định
8. → `report.html`

Mỗi stage là một script trong `scripts/`, đọc/ghi `cache/` hoặc `results/`. Run nào xong thì có file `DONE`, chạy lại sẽ bỏ qua.

**Tech Stack:** Python 3.11; PyTorch ≥ 2.3 (wheel CUDA 12.x, tự fallback CPU); torch_geometric ≥ 2.5 (không cần torch_scatter/torch_sparse); numba, numpy, pandas, pyarrow, scipy, statsmodels, matplotlib, jinja2, pyyaml, psutil, pytest, ruff.

**Spec:** `E:\Doc\Doc\Note\study\CacChuyenDe\alibaba_experiment\alibaba_experiment\workload_aware\docs\specs\2026-11-28-workload-aware-forecast-scheduling-design.md` (bản v4). Có bản sao giống hệt tại `chuyenDe\workload_aware\docs\superpowers\specs\`. Ký hiệu §x.y trỏ tới spec. Executor đọc spec trước khi bắt đầu.

## Global Constraints

**Đường dẫn và git**
- Repo làm việc: `E:\Doc\Doc\Note\study\CacChuyenDe\chuyenDe` (gọi là `ROOT`). Code mới **chỉ** nằm trong `ROOT/workload_aware/` (gọi là `WA`). Mọi đường dẫn file trong plan tính từ `WA`.
- **Không sửa, không di chuyển, không commit:** `ROOT/alibaba_experiment/` (baseline gốc, chỉ đọc), `ROOT/GNN_Host_Selection/`, `ROOT/Lab/`, `ROOT/data/`.
- Dữ liệu nằm ở `ROOT/data/` (8,1 GB). Đọc qua biến `WA_DATA_DIR`, mặc định `../data` tính từ `WA`.
- Git:
  - Làm trên nhánh mới `feat/workload-aware`, tách từ `main` hiện tại.
  - **Không push, pull hay rebase.** `main` đang lệch với `origin`; việc đó để người dùng tự xử lý.
  - Chỉ `git add` các đường dẫn cụ thể trong `workload_aware/`. **Cấm** `git add -A` và `git add .`, vì `data/` chưa được ignore.
  - Commit message kết thúc bằng:
    ```
    Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
    Claude-Session: https://claude.ai/code/session_011FhqWJnHtquNjrim4Sr7oz
    ```

**Coding standard**
- PEP 8, kiểm bằng `ruff check` và `ruff format`. Line length 100. Rules `E, F, I, B, UP, N, D, SIM`, pydocstyle convention `google`.
- Type hints cho mọi hàm và method public.
- Mọi module, class và hàm public có **docstring Google style bằng tiếng Việt** (giữ thuật ngữ tiếng Anh). Docstring nêu: ý nghĩa, đơn vị (%, giây, bin), shape của array, và mục spec tương ứng (ví dụ `Spec §5.3`).
- Comment giải thích *vì sao*, không lặp lại code. Chỗ nào cài một công thức của spec thì có comment ghi công thức đó dạng text.
- Identifier bằng tiếng Anh, theo `snake_case`/`PascalCase`.
- Không magic number: mọi hằng số lấy từ `configs/default.yaml` qua `wa.config`.
- Thư viện dùng `logging`, không dùng `print`. Chỉ script mới in ra console.
- Lỗi đầu vào thì raise exception có thông báo rõ (`ValueError`, `FileNotFoundError`), không nuốt lỗi.
- Script dùng multiprocessing phải có `if __name__ == "__main__":` (Windows chạy chế độ spawn). Đường dẫn dùng `pathlib`.
- numba dùng `@njit(cache=True)`. Mỗi hàm numba có một bản numpy tham chiếu `*_ref` để test đối chiếu.

**Hằng số từ spec** (ghi vào `configs/default.yaml`)

| Nhóm | Giá trị |
|---|---|
| Thời gian | `bin_s: 300`, `n_bins: 2304`, `trace_end_s: 691200` |
| Split | `fit_end = 2304*70//100 = 1612`, `val_end = 2304*75//100 = 1728`, `cal_end = 2304*80//100 = 1843` |
| Model | `T: 12`, `horizons: [1, 3, 6]`, `hidden: 64`, `gnn_layers: 2` |
| Train | `lr: 1e-3`, `max_epochs: 100`, `patience: 10`, `grad_clip: 1.0`, `block_bins: 64` |
| Machine | `n_machines: 200`, `machine_seed: 0`, `min_coverage: 0.95`, `cpu_cores: 96` |
| Ngưỡng | `theta_cpu: 80`, `theta_mem: 95`, `theta_metric: [80, 90]` |
| MOMS | `n_residual: 256`, `tau_or: [0.3, 0.5, 0.7]`, `weight_step: 0.25`, `queue_max_bins: 3`, `min_type_count: 100`, `eps: 1e-8` |
| Simulator | `N_default: 40`, `N_robust: [20, 80]`, `theta_robust: [70, 90]`, `kappa: [0.5, 1, 2]`, `warmup_bins: 3`, `max_workers: 5` |
| Seed | Forecasting chính `[0..4]`, ablation `[0..2]`; scheduling chính `[0..9]`, robustness `[0..2]`; tune `[0, 1]` |
| Kiểm định | `n_boot: 10000`, `block_len: 12`, `block_sens: [6, 36]` |
| Đọc file | `chunksize: 2000000` |

**Ngân sách:** mặc định mức B (spec §12.1); mọi ma trận thí nghiệm sinh từ `configs/default.yaml → budget.B`. Ngoài ra có:
- `budget.A`: chỉ tune MOMS cho GNN+GRU, các nguồn khác dùng chung trọng số.
- `budget.smoke`: xem Task 14.

**Chống leakage**
- Không feature hay quyết định nào được đọc `cpu_avg`, `cpu_max`, `mem_avg`, `mem_max` hay `end_time` của instance. Ngoại lệ: ground truth của simulator, Full Oracle và Perfect-B.
- Scaler, $\mu/\sigma$ của Delta, survival, $\rho$, $\Gamma$ và $q_{cpu}$ chỉ được fit trên bin `< fit_end`.
- Residual cho OR chỉ lấy từ cal.

## Review Focus
1. **Machine thiếu nhiều bin liên tiếp** (mask = 0, kể cả ở $y_k$). Kỳ vọng: loss và metric bỏ đúng các điểm đó, không sinh Delta giả, không xuất hiện NaN. Test: Task 2 `test_long_gap_masked`, Task 5 `test_mask_both_ends`.
2. **Instance có end_time = 0 (censored) hoặc end = start.** Kỳ vọng: đi qua join, survival, graph và simulator mà không crash, không tạo tải âm. Test: Task 3 `test_censored_and_zero_duration`, Task 10 `test_zero_duration_no_load`.
3. **Không còn máy khả thi** (MEM đầy hoặc mọi OR > τ). Kỳ vọng: instance vào hàng đợi, bị reject đúng sau 3 bin, và mọi policy dùng cùng luật. Test: Task 10 `test_queue_then_reject`, `test_same_rules_all_policies`.
4. **Tắt máy giữa stage 03 hoặc 05 rồi chạy lại.** Kỳ vọng: run đã có `DONE` được bỏ qua; run dở được xoá và chạy lại; kết quả không bị trộn. Test: Task 0 `test_run_once_skips_done`, `test_run_once_cleans_partial`; Task 12 `test_resume_skips_done`.
5. **Không có GPU, hoặc driver NVIDIA cũ** (CUDA 11.6). Kỳ vọng: pipeline chạy hết trên CPU, có cảnh báo rõ. Test: Task 0 `test_device_fallback_cpu`.

---

## File Structure

```
workload_aware/
  pyproject.toml  requirements.txt  README.md  .gitignore
  configs/default.yaml
  wa/__init__.py
  wa/config.py              # load config, path, split bounds
  wa/env.py                 # device, RAM, GPU check
  wa/runner.py              # run_once resumable, logging
  wa/data/schema.py         # schema CSV
  wa/data/loaders.py        # đọc CSV theo chunk
  wa/data/preprocess.py     # chọn machine, bin machine/container, mask
  wa/data/scaling.py        # FeatureScaler, DeltaScaler
  wa/data/workload.py       # join task, InstAgg, overlap
  wa/data/survival.py       # Kaplan–Meier có censoring, overlap kỳ vọng (ref)
  wa/data/stats_fit.py      # rho, GammaTable, q_cpu
  wa/graph/snapshot.py      # HeteroData G_k
  wa/graph/dataset.py       # BlockDataset
  wa/models/baselines.py    # naive, PaperRNN, GRUMulti
  wa/models/hetero_gnn_gru.py
  wa/train/trainer.py       # masked loss, early stopping, checkpoint
  wa/train/predict.py       # registry, predictions.npz, residual vectors
  wa/eval/forecast_metrics.py
  wa/eval/stats.py          # Wilcoxon+HL, DM, Holm, CBB
  wa/sched/objectives.py    # OR, Imb, Frag, expected overlap (numba)
  wa/sched/provider.py      # ForecastProvider
  wa/sched/state.py         # ClusterState
  wa/sched/policies.py      # Random, FF, BF, LL, MOMS, FullOracle
  wa/sim/stream.py  wa/sim/simulator.py  wa/sim/metrics.py  wa/sim/experiments.py
  wa/report/build_html.py  wa/report/templates/report.html.j2
  scripts/00_env_benchmark.py … 06_report.py, run_all.py
  tests/conftest.py         # fixture dữ liệu tổng hợp nhỏ (CSV đúng schema)
  tests/test_*.py
```

**Cache** (`WA/cache/`):
- `machines.json`
- `machine_bins.parquet`, `container_bins.parquet`, `container_assign.parquet`
- `instances_200.parquet`, `instances_all.parquet`
- `instagg.parquet`
- `fit_tables.npz`, `scalers.json`
- `snapshots/{edge_set}/G_{k:04d}.pt`

**Results** (`WA/results/`):
- `forecast/{model}/seed{s}/{model.pt, predictions.npz, DONE}`
- `forecast/summary/`
- `tune/`
- `sched/{exp}/{policy}/seed{s}/`
- `report/`

**Format `predictions.npz`:**
- `y_hat: float32[K_origin, M, H, 2]`: phần tử `y_hat[i, m, j, c]` là dự báo, tạo tại cuối bin `origins[i]`, cho bin `origins[i] + horizons[j]`, ở thang % gốc.
- `origins: int32[K_origin]`
- `machines: str[M]`

---

### Task 0: Branch, scaffold, config, môi trường

**Files:**
- Create: `pyproject.toml`, `requirements.txt`, `.gitignore`, `configs/default.yaml`, `wa/__init__.py`, `wa/config.py`, `wa/env.py`, `wa/runner.py`, `tests/conftest.py`
- Test: `tests/test_config_env.py`

**Interfaces:**
- Produces:
  - `load_config(path: Path | None = None) -> dict`: đọc YAML và `WA_DATA_DIR`; thêm các path tuyệt đối `data_dir`, `cache_dir`, `results_dir`.
  - `split_bounds(n_bins: int = 2304) -> dict[str, tuple[int, int]]`, keys `fit/val/cal/test`, mỗi khoảng là half-open.
  - `get_device(prefer_gpu: bool = True) -> torch.device`: khi phải fallback sang CPU thì log WARNING.
  - `env_report() -> dict`, gồm `python, torch, cuda_available, cuda_version, gpu_name, ram_total_gb, ram_free_gb, cpu_count`.
  - `run_once(run_dir: Path, fn: Callable[[Path], None]) -> bool`:
    - `DONE` đã tồn tại → bỏ qua, trả False.
    - Ngược lại: xoá nội dung dở trong `run_dir`, gọi `fn(run_dir)`, ghi `DONE`, trả True.
  - `setup_logging(log_path: Path) -> None`

- [x] **Step 1:** Trong `ROOT`: `git switch -c feat/workload-aware`. Kiểm tra `git status` không có gì staged.
- [x] **Step 2: Viết test**
  ```python
  def test_split_bounds():
      assert split_bounds(2304) == {
          "fit": (0, 1612),
          "val": (1612, 1728),
          "cal": (1728, 1843),
          "test": (1843, 2304),
      }


  def test_config_paths(tmp_path, monkeypatch):
      monkeypatch.setenv("WA_DATA_DIR", str(tmp_path))
      cfg = load_config()
      assert cfg["data_dir"] == tmp_path and cfg["horizons"] == [1, 3, 6]


  def test_device_fallback_cpu(monkeypatch):
      monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
      assert get_device().type == "cpu"


  def test_run_once_skips_done(tmp_path):
      calls = []
      run_once(tmp_path / "r", lambda d: calls.append(1))
      run_once(tmp_path / "r", lambda d: calls.append(1))
      assert calls == [1]


  def test_run_once_cleans_partial(tmp_path):
      d = tmp_path / "r"
      d.mkdir()
      (d / "stale.txt").write_text("x")
      run_once(d, lambda p: None)
      assert not (d / "stale.txt").exists() and (d / "DONE").exists()
  ```
- [x] **Step 3:** Chạy `pytest tests/test_config_env.py -v`. Kỳ vọng FAIL (module chưa có).
- [x] **Step 4: Implement**
  - `requirements.txt`: `torch>=2.3`, `torch_geometric>=2.5`, `numba>=0.59`, `numpy`, `pandas>=2.0`, `pyarrow`, `scipy`, `statsmodels`, `matplotlib`, `jinja2`, `pyyaml`, `psutil`, `pytest`, `ruff`.
  - `.gitignore`: `cache/`, `results/`, `.venv/`, `*.pt`, `*.npz`, `__pycache__/`.
  - `pyproject.toml`: cấu hình ruff theo Global Constraints, pytest `testpaths = ["tests"]`.
- [x] **Step 5:** Chạy `pytest tests/test_config_env.py -v`, rồi `ruff check . && ruff format --check .`. Kỳ vọng PASS và lint sạch.
- [x] **Step 6:** Chạy `engineering:code-review` trên diff, sửa Critical/High.
- [x] **Step 7:** `git add workload_aware/pyproject.toml workload_aware/requirements.txt workload_aware/.gitignore workload_aware/configs workload_aware/wa workload_aware/tests`, rồi commit `feat(wa): scaffold, config, env check, resumable runner`.

### Task 1: Đọc CSV theo chunk

**Files:**
- Create: `wa/data/schema.py`, `wa/data/loaders.py`
- Test: `tests/test_loaders.py`

**Interfaces:**
- Produces:
  - `SCHEMAS: dict[str, list[str]]`: tên cột theo spec §2, gồm cả 3 file không header.
  - `HAS_HEADER: dict[str, bool]`
  - `iter_csv(name: str, data_dir: Path, usecols: list[str] | None = None, machines: set[str] | None = None, chunksize: int = 2_000_000) -> Iterator[pd.DataFrame]`:
    - Lọc `machine_id ∈ machines` ngay trong từng chunk.
    - Thiếu file thì raise `FileNotFoundError` có tên file.

- [x] **Step 1: Viết test** (CSV nhỏ ghi vào `tmp_path`)
  - `test_headerless_names`: dòng `c_1,m_2556,0,app_5052,started,400,400,1.56` cho ra `cpu_request == 400` và `app_du == "app_5052"`.
  - `test_machine_filter`
  - `test_chunk_concat_equals_full`: kết quả với `chunksize=2` khớp với đọc một lần.
  - `test_missing_file_raises`
- [x] **Step 2:** Chạy test. Kỳ vọng FAIL.
- [x] **Step 3:** Implement bằng `pd.read_csv(..., chunksize=, header=0 | None, names=)`.
- [x] **Step 4:** Chạy test và ruff. Kỳ vọng PASS.
- [x] **Step 5:** `engineering:code-review`, rồi commit `feat(wa): chunked CSV loaders`.

### Task 2: Chọn machine, chuỗi theo bin, scaler

**Files:**
- Create: `wa/data/preprocess.py`, `wa/data/scaling.py`, `scripts/01_build_cache.py` (phần machine/container)
- Test: `tests/test_preprocess.py`, `tests/test_scaling.py`

**Interfaces:**
- Consumes: `iter_csv`, `load_config`, `split_bounds`.
- Produces:
  - `coverage_by_machine(data_dir: Path, n_bins: int) -> pd.Series`: tỉ lệ bin có ≥ 1 mẫu.
  - `machines_with_container_usage(data_dir: Path) -> set[str]`
  - `select_machines(coverage: pd.Series, eligible: set[str], n: int, seed: int, min_cov: float) -> list[str]`: trả về danh sách đã sort.
  - `bin_machine_usage(df: pd.DataFrame, n_bins: int, ffill_max: int = 2) -> pd.DataFrame`: index `(machine_id, k)`, cột `cpu, mem, net_in, net_out, disk_io, mask`.
  - `bin_container_usage(df: pd.DataFrame, n_bins: int) -> pd.DataFrame`: cột `cpu, mem, staleness, mask`; chỉ forward-fill.
  - `container_assignment(meta: pd.DataFrame, n_bins: int) -> pd.DataFrame`: cột `container_id, machine_id, k_from, k_to, app_du, cpu_request, mem_size`.
  - `class FeatureScaler`, theo §3.3:
    - `fit(df, cols, log1p_cols, rows)`, `transform(df)`, `inverse(col, x)`, `to_json()` / `from_json()`.
    - Có ε, không clip, không scale one-hot/mask.
  - `class DeltaScaler`:
    - `fit(delta: np.ndarray[n, H, 2], valid: np.ndarray[n, H])`, `transform`, `inverse`.
    - Lưu `mu[H, 2]`, `sigma[H, 2]`.
  - `subcluster_pool(mask: np.ndarray[M, K], k_from: int, k_to: int) -> np.ndarray[bool]`: True cho machine có mask = 1 trên toàn bộ `[k_from, k_to)`.

- [x] **Step 1: Viết test**
  - `test_bin_mean`: mẫu tại t = 0, 20, 299 vào bin 0; t = 300 vào bin 1; giá trị bin là trung bình.
  - `test_ffill_two_bins`: thiếu 2 bin thì được forward-fill, mask = 1.
  - `test_long_gap_masked`: thiếu 3 bin thì cả 3 bin có giá trị 0 và mask = 0.
  - `test_container_no_backfill`: bin trước mẫu đầu tiên có mask = 0; staleness = 0, 1, 2 sau mẫu cuối.
  - `test_drop_empty_container_id`
  - `test_select_deterministic_sorted`
  - `test_scaler_fit_only_on_rows`: max nằm ngoài các dòng fit không làm đổi scaler, và transform giá trị đó ra > 1.
  - `test_scaler_constant_feature`
  - `test_delta_scaler_roundtrip`
  - `test_subcluster_pool`
- [x] **Step 2:** Chạy test. Kỳ vọng FAIL.
- [x] **Step 3: Implement.** `scripts/01_build_cache.py` làm theo thứ tự:
  1. Pass 1: tính coverage.
  2. Chọn 200 machine (seed 0), giới hạn trong các machine có container usage.
  3. Pass 2: bin dữ liệu, ghi parquet và `machines.json`.
  4. Log thời gian và RAM.
- [x] **Step 4:** Chạy test và ruff. Kỳ vọng PASS.
- [x] **Step 5:** `engineering:code-review`, rồi commit `feat(wa): machine selection, binning, scalers`.

### Task 3: Workload, survival, các bảng fit

**Files:**
- Create: `wa/data/workload.py`, `wa/data/survival.py`, `wa/data/stats_fit.py`
- Modify: `scripts/01_build_cache.py` (thêm phần instance)
- Test: `tests/test_workload.py`, `tests/test_survival.py`, `tests/test_stats_fit.py`

**Interfaces:**
- Produces:
  - `join_tasks(inst: pd.DataFrame, task: pd.DataFrame) -> pd.DataFrame`:
    - Join theo `(job_name, task_name)`.
    - Thêm `r_cpu = plan_cpu/96` và `r_mem = plan_mem`; giá trị rỗng điền median theo task_type.
    - Thêm `censored = end_time == 0` và `duration = end − start` (NaN nếu censored).
    - Gặp `end < start` với end ≠ 0 thì raise `ValueError`.
  - `overlap_seconds(start: np.ndarray, end: np.ndarray, k: int, bin_s: int = 300) -> np.ndarray`
  - `build_instagg(inst200: pd.DataFrame, n_bins: int, trace_end_s: int) -> pd.DataFrame`:
    - Mỗi `(k, machine_id, job_name, task_name)` là một dòng, gồm `n_run, n_new, sum_r_cpu, sum_r_mem, mean_elapsed, task_type` (§4.2).
    - Instance censored được coi là chạy tới `trace_end_s`.
  - `fit_survival_inputs(inst: pd.DataFrame, fit_end_s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]`, trả về `(durations, observed, groups)`:
    - Chỉ lấy instance có start < fit_end_s.
    - Instance kết thúc sau fit_end_s, hoặc có end = 0, bị censor tại `fit_end_s − start`, theo §5.2a.
  - `class KaplanMeier`:
    - `fit(durations, observed, groups, min_count: int = 100)`
    - `S(tau: int, x: float) -> float`
    - `arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]`: `times[G, L]`, `surv[G, L]`, `lens[G]`, để numba dùng.
    - Group có ít mẫu hơn `min_count` dùng bảng pooled; nhóm pooled có chỉ số G − 1.
  - `expected_overlap_ref(times: np.ndarray, surv: np.ndarray, elapsed: float, t: float, b0: float, b1: float) -> float`:
    - Tính $c_{i,b}$ theo §5.2c, tích phân chính xác trên hàm bậc thang.
    - Nếu $S(e) < 10^{-6}$ thì tỉ số được đặt bằng 1.
  - `fit_rho(inst_fit: pd.DataFrame, min_count: int = 100) -> dict[int, float]`: key `-1` là median pooled.
  - `class GammaTable`:
    - `from_requests(r_eff: np.ndarray) -> GammaTable`
    - `.gamma(x: np.ndarray) -> np.ndarray` $= x\cdot P(r_{eff}>x)\cdot\mathbb{1}[x>0]$ (§5.3)
    - `.arrays()` cho numba.
  - `q_cpu(inst_fit: pd.DataFrame) -> float`: median của r_cpu.
  - Cache:
    - `instances_200.parquet`, `instances_all.parquet`, với các cột `machine_id, job_name, task_name, task_type, start_time, end_time, censored, r_cpu, r_mem, cpu_avg, mem_avg`.
    - `instagg.parquet`
    - `fit_tables.npz`

- [x] **Step 1: Viết test**
  - `overlap_seconds(np.array([250]), np.array([610]), k)` cho `[50]`, `[300]`, `[10]` với k = 0, 1, 2.
  - `test_join_units`: plan_cpu = 96 → `r_cpu == 1.0`; plan_cpu rỗng → median của task_type.
  - `test_censored_and_zero_duration`: end = 0 → `censored`; end = start → `duration == 0`, không raise.
  - `test_km_no_censor`: durations [10, 20, 30], đều observed → `S(15) == 2/3`.
  - `test_km_censoring`: durations [10, 20, 30] với 20 bị censored → `S(25) == 2/3` (mốc censored không làm giảm S) và `S(30) == 0`.
  - `test_censor_at_fit_end`: start = 100, end = fit_end_s + 50 → observed = False, duration = fit_end_s − 100.
  - `test_expected_overlap_full_bin`: S ≡ 1 → `c == 1.0` khi t ≤ b0.
  - `test_expected_overlap_short`: mọi duration = 10 s, t = b0, elapsed = 0 → `c == 10/300`.
  - `test_expected_overlap_s_zero`: elapsed > duration lớn nhất → tỉ số = 1.
  - `test_rho_pooled_fallback`
  - `test_gamma`: r_eff = [1, 2, 3] → `gamma([1.5]) == 1.5*2/3` và `gamma([-1]) == 0`.
  - `test_instagg_no_future`: instance có start ≥ 300(k+1) không xuất hiện ở bin k.
- [x] **Step 2:** Chạy test. Kỳ vọng FAIL.
- [x] **Step 3: Implement.**
  - KM theo công thức $\hat S(x)=\prod_{t_i\le x}(1-d_i/n_i)$.
  - batch_task đọc theo chunk, chỉ giữ các job có trong instance.
  - Script log: tỉ lệ join (kỳ vọng 1.0), số instance censored (kỳ vọng khoảng 18.073 trên toàn file), số instance có end = start.
- [x] **Step 4:** Chạy test và ruff. Kỳ vọng PASS.
- [x] **Step 5:** `engineering:code-review`, rồi commit `feat(wa): workload join, InstAgg, Kaplan-Meier, fit tables`.

### Task 4: Snapshot graph và dataset

**Files:**
- Create: `wa/graph/snapshot.py`, `wa/graph/dataset.py`, `scripts/02_precompute_snapshots.py`
- Test: `tests/test_snapshot.py`

**Interfaces:**
- Consumes: cache của Task 2–3, `FeatureScaler`.
- Produces:
  - `EDGE_SETS = {"full": {"container", "instagg"}, "no_inst": {"container"}, "no_cont": {"instagg"}, "app": {"container", "instagg", "app"}}`
  - `class CacheStore(cache_dir: Path)`: nạp parquet một lần; có thuộc tính `machines: list[str]`, `y_raw: np.ndarray[M, K, 2]`, `mask: np.ndarray[M, K]`.
  - `build_snapshot(store: CacheStore, k: int, edge_set: str, scalers: dict) -> HeteroData`:
    - Node types `machine`, `container`, `instagg`, `task`, thêm `app` khi edge_set là `"app"`.
    - Feature theo §4.2: các đại lượng đếm qua log1p rồi Min-Max; one-hot giữ nguyên.
    - Edges: `("container","on","machine")`, `("instagg","on","machine")`, `("instagg","of","task")`, `("container","in","app")`, rồi `T.ToUndirected()`.
    - Thứ tự machine theo `store.machines`.
  - `precompute(store, edge_set, out_dir: Path, k_range: range) -> None`: ghi `G_{k:04d}.pt`, bỏ qua file đã có.
  - `valid_origins(split: tuple[int, int], T: int, hmax: int) -> list[int]`: các k thỏa `k − T + 1 ≥ 0` và `k + hmax < split[1]`, k ∈ [split[0], split[1]) (§3.2).
  - `class BlockDataset(snap_dir: Path, origins: list[int], block: int, T: int, horizons: list[int], y_raw, mask, delta_scaler: DeltaScaler | None)`:
    - Mỗi item gồm:
      - `graphs`: list HeteroData cho `[k0−T+1, k0+block−1]`
      - `target[block, M, H, 2]`: Delta đã chuẩn hoá, hoặc Level Min-Max khi `delta_scaler=None`
      - `valid[block, M, H]` $=\text{mask}_k\cdot\text{mask}_{k+h}$
      - `y_k[block, M, 2]`: giá trị % gốc
    - Các block chỉ chứa origin hợp lệ; block cuối có thể ngắn hơn.

- [x] **Step 1: Viết test** (fixture tổng hợp: 3 machine, 2 container, 4 instance)
  - `test_no_future_instance`
  - `test_forbidden_features`: tên feature của instagg/task không chứa `cpu_avg`, `mem_avg`, `cpu_max`, `mem_max`, `end`.
  - `test_running_included`: start < 300(k+1) < end → `n_run ≥ 1`.
  - `test_all_types_are_destinations`: với mỗi edge_set, mọi node type có ≥ 1 edge type trỏ vào.
  - `test_edge_set_no_inst`: không có node `instagg` hay `task`.
  - `test_machine_order_stable`
  - `test_valid_origins_bounds`: `valid_origins((0, 1612), 12, 6)` bắt đầu ở 11, kết thúc ở 1605.
  - `test_block_valid_mask`: mask = 0 tại $y_k$ → `valid = 0`.
- [x] **Step 2:** Chạy test. Kỳ vọng FAIL.
- [x] **Step 3:** Implement. Script 02 precompute đủ 4 edge_set với k ∈ [0, 2304).
- [x] **Step 4:** Chạy test và ruff. Kỳ vọng PASS.
- [x] **Step 5:** `engineering:code-review`, rồi commit `feat(wa): hetero snapshots and block dataset`.

### Task 5: Baseline, trainer, masked loss

**Files:**
- Create: `wa/models/baselines.py`, `wa/train/trainer.py`
- Test: `tests/test_models.py`, `tests/test_trainer.py`

**Interfaces:**
- Produces:
  - `naive_predict(y_raw: np.ndarray[M, K, 2], origins: np.ndarray, n_h: int) -> np.ndarray[len(origins), M, n_h, 2]`
  - `PaperRNN(cell: Literal["rnn", "lstm"], hidden: int = 64, n_out: int = 3)`:
    - `forward(x: Tensor[B, T]) -> Tensor[B, n_out]`
    - Cấu trúc: `nn.RNN(1, 64, nonlinearity="tanh", batch_first=True)` (hoặc `nn.LSTM`), rồi `Linear(64, n_out)`.
    - Target Level Min-Max; batch 32 (§4.6).
  - `GRUMulti(in_dim: int, hidden: int = 64, n_h: int = 3)`: `forward(x: Tensor[B, T, F]) -> Tensor[B, n_h, 2]`.
  - `masked_mse(pred: Tensor, target: Tensor, valid: Tensor) -> Tensor`:
    - `pred`, `target` có shape `[..., H, 2]`; `valid` có shape `[..., H]`.
    - Mẫu số $=2\cdot\sum valid$ (§4.4(6)).
    - `valid.sum() == 0` thì trả 0 và vẫn có grad.
  - `reconstruct_delta(y_k: np.ndarray, delta_hat: np.ndarray, scaler: DeltaScaler) -> np.ndarray`: $\hat y=y_k+\sigma\hat{\tilde\Delta}+\mu$, clip [0, 100] (§4.3).
  - `train_loop(model, train_iter_fn, val_mae_fn, cfg: dict, seed: int, ckpt_path: Path, device) -> dict`:
    - Seed cho torch, numpy, random.
    - Early stopping theo MAE (thang %) trên val, với patience và max_epochs từ config.
    - Grad clip 1.0; lưu checkpoint tốt nhất; trả về history.

- [x] **Step 1: Viết test**
  - Shape đầu ra của mỗi model.
  - `test_mask_both_ends`: target = 1e6 ở vị trí valid = 0 → loss không đổi.
  - `test_masked_mse_value`: pred = 0, target = 1, valid toàn 1 → loss 1.0; một nửa valid → vẫn 1.0.
  - `test_reconstruct`: y_k = 40, μ = 1, σ = 2, Δ̂ = 1 → 43; Δ̂ = 100 → 100 (clip).
  - `test_seed_reproducible`
  - `test_early_stopping`: val không cải thiện → dừng sau `patience + 1` epoch.
- [x] **Step 2:** Chạy test. Kỳ vọng FAIL.
- [x] **Step 3:** Implement.
- [x] **Step 4:** Chạy test và ruff. Kỳ vọng PASS.
- [x] **Step 5:** `engineering:code-review`, rồi commit `feat(wa): baselines, masked loss, trainer`.

### Task 6: Heterogeneous GraphSAGE + GRU

**Files:**
- Create: `wa/models/hetero_gnn_gru.py`
- Modify: `wa/train/trainer.py` (thêm `gnn_block_step`)
- Test: `tests/test_gnn.py`

**Interfaces:**
- Consumes: `BlockDataset`, `masked_mse`, `train_loop`.
- Produces:
  - `HeteroGNNGRU(metadata, in_dims: dict[str, int], hidden: int = 64, layers: int = 2, n_h: int = 3)`:
    - Mỗi node type có một `Linear` projection riêng.
    - Mỗi layer: `HeteroConv({et: SAGEConv(64, 64, aggr="mean")}, aggr="sum")`, rồi ReLU riêng cho từng node type, ở cả 2 layer (§4.4).
    - Constructor assert mọi node type đều là destination.
    - `encode(g: HeteroData) -> Tensor[M, 64]`.
    - `forward_block(graphs: list[HeteroData], block: int, T: int) -> Tensor[block, M, n_h, 2]`:
      1. Encode mỗi snapshot **đúng một lần** (§12.2).
      2. Xếp các cửa sổ trượt độ dài T thành batch `[block·M, T, 64]`.
      3. Đưa qua `nn.GRU(64, 64, batch_first=True)` với $s_0 = 0$, lấy hidden cuối, rồi `Linear(64, n_h·2)`.
  - `gnn_block_step(model, item, device) -> Tensor` (trả về loss)

- [x] **Step 1: Viết test**
  - `test_block_equals_per_window`: kết quả `forward_block` khớp với chạy từng cửa sổ riêng (atol 1e-5).
  - `test_encode_called_once_per_snapshot`: đếm số lần gọi `encode` bằng mock, phải bằng `block + T − 1`.
  - `test_overfit_tiny`: loss < 1e-3 trên 1 block sau 300 bước.
  - `test_each_edge_set_runs`: cả 4 edge_set đều forward được.
- [x] **Step 2:** Chạy test. Kỳ vọng FAIL.
- [x] **Step 3:** Implement.
- [x] **Step 4:** Chạy test và ruff. Kỳ vọng PASS.
- [x] **Step 5:** `engineering:code-review`, rồi commit `feat(wa): hetero GraphSAGE + GRU with block training`.

### Task 7: Metric forecasting và kiểm định

**Files:**
- Create: `wa/eval/forecast_metrics.py`, `wa/eval/stats.py`
- Test: `tests/test_forecast_metrics.py`, `tests/test_stats.py`

**Interfaces:**
- Produces:
  - `pooled_errors(y: np.ndarray, y_hat: np.ndarray, valid: np.ndarray) -> pd.DataFrame`: cột `h, c, mae, rmse, n` (§4.7).
  - `per_machine_mae(y, y_hat, valid) -> np.ndarray[M, H, 2]`
  - `mase(mae_model: np.ndarray, mae_naive: np.ndarray) -> np.ndarray`
  - `overload_scores(y_cpu: np.ndarray, yhat_cpu: np.ndarray, theta: float = 80) -> dict`:
    - Gồm `precision, recall, f1, average_precision, prevalence, n_pos`.
    - AP tính step-wise: $\sum_n (R_n-R_{n-1})P_n$.
  - `wilcoxon_hl(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]`, trả `(p, hl_low, hl_high)`. HL-CI 95% tính từ Walsh averages của $a-b$.
  - `dm_test(d: np.ndarray, h: int) -> float`:
    - p-value hai phía.
    - Phương sai HAC Newey–West, lag h − 1.
    - Hiệu chỉnh Harvey–Leybourne–Newbold, so với $t_{n-1}$.
    - Phương sai bằng 0 thì trả 1.0.
  - `holm(pvals: Sequence[float]) -> list[float]`
  - `circular_block_bootstrap(d: np.ndarray, block: int, n_boot: int, seed: int) -> tuple[float, float]`: CI 95% của mean.
  - `ratio_cbb(num: np.ndarray, den: np.ndarray, block: int, n_boot: int, seed: int) -> tuple[float, float]`

- [ ] **Step 1: Viết test**
  - MAE và RMSE với số đã biết.
  - `assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])`
  - `test_dm_zero_variance`: d toàn 0 → p = 1.0.
  - `test_dm_shift`: d ~ N(1, 1), n = 400 → p < 0.01.
  - `test_cbb_covers_mean`: AR(1) có mean 0,5 → CI chứa 0,5.
  - `test_cbb_wraps`: block vượt cuối chuỗi thì quay về đầu.
  - `test_hl_ci_contains_shift`
  - `test_ap_perfect`: AP = 1.0.
- [ ] **Step 2:** Chạy test. Kỳ vọng FAIL.
- [ ] **Step 3:** Implement bằng `scipy.stats.wilcoxon` và `scipy.stats.t`.
- [ ] **Step 4:** Chạy test và ruff. Kỳ vọng PASS.
- [ ] **Step 5:** `engineering:code-review`, rồi commit `feat(wa): forecast metrics and statistical tests`.

### Task 8: Stage 03 — forecasting

**Files:**
- Create: `wa/train/predict.py`, `scripts/03_forecast.py`
- Test: `tests/test_predict.py`

**Interfaces:**
- Consumes: Task 2–7.
- Produces:
  - `MODEL_REGISTRY: dict[str, ModelSpec]`:
    - Model chính: `naive`, `rnn_paper`, `lstm_paper`, `gru_multi`, `gnn_gru` (edge_set full, Delta).
    - Ablation: `gnn_gru_level`, `gnn_gru_no_inst`, `gnn_gru_no_cont`, `gnn_gru_app`.
    - `rnn_paper_mean200`: train trên chuỗi trung bình của 200 máy, dùng cho so sánh thứ (3) ở §4.7.
    - `ModelSpec` gồm `kind, edge_set, target, seeds_key`.
  - `train_and_predict(name: str, seed: int, cfg: dict) -> Path`: ghi `results/forecast/{name}/seed{s}/predictions.npz`, phủ mọi origin k ∈ [fit_end − 1, 2304 − 2].
  - `residual_vectors(pred_path: Path, y_raw: np.ndarray, mask: np.ndarray, cal: tuple[int, int]) -> np.ndarray[n, 3]`:
    - Residual CPU $y_{k+h}-\hat y_{k+h}$, với origin k thuộc cal và k + 6 < cal_end.
    - Chỉ giữ vector có đủ 3 h hợp lệ.
  - `scripts/03_forecast.py`:
    1. Chạy registry × seed theo budget, mỗi run bọc trong `run_once`.
    2. Ghi vào `results/forecast/summary/`:
       - `per_machine_mae.csv`, `pooled.csv`, `mase.csv`, `overload.csv`
       - `mean200.csv`
       - `tests.csv`: 2 family ở §4.7; mỗi dòng gồm Wilcoxon p, HL-CI, DM p, Holm p và kết luận.
       - `latency.csv`

- [ ] **Step 1: Viết test** (fixture nhỏ, train 2 epoch)
  - `test_predictions_shape_and_scale`: `y_hat` có shape `[K, M, 3, 2]`, giá trị ∈ [0, 100].
  - `test_origin_semantics_naive`: `y_hat[i, m, j] == y_raw[m, origins[i]]`.
  - `test_residual_vectors_only_cal`
  - `test_resume_skips_done`: chạy 2 lần thì mtime của `model.pt` không đổi.
- [ ] **Step 2:** Chạy test. Kỳ vọng FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Chạy test và ruff. Kỳ vọng PASS.
- [ ] **Step 5:** `engineering:code-review`, rồi commit `feat(wa): forecasting stage with registry and summaries`.

### Task 9: Mục tiêu MOMS và forecast provider

**Files:**
- Create: `wa/sched/objectives.py`, `wa/sched/provider.py`
- Test: `tests/test_objectives.py`, `tests/test_provider.py`

**Interfaces:**
- Consumes: `fit_tables.npz`, `predictions.npz`, `residual_vectors`.
- Produces (mỗi hàm numba đi kèm bản `_ref` viết bằng numpy):
  - `joint_overload_risk(a: float64[M, H], eps: float64[n, H], theta: float) -> float64[M]` $=\frac1n\sum_i\mathbb 1[\exists h:a_{m,h}+\varepsilon_{i,h}>\theta]$ (§5.3)
  - `max_h_overload_risk(a, eps, theta) -> float64[M]`: chỉ dùng cho ablation.
  - `gaussian_overload_risk(a, mu: float64[H], sigma: float64[H], theta) -> float64[M]` $=\max_h\Phi((a+\mu_h-\theta)/\sigma_h)$
  - `imbalance(a1: float64[M], base1: float64[M], feasible: bool[M]) -> float64[M]` $=(a_1-\overline{base_1}^{\mathcal F})/100$
  - `frag_delta(a1, base1, theta, g_x: float64[L], g_p: float64[L]) -> float64[M]` $=(\Gamma(\theta-a_1)-\Gamma(\theta-base_1))/100$. Γ tính từ bảng `(g_x = r_eff đã sort, g_p = P(r>x))` theo §5.3.
  - `expected_overlap(times, surv, lens, tau, elapsed, t, b0, b1) -> float`: phải khớp `expected_overlap_ref`.
  - `class ForecastProvider(source: str, cfg: dict, seed: int)` với `source ∈ {naive, rnn_paper, gru_multi, gnn_gru, perfect_b}`:
    - `background(k: int, idx: np.ndarray) -> float64[N, H]`: $\hat B_{m,(k-1)+h}$ (CPU, %), lấy từ origin k − 1. Với `perfect_b` thì lấy `y_raw[m, k-1+h, 0]`.
    - `eps() -> float64[256, H]`: mẫu con cố định (seed 0). Với `perfect_b` là mảng 0.
    - `gauss_params() -> tuple[np.ndarray, np.ndarray]`
  - `NoisyProvider(base: ForecastProvider, kappa: float, ar1: float, rmse_h: np.ndarray, seed: int)`: cộng nhiễu AR(1) theo §6.5.

- [ ] **Step 1: Viết test** (số tính tay)
  - `test_or_joint_vs_max`: `a = [[78, 70, 70]]`, `eps = [[3, 0, 0], [0, 0, 11], [0, 0, 0]]`, θ = 80 → joint = 2/3, max_h = 1/3.
  - `test_or_perfect`: eps = 0 → OR = 1[∃h: a > 80].
  - `test_gaussian_sign`: a > θ → OR > 0,5; μ_h > 0 làm OR tăng.
  - `test_imbalance_signed`: base1 = [50, 60, 70], a1 = [55, 60, 70] → [−0.05, 0, 0.10].
  - `test_frag_delta`: r = [1, 2, 3], θ = 80, base1 = 77,5, a1 = 78,5 → (1,5·2/3 − 2,5·1/3)/100.
  - `test_numba_matches_ref`: 100 bộ input ngẫu nhiên, sai lệch < 1e-12.
  - `test_provider_uses_k_minus_1`
  - `test_perfect_b`
- [ ] **Step 2:** Chạy test. Kỳ vọng FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Chạy test và ruff. Kỳ vọng PASS.
- [ ] **Step 5:** `engineering:code-review`, rồi commit `feat(wa): MOMS objectives and forecast provider`.

### Task 10: State, policy, simulator

**Files:**
- Create: `wa/sched/state.py`, `wa/sched/policies.py`, `wa/sim/stream.py`, `wa/sim/simulator.py`
- Test: `tests/test_policies.py`, `tests/test_simulator.py`

**Interfaces:**
- Consumes: Task 3, 9.
- Produces:
  - `load_stream(cfg: dict, split: str, sample_p: float = 1.0, seed: int = 0) -> pd.DataFrame`:
    - Lấy instance từ `instances_all` có start trong split, tính thêm `warmup_bins` bin trước split.
    - Sắp theo start.
    - Cột: `start, end, censored, task_type, r_cpu, r_mem, cpu_avg, mem_avg`. Instance censored có `end = trace_end_s`.
  - `class ClusterState(idx: np.ndarray, container_mem_req: np.ndarray[N, K], fit_tables)`:
    - `place(j: int, m: int, t: float, contrib: np.ndarray[H])`, `complete(j: int)`, `mem_req(k) -> float64[N]`.
    - `I(k: int) -> float64[N, H]` theo **luật cập nhật cố định**:
      1. **Đầu bin k:** tính lại toàn bộ $I_{m,h}=\sum\rho r\,c_{i,b_h}$ với t = 300k.
      2. **Khi đặt j:** cộng `contrib` (tính tại t), lưu lại theo j.
      3. **Khi j kết thúc:** trừ phần đã lưu.
  - `class Policy(Protocol)`: `choose(j: InstanceView, state: ClusterState, k: int, t: float, ctx: SimContext) -> int | None`, với `None` nghĩa là không có máy khả thi.
  - Các policy:
    - `RandomPolicy`
    - `FirstFit`
    - `BestFit`
    - `LeastLoaded`
    - `MOMS(w: tuple[float, float, float], tau_or: float, or_mode: Literal["joint", "max", "gauss"] = "joint")`
    - `FullOracleMOMS(w, tau_or)`: B thật; cpu_avg/96·ov/300 thật cho cả j lẫn các instance đang chạy.
    - Quy tắc chung: mọi policy lọc `mem_req + r_mem ≤ 100`; BF/LL theo §5.4; MOMS theo pseudo-code §5.3; hoà chọn index nhỏ nhất.
  - `@dataclass SimContext`:
    - `provider`, `eps`, `fit_tables`
    - `B_true_cpu: np.ndarray[N, K]`, `B_true_mem: np.ndarray[N, K]`, `container_mem_req: np.ndarray[N, K]`
    - `theta: float`, `rng: np.random.Generator`
  - `simulate(policy: Policy, stream: pd.DataFrame, ctx: SimContext, k_range: tuple[int, int], record_decisions: bool) -> SimResult`, theo §6.3. Mỗi bin:
    1. Xử lý completion tới ≤ 300k.
    2. Thử lại hàng đợi theo FIFO; reject khi `k_now − k_arrival > 3`.
    3. Xử lý event trong bin theo thời gian; completion đứng trước arrival khi trùng t.
  - `SimResult` gồm:
    - `U_cpu[N, K]`, `U_mem[N, K]` (§6.2)
    - Per-instance: `m, start_eff, end_eff, waited_bins, rejected`
    - `decisions`: OR của máy được chọn, k, m
    - `latency_us[]`

- [ ] **Step 1: Viết test**
  - `test_moms_avoids_predicted_overload`: dùng ví dụ trong spec. B̂ = 78/55/50, r = 10, eps = 0 → MOMS không chọn M1; LeastLoaded với B_obs = 40/55/60 chọn M1.
  - `test_queue_then_reject`: mem_req = 100 ở mọi máy → reject ở lần thử tại k_arrival + 4, `waited_bins == 3`.
  - `test_same_rules_all_policies`: cùng kịch bản, mọi policy cho cùng tập instance bị reject.
  - `test_no_future_leak`: đổi `B_true[:, k:]` không đổi quyết định trong bin k, với mọi policy trừ Perfect-B/FullOracle.
  - `test_overlap_ground_truth`: instance 250–610 s, cpu_avg = 96 → U tăng [50/300, 1, 10/300] ở bin 0, 1, 2.
  - `test_delay_shifts_load`: chờ 1 bin → tải dời đúng 300 s.
  - `test_zero_duration_no_load`
  - `test_I_update_rules`: đặt rồi kết thúc → I trở lại giá trị ban đầu.
- [ ] **Step 2:** Chạy test. Kỳ vọng FAIL.
- [ ] **Step 3:** Implement. Các phép tính nặng ($c_{i,b}$ hàng loạt, OR, Frag) gọi numba; vòng lặp event viết bằng Python trên numpy.
- [ ] **Step 4:** Chạy test và ruff. Kỳ vọng PASS.
- [ ] **Step 5:** `engineering:code-review`, rồi commit `feat(wa): cluster state, policies, trace-driven simulator`.

### Task 11: Metric scheduling

**Files:**
- Create: `wa/sim/metrics.py`
- Test: `tests/test_sim_metrics.py`

**Interfaces:**
- Consumes: `SimResult`, `GammaTable`, `circular_block_bootstrap`, `ratio_cbb`.
- Produces:
  - `compute_metrics(res: SimResult, q_cpu: float, gamma: GammaTable, measure: tuple[int, int]) -> dict`, gồm theo §6.4:
    - `overload_80`, `overload_90`, `overload_mem95`
    - `sla_time`: chỉ tính instance có duration > 0 và đã được đặt.
    - `rejection`, `mean_wait`
    - `util_cpu`, `util_mem` (clip 100)
    - `imbalance` (ddof = 0)
    - `frag_rate`, `frag_amount`
    - `frac_U_over_100`
    - `latency_p50_us`, `latency_p99_us`
  - `per_bin_series(res: SimResult, measure) -> dict[str, np.ndarray]`: metric theo từng bin, thêm tử số/mẫu số theo bin của SLA và Rejection.
  - `or_calibration(res: SimResult, horizon_bins: int = 6) -> pd.DataFrame`: chia OR thành các khoảng rộng 0,1; mỗi khoảng so OR trung bình với tỉ lệ máy được chọn bị overload trong k..k+5.
  - `compare_policies(sa: dict, sb: dict, block: int, n_boot: int, seed: int, sens_blocks: list[int]) -> dict`

- [ ] **Step 1: Viết test**
  - `test_overload_known`: 2 máy × 3 bin, đúng 1 ô > 80 → 1/6.
  - `test_sla_time_fraction`: instance chạy 300 s, trong đó 150 s ở bin overload → 0,5.
  - `test_rejection_separate`: instance bị reject không vào mẫu số của `sla_time`.
  - `test_util_clip`: U = 120 được tính là 100.
  - `test_calibration_bins`
- [ ] **Step 2:** Chạy test. Kỳ vọng FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Chạy test và ruff. Kỳ vọng PASS.
- [ ] **Step 5:** `engineering:code-review`, rồi commit `feat(wa): scheduling metrics and OR calibration`.

### Task 12: Stage 04 (tune) và stage 05 (thí nghiệm scheduling)

**Files:**
- Create: `wa/sim/experiments.py`, `scripts/04_tune_moms.py`, `scripts/05_run_sched.py`
- Test: `tests/test_experiments.py`

**Interfaces:**
- Consumes: Task 8–11.
- Produces:
  - `simplex_grid(step: float) -> list[tuple[float, float, float]]`
  - `@dataclass RunSpec`: `exp, policy, source, w, tau, or_mode, N, theta, kappa, seed, split`.
  - `tune_matrix(budget: str, cfg) -> list[RunSpec]`:
    - Budget B: 15 tổ hợp × 3 τ × seed {0, 1} × source {naive, rnn_paper, gru_multi, gnn_gru, perfect_b}.
    - Chạy trên cal, N = 40.
    - Kèm baseline LL trên cal để có ràng buộc rejection.
  - `select_weights(df: pd.DataFrame, budget: str) -> dict[str, dict]`:
    1. Lọc `rejection ≤ max(rejection_LL_cal, 0.01)`.
    2. Chọn tổ hợp có `overload_80` trung bình qua seed nhỏ nhất.
    3. Hoà thì chọn `util_cpu` cao hơn.
    - Budget A: mọi source dùng kết quả của gnn_gru.
    - Ghi `results/tune/selected.json` và `pareto.csv`.
  - `sched_matrix(budget: str, cfg, selected: dict) -> list[RunSpec]`, theo §12.1:
    - Thí nghiệm chính: 11 policy × seed 0..9 × N = 40, θ = 80.
    - Robustness: {N = 20, N = 80, θ = 70, θ = 90} × 11 policy × seed 0..2.
    - Nhiễu: MOMS + gnn_gru × κ × seed 0..2.
    - Ablation MOMS × seed 0..2: chỉ OR; OR + Imb (tune lại trên cal với w3 = 0); Gaussian; max_h.
    - Scalability: latency trên 1 bin với N ∈ {20, 40, 80, 200}.
  - `run_spec(spec: RunSpec, cfg) -> None`: chạy simulate, ghi `metrics.json`, `series.npz`, `decisions.parquet` (chỉ MOMS) và `DONE`.
    - Sub-cluster cho seed s: `np.random.default_rng(s).choice(pool, N, replace=False)`.
    - Checkpoint forecasting: seed `s % 5` cho model chính, `s % 3` cho ablation.
  - Script 04 và 05:
    - Chạy song song bằng `ProcessPoolExecutor(max_workers=min(cfg.max_workers, os.cpu_count() − 1))`.
    - Mỗi spec bọc trong `run_once`.
    - Cập nhật tiến độ vào `results/progress.log`.

- [ ] **Step 1: Viết test**
  - `len(simplex_grid(0.25)) == 15`, mỗi tổ hợp có tổng bằng 1.
  - `test_select_weights_constraint`: tổ hợp có overload thấp nhất nhưng vi phạm ràng buộc rejection thì không được chọn.
  - `test_matrix_counts_B`: tune 450 spec MOMS, chính 110, robustness 132.
  - `test_resume_skips_done`: tạo sẵn `DONE` → spec không được chạy.
  - `test_subcluster_deterministic`
- [ ] **Step 2:** Chạy test. Kỳ vọng FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Chạy test và ruff. Kỳ vọng PASS.
- [ ] **Step 5:** `engineering:code-review`, rồi commit `feat(wa): MOMS tuning and scheduling experiments`.

### Task 13: Stage 06 — report HTML

**Files:**
- Create: `wa/report/build_html.py`, `wa/report/templates/report.html.j2`, `scripts/06_report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes:
  - `results/forecast/summary/*`
  - `results/tune/*`, `results/sched/*`
  - `ROOT/alibaba_experiment/results/pattern_summary.csv` (chỉ đọc)
- Produces:
  - `build_report(results_dir: Path, baseline_summary: Path, out_dir: Path) -> Path`, ghi:
    - `report.html` tự chứa: CSS/JS inline, biểu đồ matplotlib dạng SVG inline.
    - `tables/*.csv`
    - `summary.md`
  - Report đủ 9 mục theo §7.1.
  - **Ngay trên mỗi bảng có một `<p class="what">` mô tả: đang so sánh cái gì, trên dữ liệu nào.** Dùng đúng 3 phép so sánh forecasting ở §4.7.
  - Bảng sort được bằng JS, ô tốt nhất in đậm, ✓ đánh dấu kết luận có ý nghĩa theo quy tắc ở §4.7 và §6.4.

- [ ] **Step 1: Viết test**
  - `test_report_self_contained`: không có `src="http` và không có `<link href=`.
  - `test_report_sections`: đủ 9 tiêu đề mục.
  - `test_every_table_has_caption`: mỗi `<table>` có `<p class="what">` ngay trước.
  - `test_report_from_fixture_results`
- [ ] **Step 2:** Chạy test. Kỳ vọng FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Chạy test và ruff. Kỳ vọng PASS.
- [ ] **Step 5:** `engineering:code-review`, rồi commit `feat(wa): self-contained HTML report`.

### Task 14: run_all, benchmark, smoke run, README

**Files:**
- Create: `scripts/00_env_benchmark.py`, `scripts/run_all.py`, `README.md`
- Modify: `configs/default.yaml` (thêm `budget.smoke`)
- Test: `tests/test_smoke.py`

**Interfaces:**
- Produces:
  - `scripts/run_all.py --budget {A, B, smoke} [--from STAGE] [--only STAGE]`: chạy tuần tự stage 00 → 06, ghi tiến độ và ETA vào `results/progress.log`.
  - Stage 00:
    - In `env_report()`.
    - WARNING khi RAM trống < 8 GB, hoặc `cuda_available` là False. Kèm hướng dẫn: cập nhật driver NVIDIA ≥ 522, kiểm tra bằng `nvidia-smi`.
    - Benchmark 1 epoch GNN+GRU và 1 run simulator với N = 40 trên 10 bin, rồi ngoại suy tổng thời gian cho budget đang chọn.
    - Ước lượng > 15 giờ thì in khuyến nghị dùng `--budget A`.
    - Ghi `results/benchmark.json`.
  - `budget.smoke`:
    - 10 machine, N = 5.
    - 1 ngày dữ liệu (bin 0..287), split theo cùng tỉ lệ 70/5/5/20.
    - 1 seed, 2 epoch.
    - Grid 3 tổ hợp, 1 τ.
  - README (tiếng Việt):
    - Cài đặt: venv; torch CUDA bằng `pip install torch --index-url https://download.pytorch.org/whl/cu124`; kiểm tra bằng `nvidia-smi`.
    - Lệnh chạy, thời gian dự kiến, cách dừng và chạy tiếp.
    - Cấu trúc thư mục và ý nghĩa các file kết quả.

- [ ] **Step 1: Viết test.** `test_smoke_end_to_end`: tạo dữ liệu tổng hợp trong `tmp_path/data`, chạy `run_all --budget smoke` bằng subprocess. Assert:
  - Có `results/report/report.html`.
  - Mọi stage có `DONE`.
- [ ] **Step 2:** Chạy test. Kỳ vọng FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Chạy `pytest -q` và `ruff check . && ruff format --check .`. Kỳ vọng mọi test PASS, lint sạch.
- [ ] **Step 5:** Chạy smoke trên **dữ liệu thật**: `python scripts/run_all.py --budget smoke`. Kỳ vọng có `report.html` và log không có ERROR. Ghi thời gian chạy vào README.
- [ ] **Step 6:** Chạy `python scripts/00_env_benchmark.py --budget B`, ghi ước lượng thời gian vào README.
- [ ] **Step 7:** `engineering:code-review`, rồi commit `feat(wa): run_all, benchmark, smoke run, README`.

### Task 15: Review toàn nhánh và bàn giao

- [ ] **Step 1:** Chạy `engineering:code-review` trên `git diff main...feat/workload-aware`, tập trung vào:
  - Leakage: ràng buộc thời gian, các cột bị cấm.
  - Công thức có khớp spec §4.3–§6.4 không.
  - Đơn vị: /96, %, giây.
  - Khả năng resume.
  - Docstring và comment theo coding standard.
- [ ] **Step 2:** Sửa mọi finding mức Critical/High. Chạy lại `pytest -q`, `ruff check .` và smoke run.
- [ ] **Step 3:** Commit `chore(wa): address final review`. **Không push.**
- [ ] **Step 4:** Báo cho người dùng:
  - Lệnh chạy đầy đủ: `python scripts/run_all.py --budget B`.
  - Thời gian ước lượng (lấy từ benchmark).
  - Nếu `nvidia-smi` báo CUDA < 11.8 thì cần cập nhật driver NVIDIA trước khi chạy.
  - Phiên code không tự chạy thí nghiệm đầy đủ (spec §12.3).
