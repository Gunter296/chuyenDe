# Chia lượt, checkpoint epoch và trang HTML từng stage: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> **Review bắt buộc (quy ước của repo):** cuối mỗi task, gọi skill `engineering:code-review` trên diff của task đó, sửa finding Critical/High rồi mới commit.

**Goal:** Dừng sạch và chạy tiếp pipeline theo từng lượt, ngắt giữa một run train chỉ mất tối đa một epoch, và mỗi stage 00-06 có một trang HTML tự cập nhật kèm biểu đồ.

**Architecture:** `wa/stop.py` định nghĩa điều kiện dừng dùng chung. `train_loop` lưu và nạp trạng thái mỗi epoch. `run_once` giữ lại run dở khi có state. `run_all` chạy stage bằng `Popen`, dựng lại trang HTML (`wa/report/stage_pages.py`, `stage_sections.py`) mỗi 15 giây, và coi mã thoát 75 là "dừng chủ động".

**Tech Stack:** Python 3.11, torch 2.6, pandas, pytest, ruff. SVG tự sinh, không thêm thư viện.

**Spec:** `docs/specs/2026-12-03-resumable-runs-and-stage-pages-design.md` (đọc cùng spec chính `2026-11-28-...-design.md` §4.7, §12.3).

## Global Constraints

- Mọi docstring, log, thông báo bằng tiếng Việt; hằng số lấy từ `configs/default.yaml` qua `wa.config`.
- Mã thoát dừng chủ động = `75`; thời gian làm mới trang = `15` giây; trang ở `results/<budget>/pages/NN.html` và `pages/index.html`.
- Chỉ đọc `results/` và `cache/`; không đổi nội dung hay hash của run đã `DONE`; không động tới `results/B/`.
- Trang HTML tự chứa (CSS, SVG inline, không JS, không CDN); `<meta http-equiv="refresh" content="15">` chỉ khi trạng thái là `running`.
- Lỗi sinh trang phải bị bắt và ghi log, không bao giờ làm hỏng stage.
- **Stage 05 của B đang chạy: Task 9 (sửa `wa/sim/experiments.py`) chỉ làm khi stage 05 không còn chạy.** Task 1-8 và 10 không đụng `wa/sim/`, `wa/sched/`.
- Chạy test: `.venv/Scripts/python.exe -m pytest <path> -q` từ `workload_aware/`; lint: `.venv/Scripts/python.exe -m ruff check wa scripts tests`.

## Review Focus

1. **State hỏng hoặc cụt** (ngắt đúng lúc ghi): resume bỏ state và train lại từ đầu, không crash, không dùng nửa vời. Task 2.
2. **State của cấu hình khác** (seed, lr, `max_epochs` đổi): không được nạp. Task 2.
3. **File `STOP` còn sót từ lần trước**: lần chạy kế tiếp không được dừng ngay vĩnh viễn. Task 4.
4. **`--max-runs 0` hoặc `--time-limit` đã hết trước khi bắt đầu**: thoát 75, không chạy gì, không lỗi. Task 4.
5. **Trang cho stage chưa chạy, thư mục rỗng hoặc CSV thiếu cột**: hiện "chưa có dữ liệu", không ném lỗi; ghi trang nguyên tử để trình duyệt không đọc file nửa chừng. Task 5-7.

---

## File Structure

| File | Việc |
|---|---|
| `wa/stop.py` (mới) | `StopCondition`, `StopRequested`, `EXIT_STOPPED` |
| `wa/train/trainer.py` | `train_loop` thêm state/stop/on_epoch |
| `wa/runner.py` | `run_once(..., keep_partial=)` |
| `wa/train/predict.py` | checkpoint cho block model và RNN từng channel, `train_and_predict(..., stop=)` |
| `scripts/03_forecast.py`, `scripts/run_all.py` | cờ `--time-limit/--max-runs/--stop-file`, mã 75, vòng `Popen` |
| `wa/report/stage_pages.py` (mới) | SVG, khung trang, tiến độ, ghi nguyên tử, index |
| `wa/report/stage_sections.py` (mới) | nội dung riêng từng stage, `seed_evidence`, `model_ranks` |
| `wa/sim/experiments.py`, `scripts/04_tune_moms.py`, `scripts/05_run_sched.py` | dừng ở ranh giới spec (Task 9) |
| `tests/test_stop.py`, `test_runner_resume.py`, `test_run_all.py`, `test_stage_pages.py` (mới); `test_trainer.py`, `test_predict.py`, `test_smoke.py` (sửa) | |

---

### Task 1: Điều kiện dừng dùng chung

**Files:**
- Create: `wa/stop.py`, `tests/test_stop.py`

**Interfaces:**
- Produces:
  - `EXIT_STOPPED: int = 75`
  - `class StopRequested(Exception)`
  - `@dataclass class StopCondition(stop_file: Path | None = None, deadline: float | None = None, max_runs: int | None = None, runs_done: int = 0)` với `should_stop() -> bool` (True nếu `stop_file` tồn tại, hoặc `time.time() >= deadline`, hoặc `max_runs is not None and runs_done >= max_runs`), `note_run() -> None`, `reason() -> str`.
  - `StopCondition.from_args(stop_file: Path | None, time_limit_s: float | None, max_runs: int | None) -> StopCondition` (`deadline = time.time() + time_limit_s`).
  - `install_sigint(stop: StopCondition) -> None`: SIGINT đầu tiên đặt `stop.interrupted = True` (đưa vào `should_stop`), SIGINT thứ hai ném `KeyboardInterrupt`.

- [ ] **Step 1: Test** trong `tests/test_stop.py`: `test_stop_file_triggers`, `test_deadline_triggers`, `test_max_runs_zero_stops_immediately` (`StopCondition(max_runs=0).should_stop()` là True), `test_note_run_counts_to_max`, `test_no_limits_never_stops`, `test_sigint_sets_interrupted_once` (gọi handler trực tiếp, lần hai ném `KeyboardInterrupt`).
- [ ] **Step 2:** Chạy `pytest tests/test_stop.py -q`; mong đợi FAIL (module chưa có).
- [ ] **Step 3:** Cài `wa/stop.py` theo interface trên.
- [ ] **Step 4:** Chạy lại; mong đợi PASS. Chạy `ruff check wa/stop.py tests/test_stop.py`.
- [ ] **Step 5:** `git add wa/stop.py tests/test_stop.py && git commit -m "feat(wa): điều kiện dừng sạch dùng chung"`.

---

### Task 2: `train_loop` lưu và nạp trạng thái mỗi epoch

**Files:**
- Modify: `wa/train/trainer.py` (`train_loop`, dòng 93-176)
- Test: `tests/test_trainer.py` (dùng `_setup`, `_Net`, `_run`-style helper có sẵn)

**Interfaces:**
- Consumes: `StopRequested` (Task 1; kiểu `stop` chỉ cần có `should_stop() -> bool`).
- Produces: `train_loop(model, train_iter_fn, val_mae_fn, cfg, seed, ckpt_path, device, *, state_path: Path | None = None, stop: Any | None = None, on_epoch: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]`.
  - Cuối mỗi epoch (sau cập nhật best/`bad`): nếu chưa early stop thì ghi `state_path` nguyên tử (`.tmp` rồi `os.replace`) với khoá `model, opt, hist, bad, next_epoch, seed, lr, max_epochs, rng` (rng gồm random, numpy, torch CPU, torch CUDA nếu có); gọi `on_epoch(hist)`; nếu `stop.should_stop()` thì ném `StopRequested`.
  - Đầu hàm: nếu `state_path` tồn tại và `seed, lr, max_epochs` khớp thì nạp (dùng `torch.load(..., weights_only=False)`) và đặt lại RNG; nếu hỏng hoặc khác cấu hình thì ghi WARNING, xoá state và bắt đầu từ epoch 0.
  - Kết thúc bình thường (hết epoch hoặc early stop): xoá `state_path`.

- [ ] **Step 1: Test** `test_resume_matches_uninterrupted` (một `_Stop` giả trả `should_stop` True ở lần gọi thứ 3; chạy, bắt `StopRequested`, chạy lại với cùng `state_path`; so `hist["train_loss"]`, `hist["val_mae"]` và `state_dict` với run liền mạch, bằng `torch.allclose`); `test_stop_leaves_state_file_and_no_final_load`; `test_corrupt_state_restarts_from_scratch` (ghi file rác vào `state_path`, kết quả bằng run liền mạch, có WARNING); `test_state_from_other_seed_not_loaded`; `test_state_removed_after_normal_finish`; `test_on_epoch_called_each_epoch`.
- [ ] **Step 2:** Chạy `pytest tests/test_trainer.py -q`; mong đợi các test mới FAIL.
- [ ] **Step 3:** Cài như Interfaces. Hành vi cũ (không truyền `state_path`) giữ nguyên; các test cũ trong file phải vẫn PASS.
- [ ] **Step 4:** Chạy lại cả file; mong đợi PASS toàn bộ.
- [ ] **Step 5:** Commit `feat(wa): train_loop lưu và nạp trạng thái mỗi epoch`.

---

### Task 3: Run dở được giữ lại; checkpoint cho mọi model của stage 03

**Files:**
- Modify: `wa/runner.py` (`run_once`), `wa/train/predict.py` (`_train_blocks` dòng ~504, `_train_rnn` dòng 320-372, `_fit_and_save`, `train_and_predict`)
- Test: `tests/test_runner_resume.py` (mới), `tests/test_predict.py`

**Interfaces:**
- Consumes: `train_loop(..., state_path=, stop=, on_epoch=)` (Task 2), `StopRequested`.
- Produces:
  - `run_once(run_dir, fn, *, keep_partial: Callable[[Path], bool] | None = None) -> bool`: có `DONE` thì bỏ qua; run dở bị xoá trừ khi `keep_partial(run_dir)` là True; `StopRequested` từ `fn` được truyền ra ngoài, giữ nguyên thư mục, không ghi `DONE`.
  - `train_and_predict(name: str, seed: int, cfg: dict, stop: Any | None = None) -> Path`: gọi `run_once(..., keep_partial=has_resume_state)`; sau mỗi run mới gọi `stop.note_run()`.
  - `has_resume_state(run_dir: Path) -> bool`: True nếu có `state.pt`, `state_c*.pt` hoặc `net_c*.pt`.
  - Tên file: block model dùng `state.pt` (ckpt `model.pt`); RNN channel c dùng `state_c{c}.pt`, ckpt `ckpt_c{c}.pt`, channel đã xong lưu `net_c{c}.pt` + `hist_c{c}.json` và bị bỏ qua khi resume.
  - Mỗi epoch ghi `history_partial.json` = `{"c": <channel hoặc null>, "train_loss": [...], "val_mae": [...]}` vào `run_dir`.

- [ ] **Step 1: Test** `tests/test_runner_resume.py`: `test_done_run_skipped`, `test_partial_without_state_deleted`, `test_partial_with_state_kept` (`keep_partial=lambda d: (d/"state.pt").exists()`), `test_stop_requested_propagates_without_done`. Trong `tests/test_predict.py` (dùng helper tạo dữ liệu tổng hợp sẵn có của file đó): `test_gru_multi_resume_equals_uninterrupted` (CPU; dừng sau epoch 2 bằng `_Stop` giả, chạy lại, so `predictions.npz` với run liền mạch bằng `np.allclose`), `test_rnn_resume_skips_finished_channel` (dừng trong channel 1; sau resume `net_c0.pt` không bị train lại, kiểm bằng `mtime`), `test_partial_history_written`.
- [ ] **Step 2:** Chạy hai file; mong đợi FAIL.
- [ ] **Step 3:** Cài như Interfaces; `_train_blocks` và `_train_rnn` nhận `stop` và truyền `state_path`/`on_epoch` cho `train_loop`.
- [ ] **Step 4:** Chạy `pytest tests/test_runner_resume.py tests/test_predict.py -q`; mong đợi PASS.
- [ ] **Step 5:** Commit `feat(wa): checkpoint epoch cho stage 03, run dở được giữ lại`.

---

### Task 4: Cờ chia lượt ở stage 03 và `run_all`

**Files:**
- Modify: `scripts/03_forecast.py`, `scripts/run_all.py`
- Test: `tests/test_run_all.py` (mới)

**Interfaces:**
- Consumes: `StopCondition`, `StopRequested`, `EXIT_STOPPED`, `install_sigint` (Task 1); `train_and_predict(..., stop=)` (Task 3).
- Produces:
  - Stage 03 nhận `--time-limit SECONDS`, `--max-runs N`, `--stop-file PATH` (mặc định `results/<budget>/STOP`). Trước mỗi job còn lại, nếu `stop.should_stop()` thì dừng: không gọi `build_summary`, thoát `EXIT_STOPPED`. Hết job tự nhiên thì chạy summary dù `max_runs` vừa đủ. `StopRequested` từ train cũng thoát 75.
  - `run_all.py` nhận `--time-limit SECONDS` (đổi thành thời gian còn lại khi gọi từng stage) và `--max-runs N` (áp cho mỗi lần gọi stage, ghi rõ trong `--help`), truyền cho stage `03` (và `04`, `05` sau Task 9) qua `stage_cmd(stage, budget, extra: list[str])`.
  - `run_stage(...) -> str` trả `"done"` hoặc `"stopped"`; mã thoát 75 → `"stopped"`: không ghi `DONE`, không xoá `DONE` của stage sau, `_note` ghi số run xong/còn lại và câu "dừng chủ động, chạy lại đúng lệnh cũ để tiếp tục". `main` thoát mã 0 khi gặp `"stopped"`. Mã khác 0 và khác 75 vẫn là `RuntimeError`.
  - Khi khởi động `main` xoá `STOP` còn sót và ghi một dòng `_note`.

- [ ] **Step 1: Test** `tests/test_run_all.py` (nạp `run_all` bằng `_load_run_all` như `test_smoke.py`; giả `ra.subprocess.run` trả `returncode`): `test_exit_75_means_stopped_not_failed` (không `DONE`, không `RuntimeError`), `test_exit_1_still_raises`, `test_stopped_stage_does_not_invalidate_later` , `test_main_stops_after_stopped_stage` (các stage sau không được gọi), `test_stale_stop_file_removed_at_start`, `test_time_limit_already_expired_runs_nothing` (thoát 0, không gọi stage nào). Trong `tests/test_predict.py` hoặc test script 03: `test_script03_max_runs_zero_exits_75_without_summary`.
- [ ] **Step 2:** Chạy; mong đợi FAIL.
- [ ] **Step 3:** Cài như Interfaces.
- [ ] **Step 4:** Chạy `pytest tests/test_run_all.py tests/test_smoke.py -q`; mong đợi PASS (smoke cũ không đổi hành vi).
- [ ] **Step 5:** Commit `feat(wa): chia lượt chạy stage 03 và run_all (mã 75)`.

---

### Task 5: Khung trang HTML, biểu đồ SVG, tiến độ

**Files:**
- Create: `wa/report/stage_pages.py`, `tests/test_stage_pages.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class StageStatus(state: str, elapsed_s: float | None = None, eta_s: float | None = None, updated: str = "")`, `state` thuộc `pending|running|done|stopped|failed`.
  - `write_atomic(path: Path, text: str) -> None` (ghi `.tmp` rồi `os.replace`, thử lại 3 lần nếu `PermissionError`).
  - `svg_bars(series: list[tuple[str, float, float | None]], *, title: str) -> str`, `svg_lines(lines: dict[str, list[float]], *, title: str, x_label: str = "epoch") -> str`, `svg_scatter(points: list[tuple[float, float, str, bool]], *, title: str, x_label: str, y_label: str) -> str` (điểm = x, y, tooltip, nổi bật); mỗi phần tử có `<title>` làm tooltip; danh sách rỗng trả đoạn "chưa có dữ liệu".
  - `stage_progress(stage: str, cfg: dict) -> tuple[int, int]` (số run xong, tổng run; stage không nhiều run trả `(1, 1)` nếu có `DONE` còn lại `(0, 1)`); tổng của 03 từ `MODEL_REGISTRY` x `seeds_for`, 04 từ `tune_matrix`, 05 từ `sched_matrix` (cần `tune/selected.json`; thiếu thì tổng 0).
  - `list_outputs(stage: str, cfg: dict) -> list[tuple[str, int]]` (đường dẫn tương đối, byte).
  - `render_page(stage: str, status: StageStatus, sections: list[str], cfg: dict) -> str`: thanh tiến độ, ETA, danh sách output, liên kết trước/sau/index, và thẻ refresh chỉ khi `running`.
  - `write_stage_page(stage: str, cfg: dict, status: StageStatus) -> Path`: gom `sections_for` (Task 6-7), ghi `pages/NN.html`, **không bao giờ ném lỗi** (bắt, ghi log, vẫn ghi trang có thông báo lỗi).
  - `write_index(cfg: dict, statuses: dict[str, StageStatus]) -> Path`.

- [ ] **Step 1: Test** `tests/test_stage_pages.py`: `test_refresh_tag_only_when_running`, `test_empty_series_shows_no_data`, `test_bar_tooltips_contain_values`, `test_write_atomic_replaces_existing`, `test_page_for_pending_stage_has_no_error` (thư mục kết quả rỗng), `test_write_stage_page_swallows_errors` (monkeypatch `sections_for` ném lỗi, trang vẫn được ghi), `test_index_links_all_seven_pages`, `test_stage_progress_counts_done_markers` (tạo vài `DONE` giả).
- [ ] **Step 2:** Chạy; mong đợi FAIL.
- [ ] **Step 3:** Cài như Interfaces; `sections_for` tạm trả `[]` bằng import trễ.
- [ ] **Step 4:** Chạy lại; mong đợi PASS.
- [ ] **Step 5:** Commit `feat(wa): khung trang HTML và biểu đồ SVG cho từng stage`.

---

### Task 6: Nội dung trang stage 03 (đường học, MAE, bảng seed, đối chiếu bài gốc)

**Files:**
- Create: `wa/report/stage_sections.py`; Test: `tests/test_stage_pages.py`

**Interfaces:**
- Consumes: `svg_bars`, `svg_lines`, `StageStatus` (Task 5); `results/<budget>/forecast/summary/pooled.csv` (cột `model, seed, h, c, mae, rmse, n, horizon_bins`), `<run>/history.json`, `history_partial.json`, `../results/pattern_summary.csv` (cột `var, model, MAE, MAE_std, RMSE, RMSE_std, paper_MAE, paper_RMSE`).
- Produces:
  - `seed_evidence(pooled: pd.DataFrame, ref: str = "rnn_paper") -> pd.DataFrame`: cột `model, horizon_bins, c, mean, std, n_seeds, wins_vs_ref, n_pairs, gap, ratio, one_seed_unreliable`; `gap` = trung bình (MAE model − MAE ref) trên seed chung, `wins_vs_ref` = số seed chung model thấp hơn ref, `ratio = |gap| / std(ref)`, `one_seed_unreliable = ratio < 2`; dòng `seed == "mean"` bị loại.
  - `model_ranks(pooled: pd.DataFrame) -> pd.DataFrame`: hạng model theo MAE trung bình mỗi `(horizon_bins, c)`.
  - `sections_for(stage: str, cfg: dict, status: StageStatus) -> list[str]` (stage 03 ở task này): đường val MAE theo epoch của các run xong và của run đang chạy (từ `history_partial.json`), cột MAE `mean ± std` kèm chấm từng seed, bảng `seed_evidence` kèm chú thích rằng Wilcoxon/DM đo biến thiên giữa máy và theo thời gian, không phải giữa seed; bảng đối chiếu bài gốc (`paper_MAE`, `paper_RMSE`, thang Min-Max) và ghi chú chỉ so được thứ hạng.

- [ ] **Step 1: Test:** `test_seed_evidence_matches_hand_computed` (bảng nhỏ: ref seed 0,1,2 MAE 4,0/4,2/4,4 và model 3,9/4,3/4,1; kỳ vọng `wins_vs_ref = 2`, `gap = -0,1`, `ratio = 0,5`, cờ True); `test_seed_evidence_ignores_mean_rows`; `test_seed_evidence_single_seed_ref_gives_nan_ratio`; `test_stage03_sections_on_real_b_summary` (bỏ qua nếu thiếu `results/B/forecast/summary/pooled.csv`; chỉ đọc); `test_stage03_sections_without_data` trả nội dung "chưa có dữ liệu".
- [ ] **Step 2:** Chạy; mong đợi FAIL.
- [ ] **Step 3:** Cài như Interfaces.
- [ ] **Step 4:** Chạy lại; mong đợi PASS. Mở thử trang stage 03 từ `results/B` bằng script tạm ngoài repo để kiểm bằng mắt (chỉ đọc).
- [ ] **Step 5:** Commit `feat(wa): trang stage 03 với bảng seed và đối chiếu bài gốc`.

---

### Task 7: Nội dung trang các stage còn lại

**Files:**
- Modify: `wa/report/stage_sections.py`; Test: `tests/test_stage_pages.py`

**Interfaces:**
- Consumes: `benchmark.json` (`estimate.stage_s`, `env`), `cache/<budget>/` (`machines.json`, `fit_tables.npz`, `snapshots/*`), `results/<budget>/tune/pareto.csv` (cột `source, w1, w2, w3, tau, overload_80, rejection, util_cpu, pareto`), `tune/selected.json`, `sched/*/*/*/seed*/metrics.json`, `tune/ll/**/metrics.json`, `tune/perfect_b/**/metrics.json`, `report/report.html`, `report/summary.md`.
- Produces: `sections_for` hoàn chỉnh cho 00-02 và 04-06:
  - 00: cột thời gian ước lượng mỗi stage, môi trường, cảnh báo RAM/GPU.
  - 01: số máy, số bin, khoảng split fit/val/cal/test. 02: số snapshot và dung lượng theo `edge_set`.
  - 04: `svg_scatter` Pareto (x = `util_cpu`, y = `overload_80`, nổi bật dòng `pareto`), bảng `w`, `tau` được chọn, so với Least-Loaded và Perfect-B.
  - 05: các metric theo policy `mean ± std`, kèm dòng chênh lệch so với Least-Loaded (nêu rõ kiểm định bootstrap nằm ở report stage 06).
  - 06: liên kết tới `report.html`, nội dung `summary.md`.

- [ ] **Step 1: Test** (mỗi stage một test, dựng thư mục kết quả giả nhỏ trong `tmp_path`): `test_stage04_page_has_scatter_and_selected`, `test_stage05_page_compares_to_least_loaded`, `test_stage00_to_02_render_from_minimal_files`, `test_stage06_links_report`, `test_every_stage_renders_when_inputs_missing` (parametrize 00..06).
- [ ] **Step 2:** Chạy; mong đợi FAIL.
- [ ] **Step 3:** Cài như Interfaces; mỗi hàm riêng cho từng stage, thiếu file thì trả "chưa có dữ liệu".
- [ ] **Step 4:** Chạy lại; mong đợi PASS.
- [ ] **Step 5:** Commit `feat(wa): trang HTML cho stage 00-02 và 04-06`.

---

### Task 8: `run_all` dựng lại trang khi stage đang chạy

**Files:**
- Modify: `scripts/run_all.py` (`run_stage`), `tests/test_smoke.py` (test monkeypatch `subprocess.run` ở dòng 196 phải đổi sang `subprocess.Popen` giả có `poll()`, `wait()`, `returncode`), `tests/test_run_all.py`

**Interfaces:**
- Consumes: `write_stage_page`, `write_index`, `StageStatus` (Task 5).
- Produces: `run_stage` dùng `subprocess.Popen`; trong lúc `poll()` còn `None`, mỗi `PAGE_REFRESH_S = 15` giây gọi `write_stage_page(stage, cfg, StageStatus("running", elapsed_s=..., eta_s=...))` và `write_index`. Khi kết thúc ghi trạng thái `done`, `stopped` hoặc `failed`. Stage bỏ qua (đã `DONE`) ghi trang `done` một lần. SIGINT ở tiến trình cha: `run_all` chỉ ghi nhận và tiếp tục chờ stage con tự dừng sạch (stage con đã `install_sigint`).

- [ ] **Step 1: Test:** `test_pages_written_while_running` (giả `Popen` sống qua 3 lần `poll`, `PAGE_REFRESH_S` đặt 0 bằng monkeypatch; kiểm `pages/04.html` có thẻ refresh), `test_final_page_has_no_refresh`, `test_page_failure_does_not_fail_stage`, và cập nhật test cũ ở `test_smoke.py` cho `Popen`.
- [ ] **Step 2:** Chạy; mong đợi FAIL.
- [ ] **Step 3:** Cài như Interfaces; gọi `install_sigint` trong `main` của từng stage script 03 (04-05 ở Task 9).
- [ ] **Step 4:** Chạy `pytest tests/test_run_all.py tests/test_smoke.py -q`; mong đợi PASS.
- [ ] **Step 5:** Commit `feat(wa): run_all cập nhật trang HTML khi stage đang chạy`.

---

### Task 9: Dừng sạch ở stage 04-05 (làm khi stage 05 của B đã dừng)

**Files:**
- Modify: `wa/sim/experiments.py` (`run_specs`, dòng 634-675), `scripts/04_tune_moms.py`, `scripts/05_run_sched.py`; Test: `tests/test_experiments.py`

**Interfaces:**
- Consumes: `StopCondition`, `EXIT_STOPPED`, `install_sigint`.
- Produces: `run_specs(specs, cfg, tag, stop: Any | None = None) -> int` giữ nguyên kiểu trả về; thêm thuộc tính cờ chưa-hết qua hàm `run_specs_ex(...) -> tuple[int, bool]` (số spec mới, còn spec chưa chạy) để script biết có dừng sớm. Khi `stop.should_stop()` thì không nộp spec mới, chờ spec đang chạy xong. Worker của `ProcessPoolExecutor` bỏ qua SIGINT (initializer). Script 04 dừng sớm thì không gọi `collect_tune`/`select_weights`; script 05 dừng sớm thì không ghi tổng kết. Cả hai nhận `--time-limit/--max-runs/--stop-file` như stage 03 và thoát 75.

- [ ] **Step 1: Test:** `test_run_specs_stops_submitting_after_stop` (spec giả nhẹ, `max_runs=2`, kiểm chỉ 2 spec có `DONE`), `test_run_specs_without_stop_unchanged`, `test_tune_script_exit_75_skips_select_weights`.
- [ ] **Step 2:** Xác nhận `results/B/progress.log` không còn ghi `[sched]` mới; chạy test, mong đợi FAIL.
- [ ] **Step 3:** Cài như Interfaces; `run_all` đã truyền cờ cho 04, 05 từ Task 4.
- [ ] **Step 4:** Chạy `pytest tests/test_experiments.py tests/test_run_all.py -q`; mong đợi PASS.
- [ ] **Step 5:** Commit `feat(wa): dừng sạch ở ranh giới spec cho stage 04-05`.

---

### Task 10: Smoke end-to-end và tài liệu

**Files:**
- Modify: `tests/test_smoke.py`, `README.md`

- [ ] **Step 1: Test** trong `test_smoke.py`: `test_smoke_stop_and_resume` (dữ liệu tổng hợp như `test_smoke_end_to_end`; chạy `run_all --budget smoke --max-runs 1`, kỳ vọng mã 0 và stage 03 chưa `DONE`; chạy lại không cờ, kỳ vọng mọi stage `DONE`); mở rộng `test_smoke_end_to_end` kiểm `pages/00.html` đến `pages/06.html` và `pages/index.html` tồn tại, trang cuối không còn thẻ refresh.
- [ ] **Step 2:** Chạy; nếu FAIL thì sửa nguyên nhân gốc rồi lặp lại.
- [ ] **Step 3:** Cập nhật `README.md` (mục "Dừng và chạy tiếp"): cờ `--time-limit`, `--max-runs`, file `STOP`, Ctrl+C, mã 75, vị trí và cách mở `pages/index.html`.
- [ ] **Step 4:** Chạy toàn bộ `pytest -q` và `ruff check wa scripts tests`; mong đợi PASS và sạch lỗi. Chạy `run_all --budget smoke` thật và mở `results/smoke/pages/index.html` bằng trình duyệt để xem bằng mắt.
- [ ] **Step 5:** Commit `test(wa): smoke dừng-chạy-tiếp và trang HTML; cập nhật README`.

---

## Self-review

- **Phủ spec:** §5.1 → Task 1, 4, 9; §5.2 → Task 2, 3; §5.3 → Task 5, 7, 8; §5.4, §5.5 → Task 6; §6 kiểm thử → các task và Task 10; ràng buộc "chờ stage 05" → Task 9.
- **Nhất quán tên:** `StopCondition.should_stop/note_run`, `StopRequested`, `EXIT_STOPPED`, `train_loop(state_path, stop, on_epoch)`, `run_once(keep_partial)`, `train_and_predict(stop)`, `StageStatus`, `write_stage_page`, `sections_for` dùng đồng nhất.
- **Điểm tác giả đặt (ngoài spec, người dùng nên biết):** `--max-runs` áp cho mỗi lần gọi stage (không cộng dồn qua stage); `run_all` xoá `STOP` còn sót khi khởi động; state bị bỏ nếu `seed`, `lr` hoặc `max_epochs` khác.
