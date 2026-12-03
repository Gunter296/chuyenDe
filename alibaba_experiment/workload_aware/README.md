# workload_aware: dự báo tải theo workload và scheduling MOMS

Pipeline dự báo CPU/MEM của machine (GNN+GRU và các baseline) và mô phỏng scheduling
(Random, FF, BF, LL, MOMS x 5 nguồn dự báo, Full Oracle) trên trace Alibaba 2018. Thiết kế đầy đủ
trong `docs/specs/2026-11-28-workload-aware-forecast-scheduling-design.md`; các quyết định lệch
plan/spec ghi ở `docs/plan-spec-conflicts.md`.

## 1. Cài đặt

Yêu cầu Python 3.11, GPU NVIDIA (khuyến nghị) và khoảng 8 GB RAM trống.

```powershell
cd alibaba_experiment/workload_aware
python -m venv .venv
.venv\Scripts\activate
# torch bản CUDA 12.4 (cài trước requirements để pip không kéo bản CPU)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
nvidia-smi          # phải thấy GPU; driver NVIDIA >= 522
python -c "import torch; print(torch.cuda.is_available())"   # True
```

Không có GPU hoặc driver cũ (CUDA 11.6) thì pipeline vẫn chạy trên CPU nhưng chậm hơn nhiều;
stage 00 sẽ in cảnh báo kèm hướng dẫn cập nhật driver.

Dữ liệu (6 file CSV, 8,1 GB) mặc định đọc từ `../../data` (tức `ROOT/data`); đổi bằng biến môi
trường `WA_DATA_DIR`. Hai biến tuỳ chọn khác: `WA_CACHE_DIR` (mặc định `cache/`) và
`WA_RESULTS_DIR` (mặc định `results/`; mỗi budget ghi vào thư mục con `<gốc>/<budget>/`). Dữ liệu
chỉ được đọc, không bao giờ bị ghi.

## 2. Chạy

```powershell
python scripts/run_all.py --budget smoke   # kiểm tra pipeline trên dữ liệu thật, full trace, khoảng 2,6 giờ
python scripts/00_env_benchmark.py --budget B   # ước lượng thời gian (cần cache của budget B)
python scripts/run_all.py --budget B       # thí nghiệm đầy đủ (mặc định)
python scripts/run_all.py --budget A       # rút gọn: chỉ tune MOMS cho GNN+GRU
python scripts/run_all.py --budget B --from 03   # chạy từ stage 03 đến hết
python scripts/run_all.py --budget B --only 06   # chỉ sinh lại report
```

| Budget | Nội dung | Thư mục |
|---|---|---|
| `B` (mặc định) | 200 máy, 8 ngày, forecasting 5 seed, tune MOMS đủ 5 nguồn x 15 tổ hợp x 3 tau x 2 seed | `results/B/`, `cache/` |
| `A` | như B nhưng tune MOMS chỉ cho GNN+GRU, các nguồn khác dùng chung trọng số | `results/A/`, `cache/` (cache dùng chung với B) |
| `smoke` | 10 máy, N = 5, full trace 8 ngày (2304 bin, split 70/5/5/20 như B), 1 seed, 2 epoch, lưới 3 tổ hợp, 1 tau | `results/smoke/`, `cache/smoke/` |

**Về smoke.** Quyết định người dùng 2026-11-29: smoke chạy trên dữ liệu thật với toàn bộ trace (2304
bin) vì ngày 1 gần như không có instance (Kaplan-Meier không fit được). Giảm so với B: 10 máy, N = 5
(danh sách N <= 10), 1 seed, 2 epoch, lưới 3 tổ hợp, 1 tau. Smoke có cache (`cache/smoke/`) và kết
quả (`results/smoke/`) riêng nên không ghi đè cache B. Đã đo: khoảng 2,6 giờ, chủ yếu ở stage 05
(xem mục 4). `tests/test_smoke.py::test_smoke_end_to_end` chạy cùng pipeline trên CSV tổng hợp 1 ngày
(đặt `WA_SMOKE_DAYS=1`) trong thư mục tạm.

**Chạy đầy đủ:** `python scripts/run_all.py --budget B` (khuyến nghị chạy `00_env_benchmark.py
--budget B` trước). Dừng bằng Ctrl+C hoặc tắt máy; chạy lại đúng lệnh cũ để tiếp tục (xem "Dừng và
chạy tiếp").

### Các stage

| Stage | Script | Việc làm |
|---|---|---|
| 00 | `00_env_benchmark.py` | In môi trường, cảnh báo RAM trống < 8 GB hoặc thiếu GPU, đo 1 epoch GNN+GRU và 1 run simulator (N = 40, 10 bin), ngoại suy thời gian stage 03-05, ghi `benchmark.json`. Ước lượng > 15 giờ thì khuyến nghị `--budget A`. |
| 01 | `01_build_cache.py` | Chọn machine, gộp bin 300 s, join instance-task, fit survival, rho, Gamma, q_cpu. |
| 02 | `02_precompute_snapshots.py` | Fit scaler (chỉ bin fit) và dựng snapshot đồ thị cho 4 edge_set. |
| 03 | `03_forecast.py` | Train và dự báo 10 model x seed, tổng hợp metric và kiểm định. |
| 04 | `04_tune_moms.py` | Tune trọng số (w, tau_OR) của MOMS trên đoạn cal. |
| 05 | `05_run_sched.py` | Mô phỏng scheduling trên test (chính, robustness, nhiễu, ablation, scalability). |
| 06 | `06_report.py` | Sinh `report.html` tự chứa. |

Stage 00 cần cache nên lần đầu (chưa có cache) nó chỉ kiểm tra môi trường; `run_all` tự chạy lại
nó ngay sau stage 02 để có ETA cho stage 03-05.

### Dừng và chạy tiếp

Cứ ngắt (Ctrl+C) hoặc tắt máy, rồi chạy lại đúng lệnh cũ:

- Mỗi stage xong có file `DONE` (`cache/stages/01|02/` và `results/<budget>/stages/NN/`); stage đã `DONE` bị bỏ qua.
- Kết quả tách theo budget (`results/A/`, `results/B/`, `results/smoke/`), nên chạy A sau B (hay
  ngược lại) không bỏ qua stage hay trộn kết quả của budget kia. Chỉ cache 01-02 là A và B dùng chung;
  A có forecasting (stage 03) riêng trong `results/A/forecast/`.
- Stage 03-05 resume theo từng run: run có `DONE` bị bỏ qua, run dở bị xoá rồi chạy lại, nên kết quả không bị trộn.
- Run tune/sched chỉ được dùng lại khi hash spec trong `spec.json` khớp (w, tau lấy từ `selected.json`); stage 04 chạy lại thì `DONE` của 05-06 bị xoá, và run sched có w/tau cũ bị chạy lại.
- Muốn chạy lại một stage đã xong: `--only NN` (xoá `DONE` của stage đó rồi chạy).
- Tiến độ và ETA ghi vào `results/<budget>/progress.log`; log từng stage nằm cạnh kết quả của stage đó.

**Chia nhỏ lượt chạy.** Stage 03-05 dừng sạch ở ranh giới an toàn (giữa hai run, hoặc cuối một epoch
đã lưu trạng thái) thay vì bị ngắt cứng:

| Cách dừng | Cách dùng |
|---|---|
| `--max-runs N` | chỉ chạy tối đa N run mới trong mỗi stage (đếm riêng từng stage), rồi dừng |
| `--time-limit GIÂY` | dừng sạch khi hết giờ (tính chung cho cả `run_all`) |
| file `STOP` | tạo file `results/<budget>/STOP` (trống cũng được); `run_all` xoá file STOP còn sót khi khởi động |
| Ctrl+C | lần 1 dừng sạch sau run/epoch hiện tại; lần 2 ngắt cứng |

Ví dụ: `python scripts/run_all.py --budget B --time-limit 7200` chạy khoảng 2 giờ rồi dừng;
chạy lại đúng lệnh cũ để tiếp tục. Dừng chủ động thoát với mã 75 (không phải lỗi); `run_all` thoát mã
0 và ghi dòng "dừng chủ động" vào `progress.log`. Stage 03 còn lưu checkpoint theo epoch
(`state.pt`), nên run train dở được nối tiếp từ epoch đã lưu; checkpoint của cấu hình khác (seed,
lr, max_epochs) hoặc bị hỏng thì bị bỏ và train lại từ đầu.

**Trang HTML theo dõi.** Mỗi stage có trang riêng `results/<budget>/pages/NN.html` kèm
`pages/index.html` (tổng quan). Trang tự chứa (biểu đồ SVG, không cần server hay mạng), tự làm mới
mỗi 15 giây khi stage đang chạy và bỏ làm mới khi xong. Mở trực tiếp bằng trình duyệt, ví dụ
`start results\B\pages\index.html`. Mỗi trang nêu kết quả, output của lượt chạy, đối chiếu bài gốc
(stage 03) hoặc Least-Loaded/Perfect-B (stage 04-05) và bằng chứng về số seed.

### Thời gian dự kiến

Số đo thật nằm trong `results/<budget>/benchmark.json` (chạy stage 00; số đo B ở `results/B/benchmark.json`). Ghi chú về cách ước lượng: chỉ tính
stage 03-05 (stage 01-02 chạy một lần, phụ thuộc tốc độ đĩa), giả định chi phí simulator tuyến
tính theo số bin và N, và số tiến trình song song là `min(5, số CPU - 1)`. Phần "thường gặp"
giả định early stopping dừng ở khoảng một nửa `max_epochs`; phần "xấu nhất" chạy đủ 100 epoch.

| Việc | Thời gian đo | Ghi chú |
|---|---|---|
| Stage 01 (B, 200 máy) | 1,5 phút | RAM đỉnh khoảng 3,1 GB |
| Stage 02 (B, 4 edge_set x 2304 snapshot) | 3,2 phút, 2,1 GB đĩa | |
| Stage 00 (B) | 53 giây | 1 epoch GNN+GRU = 29,6 s (25 block); 1 run simulator N = 40 trên 10 bin = 10,6 s |
| Stage 03-05, budget B (ước lượng) | khoảng 15,6 giờ thường gặp, 23,4 giờ xấu nhất | 03: 7,8 giờ; 04: 2,4 giờ; 05: 5,4 giờ (thường gặp) |
| Smoke, dữ liệu tổng hợp (test) | khoảng 3,6 phút cho 2 lần chạy `run_all` | `tests/test_smoke.py` |
| Smoke, dữ liệu thật: tổng | 9356 s (khoảng 2,6 giờ) | `results/smoke/progress.log` |
| Smoke stage 00 / 01 / 02 | 9 s / 87 s / 161 s | |
| Smoke stage 03 / 04 | 387 s / 461 s | |
| Smoke stage 05 (97 spec) | 8175 s (khoảng 2,3 giờ) | spec MOMS mỗi cái 15-20 phút |
| Smoke stage 06 | 21 s | `results/smoke/report/report.html` |

Ước lượng B (15,6 giờ thường gặp, 23,4 giờ xấu nhất) vượt 15 giờ nên stage 00 khuyến nghị `--budget A`. Lưu ý: ETA stage 05 của benchmark thấp hơn thực tế với smoke (ước lượng ~3,4 nghìn giây, đo 8175 s), nên ước lượng B cũng có thể thấp. Chi phí GRU/RNN trong stage 03 là
giả định (0,1 lần GNN), chưa đo riêng.

## 3. Cấu trúc thư mục

```
configs/default.yaml     mọi hằng số (spec §12), gồm budget.B / A / smoke
wa/                      thư viện: data, graph, models, train, eval, sched, sim, report
scripts/                 stage 00-06 và run_all.py
tests/                   pytest (dữ liệu tổng hợp nhỏ; test_smoke.py chạy cả pipeline)
docs/                    spec, plan, nhật ký quyết định
cache/                   parquet, fit_tables.npz, scalers.json, snapshots/{edge_set}/G_k.pt
cache/smoke/             cache của budget smoke
results/{A,B,smoke}/     kết quả, mỗi budget một thư mục (xem bên dưới)
```

## 4. Các file kết quả (`results/<budget>/`)

| Đường dẫn | Ý nghĩa |
|---|---|
| `benchmark.json` | Môi trường, thời gian đo (1 epoch, 1 run simulator), ước lượng giờ chạy |
| `progress.log` | Tiến độ, ETA của run_all và của stage 04-05 |
| `stages/NN/DONE` | Stage NN đã xong |
| `forecast/{model}/seed{s}/` | `model.pt`, `predictions.npz` (`y_hat[K_origin, M, H, 2]`, thang %), `history.json`, `DONE` |
| `forecast/summary/` | `per_machine_mae.csv`, `pooled.csv`, `mase.csv`, `overload.csv`, `mean200.csv`, `tests.csv`, `latency.csv` |
| `tune/` | `selected.json` (w, tau_OR đã chọn cho từng nguồn), `pareto.csv`, các run tune |
| `sched/{exp}/{policy}/.../seed{s}/` | `metrics.json`, `series.npz`, `decisions.parquet` (MOMS), `spec.json` (hash của spec, gồm w/tau đã chọn), `DONE` |
| `report/report.html` | Báo cáo tự chứa; kèm `tables/*.csv` và `summary.md` |

Quy tắc chống "chỉnh theo test": hyperparameter và trọng số chỉ chọn trên val/cal; không sửa cấu
hình sau khi xem kết quả test.

## 5. Vấn đề đã biết với dữ liệu thật

- Spec §3.1 (a) ban đầu yêu cầu coverage >= 95% nhưng trên dữ liệu thật chỉ 9 máy đạt; quyết định
  người dùng 2026-11-29: `min_coverage = 0.90` (2.542 máy đạt trên cả trace).
- Smoke "1 ngày, bin 0..287" (đã bỏ) không chạy được trên dữ liệu thật: `batch_instance` chỉ bắt đầu từ
  giây 85.997 (hết ngày 1), nên đoạn fit (bin < 201) không có instance nào và Kaplan-Meier lỗi
  `durations/observed/groups phải cùng độ dài và không rỗng`. Ngoài ra coverage 0,90 trên 2 hoặc 3
  ngày đầu cũng cho 0 máy. Quyết định người dùng 2026-11-29: smoke dùng full trace (2304 bin); `01_build_cache.py` báo lỗi rõ khi cửa sổ không có instance trước fit_end.
