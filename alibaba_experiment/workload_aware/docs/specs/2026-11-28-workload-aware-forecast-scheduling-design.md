# Design Doc: Workload-aware Forecasting (Heterogeneous GraphSAGE + GRU) & Prediction-aware Multi-objective Machine Selection

| | |
|---|---|
| Ngày | 2026-11-29 (v5; v4: đã sửa theo đợt kiểm tra công thức, §11) |
| Changelog v4 → v5 (2026-11-29) | Áp dụng 12 quyết định trong `docs/plan-spec-conflicts.md` (các dòng 1–4, 6–13; dòng 5 không cần sửa spec): tên cột `mkpi` (§2); `min_coverage` 0,95 → 0,90 kèm số đo (§3.1); imputation chỉ dùng fit (§4.1, §5.3); Newey–West/Bartlett và ghép cặp theo seed chung (§4.7); luật cập nhật $I$ khi hoàn thành và Full Oracle (§5.1, §5.4); $c_{j,b}$ khi $e=0$ (§5.2c); $n=256$ (§5.3); 10 policy, main 100 run, robustness 120 run (§0.2, §12.1); smoke dùng full trace (§12.3); kết quả theo `results/<budget>/` (§12) |
| Phạm vi | Báo cáo môn học, cải tiến bài báo Yun Zi (2024), *Time-Series Load Prediction for Cloud Resource Allocation Using RNN* |
| Code mới | `E:\Doc\Doc\Note\study\CacChuyenDe\chuyenDe\workload_aware\` (nhánh git `feat/workload-aware`); baseline `chuyenDe\alibaba_experiment\` giữ nguyên, chỉ đọc |
| Dữ liệu | `E:\Doc\Doc\Note\study\CacChuyenDe\chuyenDe\data` (Alibaba Cluster Trace v2018) |
| Trạng thái | Đã chốt D1–D17 (§10); công thức đã kiểm tra và sửa (§11); sẵn sàng viết implementation plan |

---

## 0. Tóm tắt

### 0.1 Bài toán và hướng cải tiến
Bài gốc dự báo **một chuỗi duy nhất**: CPU/MEM trung bình toàn cụm, bước 300 s, bằng RNN. Bản tái tạo cho RNN MAE $=0.0648$ (CPU) so với Naive $0.0722$. Bài gốc không có scheduling.

| # | Phương án | Ý tưởng | Chứng minh bằng |
|---|---|---|---|
| **P1** | **Workload-aware Forecasting**: GNN dùng layer Heterogeneous GraphSAGE, nối với GRU | Dự báo CPU/MEM **từng machine** cho 5/15/30 phút tới. Học từ chuỗi thời gian của machine **và** quan hệ Machine–Container–Instance–Task. Target là độ thay đổi so với hiện tại | MAE/RMSE per-machine so với RNN/LSTM bài gốc trên cùng dữ liệu; ablation GRU-multi (không graph) và Level-target |
| **P2** | **Prediction-aware Multi-objective Machine Selection (MOMS)** | Khi batch instance đến, chấm điểm mỗi machine theo 3 mục tiêu (Overload Risk, Imbalance, Fragmentation) dựa trên **tải dự báo**, rồi chọn máy có điểm phạt nhỏ nhất | Trace-driven simulator: Overload/SLA/Utilization… so với Random, First-Fit, Best-Fit, Least-Loaded |
| **P1+P2** | Kết hợp | Cùng MOMS, thay nguồn dự báo: Naive → RNN gốc → GRU-multi → GNN+GRU → Perfect | Dự báo càng chính xác thì overload càng thấp |

### 0.2 Luồng triển khai

```mermaid
flowchart LR
  subgraph PH1[Phase 1: Dữ liệu và baseline]
    A[6 file CSV] --> B[Đọc chunk, lọc 200 machine]
    B --> C[Bin 300 s: machine, container, instance-agg]
    C --> D[(Cache parquet)]
    D --> E[Split fit/val/cal/test và scaler]
    E --> F[Baseline: Naive, RNN-paper, LSTM-paper, GRU-multi]
  end
  subgraph PH2[Phase 2: GNN+GRU]
    D --> G[Snapshot graph G_k cho mọi bin]
    G --> H[HeteroGraphSAGE x2 rồi GRU]
    H --> I[Dự báo Delta, h = 1, 3, 6]
    F --> J[So sánh dự báo: tái tạo bài gốc, từng máy, trung bình cụm, ablation]
    I --> J
  end
  subgraph PH3[Phase 3: Scheduling]
    I --> K[Forecast cache từ G_k-1 và residual CDF]
    F --> K
    L[Instance stream đoạn test, dồn lên N máy] --> M[Simulator]
    K --> N[MOMS / Random / FF / BF / LL]
    N --> M
    M --> O[Metric scheduling, tune trọng số trên cal]
  end
  J --> P[report.html]
  O --> P
```

| Phase | Làm gì (cụ thể) | Input | Output | Xong khi |
|---|---|---|---|---|
| **1a. Data pipeline** | (1) Quét coverage của 4.023 machine, chọn 200 machine (§3.1). (2) Đọc CSV theo chunk 2 triệu dòng, chỉ giữ 200 machine. (3) Gộp theo bin 300 s: chuỗi machine, chuỗi container, instance gộp theo (task, machine). (4) Join instance–task để lấy request. (5) Fit survival theo task_type. (6) Lưu parquet | 6 CSV | `cache/*.parquet`, `machines.json` | Test đơn vị/overlap/leakage pass; log in đủ 200 machine |
| **1b. Baseline forecasting** | Split thời gian, scaler, train Naive / RNN-paper / LSTM-paper / GRU-multi trên 5 seed | cache | `predictions_*.npz`, `per_machine_errors.csv` | Chạy hết 5 seed; RNN-paper per-machine ra số hợp lý (≤ Naive về MAE) |
| **2. GNN+GRU** | (1) Precompute snapshot $G_k$ cho mọi bin. (2) Train HeteroGraphSAGE+GRU target Delta. (3) Ablation: Level-target, bỏ cạnh instance, bỏ cạnh container, thêm node App. (4) Ba phép so sánh ở §4.7 (đối chiếu tái tạo bài gốc; so từng máy giữa RNN/LSTM gốc và model mới; so trên chuỗi trung bình như bài gốc) + kiểm định | cache, snapshot | predictions, bảng so sánh, p-value, CI | Có bảng so sánh từng máy và bảng so sánh trung bình cụm, kèm Wilcoxon và bootstrap CI |
| **3a. Forecast provider** | Với mỗi nguồn dự báo: dự báo nền của test/cal dùng $G_{k-1}$; residual vector trên cal; $\rho_\tau$, survival $S_\tau$, $\Gamma(\cdot)$ trên fit | predictions, cache | provider, residual, bảng $\rho$/$S$/$G$ | Test "chỉ dùng $k-1$" pass |
| **3b. Simulator + scheduler** | Replay instance đoạn test dồn lên $N$ máy; các policy chung luật lọc/hàng đợi; ghi $U_{m,k}$ | provider, instance stream, $B$ thật | `SimResult` | Test kịch bản tay (§5.3, §6) pass |
| **3c. Tune và thí nghiệm** | Grid trọng số trên cal → chạy test 10 seed × $N\in\{20,40,80\}$ × $\theta\in\{70,80,90\}$ + ablation MOMS | mọi thứ | `sched_runs.csv`, Pareto | Đủ mọi cấu hình |
| **4. Report** | Sinh **một file HTML tự chứa** (§7.1) với bảng sắp xếp được, biểu đồ SVG nhúng, đánh dấu ý nghĩa thống kê; kèm CSV gốc và `summary.md` ngắn | results | `report.html`, `tables/*.csv`, `summary.md` | Mở được offline; mọi kết luận "tốt hơn" có CI không chứa 0 |

### 0.3 Quyết định đã chốt (chi tiết §10)

| ID | Vấn đề | Quyết định |
|---|---|---|
| D1 | `batch_instance` chỉ chiếm khoảng 0,4% CPU | Replay dồn tải lên $N$ máy |
| D2 | Horizon | $H=\{1,3,6\}$ (5/15/30 phút) |
| D3 | Phần cứng | Dell G5 5500: GTX 1660 Ti 6 GB, RAM 16 GB, SSD NVMe; tự dùng GPU, fallback CPU; song song tối đa 5 tiến trình |
| D4 | Node App (`app_du`) | Chỉ làm biến thể ablation |
| D5 | Ngưỡng MEM | $\theta_{mem}=95$, metric phụ |
| D6 | Target | **Delta** cho model mới, kèm ablation **Level** |
| D7 | Biểu diễn instance | **Gộp theo (task, machine)** mỗi bin |
| D8 | Không có máy khả thi | **Hàng đợi FIFO, reject sau 3 bin** |
| D9 | Cách train | **Full-graph**: mỗi mẫu là cửa sổ 12 snapshot của cả 200 machine |
| D10 | Overload Risk khi có nhiều horizon | Xác suất **đồng thời** (joint) tính trên vector residual của cal |
| D11 | Đưa request về usage | Hệ số $\rho_\tau$ = median(cpu_avg/plan_cpu) theo task_type, ước lượng trên fit |
| D12 | Đóng góp của instance vào bin | Overlap kỳ vọng tính từ survival, không lấy tại tâm bin |
| D13 | Imbalance | Có dấu: $(a-\bar a)/100$ |
| D14 | Fragmentation | FGD-1D trên **CPU headroom dự báo**; không dùng MEM vì luôn ≈ 0 (đã kiểm) |
| D15 | Dùng đoạn cal | Dùng chung cho $F_h$ và grid; thêm calibration check trên test |
| D16 | Kiểm định scheduling | Circular block bootstrap (block 12 bin) + độ phân tán qua seed |
| D17 | Kiểm định forecasting | Wilcoxon + Holm + Diebold–Mariano + Hodges–Lehmann CI |
| D18 | Ngân sách thí nghiệm | **Mức B** (§12) |
| D19 | Cách thực thi | Claude Code code + test + smoke run; người dùng chạy thí nghiệm đầy đủ bằng một lệnh, resumable (§12) |

---

## 1. Bảng thuật ngữ và viết tắt

| Thuật ngữ / viết tắt | Nghĩa |
|---|---|
| **Machine** | Máy vật lý (96 core, bộ nhớ chuẩn hoá = 100) |
| **Container** | Dịch vụ online, chạy lâu, cố định trên một machine |
| **Batch job / Task / Instance** | Job tính toán; job gồm nhiều task, task gồm nhiều instance (đơn vị chạy thật) |
| **InstAgg** | Node gộp các instance **cùng task, cùng machine, cùng bin** (D7) |
| **app_du** | Nhóm ứng dụng của container |
| **Bin** | Khoảng 300 s; bin $k=[300k,\,300(k+1))$ |
| **Horizon $h$** | Số bin phía trước cần dự báo; $h=1,3,6$ tương ứng 5/15/30 phút |
| **Window $T$** | Số bin lịch sử đưa vào mô hình ($T=12$, tức 1 giờ) |
| **GNN** | Graph Neural Network, họ mô hình học trên đồ thị |
| **Heterogeneous graph** | Đồ thị có nhiều loại node và loại cạnh |
| **GraphSAGE (SAGEConv)** | **Một loại layer của GNN**: mỗi node lấy trung bình feature của láng giềng rồi kết hợp với feature của chính nó. Có tính *inductive*, tức áp được cho node mới chưa thấy lúc train |
| **Heterogeneous GraphSAGE (HeteroConv)** | Layer GraphSAGE có **bộ trọng số riêng cho từng loại cạnh**; kết quả từ các loại cạnh được cộng lại. Đây là layer GNN dùng trong P1 |
| **GRU** | Gated Recurrent Unit, mạng hồi quy học biến thiên theo thời gian |
| **RNN / LSTM** | Mô hình của bài gốc |
| **GRU-multi** | GRU đa biến trên feature machine, **không** graph (ablation) |
| **Naive** | $\hat{y}_{k+h}=y_k$ |
| **Delta / Level target** | Dự báo độ thay đổi $y_{k+h}-y_k$ / dự báo trực tiếp $y_{k+h}$ |
| **MAE / RMSE** | Mean Absolute Error / Root Mean Squared Error |
| **PR-AUC / F1** | Diện tích dưới đường Precision–Recall / trung bình điều hoà của precision và recall |
| **MOMS** | Prediction-aware Multi-objective Machine Selection |
| **OR, Imb, Frag** | Overload Risk, Resource Imbalance, Resource Fragmentation |
| **FF, BF, LL** | First-Fit, Best-Fit, Least-Loaded |
| **Perfect-B / Full Oracle** | MOMS biết tải nền thật tương lai / biết thêm tải thật của instance (giới hạn trên) |
| **SLA** | Service Level Agreement; vi phạm = instance chạy trên máy overload hoặc bị reject |
| **Overcommit** | Tổng request vượt capacity |
| **Leakage** | Dùng thông tin tương lai hoặc không có tại thời điểm quyết định |
| **Ablation** | Bỏ hoặc đổi một thành phần để đo đóng góp của nó |
| **Bootstrap CI** | Khoảng tin cậy 95% bằng cách resample |
| **Wilcoxon** | Kiểm định phi tham số cho dữ liệu ghép cặp |
| **Survival $S(\cdot)$** | Xác suất instance còn chạy sau một khoảng thời gian (ước lượng Kaplan–Meier) |
| **CDF** | Cumulative Distribution Function, hàm phân phối tích luỹ |
| **Residual vector** | Bộ sai số $(\varepsilon_1,\varepsilon_3,\varepsilon_6)$ của cùng một lần dự báo ở 3 horizon |
| **Censored** | Instance chưa kết thúc khi trace dừng: chỉ biết duration lớn hơn một giá trị |
| **$\rho_\tau$** | Tỉ lệ usage thật / request của task_type $\tau$ |
| **FGD** | Fragmentation Gradient Descent (Weng et al., ATC'23): chọn máy làm phần tài nguyên "kẹt" tăng ít nhất |
| **MASE** | Mean Absolute Scaled Error = MAE của model / MAE của Naive |
| **DM test** | Diebold–Mariano, kiểm định so sánh hai chuỗi sai số dự báo theo thời gian |
| **HAC** | Heteroskedasticity and Autocorrelation Consistent, cách ước lượng phương sai khi dữ liệu tự tương quan |
| **Holm** | Hiệu chỉnh p-value khi làm nhiều phép kiểm định cùng lúc |
| **HL-CI** | Khoảng tin cậy Hodges–Lehmann cho median của chênh lệch |
| **CBB** | Circular Block Bootstrap: resample các khối liên tiếp (nối vòng), giữ tự tương quan |
| **fit / val / cal / test** | Bốn đoạn thời gian: train / early stopping / hiệu chỉnh rủi ro và trọng số / đánh giá cuối |

---

## 2. Dữ liệu: các sự thật đã kiểm tra

| File | Header | Quy mô | Cột dùng |
|---|---|---|---|
| machine_usage_bigger.csv | có | 95 triệu dòng, 4.023 machine, $t\in[0,691190]$ s, khoảng 20 s/mẫu | machine_id, time_stamp, cpu_util_percent, mem_util_percent, net_in, net_out, disk_io_percent. Lưu ý: header thật của file này ghi cột `mkpi` (không phải `mpki` như tài liệu; `container_usage` vẫn là `mpki`); code dùng đúng tên `mkpi` cho machine_usage |
| container_usage.csv | có | 31,67 triệu dòng; 33.519 container có usage, khoảng 730 s/mẫu | container_id, machine_id, time_stamp, cpu_util_percent, mem_util_percent |
| container_meta.csv | **không** | 71.476 container (92% có từ $t=0$) | container_id, machine_id, time_stamp, app_du, status, cpu_request, cpu_limit, mem_size |
| batch_instance.csv | có | 15 triệu dòng; 46.267 job; duration median 10 s, p90 93 s | task_name, job_name, task_type, start_time, end_time, machine_id; cpu_avg, mem_avg **chỉ để đo** |
| batch_task.csv | **không** | 14,3 triệu task; 4,2 triệu job | task_name, instance_num, job_name, task_type, status, start_time, end_time, plan_cpu, plan_mem |
| machine_meta.csv | **không** | mọi machine 96 core, mem_size = 100 | machine_id, time_stamp, failure_domain_1, failure_domain_2, cpu_num, mem_size, status |

| # | Phát hiện | Hệ quả |
|---|---|---|
| F1 | Join (job_name, task_name) instance → task khớp 100% | Dùng plan_cpu/plan_mem làm request |
| F2 | batch_instance khoảng 1% số job, khoảng **0,4% CPU cụm** | Replay dồn tải (D1) |
| F3 | MEM trung bình 88%; 93% mẫu > 80%; 8% > 95% | MEM chỉ là metric phụ (D5) |
| F4 | Tổng cpu_request container: median 100%, p90 133% capacity; MEM request median 38% | Chỉ lọc cứng theo MEM |
| F5 | plan_cpu, cpu_request, cpu_avg đo bằng 1/100 core | %CPU máy $= x/96$; MEM đã ở thang % |
| F6 | Instance ngắn hơn bin | Đóng góp vào bin nhân $\text{overlap}/300$ |
| F7 | Container usage thưa (khoảng 730 s) | Chỉ forward-fill, kèm staleness |
| F8 | 18.073 instance có end_time = 0 (14.523 Running, 2.096 Failed, 1.454 Interrupted); 210.707 instance có end = start (chạy < 1 s) | end = 0 xử lý là **censored** trong survival; end = start giữ lại (duration 0), không tạo tải |
| F9 | cpu_avg/plan_cpu: median 0,83 (p10 0,25, p90 1,64), khác nhau theo task_type (0,19–0,98); mem_avg/plan_mem median 0,15. Tỉ lệ không giảm theo instance_num | plan_cpu/plan_mem là **request cho mỗi instance**; request lệch usage nên cần $\rho_\tau$ (D11) |
| F10 | $r_{cpu}$ = plan_cpu/96: p10 0,52%, median 1,04%, p90 1,04%; plan_mem: median 0,30, p99 0,59 | $q_{cpu}=1{,}04$; MEM request còn trống (median khoảng 62%) ≫ plan_mem, nên fragmentation theo MEM gần như không bao giờ xảy ra |
| F11 | Tải instance trong đoạn test (3,49 triệu instance) = 689 điểm-% | Dồn lên $N$ = 20/40/80 máy: +34/+17/+9% CPU mỗi máy |

---

## 3. Thiết lập chung

**3.1 Chọn machine.** 200 machine ngẫu nhiên (seed 0) trong số các machine thỏa: (a) machine_usage phủ ≥ 90% số bin (`min_coverage: 0.90`; luật ffill ≤ 2 bin + mask giữ nguyên); (b) có ≥ 1 container có usage.
- Lý do hạ từ 0,95 xuống 0,90 (đã đo trên dữ liệu thật): ở 0,95 toàn trace chỉ có 9/4.023 machine đủ điều kiện (14 sau ffill ≤ 2), và ngày 1 có 0 machine (1 sau ffill). 80% số bin thiếu nằm trong các đoạn thiếu dài hơn 12 bin nên ffill không cứu được. Ở 0,90: toàn trace có 2.542 machine đủ điều kiện, ngày 1 có 18. Ngưỡng 0,90 dùng cho cả B và smoke. Thứ tự machine là thứ tự id đã sắp xếp, cố định trong mọi bước.

**3.2 Chia thời gian** ($K_{tot}=2304$ bin, liên tiếp):

| Đoạn | Tỉ lệ | Bin | Dùng cho |
|---|---|---|---|
| fit | 70% | $[0,1612)$ | train, scaler, survival, $q_{cpu}$ |
| val | 5% | $[1612,1728)$ | early stopping |
| cal | 5% | $[1728,1843)$ | residual CDF $F_h$, grid trọng số MOMS |
| test | 20% | $[1843,2304)$ | đánh giá cuối |

(Biên: $\lfloor 0.70 \cdot 2304\rfloor=1612$, $\lfloor 0.75\cdot2304\rfloor=1728$, $\lfloor 0.80\cdot 2304\rfloor=1843$. Code lấy biên theo đúng công thức này.)

Mẫu có target nằm ngoài đoạn của nó thì bị loại. Ví dụ mẫu tại bin $k$ thuộc fit chỉ dùng khi $k+6<1612$.

**3.3 Chuẩn hoá.** Mỗi feature dùng **một scaler chung cho mọi machine** (global), fit trên đoạn fit:
$$\tilde{x}=\frac{x-\min_{fit}(x)}{\max_{fit}(x)-\min_{fit}(x)+\epsilon},\qquad \epsilon=10^{-8}$$
- Không clip giá trị ở val/test (được phép < 0 hoặc > 1).
- **Không scale** các feature one-hot và mask.
- Các feature đếm hoặc tổng heavy-tailed ($n_{new}$, $n_{run}$, $\sum r$, staleness, instance_num) được biến đổi $\log(1+x)$ trước khi Min-Max.
- Ranh giới split tính bằng số nguyên: `fit_end = 2304*70//100`, `val_end = 2304*75//100`, `cal_end = 2304*80//100`.

**3.4 Seed.**
- Forecasting dùng seed 0–4 (khởi tạo trọng số, thứ tự mẫu).
- Scheduling dùng seed $s$ = 0–9. Seed $s$ quyết định: (1) tập $N$ máy của sub-cluster; (2) checkpoint forecasting seed $s \bmod 5$; (3) RNG của policy Random. Stream instance là cố định (toàn bộ instance trong đoạn test).

---

## 4. P1: Workload-aware Forecasting

### 4.1 Tiền xử lý theo bin

| Nguồn | Cách gộp | Thiếu dữ liệu |
|---|---|---|
| machine_usage | trung bình cpu, mem, net_in, net_out, disk_io trong bin | thiếu ≤ 2 bin liên tiếp: forward-fill; dài hơn: giá trị 0, mask = 0 |
| container_usage | trung bình cpu, mem trong bin; bỏ dòng container_id rỗng | **chỉ forward-fill**; staleness = số bin kể từ mẫu thật gần nhất; chưa có mẫu nào: 0, mask = 0 |
| container_meta | gán container → machine theo bản ghi mới nhất có time_stamp ≤ đầu bin | không có bản ghi: không có cạnh |
| batch_instance + batch_task | join (job, task); $r_{cpu}=\text{plan\_cpu}/96$, $r_{mem}=\text{plan\_mem}$ (request **cho mỗi instance**, F9); plan_cpu/plan_mem rỗng thì dùng median theo task_type, **chỉ tính trên instance có start < fit_end_s** (imputation chỉ dùng đoạn fit, tránh rò rỉ vào $\Gamma$, $q_{cpu}$) | end_time = 0: không tạo tải trong graph sau thời điểm quan sát cuối; là censored trong survival (§5.2). end = start: giữ lại, không tạo tải |

### 4.2 Snapshot graph $G_k$
$G_k$ chỉ chứa thông tin quan sát được **tại cuối bin $k$** ($t_k^{end}=300(k+1)$).

**Node InstAgg (D7).** Với mỗi cặp (task, machine), gộp các instance $j$ thỏa $\text{start}_j<t_k^{end}$ và ($\text{start}_j\ge 300k$ hoặc $\text{end}_j>t_k^{end}$), tức bắt đầu trong bin $k$ hoặc vẫn còn chạy ở cuối bin.

| Node | Feature (trước khi chuẩn hoá) |
|---|---|
| **machine** (200) | $cpu, mem, net_{in}, net_{out}, disk$; mask; $\sum CR/96$, $\sum MS$ của container trên máy; $n_{new}$ = số instance bắt đầu trong bin $k$; $\sum r_{cpu}, \sum r_{mem}$ của các instance đó |
| **container** | $cpu, mem$ (ffill), staleness, mask, $CR/96$, $MS$ |
| **InstAgg** | $n_{run}$ (số đang chạy ở cuối bin), $n_{new}$, $\sum r_{cpu}$, $\sum r_{mem}$ (của các instance trong nhóm), $\overline{elapsed}$ (trung bình $t_k^{end}-\text{start}$), one-hot(task_type) |
| **task** | $r_{cpu}, r_{mem}$, $\log(1+\text{instance\_num})$, one-hot(task_type) |
| *app* (chỉ ablation D4) | $\log(1+\#\text{container của app})$ |

Ký hiệu: $CR$ = cpu_request, $MS$ = mem_size. task_type có 12 giá trị ($1..12$).

**Cạnh** (thêm cạnh ngược bằng `ToUndirected`):

| Cạnh | Nối |
|---|---|
| (container, on, machine) | container đang gán cho machine |
| (instagg, on, machine) | InstAgg của machine đó |
| (instagg, of, task) | InstAgg thuộc task |
| (container, in, app) | chỉ trong ablation D4 |

**Cấm làm feature:** cpu_avg, cpu_max, mem_avg, mem_max, end_time. Biết "còn chạy ở cuối bin" thì được phép, vì đó là quan sát tại thời điểm đó.

### 4.3 Target (D6)
Gọi $y_{m,k}\in\mathbb{R}^2$ là (CPU%, MEM%) **ở thang % gốc** của machine $m$ tại bin $k$.

**Delta (model chính):**
$$\Delta_{m,k,h}=y_{m,k+h}-y_{m,k},\qquad \tilde{\Delta}_{m,k,h,c}=\frac{\Delta_{m,k,h,c}-\mu_{h,c}}{\sigma_{h,c}+\epsilon}$$
$\mu_{h,c},\sigma_{h,c}$ là trung bình và độ lệch chuẩn của $\Delta$, tính **chỉ trên các mẫu fit** có $k+6<1612$ và $M_{m,k,h}=1$ (định nghĩa ở dưới).

**Đưa dự báo về thang %:**
$$\hat{y}_{m,k+h,c}=y_{m,k,c}+\sigma_{h,c}\,\hat{\tilde{\Delta}}_{m,k,h,c}+\mu_{h,c}$$
Ở đây $y_{m,k,c}$ là giá trị % gốc, không phải giá trị đã Min-Max.

**Level (ablation):** học $\tilde{y}_{m,k+h}$ đã Min-Max (§3.3), đưa về thang % bằng $\hat{y}=\hat{\tilde{y}}\,(\max-\min+\epsilon)+\min$.

**Mask:** $M_{m,k,h}=\text{mask}_{m,k}\cdot\text{mask}_{m,k+h}$. Mask phải phủ **cả hai đầu**: nếu $y_{m,k}$ bị thiếu (lưu là 0) thì $\Delta$ là giá trị giả. Bin được forward-fill (mask = 1) được tính là target hợp lệ.

Mọi metric tính trên $\hat{y}$ ở thang % gốc. Mọi model (kể cả baseline) được clip $\hat{y}\in[0,100]$ giống nhau trước khi đánh giá.

| Ký hiệu | Nghĩa |
|---|---|
| $m,k,h,c$ | machine; bin hiện tại; horizon $h\in H$; resource $c\in\{CPU,MEM\}$ |
| $\epsilon$ | $10^{-8}$, tránh chia cho 0 |

### 4.4 Mô hình Heterogeneous GraphSAGE + GRU

**(1) Chiếu feature** về 64 chiều, riêng cho mỗi loại node $\tau$:
$$h_v^{(0)}=W_\tau\,x_v+b_\tau$$

**(2) Hai layer Heterogeneous GraphSAGE** (đúng với `HeteroConv({r: SAGEConv(64, 64, aggr='mean')}, aggr='sum')` của PyG). Với node $v$ loại $\tau$, tại layer $l\in\{0,1\}$:
$$h_v^{(l+1)}=\mathrm{ReLU}\!\left(\sum_{r\in R(\tau)}\Big[W^{self}_{r,l}\,h_v^{(l)}+W^{nbr}_{r,l}\cdot\operatorname{mean}_{u\in N_r(v)}h_u^{(l)}+b_{r,l}\Big]\right)$$

| Ký hiệu | Nghĩa |
|---|---|
| $x_v$ | feature đã chuẩn hoá của node $v$ |
| $R(\tau)$ | các loại cạnh trỏ **vào** loại node $\tau$ |
| $N_r(v)$ | láng giềng của $v$ theo cạnh $r$ |
| $W^{self}_{r,l}$ | `lin_r` của SAGEConv (không bias) |
| $W^{nbr}_{r,l}, b_{r,l}$ | `lin_l` của SAGEConv (có bias) |

Ghi chú triển khai:
- Self term xuất hiện **một lần cho mỗi relation** trỏ vào $\tau$. Ví dụ machine nhận từ container và từ InstAgg, nên có hai self term. Điều này tương đương một ma trận self tổng hợp, không phải lỗi.
- Node không có láng giềng theo $r$: phần mean bằng 0, nhưng self term và $b_{r,l}$ vẫn được cộng.
- ReLU áp dụng **sau** phép cộng giữa các relation, cho từng loại node, ở cả hai layer.
- Mọi loại node phải là đích của ít nhất một relation (đã đảm bảo nhờ `ToUndirected`). Code cần assert điều này, vì HeteroConv bỏ mất các loại node không phải đích.

**(3) Embedding machine theo thời gian:** $z_{m,k}=h_m^{(2)}$ tính trên $G_k$. Hai layer GraphSAGE dùng **chung trọng số** cho mọi bin.

**(4) GRU** (`nn.GRU`, hidden 64, 1 layer, $s_0=0$), chạy trên $z_{m,k-11},\dots,z_{m,k}$. Dạng PyTorch:
$$\begin{aligned}
r_t&=\sigma(W_{ir}z_t+b_{ir}+W_{hr}s_{t-1}+b_{hr})\\
u_t&=\sigma(W_{iz}z_t+b_{iz}+W_{hz}s_{t-1}+b_{hz})\\
\tilde{s}_t&=\tanh\big(W_{in}z_t+b_{in}+r_t\odot(W_{hn}s_{t-1}+b_{hn})\big)\\
s_t&=(1-u_t)\odot\tilde{s}_t+u_t\odot s_{t-1}
\end{aligned}$$
Ký hiệu: $\sigma$ là sigmoid; $\odot$ là nhân từng phần tử; $r_t$ là reset gate; $u_t$ là update gate (PyTorch gọi là $z_t$); $s_t$ là hidden state. Dạng gốc của Cho et al. (2014) đặt $r_t$ **trước** phép nhân $W_{hn}$; PyTorch đặt sau. Khác biệt nhỏ, doc theo dạng của code.

**(5) Đầu ra:** lấy hidden state cuối, $\hat{\tilde{\Delta}}_{m,k}=W_o\,s_{m,k}+b_o\in\mathbb{R}^{|H|\times 2}$.

**(6) Loss** (MSE có mask, chuẩn hoá theo số phần tử hợp lệ trên cả $m,h,c$):
$$\mathcal{L}=\frac{\sum_{m}\sum_{h\in H}\sum_{c}M_{m,k,h}\big(\hat{\tilde{\Delta}}_{m,k,h,c}-\tilde{\Delta}_{m,k,h,c}\big)^2}{\sum_{m}\sum_{h}\sum_{c}M_{m,k,h}}$$

### 4.5 Huấn luyện (D9: full-graph)
- **Một mẫu** = cửa sổ $(G_{k-11},\dots,G_k)$ của **toàn bộ 200 machine** cùng target $\Delta_{\cdot,k,\cdot}$. Một mẫu cho 200 lượt dự báo.
- **Một epoch:** duyệt mọi $k$ hợp lệ trong fit (khoảng 1.590), xáo trộn thứ tự, batch = 1 cửa sổ.
- Snapshot được precompute và lưu `.pt` một lần (khoảng 2.300 file). Khi train chỉ nạp từ đĩa.
- Adam, lr $=10^{-3}$, gradient clipping 1.0, tối đa 100 epoch, early stopping theo MAE trên val (patience 10), lưu checkpoint tốt nhất.

### 4.6 Mô hình so sánh (cùng 200 machine, split, scaler)

| Model | Input | Target | Ghi chú |
|---|---|---|---|
| Naive | $y_{m,k}$ | — | $\hat{y}_{m,k+h}=y_{m,k}$ |
| RNN-paper | chuỗi univariate $T=12$ | Level | $h_t=\tanh(W_hh_{t-1}+W_xx_t+b)$, $\hat{\tilde{y}}=W_yh_T+b_y\in\mathbb{R}^{|H|}$, hidden 64, giống `alibaba_experiment/reproduce_pattern.py` (đã xác nhận: `nn.RNN(1,64)` + `Linear(64,1)`, $T=12$, Adam lr $10^{-3}$, batch 32); đổi đầu ra thành $|H|$; 1 model cho CPU, 1 cho MEM; train chung mọi machine; inverse Min-Max về % |
| LSTM-paper | như trên | Level | cell LSTM |
| GRU-multi | feature hàng machine ở §4.2, $T=12$ | Delta | GRU 64, không graph |
| **GNN+GRU** | §4.4 | Delta | model chính |
| GNN+GRU-Level | §4.4 | Level | ablation D6 |
| GNN+GRU −inst | bỏ InstAgg và task | Delta | ablation |
| GNN+GRU −cont | bỏ container | Delta | ablation |
| GNN+GRU +app | thêm node app | Delta | ablation D4 |

### 4.7 Đánh giá forecasting

Bài gốc dự báo **một chuỗi**: CPU/MEM trung bình của toàn cụm. Cách mới dự báo **200 chuỗi riêng**, mỗi máy một chuỗi. So hai thứ này trực tiếp là không công bằng, nên có ba phép so sánh, mỗi phép trả lời một câu hỏi:

**(1) Đối chiếu tái tạo bài gốc** (không chạy lại, chỉ đọc kết quả)
- *So sánh:* MAE/RMSE do code gốc tạo ra (`alibaba_experiment/results/pattern_summary.csv`, chuỗi trung bình toàn cụm 4.023 máy) với số trong bảng của bài báo.
- *Trả lời:* ta đã chạy lại đúng bài gốc chưa (thứ hạng các model có khớp không)?
- *Trong report:* bảng "Tái tạo bài báo gốc", gồm các cột Model | MAE (bài báo) | MAE (tái tạo) | RMSE (bài báo) | RMSE (tái tạo).

**(2) So sánh dự báo tải từng máy** (so sánh chính)
- *So sánh:* sai số dự báo CPU% và MEM% **của từng máy trong 200 máy**, 5/15/30 phút tới, trên đoạn test. Các model: Naive, RNN và LSTM cấu hình bài gốc, GRU-multi, GNN+GRU và các biến thể ablation (§4.6). Mọi model dùng cùng máy, cùng cách chia dữ liệu và cùng scaler.
- *Trả lời:* với cùng một bài toán dự báo từng máy, kiến trúc mới có sai số thấp hơn RNN/LSTM của bài gốc không? Phần cải thiện đến từ thêm feature (GRU-multi), từ đồ thị (GNN+GRU), hay từ cách chọn target (Delta so với Level)?
- *Trong report:* bảng "MAE/RMSE dự báo từng máy", mỗi dòng một model, cột theo (CPU, MEM) × (5, 15, 30 phút); thêm cột "% cải thiện so với RNN bài gốc", p-value và CI. Kèm bảng ablation và biểu đồ MAE theo horizon.

**(3) So sánh trên chuỗi trung bình, đúng kiểu bài gốc**
- *So sánh:* (a) GNN+GRU dự báo 200 máy rồi lấy trung bình $\bar{\hat{y}}_k=\frac{1}{200}\sum_m\hat{y}_{m,k}$, với (b) RNN cấu hình bài gốc dự báo **thẳng** chuỗi trung bình $\bar{y}_k=\frac{1}{200}\sum_m y_{m,k}$ của cùng 200 máy. Cả hai được chấm trên cùng chuỗi trung bình thật.
- *Ví dụ:* trung bình thật là 40%; RNN dự báo thẳng ra 41,5%; GNN+GRU gộp 200 dự báo được 40,4%. Bên nào gần 40% hơn thì thắng.
- *Trả lời:* nếu chấm điểm đúng theo đích mà bài gốc dùng (một chuỗi trung bình), cách mới có tốt hơn không?
- *Trong report:* bảng "Dự báo CPU/MEM trung bình 200 máy", gồm các cột Phương pháp | MAE | RMSE theo từng horizon.

**Metric** (pooled trên mọi $(m,k)$ hợp lệ của đoạn test, theo từng $h$ và $c$; $n$ = số điểm có $M=1$):
$$\text{MAE}=\frac{1}{n}\sum|y-\hat{y}|,\qquad \text{RMSE}=\sqrt{\frac{1}{n}\sum(y-\hat{y})^2},\qquad \text{MASE}=\frac{\text{MAE}}{\text{MAE}_{\text{Naive}}}$$
- MASE < 1 nghĩa là tốt hơn Naive. Đây là cách so sánh dễ hiểu nhất vì không phụ thuộc thang đo.
- Báo cáo trên thang % gốc. Bản thang Min-Max chỉ để đặt cạnh bài gốc. Bài gốc chỉ có một cặp số (RNN MAE 0,190, RMSE 0,250), không ghi horizon, nên **chỉ so được thứ hạng model**, không so độ lớn sai số.
- **Overload detection:** nhãn $\mathbb{1}[y_{cpu,k+h}>80]$, điểm dự báo $\hat{y}_{cpu,k+h}$. Báo cáo theo từng $h$: precision, recall, F1 tại ngưỡng 80; Average Precision (PR-AUC); prevalence và số mẫu dương.
- **MAE-new:** MAE chỉ trên các $(m,k)$ có $n_{new}>0$.
- **Latency:** ms cho một lần dự báo cả 200 machine; báo p50 và p99 trên 100 lần.

**Kiểm định** (D17). Khai báo trước 2 family: (F-A) mỗi model mới (GRU-multi, GNN+GRU và các ablation; `LSTM-paper` không thuộc F-A) so với RNN-paper; (F-B) GNN+GRU so với từng ablation. Mỗi family gồm các cặp × $h$ × $c$.
1. **Wilcoxon signed-rank** trên 200 cặp $(\text{MAE}^{A}_m,\text{MAE}^{B}_m)$; MAE của mỗi machine lấy trung bình qua các seed **chung** của hai model trong cặp (ablation chỉ có seed 0–2 nên cặp với ablation, và cặp ablation với RNN-paper, ghép trên seed 0–2; các model chính ghép trên seed 0–4). Kèm **Hodges–Lehmann CI 95%** của chênh lệch, cùng đại lượng (median) với Wilcoxon.
2. **Diebold–Mariano** trên chuỗi chênh lệch loss trung bình cụm theo thời gian: $d_k=\frac{1}{200}\sum_m\big(|e^A_{m,k}|-|e^B_{m,k}|\big)$. Phương sai dùng HAC (Newey–West với kernel Bartlett, lag $h-1$) cộng hiệu chỉnh mẫu nhỏ Harvey–Leybourne–Newbold. Test này bù cho việc Wilcoxon coi các machine là độc lập.
3. **Holm** hiệu chỉnh p-value trong từng family. Báo cáo cả p gốc và p đã hiệu chỉnh.
4. **Kết luận "A tốt hơn B"** khi: $p_{Holm}^{Wilcoxon}<0.05$, $p_{Holm}^{DM}<0.05$, **và** HL-CI nằm hẳn dưới 0.

---

## 5. P2: Prediction-aware Multi-objective Machine Selection

### 5.1 Thông tin scheduler được biết
Instance $j$ đến tại thời điểm $t$, thuộc bin $k$ ($300k\le t<300(k+1)$).

| Được biết | Không được biết |
|---|---|
| Dự báo nền $\hat{B}_{m,(k-1)+h}$, tạo từ $G_{k-1}$ ($h=1$ là bin hiện tại) | cpu_avg, mem_avg, end_time của mọi instance |
| $r_{cpu,j}, r_{mem,j}$, task_type của $j$ | usage tương lai |
| Request, start và task_type của các instance đã đặt; biết instance nào đã kết thúc (khi việc đó xảy ra) | |
| Quan sát gần nhất $B_{m,k-1}$ | |
| Hệ số $\rho_\tau$, survival $S_\tau$, $F_h$ (đều ước lượng từ quá khứ: fit/cal) | |

$G_{k-1}$ chỉ chứa instance của trace gốc, không chứa các instance mà simulator đặt lại. Các instance đó chỉ đi vào tính toán qua phần tải instance $I_{m,h}$ (§5.2).

**Cập nhật $I$ khi instance hoàn thành** (thông tin hợp lệ: scheduler biết instance nào đã kết thúc). Khi instance $i$ hoàn thành tại $t_c$ trong bin $k$ (áp dụng cho BF, LL, MOMS):
- $h=1$: đóng góp kỳ vọng của $i$ được thay bằng phần đã thực sự chạy, $\rho_{\tau}\,r_{cpu}\,(t_c-\max(300k,\,t_{place}))/300$;
- $h\ge2$: đóng góp của $i$ bằng 0.

### 5.2 Tải instance kỳ vọng (D11, D12)

**(a) Survival theo task_type** $\tau$, ước lượng Kaplan–Meier trên đoạn fit:
$$S_\tau(x)=P(\text{duration}>x\mid\tau)$$
- Instance có end_time = 0 (F8) là **censored** tại thời điểm quan sát cuối.
- Instance kết thúc sau ranh giới fit ($t=300\cdot1612$) bị **censor tại ranh giới**. Lý do: thời điểm kết thúc của chúng là thông tin tương lai so với fit.
- Instance có end = start có duration 0.
- Task_type có dưới 100 mẫu thì dùng survival chung của mọi type.

**(b) Hệ số request → usage:**
$$\rho_\tau=\operatorname{median}_{j\in fit,\ \tau_j=\tau}\frac{\text{cpu\_avg}_j}{\text{plan\_cpu}_j}$$
Task_type có dưới 100 mẫu thì dùng median chung (khoảng 0,83, F9). Lý do: simulator chấm điểm bằng usage thật (cpu_avg), còn request lệch usage từ 0,19 đến 0,98 lần tuỳ task_type.

**(c) Phần thời gian kỳ vọng instance chạy trong bin $b$.** Instance $i$ đã chạy $e_i$ giây tại thời điểm $t$:
$$c_{i,b}=\frac{1}{300}\int_{\max(t,\,300b)}^{300(b+1)}\frac{S_{\tau_i}(e_i+u-t)}{S_{\tau_i}(e_i)}\,du$$
Với instance mới ($e=0$, xuất phát tại $t$) mẫu số là 1 ($S(0^-)=1$), tức
$$c_{j,b}=\frac{1}{300}\int_{\max(t,\,300b)}^{300(b+1)}S_{\tau_j}(u-t)\,du$$
Lý do: chia cho $S(0)=P(D>0)<1$ sẽ thổi phồng tải kỳ vọng của instance mới (ví dụ 0,0333 thay vì 0,0167). Với $e>0$ giữ nguyên mẫu số $S(e)$.
- $S$ là hàm bậc thang, nên tích phân tính chính xác bằng tổng các đoạn.
- Nếu $S_{\tau}(e_i)<10^{-6}$ (đã chạy lâu hơn mọi mẫu quan sát) thì đặt tỉ số bằng 1 (giả định bảo thủ: còn chạy).
- $c_{i,b}$ cùng đơn vị với $\text{ov}_{i,b}/300$ của ground truth (§6.2). Đây chính là điểm sửa so với v3, vốn lấy survival tại tâm bin.

**(d) Tải instance kỳ vọng** trên máy $m$ ở bin $b_h=(k-1)+h$:
$$I_{m,h}=\sum_{i\in\text{running}(m)}\rho_{\tau_i}\,r_{cpu,i}\,c_{i,b_h}$$

| Ký hiệu | Nghĩa |
|---|---|
| $e_i$ | thời gian instance $i$ đã chạy tới $t$ (giây) |
| $b_h$ | bin đích của horizon $h$; $h=1$ là bin hiện tại $k$ |
| $c_{i,b}$ | phần thời gian kỳ vọng $i$ chạy trong bin $b$, giá trị trong $[0,1]$ |
| $\rho_\tau$ | tỉ lệ usage/request của task_type $\tau$ |

### 5.3 Thuật toán MOMS

```
Input: instance j, trạng thái cụm, B̂, I, residual vectors E_cal, (w1,w2,w3), τ_OR
1  Feasible ← { m : MemReq_m + r_mem,j ≤ 100 }
2  for m ∈ Feasible, h ∈ H:
       base[m,h] ← B̂[m,b_h] + I[m,h]
       a[m,h]    ← base[m,h] + ρ_τj · r_cpu,j · c_j,b_h
3  OR[m]   ← (1/n) Σ_i 1[ ∃h: a[m,h] + ε_i,h > θ_cpu ]
4  Imb[m]  ← (a[m,1] − ā₁) / 100
5  Frag[m] ← (Γ(θ_cpu − a[m,1]) − Γ(θ_cpu − base[m,1])) / 100
6  Score[m] ← w1·OR[m] + w2·Imb[m] + w3·Frag[m]
7  Cand ← { m ∈ Feasible : OR[m] ≤ τ_OR }
8  if Cand ≠ ∅: place j on argmin_{m∈Cand} Score[m]   (hoà: id nhỏ nhất)
9  else: đưa j vào hàng đợi FIFO (D8)
```

**Tải dự kiến sau khi đặt:**
$$a_{m,h}=\underbrace{\hat{B}_{m,b_h}+I_{m,h}}_{\text{base}_{m,h}}+\rho_{\tau_j}\,r_{cpu,j}\,c_{j,b_h}$$

**Overload Risk (D10): xác suất có ít nhất một horizon vượt ngưỡng.**
$$OR_m=\frac{1}{n}\sum_{i=1}^{n}\mathbb{1}\Big[\exists h\in H:\ a_{m,h}+\varepsilon_{i,h}>\theta_{cpu}\Big]$$
- $\varepsilon_i=(\varepsilon_{i,1},\varepsilon_{i,3},\varepsilon_{i,6})$ là vector residual $y-\hat{y}$ (CPU, thang %) **cùng một thời điểm gốc** $(m',k')$ trên đoạn cal. Lấy theo vector, không lấy từng horizon riêng, nên giữ được tương quan sai số giữa các horizon.
- $n$ = số vector residual của cal (khoảng 200 × 109). Để tăng tốc, dùng mẫu con cố định $n=256$ (seed 0), thống nhất với §12.2.
- Đây là ước lượng của $P(\cup_h\{y_h>\theta\})$. Bản cũ $\max_h P(y_h>\theta)$ chỉ là **cận dưới** của xác suất này.
- Không có bảo đảm coverage kiểu conformal, vì chuỗi thời gian vi phạm exchangeability. Vì vậy cần calibration check trên test (§6.4).
- Biến thể ablation Gaussian: $OR^{gauss}_m=\max_h\Phi\big((a_{m,h}+\mu_h-\theta_{cpu})/\sigma_h\big)$, với $\mu_h,\sigma_h$ là mean và std của residual trên cal.

**Imbalance (D13), có dấu:**
$$Imb_m=\frac{a_{m,1}-\bar{a}_1}{100},\qquad \bar{a}_1=\frac{1}{|\mathcal{F}|}\sum_{m'\in\mathcal{F}}\text{base}_{m',1}$$
- Lý do: khi thêm tải $r$ vào máy $i$, tổng bình phương độ lệch thay đổi một lượng $2r(U_i-\bar{u})+r^2(1-1/N)$. Lượng này tuyến tính và **có dấu** theo $U_i-\bar{u}$.
- Bản hinge cũ $\max(0,\cdot)$ cho mọi máy dưới trung bình cùng giá trị 0, nên không phân biệt được chúng.
- Dùng riêng thì Imb tương đương Least-Loaded theo dự báo. Ý nghĩa của nó nằm ở việc kết hợp với OR và Frag.

**Fragmentation (D14): FGD-1D trên CPU headroom dự báo.** Định nghĩa phần headroom bị "kẹt" kỳ vọng:
$$\Gamma(x)=\mathbb{E}_{r\sim\mathcal{R}_{fit}}\big[\,x\cdot\mathbb{1}[r_{eff}>x]\,\big]\cdot\mathbb{1}[x>0],\qquad r_{eff}=\rho_\tau\,r_{cpu}$$
$$Frag_m=\frac{\Gamma(\theta_{cpu}-a_{m,1})-\Gamma(\theta_{cpu}-\text{base}_{m,1})}{100}$$
- $\Gamma(x)$: nếu máy còn $x$ điểm-% headroom, thì đó là phần headroom kỳ vọng **không chứa nổi** một instance ngẫu nhiên. $\mathcal{R}_{fit}$ là phân phối $r_{eff}$ thực nghiệm trên fit, lưu dạng mảng đã sắp xếp.
- $Frag_m$ = độ tăng của phần bị kẹt khi đặt $j$ lên $m$, tức gradient của fragmentation theo tinh thần FGD (Weng et al., ATC'23).
- Không dùng MEM: MEM request còn trống median khoảng 62% trong khi plan_mem ≤ 0,59, nên Frag theo MEM luôn bằng 0 (F10).
- Đã kiểm trên dữ liệu: tỉ lệ machine-bin có $0<80-U<q_{cpu}$ là 0,13% ở tải gốc; 0,23% / 0,70% / 1,90% khi cộng +8 / +16 / +31 điểm. Frag vì vậy là mục tiêu **phụ**; đóng góp của nó được đo bằng ablation.

| Tham số | Giá trị | Nghĩa |
|---|---|---|
| $\mathcal{F}$ | Feasible | máy qua lọc MEM |
| $MemReq_m$ | $\sum MS_{container}+\sum r_{mem,i}$ của instance đang chạy | bộ nhớ đã cam kết (%) |
| $\theta_{cpu}$ | 80 | ngưỡng overload CPU (%) |
| $c_{j,b}$ | §5.2(c) | phần thời gian kỳ vọng |
| $q_{cpu}$ | median $r_{cpu}$ trên fit (khoảng 1,04) | instance điển hình; chỉ dùng cho metric Fragmentation. $\mathcal{R}_{fit}$, $q_{cpu}$ và median imputation plan_cpu/plan_mem chỉ dùng instance có start < fit_end_s (§4.1) |
| $w_1,w_2,w_3$ | simplex grid bước 0,1 ($w_1+w_2+w_3=1$, 66 tổ hợp) | trọng số; vì argmin không đổi khi nhân cả ba với một hằng số, grid cũ 124 tổ hợp thực chất chỉ có 91 hướng |
| $\tau_{OR}$ | $\{0.3, 0.5, 0.7\}$ | ngưỡng rủi ro tối đa |

**Hàng đợi (D8):** đầu mỗi bin, thử lại các instance trong hàng đợi theo FIFO bằng đúng policy đang dùng. Instance chờ quá 3 bin (tính từ bin đến) thì **reject**. Instance đặt muộn giữ nguyên duration thật, nhưng thời điểm bắt đầu bị dời đi.

**Chọn trọng số (D15):**
- Chạy simulator trên đoạn **cal** với mỗi tổ hợp $(w,\tau_{OR})$: 66 × 3 = 198 cấu hình × seed 0, 1, 2.
- Chọn tổ hợp có Overload Rate trung bình nhỏ nhất, với ràng buộc $\text{Rejection}\le\max(\text{Rejection}_{LL},1\%)$. Hoà thì chọn Utilization cao hơn.
- Tune riêng cho mỗi nguồn dự báo. Các baseline FF/BF/LL/Random không có tham số để tune.
- Không tune lại khi chạy robustness theo $\theta$ hay $N$.
- Hạn chế: cal vừa dùng cho $F_h$ vừa dùng cho grid, nên OR được hiệu chỉnh "quá khớp" trong lúc tune. Bù lại bằng calibration check trên test.

### 5.4 Scheduler baseline
Mọi scheduler dùng **chung**: lọc MEM, hàng đợi FIFO, reject sau 3 bin. Riêng $\tau_{OR}$ chỉ có ở MOMS. Luật cập nhật $I$ khi hoàn thành của BF/LL/MOMS theo §5.1; Full Oracle theo dòng riêng bên dưới.

| Scheduler | Quy tắc |
|---|---|
| Random | chọn đều trong $\mathcal{F}$ (RNG theo seed) |
| FF | id nhỏ nhất trong $\mathcal{F}$ |
| BF | $\arg\min_m\{\theta_{cpu}-(B_{m,k-1}+I_{m,1})-\rho_{\tau_j}r_{cpu,j}\}$ trong các máy có giá trị ≥ 0; không có máy nào thì như FF |
| LL | $\arg\min_m(B_{m,k-1}+I_{m,1})$ |
| MOMS + {Naive, RNN-paper, GRU-multi, GNN+GRU} | §5.3 với nguồn $\hat{B}$ tương ứng |
| MOMS + Perfect-B | $\hat{B}=B$ thật; residual $\varepsilon\equiv0$, nên $OR_m=\mathbb{1}[\exists h: a_{m,h}>\theta]$ |
| MOMS + Full Oracle | Perfect-B, và thay $\rho r_{cpu}c$ bằng cpu_avg/96 · ov/300 thật. Luật cập nhật: khi instance hoàn thành chỉ bỏ nó khỏi tập đang chạy, **không** trừ khỏi $I$ (giữ tải thật, để Oracle vẫn là cận trên) |

---

## 6. Simulator

### 6.1 Replay dồn tải (D1)
- **Sub-cluster:** $N$ máy chọn ngẫu nhiên (theo seed) trong 200 máy; mặc định $N=40$; robustness $N\in\{20,80\}$.
- **Stream:** mọi batch instance của cả cụm có start_time trong đoạn đang chạy (cal hoặc test), xếp theo start_time. Đoạn test có 3,49 triệu instance (F11).
- **Tải thêm** (đã tính trên đoạn test):
$$\frac{1}{N}\cdot\frac{\sum_j(\text{cpu\_avg}_j/96)\cdot|[s_j,e_j)\cap\text{test}|}{|\text{test}|}=\frac{689}{N}\ \text{điểm \%}$$
Với $|\text{test}|=461\times300=138.300$ s, ta có $N=20\to+34\%$, $N=40\to+17\%$, $N=80\to+9\%$.
- **Warm-up:** simulator bắt đầu chạy từ 3 bin trước đoạn đo, để hàng đợi và các instance đang chạy ổn định. Metric chỉ tính từ bin đầu tiên của đoạn.
- **Lấy mẫu (chỉ khi một run test > 60 phút):** giữ tỉ lệ $p$ instance ngẫu nhiên và dùng $N'=\mathrm{round}(pN)$, để tải thêm mỗi máy không đổi. Ghi rõ $p$ trong report; phương sai sẽ tăng.
- Đây là một **stress test**: tương đương nhân tốc độ arrival của mỗi máy lên khoảng $4023/N$ lần.

### 6.2 Ground truth (chỉ để đo)
$$U^{cpu}_{m,k}=B^{cpu}_{m,k}+\sum_{j\in\text{placed}(m)}\frac{\text{cpu\_avg}_j}{96}\cdot\frac{ov_{j,k}}{300}$$
$$U^{mem}_{m,k}=B^{mem}_{m,k}+\sum_{j\in\text{placed}(m)}\text{mem\_avg}_j\cdot\frac{ov_{j,k}}{300}$$
$$ov_{j,k}=\big|\,[s_j+d_j,\;e_j+d_j)\cap[300k,\,300(k+1))\,\big|$$

| Ký hiệu | Nghĩa |
|---|---|
| $B_{m,k}$ | usage thật của máy trong trace (gồm container; phần instance gốc khoảng 0,4% nên bỏ qua) |
| $s_j,e_j$ | start_time, end_time gốc; instance có end_time = 0 thì dùng $e_j=691200$ (chạy tới hết trace) |
| $d_j$ | thời gian chờ trong hàng đợi (giây) |
| $ov_{j,k}$ | số giây $j$ chạy trong bin $k$ |

Giả định, cần ghi trong report:
- **Không có contention:** tải cộng tuyến tính, instance không chạy chậm lại khi máy đầy.
- $U$ được phép vượt 100. Report ghi tỉ lệ bin có $U>100$.

### 6.3 Vòng lặp
Với mỗi bin $k$ trong đoạn (cal hoặc test):
1. Nạp $\hat{B}_{\cdot,(k-1)+h}$.
2. Xử lý completion có thời điểm ≤ $300k$.
3. Thử lại hàng đợi; reject các instance chờ quá 3 bin.
4. Duyệt arrival và completion trong bin theo thời gian; completion trước nếu trùng thời điểm.
5. Cộng dồn $U_{\cdot,k}$.

### 6.4 Metric scheduling ($K$ = số bin của đoạn, $J$ = số instance)

| Metric | Công thức |
|---|---|
| Overload Rate | $\frac{1}{NK}\sum_{m,k}\mathbb{1}[U^{cpu}_{m,k}>80]$; báo thêm bản ngưỡng 90. **Ngưỡng đo cố định 80/90**, kể cả khi scheduler chạy với $\theta\in\{70,90\}$ |
| MEM Overload | $\frac{1}{NK}\sum_{m,k}\mathbb{1}[U^{mem}_{m,k}>95]$; ghi chú MEM nền khoảng 88% |
| SLA Violation (theo thời gian) | $\frac{1}{J_{placed}}\sum_j\frac{\sum_k ov_{j,k}\,\mathbb{1}[U^{cpu}_{m(j),k}>80]}{\sum_k ov_{j,k}}$: phần thời gian chạy của instance rơi vào bin overload. Tính trên instance có duration > 0 |
| Rejection Rate | $\#\text{reject}/J$, báo **riêng**, không trộn vào SLA; kèm thời gian chờ trung bình (bin) |
| Utilization | $\frac{1}{NK}\sum\min(U^{cpu}_{m,k},100)$ (tương tự MEM) |
| Imbalance | $\frac{1}{K}\sum_k\mathrm{std}_m\big(U^{cpu}_{m,k}\big)$ (ddof = 0) |
| Fragmentation | (a) tỉ lệ $\frac{1}{NK}\sum\mathbb{1}[0<80-U^{cpu}_{m,k}<q_{cpu}]$; (b) lượng $\frac{1}{NK}\sum \Gamma(80-U^{cpu}_{m,k})$. Ghi chú: MOMS tối ưu trực tiếp đại lượng gần với (b), nên metric này thiên vị MOMS |
| Calibration của OR | chia các quyết định của MOMS theo bin OR dự báo (0–0,1; 0,1–0,2; …); so OR trung bình của mỗi nhóm với tỉ lệ overload thực tế của máy được chọn trong 6 bin sau |
| Latency | µs/quyết định, báo p50/p99; hai bản: không gồm inference, và gồm inference chia đều cho các quyết định trong bin |

**Kiểm định (D16):**
- Với mỗi cặp scheduler (A, B) và mỗi metric theo bin, lập chuỗi chênh lệch $d_k=\text{metric}^A_k-\text{metric}^B_k$, lấy trung bình qua 10 seed.
- **Circular block bootstrap**, block 12 bin (1 giờ), 10.000 lần → CI 95% của $\bar{d}$.
- Sensitivity với block 6 và 36 bin, ghi trong phụ lục.
- Metric theo instance (SLA, Rejection): gán instance vào bin đến, bootstrap dạng tỉ số (tổng tử số / tổng mẫu số trên các block được chọn).
- Báo thêm min–max của metric qua 10 seed (độ phân tán do chọn sub-cluster).
- Kết luận "A tốt hơn B" khi CI nằm hẳn về phía có lợi.
- Lý do bỏ block 1 ngày: đoạn test chỉ có 461 bin, nên block 288 bin chỉ cho 1 block đầy đủ.

### 6.5 Ablation, robustness, scalability
- **MOMS:** chỉ OR ($w=(1,0,0)$); OR + Imb (tune trên $w_3=0$); đầy đủ; OR theo Gaussian; OR theo $\max_h$ (bản cũ).
- **Robustness:**
  - $N\in\{20,40,80\}$; $\theta_{cpu}\in\{70,80,90\}$ cho scheduler, dùng trọng số đã tune ở $\theta=80$.
  - Nhiễu: $\hat{B}+\eta$, với $\eta$ là AR(1) có hệ số tự tương quan bằng lag-1 autocorrelation của residual trên cal, và độ lệch chuẩn $\kappa\cdot\text{RMSE}_{h,cal}$ (CPU, theo từng $h$), $\kappa\in\{0.5,1,2\}$.
- **Scalability:** latency p50/p99 theo $N\in\{20,40,80,200\}$ ($N=200$ chỉ đo latency).

---

## 7. Kiến trúc code
```
workload_aware/
  configs/default.yaml        # mọi hằng số trong doc
  wa/data/                     # loaders (chunk), preprocess, workload (join, InstAgg, overlap, survival), split
  wa/graph/                    # snapshot (HeteroData), dataset (window T=12)
  wa/models/                   # baselines.py, hetero_gnn_gru.py
  wa/train/                    # trainer (target Delta/Level), evaluate
  wa/eval/                     # stats (wilcoxon, bootstrap)
  wa/sched/                    # forecast provider, residual CDF, state, objectives, policies
  wa/sim/                      # simulator, metrics
  scripts/01..06               # build_cache → precompute → forecast → tune → sched → report
  wa/report/                   # build_html.py, templates/report.html.j2
  tests/                       # pytest: leakage, đơn vị, join, công thức
  results/<budget>/            # A | B | smoke: stages, tune, sched, report (§12.1)
```
Ràng buộc: đọc CSV theo chunk 2 triệu dòng và lọc machine ngay trong chunk; cache parquet; Python ≥ 3.10, PyTorch, PyTorch Geometric; tự dùng GPU nếu `torch.cuda.is_available()`.

### 7.1 Report HTML
- **Output:** `results/<budget>/report/report.html`, một file **tự chứa** (CSS/JS/biểu đồ nhúng inline, mở offline bằng trình duyệt). Sinh bằng Jinja2.
- **Bảng:** HTML thuần + JS nhỏ để sắp xếp theo cột. Số dạng mean ± std. Ô tốt nhất trong mỗi cột in đậm. Đánh dấu ✓ khi so với baseline có CI 95% không chứa 0 (và p < 0,05 với forecasting). Mỗi bảng có một dòng mô tả **đang so sánh cái gì, trên dữ liệu nào**.
- **Biểu đồ:** matplotlib → SVG inline. Gồm: MAE theo horizon; ví dụ chuỗi thật/dự báo của 3 máy; Overload Rate theo N và θ; Pareto Overload–Utilization; latency theo N.
- **Các mục:**
  1. Tóm tắt kết luận
  2. Tái tạo bài gốc
  3. Dự báo từng máy
  4. Dự báo trung bình 200 máy
  5. Ablation dự báo
  6. Scheduling (bảng metric §6.4 cho mọi scheduler)
  7. Ablation MOMS
  8. Robustness/scalability
  9. Hạn chế
- **Kèm theo:** `tables/*.csv` (dữ liệu gốc của mọi bảng) và `summary.md` (kết luận chính, để xem nhanh).

---

## 8. Rủi ro và cách trình bày

| Rủi ro | Ảnh hưởng | Cách xử lý |
|---|---|---|
| GNN+GRU không vượt GRU-multi | Graph không đóng góp | Báo cáo trung thực; ablation đã có sẵn |
| Cải thiện đến từ target Delta chứ không từ graph | Kết luận sai nguồn | Ablation GNN+GRU-Level và GRU-multi (Delta) tách bạch |
| Cạnh instance thưa | Tín hiệu workload yếu | Container (và app) là nguồn quan hệ chính |
| Forecaster không thấy instance do simulator đặt | "Workload-aware" chỉ cải thiện dự báo tải nền | Ghi rõ; instance mới đi qua $I_{m,h}$ |
| Instance gốc nằm trong $B$ (khoảng 0,4%) | Sai số nhỏ, như nhau cho mọi scheduler | Nêu trong phần hạn chế |
| MEM cao do page cache | MEM overload ít ý nghĩa | Chỉ là metric phụ |
| Đoạn test chỉ khoảng 1,6 ngày | CI chỉ đại diện cho khoảng giờ đó, chưa phủ nhiều chu kỳ ngày | Nêu trong phần hạn chế |
| $F_h$ có thể lệch khi tải drift | OR mất hiệu chỉnh | Calibration check trên test (§6.4) |
| Frag hiếm khi khác 0 (F10) | $w_3$ có thể ít tác dụng | Báo trung thực qua ablation |

---

## 9. Ngoài phạm vi
- Đặt lại container (Cách 2); migration hay preemption; online learning.
- Dự báo Network/Disk làm target (chỉ dùng làm feature).
- Layer GNN khác (GAT, HGT).

---

## 10. Nhật ký quyết định

| ID | Quyết định | Lý do ngắn |
|---|---|---|
| D1 | Replay dồn tải lên $N$ máy | Nếu không, instance chỉ chiếm 0,4% tải và mọi scheduler cho kết quả như nhau |
| D2 | $H=\{1,3,6\}$ | $h=1$ để so với bài gốc; scheduler cần nhìn xa hơn |
| D3 | CPU-only, tự dùng GPU, RAM ≥ 8 GB | Chưa biết phần cứng; SAGE đủ nhẹ để chạy CPU |
| D4 | Node App chỉ trong ablation | Giữ 4 loại node như project; App có thể là quan hệ mạnh nhất |
| D5 | $\theta_{mem}=95$, metric phụ | MEM nền khoảng 88% |
| D6 | Delta (chính) + Level (ablation) | Model bắt đầu từ Naive và chỉ học phần biến động; ablation tách đóng góp của target và của graph |
| D7 | InstAgg theo (task, machine) mỗi bin | Instance ngắn và nhiều; gộp lại giảm nhiễu, giảm kích thước graph |
| D8 | Hàng đợi FIFO, reject sau 3 bin | Đo được đánh đổi an toàn và thông lượng |
| D9 | Full-graph, mỗi mẫu một cửa sổ | 200 machine vừa RAM; đơn giản, tái lập được |
| — | Layer GNN = Heterogeneous GraphSAGE | Inductive, chịu được đồ thị thay đổi theo bin, có trọng số theo loại cạnh, nhẹ |
| D10 | OR = xác suất joint trên vector residual của cal | $\max_h$ chỉ là cận dưới của xác suất vượt ở bất kỳ horizon nào |
| D11 | $\rho_\tau$ = median cpu_avg/plan_cpu theo task_type trên fit | Simulator chấm bằng usage; request lệch 0,19–0,98 lần |
| D12 | Overlap kỳ vọng $c_{i,b}$ | Cùng đơn vị với ground truth $ov/300$ |
| D13 | Imb có dấu | Hinge làm mọi máy nhẹ cùng giá trị |
| D14 | Frag = FGD-1D trên CPU headroom dự báo | Bản MEM luôn bằng 0; bản nhị phân rơi vào nhiễu |
| D15 | cal dùng chung cho $F_h$ và grid, cộng calibration check | Cal chỉ có 115 bin; tách đôi thì quá ít |
| D16 | Circular block bootstrap, block 12 bin | Block 1 ngày chỉ cho 1 block |
| D17 | Wilcoxon + HL-CI + DM (HAC) + Holm | Đa so sánh; các machine không độc lập |

---

## 11. Nhật ký kiểm tra công thức (2026-11-29)

Đã đối chiếu với mã nguồn PyG SAGEConv/HeteroConv, tài liệu `torch.nn.GRU`, schema Alibaba v2018, FGD (ATC'23), cùng tài liệu kiểm định (Demšar 2006; Diebold–Mariano; Politis–Romano). Hamilton 2017, Cho 2014 và tài liệu conformal được đối chiếu theo kiến thức nền, cần mở lại bài gốc trước khi trích dẫn. Mọi số liệu dưới đây đã được kiểm lại trên dữ liệu thật.

| Mục | Phát hiện | Sửa ở |
|---|---|---|
| GraphSAGE | Thiếu bias $b_{r,l}$; self term xuất hiện một lần cho mỗi relation | §4.4(2) |
| GRU | Doc viết dạng Cho; code dùng dạng PyTorch | §4.4(4) |
| Masked loss | Mask chỉ phủ $y_{k+h}$, thiếu $y_k$; mẫu số thiếu chiều $c$ | §4.3, §4.4(6) |
| Delta | Thiếu công thức đưa dự báo về thang %; $\mu,\sigma$ chưa nói rõ chỉ dùng fit | §4.3 |
| Min-Max | Thiếu $\epsilon$; chưa nói không scale one-hot; chưa có log1p cho đặc trưng đếm | §3.3 |
| RNN-paper | Đã xác nhận cấu hình với `reproduce_pattern.py`; bổ sung output layer | §4.6 |
| OR $\max_h$ | Chỉ là cận dưới của $P(\cup_h)$ → đổi sang joint | §5.3 |
| OR Gaussian | Thiếu $\mu_h$ | §5.3 |
| Tải dự kiến | Dùng request thay usage; survival lấy tại tâm bin → $\rho_\tau$ và $c_{i,b}$ | §5.2 |
| Kaplan–Meier | Thiếu censoring (18.073 instance end = 0); leak tại ranh giới fit; chia cho 0 | §5.2(a) |
| Imb | Hinge gây hoà → đổi sang có dấu | §5.3 |
| Frag | Nhị phân, cửa sổ 1%; bản MEM luôn bằng 0 (đã kiểm) → FGD-1D CPU | §5.3 |
| Grid | 124 tổ hợp chỉ có 91 hướng (đã kiểm) → simplex 66; tune trên 3 seed | §5.3 |
| Tải thêm | Mẫu số sai đoạn; tính lại trên test: 689/N (đã kiểm) | §6.1 |
| Ground truth | Thiếu warm-up và giả định không contention | §6.1, §6.2 |
| SLA | Trộn reject và thiên lệch theo duration → tính theo phần thời gian, Rejection báo riêng | §6.4 |
| Utilization | Chưa clip ở 100 | §6.4 |
| Bootstrap scheduling | Block 1 ngày, test 461 bin → chỉ 1 block (đã kiểm) → CBB 12 bin | §6.4 |
| Kiểm định forecasting | Thiếu Holm; Wilcoxon giả định các machine độc lập; CI (mean) không khớp Wilcoxon (median) | §4.7 |
| Split | 1612/1728/1843 đúng; chuyển sang tính bằng số nguyên | §3.3 |
| Đơn vị | %CPU = x/96 đúng; MEM cùng thang 0–100; plan là request cho mỗi instance (đã kiểm) | §2 F9 |
| Kết quả kiểm tra khác khuyến nghị của báo cáo | Báo cáo đề xuất Frag theo MEM request; dữ liệu cho thấy luôn bằng 0 → chọn CPU | D14 |

---

## 12. Ngân sách thí nghiệm (D18 = mức B) và cách thực thi (D19)

### 12.1 Ma trận thí nghiệm

| Nhóm | Cấu hình | Số run |
|---|---|---|
| Forecasting chính | Naive, RNN-paper, LSTM-paper, GRU-multi, GNN+GRU × seed 0–4 | 4 × 5 = 20 lượt train (Naive không train) |
| Forecasting ablation | GNN+GRU-Level, −inst, −cont, +app × seed 0–2 | 4 × 3 = 12 lượt train |
| RNN-paper trên chuỗi trung bình 200 máy (so sánh 3) | seed 0–4 | 5 |
| Tune MOMS | simplex bước 0,25 (15 tổ hợp) × $\tau_{OR}\in\{0.3,0.5,0.7\}$ × seed 0–1 × 5 nguồn dự báo (Naive, RNN-paper, GRU-multi, GNN+GRU, Perfect-B), trên cal | 15 × 3 × 2 × 5 = 450 |
| Scheduling chính | 10 policy (Random, FF, BF, LL, MOMS × 5 nguồn, Full Oracle) × $N=40$, $\theta=80$ × seed 0–9 | 100 |
| Robustness | 10 policy × {$N=20$, $N=80$, $\theta=70$, $\theta=90$} × seed 0–2 | 120 |
| Nhiễu dự báo | MOMS+GNN+GRU × $\kappa\in\{0.5,1,2\}$ × seed 0–2 | 9 |
| Ablation MOMS | 4 biến thể × seed 0–2 | 12 |
| Scalability | 10 policy × $N\in\{20,40,80,200\}$, chỉ đo latency trên 1 bin đầy đủ | nhỏ |

Kết quả của mỗi budget được ghi vào thư mục riêng `results/<budget>/` (`results/A`, `results/B`, `results/smoke`), gồm marker stage `DONE`, `progress.log`, `forecast/`, `tune/` (có `selected.json`), `sched/`, `report/` và `benchmark.json`. Budget A có forecasting riêng trong `results/A/forecast/`. Biến môi trường `WA_RESULTS_DIR` là gốc thay cho `results/`. Cache parquet/snapshot dùng chung giữa các budget (`cache/`). Nhờ vậy chạy A sau B, hay dừng B giữa chừng rồi chạy A, không bỏ qua stage hoặc trộn kết quả của hai budget.

(Doc trước ghi simplex bước 0,1 và 3 seed cho tune; mức B thay bằng bước 0,25 và 2 seed. Các mục khác giữ nguyên.)

### 12.2 Tối ưu bắt buộc
- **Train:** tính GNN một lần cho mỗi snapshot trong một khối $B_{blk}=64$ bin liên tiếp (cần thêm 11 snapshot đệm), rồi GRU trượt qua 64 cửa sổ. Thứ tự các khối được xáo trộn mỗi epoch.
- **Simulator:**
  - OR dùng $n=256$ vector residual (mẫu con cố định, seed 0).
  - Tính vector hoá trên mọi máy cùng lúc.
  - Vòng lặp sự kiện và các hàm $c_{i,b}$, $\Gamma$, OR viết bằng `numba.njit`.
- **Song song:** các run scheduling chạy song song bằng `multiprocessing` (spawn), tối đa 5 tiến trình. Train chạy tuần tự trên GPU.

### 12.3 Thực thi
- **Phiên Claude Code** chỉ làm: code, unit test, và **smoke run** (10 máy, $N=5$, **full trace** 2304 bin với cùng split 70/5/5/20, 1 seed, 2 epoch, grid 3, 1 $\tau$; ghi vào `results/smoke/`) để chứng minh pipeline chạy hết từ đầu đến cuối. Phiên này **không** chờ các thí nghiệm đầy đủ.
- **Người dùng** chạy thí nghiệm đầy đủ bằng một lệnh: `python scripts/run_all.py --budget B`. Lệnh này:
  - Chạy lần lượt các stage 01 → 06.
  - **Resumable**: run nào đã có `results/<budget>/.../DONE` thì bỏ qua, nên dừng hay tắt máy rồi chạy lại đều được.
  - Ghi log và ETA vào `results/<budget>/progress.log`.
- **Vì sao smoke không dùng 1 ngày:** trên dữ liệu thật, ngày 1 gần như không có instance (19.820 so với 1,4–2,5 triệu mỗi ngày còn lại; 0 instance trên 10 máy trước fit_end), nên Kaplan–Meier không fit được.
- **Benchmark đầu tiên** (`scripts/00_benchmark.py`): đo thời gian 1 epoch và 1 run simulator, rồi in ước lượng tổng thời gian. Nếu ước lượng vượt 15 giờ thì in cảnh báo và gợi ý `--budget A`. Kết quả ghi vào `results/<budget>/benchmark.json`.
- **Kiểm tra môi trường:**
  - In ra `torch.cuda.is_available()`, tên GPU, RAM trống.
  - Cảnh báo nếu RAM trống dưới 8 GB, hoặc không nhận GPU (driver NVIDIA phải ≥ 522 cho CUDA 11.8+).
- **Quy tắc chống "chỉnh theo test":** mọi hyperparameter và trọng số chỉ được chọn trên val/cal. Sau khi chạy test, không sửa cấu hình để cải thiện kết quả. Kết quả xấu vẫn được báo cáo.

### 12.4 Môi trường
Python 3.11; PyTorch bản CUDA 12.x; `torch_geometric` (không cần `torch_scatter`/`torch_sparse`); `numba`, `pandas`, `pyarrow`, `scipy`, `statsmodels` (cho DM/HAC), `matplotlib`, `jinja2`, `pyyaml`, `pytest`. Chạy trên Windows: mọi script có `if __name__ == "__main__":` để multiprocessing dùng được.
