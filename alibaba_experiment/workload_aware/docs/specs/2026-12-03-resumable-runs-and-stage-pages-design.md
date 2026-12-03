# Thiết kế: chia lượt chạy, checkpoint epoch và trang HTML theo dõi từng stage

Ngày: 2026-12-03. Phạm vi: `workload_aware/` (pipeline stage 00-06, `scripts/run_all.py`). Bổ sung cho spec chính `2026-11-28-workload-aware-forecast-scheduling-design.md`, không thay đổi ý nghĩa thí nghiệm.

## 1. Ý định và lý do

Budget B cần khoảng 15,6 giờ (xấu nhất 23,4 giờ) cho stage 03-05. Người dùng gặp hai vấn đề:

- Máy phải bật liên tục suốt thời gian đó.
- Một run dài đang chạy dở mà bị ngắt thì mất toàn bộ phần đã chạy của run đó (`run_once` xoá run dở).

Người dùng cũng muốn, sau mỗi stage, biết kết quả là gì, output nằm đâu và so sánh với bài gốc ra sao; đồng thời muốn có bằng chứng rằng kết quả không dựa vào một lần train duy nhất.

## 2. Mục tiêu, không mục tiêu, phản mục tiêu

**Mục tiêu**
1. Chia lượt: dừng sạch theo yêu cầu (`--max-runs`, `--time-limit`, file `STOP`, Ctrl+C) rồi chạy tiếp bằng đúng lệnh cũ.
2. Checkpoint theo epoch cho mọi run train ở stage 03 (RNN, LSTM, GRU-multi, GNN+GRU và ablation), để ngắt giữa chừng chỉ mất tối đa một epoch.
3. Mỗi stage 00-06 có một file HTML riêng, có biểu đồ, tự cập nhật khi stage đang chạy, chốt kết quả khi xong; thêm một `index.html` liên kết các trang.
4. Trang stage 03 có bảng "một seed so với nhiều seed" làm dẫn chứng.

**Không mục tiêu**
- Không đưa simulator (stage 04-05) lên GPU; không checkpoint trạng thái giữa chừng của một run mô phỏng (mất tối đa khoảng 20 phút mỗi run bị ngắt cứng, và không mất gì nếu dừng bằng STOP hoặc `--time-limit`).
- Không đổi `sim.max_workers` (người dùng chưa chọn).
- Không đổi nội dung report stage 06 (`report.html`), chỉ liên kết tới nó.
- Không chạy server nào; không dùng CDN.

**Phản mục tiêu (thất bại dù chạy được)**
- Run resume cho kết quả khác run chạy liền mạch (ngoài sai số số học GPU).
- Sinh trang HTML làm stage chậm đi đáng kể hoặc làm stage lỗi.
- Đụng vào kết quả hoặc hash của các run đã `DONE`.

## 3. Ràng buộc

- Python, Windows, subprocess spawn; mọi hằng số lấy từ `configs/default.yaml` qua `wa.config`.
- Stage 05 của budget B đang chạy (194/281 spec ở log gần nhất): **không sửa `wa/sim/` và `wa/sched/` cho đến khi nó dừng**. Phần cần sửa trong `wa/sim/experiments.py` (chỉ thêm tham số dừng cho `run_specs`) làm sau cùng.
- Trang HTML chỉ đọc file kết quả; không ghi vào thư mục kết quả của stage khác.
- Theo quy ước hiện có của repo: docstring, log và thông báo bằng tiếng Việt.

## 4. Các cách đã cân nhắc

**Về chia lượt và checkpoint** (người dùng đã chọn hướng 2):
1. Chỉ chia lượt (dừng ở ranh giới run): nhỏ, nhưng tắt máy đột ngột vẫn mất run dở.
2. **Chia lượt + checkpoint epoch cho stage 03 (đã chọn):** xử lý phần train dài; stage 04-05 chỉ mất tối đa khoảng 20 phút mỗi run nếu bị ngắt cứng.
3. Hướng 2 + checkpoint trạng thái simulator: mất mát về 0 nhưng rủi ro lệch kết quả đã hash-check.

**Về trang HTML động** (người dùng đã chọn cách 1):
1. **Trang tĩnh tự làm mới (đã chọn):** dữ liệu nhúng trong file, biểu đồ SVG, `run_all` dựng lại trang mỗi 15 giây khi stage chạy.
2. Dashboard chạy bằng server cục bộ: cần thêm tiến trình, tắt là mất.
3. Chart.js qua CDN: cần mạng, không còn là file độc lập.

**Về GPU:** stage 03 đã dùng GPU khi có CUDA (`wa/env.py:get_device`). Stage 04-05 là vòng mô phỏng tuần tự bằng numpy; không đưa lên GPU (xem Không mục tiêu).

## 5. Thiết kế

### 5.1 Dừng sạch và chia lượt

- Điều kiện dừng: (a) file `results/<budget>/STOP` tồn tại; (b) `--time-limit` (giây) hết; (c) `--max-runs N` đã chạy đủ N run mới trong lần gọi này; (d) Ctrl+C (SIGINT) được bắt thành dừng sạch.
- Chỗ kiểm tra: ranh giới giữa các run ở mọi stage có nhiều run (03, 04, 05) và **cuối mỗi epoch** khi train ở stage 03. Dừng ở cuối epoch thì state đã lưu, nên dừng bằng `--time-limit` hay STOP không mất công.
- Cơ chế: module mới `wa/stop.py` với `StopCondition` (đọc STOP file, deadline, bộ đếm run) truyền xuống bằng tham số tuỳ chọn. `run_all.py` nhận `--time-limit`, `--max-runs` và chuyển cho stage script qua dòng lệnh; STOP file được mọi tiến trình đọc trực tiếp từ đĩa.
- Stage dừng sớm thoát với mã riêng `75` (`EX_TEMPFAIL`). `run_all` coi đó là "dừng chủ động": không ghi `DONE`, không báo lỗi, ghi vào `progress.log` số run đã xong / còn lại và in dòng "chạy lại đúng lệnh cũ để tiếp tục", rồi thoát với mã 0. Stage 03 dừng sớm thì bỏ qua bước `build_summary`.
- Stage 04-05: `run_specs` (trong `wa/sim/experiments.py`) nhận `stop: StopCondition | None`; khi dừng thì không nộp spec mới, chờ các spec đang chạy xong rồi trả về cờ "chưa hết". **Sửa file này làm sau cùng, khi stage 05 không còn chạy.**

### 5.2 Checkpoint epoch (stage 03)

- `train_loop` (`wa/train/trainer.py`) nhận tham số tuỳ chọn `state_path` và `stop`. Cuối mỗi epoch ghi một file trạng thái gồm: `model.state_dict`, `optimizer.state_dict`, `hist`, `bad`, số epoch đã xong, và trạng thái RNG (random, numpy, torch CPU, torch CUDA). Ghi nguyên tử (viết ra `.tmp` rồi `os.replace`).
- Khi `stop` kích hoạt ở cuối epoch (sau khi đã lưu state), `train_loop` ném `StopRequested` thay vì trả `hist`: không nạp lại trọng số tốt nhất, không chạy bước dự báo, và `run_once` để nguyên thư mục run, không ghi `DONE`. Stage script bắt ngoại lệ này và thoát mã 75.
- Khi gọi, nếu `state_path` tồn tại thì nạp lại và tiếp tục từ epoch kế tiếp; trọng số tốt nhất vẫn nằm ở `ckpt_path` như hiện nay. Nếu không có thì chạy như cũ.
- Run train được bọc bởi `run_once`; thêm tham số `resumable` để run dở **không bị xoá** khi thư mục có file trạng thái hợp lệ (xoá như cũ nếu không có). Run `DONE` vẫn bị bỏ qua. Sau khi run xong, file trạng thái và file tạm bị xoá.
- RNN/LSTM train từng channel riêng (`_train_rnn`): lưu trọng số mỗi channel đã xong (`net_c{c}.pt`) và bỏ qua channel đó khi resume; channel đang dở dùng `state_path` riêng theo channel.
- Mỗi epoch ghi thêm `history_partial.json` (loss, val MAE theo epoch) để trang HTML vẽ đường học khi run còn dở; `history.json` cuối run giữ nguyên.
- Tính tái lập: với CPU, run bị ngắt rồi resume phải cho `history` và `predictions.npz` trùng với run liền mạch (so bằng test). Trên GPU chấp nhận sai số số học nhỏ.

### 5.3 Trang HTML theo dõi từng stage

- Module mới `wa/report/stage_pages.py`, hàm `write_stage_page(stage, cfg, status)`; vị trí đầu ra `results/<budget>/pages/NN.html` (NN = 00..06) và `results/<budget>/pages/index.html`.
- `run_all.run_stage` đổi `subprocess.run` thành `Popen`; trong lúc chờ, cứ 15 giây gọi `write_stage_page(..., status="running")`; khi xong gọi với `done`, `stopped` hoặc `failed`. Mọi lỗi sinh trang bị bắt và ghi log, không làm hỏng stage.
- Mỗi trang có thẻ `<meta http-equiv="refresh" content="15">` chỉ khi `status = running`; trang chốt không còn refresh. Trang tự chứa (CSS, SVG inline), biểu đồ do Python sinh SVG có `<title>` làm tooltip khi rê chuột; không cần JS.
- Nội dung chung mọi stage: trạng thái, thanh tiến độ (số run xong / tổng), ETA, thời gian đã chạy, thời điểm cập nhật, danh sách file output kèm đường dẫn và kích thước, liên kết tới trang trước/sau và index.
- Nội dung riêng:

| Stage | Biểu đồ và bảng |
|---|---|
| 00 | Thời gian ước lượng theo stage (cột), môi trường, cảnh báo RAM/GPU |
| 01 | Số máy, số bin, tỉ lệ coverage, khoảng split fit/val/cal/test |
| 02 | Số snapshot theo `edge_set`, dung lượng |
| 03 | Đường val MAE theo epoch của run đang chạy và các run xong; MAE từng model `mean ± std` kèm chấm từng seed; **bảng seed** (xem 5.4); bảng đối chiếu bài gốc |
| 04 | Biểu đồ Pareto (overload_80 theo util), trọng số `w` và `τ` được chọn mỗi nguồn dự báo |
| 05 | Các metric theo policy `mean ± std`, so với Least-Loaded và Perfect-B |
| 06 | Liên kết tới `report.html` và `summary.md`, các kết luận chính |

### 5.4 Dẫn chứng một seed so với nhiều seed (trang stage 03)

Với mỗi cặp (horizon h, kênh c): bảng gồm MAE `mean ± std` qua seed của từng model, số seed mà model đó thắng RNN-paper, khoảng cách trung bình (gap) so với RNN-paper, và tỉ số `|gap| / std seed của RNN-paper`; tô nhãn "1 seed có thể sai" khi tỉ số < 2. Số liệu B hiện có (ví dụ CPU 5 phút `gnn_gru` 4,110 ± 0,036 so với `rnn_paper` 4,259 ± 0,074, thắng 5/5; còn CPU 15 và 30 phút gap nhỏ hơn std seed) là trường hợp mẫu. Kiểm định Wilcoxon/DM trong stage 03 trung bình qua seed nên không đo biến thiên giữa seed; trang nêu rõ điều này.

### 5.5 Đối chiếu bài gốc (trang stage 03)

Bài gốc (Yun Zi 2024) chỉ công bố một cặp số cho RNN (MAE 0,190, RMSE 0,250, thang Min-Max, không ghi horizon), còn dự báo một chuỗi trung bình toàn cụm, nên spec §4.7 quy định chỉ so thứ hạng model. Trang hiển thị: bảng tái tạo bài gốc (đọc `../results/pattern_summary.csv`: Model | MAE bài báo | MAE tái tạo | RMSE bài báo | RMSE tái tạo), thứ hạng model theo bài gốc và theo dự báo từng máy cạnh nhau, và ghi chú rõ lý do không so độ lớn. Stage 04-05 không có đối chiếu bài gốc (bài không làm scheduling); so với Least-Loaded và Perfect-B (đồng ý của người dùng 2026-12-03).

## 6. Kiểm thử và xác minh

- Unit test trainer (CPU, dữ liệu tổng hợp nhỏ): train liền mạch so với train bị dừng giữa chừng rồi resume cho `hist` và trọng số trùng nhau; resume sau khi file trạng thái hỏng thì chạy lại từ đầu.
- Test `StopCondition`: STOP file, `--max-runs`, `--time-limit`; stage thoát mã 75 và `run_all` không ghi `DONE`.
- Test `run_once(resumable=True)`: giữ lại run dở có state, xoá run dở không có state.
- Test trang HTML: sinh được cho từng stage từ `results/smoke/`, hợp lệ khi thiếu dữ liệu (stage chưa chạy), có `refresh` khi running và không có khi done.
- Chạy lại smoke (`run_all --budget smoke`) và mở các trang để kiểm tra bằng mắt; không chạm vào `results/B/`.

## 7. Để người xây dựng quyết định

- Tên và bố cục chi tiết của file trạng thái trong thư mục run; thời gian làm mới (mặc định 15 giây).
- Bảng màu, kiểu biểu đồ cụ thể (miễn là SVG inline, đọc được ở chế độ sáng).
- Thứ tự cài đặt: nên làm theo thứ tự trainer, stop/run_all, trang HTML, rồi cuối cùng `run_specs` (sau khi stage 05 dừng).

## 8. Những lựa chọn do tác giả đặt (cần người dùng kiểm tra)

- Mã thoát `75` cho "dừng chủ động".
- Đặt trang ở `results/<budget>/pages/` thay vì trong `stages/NN/` (vì marker stage 01-02 nằm trong `cache/`).
- Dùng `<meta refresh>` thay cho JS để trang vẫn hoạt động khi mở bằng `file://`.
- Ngưỡng tỉ số 2 cho nhãn "1 seed có thể sai".
- Trang stage 05 chỉ hiển thị `mean ± std`; kiểm định ý nghĩa (bootstrap) vẫn nằm ở report stage 06.
