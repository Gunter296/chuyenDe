# Thực nghiệm RNN dự báo tải trên Alibaba Cluster Trace v2018

Dataset: Alibaba Cluster Trace v2018, bảng machine_usage, trung bình toàn cụm, lấy qua
`datacentertracesdatasets` 0.3.3 (`generation_strategy="real"`). Không cần tải file riêng.

## Cài đặt
pip install -r requirements.txt

## Thí nghiệm chính (Bảng 1, 2, Hình 1 của báo cáo) – khoảng 2 phút
python reproduce_pattern.py              # bộ nhớ + CPU, 20 epoch, 5 seed
python reproduce_pattern.py --epochs 15  # đổi ngân sách train

Điều kiện: SVR/DTR/MLP chỉ thấy bước hiện tại; SVR/DTR chọn tham số trên validation (10% cuối tập train);
MLP/LSTM/RNN cùng 20 epoch, Adam lr=1e-3, batch 32; RNN/LSTM cửa sổ 12 bước.

## Các thí nghiệm khác
| Script | Nội dung (mục trong báo cáo) |
|---|---|
| rnn_conditions.py + analyze_conditions.py | RNN vs LSTM theo cửa sổ và số epoch (mục 4, ~45 phút) |
| pattern_budget_k.py 1 / pattern_budget.py | Thứ hạng theo số epoch, mô hình tĩnh thấy 1 hoặc 12 bước (mục 5) |
| reproduce.py + analyze.py | Cấu hình chuẩn 200 epoch, mọi mô hình cửa sổ 12 (mục 5) |
| grid_search.py | 50 thiết lập: biến, bước thời gian, chuẩn hoá (mục 5) |

Kết quả đã chạy sẵn nằm trong results/.

## Thử nghiệm chuyển giao (transfer)

`python transfer.py` (~4 phút): train trên Alibaba v2018, áp dụng không train lại cho Google 2019 và Azure v2 (cùng gói datacentertracesdatasets). Kết quả: `results/transfer_summary.csv`.
