# chuyenDe

Mã nguồn các thực nghiệm chuyên đề về dự báo tải và lập lịch trên Alibaba Cluster Trace v2018.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `alibaba_experiment/` | Thực nghiệm RNN/LSTM/MLP/SVR/DTR dự báo tải toàn cụm (xem README bên trong) |
| `alibaba_experiment/workload_aware/` | Pipeline dự báo GNN+GRU và lập lịch MOMS có nhận biết workload (stage 01-05, simulator, báo cáo HTML) |

## Dữ liệu

Dữ liệu trace Alibaba (khoảng 8 GB) và các file cache/checkpoint **không** nằm trong repo
(xem `.gitignore`). Tải trace riêng và đặt vào thư mục `data/` cục bộ; riêng
`alibaba_experiment` tự lấy dữ liệu qua `datacentertracesdatasets`.

## Chạy nhanh

```
cd alibaba_experiment
pip install -r requirements.txt
python reproduce_pattern.py
```

Chi tiết từng thí nghiệm và kết quả đã chạy sẵn: `alibaba_experiment/README.md` và `alibaba_experiment/results/`.
