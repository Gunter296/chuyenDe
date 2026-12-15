# Nhóm 5 – Dự báo tải đám mây bằng RNN (Yun Zi, 2024)

Cần Python 3.10 trở lên, chạy trên CPU, không cần GPU.

## Cấu trúc

| Thư mục / file | Nội dung |
|---|---|
| `data/alibaba_machine_usage_300s.csv` | Alibaba Cluster Trace v2018, bảng `machine_usage` gộp theo cụm, bước 5 phút (2.243 dòng; cột `cpu_util_percent`, `mem_util_percent`, `net_in`, `net_out`, `disk_io_percent`) |
| `demo/` | Code demo: 5 mô hình SVR, DTR, MLP, LSTM, RNN, so sánh với Bảng 1 của bài báo |
| `train_alibaba/` | Code train và đánh giá 5 mô hình trên Alibaba Cluster Trace v2018, các thử nghiệm độ nhạy và chuyển giao |

## Chạy demo

Windows (PowerShell hoặc cmd), trong thư mục `demo`:
```
py -m pip install -r requirements.txt
py demo.py
```
Linux/macOS: `pip install -r requirements.txt` rồi `python demo.py`, hoặc `./run_demo.sh`.

Chạy 5 seed mất khoảng 4–5 phút. Kết quả lưu trong `demo/results/`: `fig2_ket_qua.png` (MAE, RMSE so với bài báo), `fig3_du_bao.png` (đường dự báo), `ket_qua_tong_hop.csv`.

## Chạy train trên Alibaba

Trong thư mục `train_alibaba`:
```
py -m pip install -r requirements.txt
py reproduce_pattern.py      # thí nghiệm chính, khoảng 2 phút
py transfer.py               # train trên Alibaba, áp dụng cho Google 2019 và Azure v2, khoảng 4 phút
```
Dữ liệu được tải tự động qua gói `datacentertracesdatasets` (cùng nội dung với `data/alibaba_machine_usage_300s.csv`). Các script khác và kết quả đã chạy: xem `train_alibaba/README.md` và `train_alibaba/results/`.

## Nguồn dữ liệu

- Alibaba Cluster Trace v2018: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018
- Gói `datacentertracesdatasets` 0.3.3: https://pypi.org/project/datacentertracesdatasets/
