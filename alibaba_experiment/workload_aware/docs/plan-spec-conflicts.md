# Mâu thuẫn giữa plan và spec — nhật ký quyết định

Plan: `docs/plans/2026-11-29-workload-aware-forecast-scheduling-plan.md`
Spec: `docs/specs/2026-11-28-workload-aware-forecast-scheduling-design.md` (v4)

Mỗi mục ghi: chỗ mâu thuẫn, quyết định, ai quyết, và việc cần cập nhật spec sau khi xong.
Cột "Spec cần sửa" sẽ được áp dụng vào spec sau khi mọi task hoàn thành và review ổn.

| # | Task | Mâu thuẫn | Quyết định | Người quyết | Spec cần sửa |
|---|------|-----------|-----------|-------------|--------------|
| 1 | 1 | Tên cột `machine_usage`: tài liệu ghi `mpki`, header thật của `machine_usage_bigger` là `mkpi` (container_usage vẫn `mpki`). | Dùng header thật `mkpi` cho machine_usage. | Coordinator (reviewer xác nhận với file thật) | §2: ghi rõ tên cột `mkpi` cho machine_usage. |
| 2 | 3 | §5.2c: $c_{j,b}$ với instance mới ($e=0$) chia cho $S(0)=P(D>0)<1$ → thổi phồng tải kỳ vọng (ví dụ 0,0333 thay vì 0,0167), trái với câu "cùng đơn vị với ov/300 (§6.2)". | $e=0$: mẫu số 1 ($S(0^-)$), tức $c=\frac{1}{300}\int S(u-t)\,du$; $e>0$: giữ $S(e)$. | Người dùng (2026-11-29) | §5.2c: tách trường hợp $e=0$ dùng mẫu số 1. |
| 3 | 3 | Điền `plan_cpu/plan_mem` thiếu bằng median toàn trace → rò rỉ vào $\Gamma$, $q_{cpu}$ (phải fit < fit_end). | Median chỉ tính trên instance có start < fit_end_s. | Coordinator (theo Global Constraints) | §4.1/§5.3: ghi rõ imputation chỉ dùng fit. |
| 4 | 7 | DM test: spec ghi "Newey–West" nhưng hiệu chỉnh HLN gốc suy ra cho cửa sổ chữ nhật. | Giữ Newey–West (Bartlett) + HLN theo chữ spec. | Coordinator | §4.7: ghi rõ kernel Bartlett, lag h−1. |
| 5 | 8 | Brief bỏ sót MAE-new trong danh sách summary, spec §4.7 định nghĩa nó. | Bổ sung `mae_new.csv` ($n_{new}>0$ tại bin gốc k). | Coordinator (spec là chuẩn) | Không cần (spec đã có); plan nên bổ sung. |
| 6 | 8 | F-A/F-B: spec §4.7 nói trung bình 5 seed, nhưng ablation chỉ có 3 seed. | So cặp trên seed chung (ablation vs rnn_paper trên seed 0–2). `lstm_paper` không thuộc F-A. | Coordinator | §4.7/D17: ghi rõ ghép cặp theo seed chung và thành phần F-A. |
| 7 | 9 | Số vector residual cho OR: §5.3 (dòng ~417) ghi n=2000; §12 (dòng ~674) và plan ghi n=256. | Dùng `n_residual = 256`. | Coordinator (plan là nguồn hằng số) | §5.3: đổi n=2000 thành 256 cho thống nhất. |
| 8 | 10 | Rule 3 của plan (hoàn thành giữa bin → trừ hết đóng góp khỏi I) làm Full Oracle mất tải thật, không còn là cận trên (§5.4 "cpu_avg/96 · ov/300 thật"). | Full Oracle: khi hoàn thành chỉ bỏ khỏi tập đang chạy, không trừ I. | Người dùng (2026-11-29) | §5.4: ghi rõ luật cập nhật cho Oracle. |
| 10 | 12 | §12.1 và plan ghi "11 policy" nhưng danh sách chỉ có 10 (4 baseline + MOMS×5 nguồn + Full Oracle); §5.4 cũng 10. Số run 110/132 không khớp. | 10 policy: main 100, robustness 120, scalability theo 10 policy. | Người dùng (2026-11-29) | §12.1 (và mọi chỗ ghi "11 policy"): sửa thành 10, cập nhật số run. |
| 9 | 10 | Rule 3 cũng trừ phần tải đã thực sự chạy trong bin cho BF/LL/MOMS (thông tin hợp lệ theo §5.1). | Khi hoàn thành tại $t_c$ trong bin k: h=1 thay bằng phần đã chạy $\rho_\tau r_{cpu}(t_c-\max(300k,t_{place}))/300$; h≥2 → 0. | Người dùng (2026-11-29) | §5.1/§5.4: thêm luật cập nhật I khi hoàn thành. |
