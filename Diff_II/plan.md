# Kế hoạch chờ duyệt
1. Tạo project, môi trường, cấu hình, CLI và artifact root riêng. Chỉ đọc split, E1, init, kết quả và SD snapshot đã khóa. Xác nhận hash, version và quyền ghi độc lập.
2. Kiểm thử dữ liệu và đối chiếu classifier bằng fixture, smoke test train-only hai lớp, đo thời gian và bộ nhớ trước chạy đầy đủ.
3. Học concept và lập suffix bank độc lập. Sau khi khóa concept tạo inversion pool. Khi cả hai sẵn sàng sinh ảnh, kiểm provenance và xem mẫu cố định, không lọc theo độ đẹp.
4. Khóa manifest, chạy ba classifier độc lập rồi test checkpoint đã chọn. Tổng hợp kết quả và chi phí theo giai đoạn. Ghi model GPU/MIG, GPU-hours, elapsed, peak VRAM, dung lượng, lần thử lại và chi phí dùng chung. Không gộp queue wait vào GPU-hours.
5. Khối lượng dự kiến 70,000 lượt ảnh học concept, 39,978 caption, 5,250 bước inversion và 21,000 bước denoise có CFG, 60 classifier epochs. Chưa đo giờ UIT.

## Nguồn
https://arxiv.org/pdf/2408.16266

https://openaccess.thecvf.com/content/CVPR2025/supplemental/Wang_Inversion_Circle_Interpolation_CVPR_2025_supplemental.pdf

https://github.com/HKUST-LongGroup/Diff-II

Diff-II commit 30243b1198126272dbc16015061750f152cb9c59, get_inversion.py, interpolation_le.py, train_classifier_imb.py, scripts/run.sh.
Appendix A.4 dẫn https://github.com/Zhicaiwww/Diff-Mix/tree/a81337b1492bcc7f7a8a61921836e94191a3a0ef — scripts/finetune_imb.sh, train_lora.py, dataset/instance/cub.py.

## Bảng quyết định cấu hình

| Tham số | Tham chiếu | Đề xuất GeoGuessr |
|---|---|---|
| Nền diffusion | Diff-II dùng SD 1.5 | Cùng revision với Geo-DiSC-DS |
| Concept | Diff-Mix imbalanced, 1 token/lớp, LoRA rank 10 dùng chung | 124 token, 1 LoRA, chỉ train thật |
| Tối ưu | 35k updates, batch 2 mỗi thiết bị, LR 5e-5 cho TI và LoRA, constant | Một GPU, batch 2, seed 42, không warmup |
| Hình học | Diff-Mix học 224 vuông có flip, Diff-II inversion 512 vuông | Fit 896×384, không flip, giữ toàn cảnh |
| Inversion | Appendix A.4 ghi 25, get_inversion.py mặc định 200 | 25 bước, CFG 1 |
| Circle | Appendix A.1, Eq. (A5), rand_slerp | Toàn vòng, lấy lại cặp được phép, cấm tự ghép |
| Denoising | DDIM 25, CFG 7.5, long-tail s=1 | Theo code, suffix 25/25 bước |
| Dữ liệu sinh | Paper §4.2 sinh 5n, xác suất thay thế 0.5, dùng noise nếu n=1 | Cộng 4n nếu 2≤n<20, không thay mẫu |
| Classifier | Paper dùng ResNet-50 224 | EfficientNet-B0 896×384 theo benchmark đích |

## Thống kê split đã đối chiếu trên UIT

| n train | Lớp | Train thật | Ảnh sinh Diff-II | Lớp có test | Ảnh test |
|---|---:|---:|---:|---:|---:|
| 1 | 19 | 19 | 0 | 6 | 6 |
| 2–4 | 2 | 6 | 24 | 2 | 2 |
| 5–9 | 8 | 59 | 236 | 8 | 8 |
| 10–19 | 11 | 145 | 580 | 11 | 18 |
| 20–99 | 36 | 2087 | 0 | 36 | 268 |
| ≥100 | 48 | 37662 | 0 | 48 | 4710 |

Các lớp có n_train=1 mà Geo-DiSC-DS vẫn sinh ảnh gồm Bermuda, Iraq, Martinique, Monaco, Myanmar và Paraguay. Không phân bổ lại 24 ảnh chênh lệch. Xem [bảng từng lớp](classes.csv), [đặc tả](spec.md) và [công việc](tasks.md).
