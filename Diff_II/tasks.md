# Công việc sau duyệt
- [ ] T01 Khóa input và môi trường. Kiểm tra toàn bộ 124 dòng classes.csv, từ chối split sai và nguồn synthetic.
- [ ] T02 Sau T01, kiểm tra chỉ token mới và LoRA thay đổi, resume giữ RNG và sampler.
- [ ] T03 Sau T01, khóa suffix bank và nguồn caption train-only.
- [ ] T04 Sau T02, kiểm 210 inversion và round-trip hình học, đối chiếu scheduler.
- [ ] T05 Sau T03/T04, kiểm công thức A5, cặp khác ID cùng lớp, góc suy biến, San Marino chỉ 1 cặp, không có n=1, đủ 840 ảnh và resume không trùng.
- [ ] T06 Sau T01, xác minh classifier độc lập khớp preprocessing, init, lịch LR, chọn epoch và metric kể cả FP từ ngoài nhóm.
- [ ] T07 Sau T05/T06, khóa train 42,331, train và infer cho 3 seed, kiểm evaluation locks.
- [ ] T08 Sau T07, so nhóm chung và toàn tail, kiểm số liệu từng seed, sample SD và chi phí, nêu dữ liệu đối chứng còn thiếu.
