# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | _(điền)_ |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | _(điền)_ |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Trên dev (160 bài, 4 mẫu thường/bài; nguồn `results/dev.json`), pass@1 của base/GRPO/DAPO lần lượt là 0.5546875/0.9765625/0.9875; pass@4 là 0.8125/1.0/1.0. Δ pass@1 so với base: GRPO 0.421875, CI 95% [0.3765625, 0.4671875]; DAPO 0.4328125, CI [0.3890625, 0.475]. Trước held-out, chọn ngưỡng trong `ACCEPTANCE.yaml`: Δ pass@1 ≥ 0.05, cận dưới CI > 0, Δ pass@4 ≥ 0.03, format rate ≥ 0.95, và không họ nào giảm pass@1 quá 0.05. Các ngưỡng đòi cải thiện có ý nghĩa thực tế, bằng chứng CI dương, giữ định dạng và không làm hại một họ bài. Quyết định cuối, lỗi theo ID và giới hạn sẽ bổ sung sau khi chạy held-out. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | _(điền)_ |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.
