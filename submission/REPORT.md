# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | _(điền)_ |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | _(điền)_ |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Xem mục 4 bên dưới. Nguồn: `results/dev.json`, `results/protocol.json`, `results/metrics.json`. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | _(điền)_ |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

## 4. Đánh giá và quyết định

Trên **dev** có 160 bài và 4 mẫu thường cho mỗi bài; kết quả trong `results/dev.json`. Trước khi chạy held-out, commit `beac037` đã khóa năm ngưỡng trong `ACCEPTANCE.yaml` và `results/protocol.json`: Δ pass@1 ≥ 0.05, cận dưới CI 95% của Δ pass@1 > 0, Δ pass@4 ≥ 0.03, format rate ≥ 0.95, và mức giảm pass@1 của từng họ so với base không quá 0.05. Các ngưỡng yêu cầu cải thiện thực tế, CI dương, đầu ra đúng định dạng và không làm hại một họ bài quá 5 điểm phần trăm. Trên dev, pass@1 của base/GRPO/DAPO lần lượt là 0.5546875/0.9765625/0.9875; pass@4 là 0.8125/1.0/1.0. Cận dưới CI của Δ pass@1 so với base lần lượt là 0.3765625 (GRPO) và 0.3890625 (DAPO).

Trên **held-out** có 200 bài thuộc hai họ chưa train, 4 mẫu thường và một mẫu greedy cho mỗi bài; nguồn `results/metrics.json`:

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format rate | Δ pass@1 so với base, CI 95% |
|---|---:|---:|---:|---:|---|
| Base | 0.5325 | 0.8600 | 0.5600 | 0.9960 | mốc so sánh |
| GRPO | 0.9425 | 0.9950 | 0.9900 | 0.9880 | +0.4100 [0.3700, 0.44875] |
| DAPO | 0.9600 | 0.9950 | 0.9900 | 0.9950 | +0.4275 [0.3875, 0.4675] |

Cả GRPO và DAPO đều qua năm ngưỡng đã khóa. `results/metrics.json` quyết định **ACCEPT_DAPO** vì DAPO có Δ pass@1 lớn hơn. DAPO hơn GRPO 0.0175 ở pass@1, nhưng CI 95% của chênh lệch này là [-0.0025, 0.0375], nên chưa đủ bằng chứng để khẳng định DAPO tốt hơn GRPO một cách ổn định. Trong `results/metrics.json`, bài `two_channels-0000`, mẫu thường `sample_idx=0` của base có đáp án đúng 619 nhưng completion kết thúc bằng `Đáp số: 615`: một lỗi tính toán cụ thể.

CI ghép cặp và phân tầng theo họ ở đây chỉ phản ánh biến thiên khi lấy mẫu lại 200 bài held-out của hai họ này; nó không bao phủ dịch chuyển dữ liệu sang họ hoặc cách viết bài toán khác. GRPO và DAPO đồng thời khác nhau về pool train, Clip-Higher, cách gộp loss, phạt độ dài và Dynamic Sampling, nên chênh lệch của chúng không thể quy cho riêng một thành phần. Cần ablation giữ các yếu tố còn lại cố định để xác định nguyên nhân.
