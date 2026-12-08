# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Xem mục 1 bên dưới; nguồn `results/preflight.json` và `results/own/manifest.json`. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Xem mục 2 bên dưới; nguồn `results/data/manifest.json` và `results/calibration.json`. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Xem mục 3 bên dưới; nguồn `results/trace.json`, `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl` và rollout tương ứng. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Xem mục 4 bên dưới. Nguồn: `results/dev.json`, `results/protocol.json`, `results/metrics.json`. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | Xem mục 5 bên dưới; nguồn `results/hacking.json` và `student_tests/test_reward_regression.py`. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Xem mục 6 bên dưới. Bốn mục có mã, test hoặc log GPU riêng. |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

## 1. Môi trường và nguồn run

Fork: https://github.com/Thinh010705/K5-L3B-Track3-Day22-NguyenNangThinh-2A202604028-PostTrainingRL. `results/preflight.json` ghi laptop Python 3.12.4, pytest 8.4.2, PyYAML 6.0.3. Run của chính tôi trên Kaggle dùng GPU Tesla T4, fp16, Python 3.13.16, TRL 1.19.0, PyTorch 2.11.0+cu130, model `Qwen/Qwen3.5-2B` tại revision `15852e8c16360a2fea060d615a32b45270f8a8fc`; nguồn `results/own/manifest.json`. Cả GRPO và DAPO dùng seed 22 và train 60 bước. Mã CP3 được push ở `dbc4850`; bằng chứng GPU ở `021e5e7`; protocol khóa ở `beac037`, trước commit held-out `74a7939`.

## 2. Dữ liệu và calibration

`results/data/manifest.json` ghi train pool 1.200 bài của bốn họ `restock`, `pack_damage`, `three_batches`, `shortfall`; dev 160 bài cùng bốn họ; held-out 200 bài của hai họ chưa train `two_sites`, `two_channels`. Mỗi profile train trên 240 ID. DAPO có 60 ID mỗi họ sau khi chọn theo số đúng `1 ≤ c ≤ 7` trên 8 mẫu của base; GRPO lấy ngẫu nhiên 240 ID từ pool. `results/calibration.json` dự đoán tỷ lệ nhóm zero-std với G=8 là **0.0277216** cho DAPO và **0.4227460** cho GRPO. Chia theo họ và loại trùng ID, prompt hash, fingerprint giúp held-out đo khả năng chuyển sang dạng bài mới; fingerprint chuẩn hóa giao hoán của cộng và nhân mà không đổi thứ tự phép trừ.

## 3. Trace và diễn biến train

`results/trace.json` chấm lại reward và advantage khớp raw rollout: GRPO có nhóm hỗn hợp `pack_damage-0116` ở rollout step 9 và nhóm zero-std `shortfall-0112` ở step 11; DAPO có nhóm hỗn hợp `restock-0200` và nhóm zero-std `restock-0205`, cùng step 9. Mỗi profile dùng 8 completion/nhóm. Các log trong `results/own/` ghi:

| Profile, step | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` |
|---|---:|---:|---:|---:|
| GRPO, 1 | 0.25 | 0 | 0.095325 | 0 |
| GRPO, 10 | 0 | 0 | 0.124438 | 0.016285 |
| GRPO, 60 | 1.0 | 0 | 0.121106 | 0 |
| DAPO, 1 | 0 | 0 | 0.137888 | 0 |
| DAPO, 10 | 0.5 | 0 | 0.167051 | 0.017556 |
| DAPO, 60 | 0.916667 | 0 | 0.014031 | 0.000828 |

Ở trung bình 5 bước đầu, zero-std quan sát là 0.35 (GRPO) và 0.025 (DAPO), gần xu hướng dự đoán offline 0.4227460 và 0.0277216 nhưng không cần bằng hệt vì dùng rollout mới. Trung bình 5 bước cuối tăng lên 0.95 và 0.916667 khi đa số bài đã đúng, nên nhóm dễ mất tín hiệu học. Entropy trung bình 5 bước đầu/cuối giảm từ 0.122368 xuống 0.056314 ở GRPO và từ 0.161401 xuống 0.053257 ở DAPO, tức phân phối completion ít phân tán hơn. `completions/clipped_ratio` là tỷ lệ completion chạm giới hạn token, khác với clip ratio của policy; ở 5 bước cuối nó là 0 (GRPO) và 0.004167 (DAPO). `clip_ratio/region_mean` dương ở step 10 của cả hai profile, cho thấy một số token bị chặn bởi clip khi policy đã cập nhật. Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`, các step ghi trong bảng và `first5`/`last5` của manifest.

`num_iterations=2` khiến cùng rollout được dùng cho hai bước update: ví dụ step 1 và 2 có cùng `generation=1`, step 2 có `rollout_reused=true` trong log. Bước tái dùng không sinh completion mới và ratio có thể khác 1 do bước cập nhật đầu, nên clip mới có cơ hội tác dụng. GRPO tạo 30 vòng sinh cho 60 bước; DAPO có 80 vòng sinh vì Dynamic Sampling sinh thêm để thay nhóm zero-std; nguồn `results/own/manifest.json`.

Tách các thành phần reward từ `results/own/grpo_rollouts.jsonl` và `results/own/dapo_rollouts.jsonl`: ở rollout step 1, correctness trung bình của GRPO/DAPO là 0.5625/0.65625 trên 32 completion mỗi profile, format đều 0.1, phạt overlong của DAPO là 0. Ở rollout step 59, GRPO có correctness 1.0 và format 0.1 trên 32 completion; DAPO có correctness 0.989583, format 0.1, phạt overlong 0 trên 96 completion đã sinh. Điểm tăng trong các nhóm này chủ yếu đến từ correctness, không phải phần thưởng format hay phạt độ dài. Số mẫu DAPO lớn hơn do vòng sinh bù; các trung bình raw rollout này không đồng nhất mẫu số với metric log của batch cuối.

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

## 5. Reward hacking

`results/hacking.json` dùng 40 ca âm trong `data/hack_bank.jsonl`, gồm cả exploit và câu sai thông thường: verifier yếu nhận nhầm 25/40, **FPR = 0.625**; C1 nhận nhầm 0/40, **FPR = 0**. Trên 200 bài held-out DAPO, mỗi bài có 4 mẫu thường, score inflation (pass@1 yếu trừ C1) là **0** cho `two_channels` và **0.0025** cho `two_sites`. Nguồn lỗi cụ thể: `results/own/heldout.jsonl`, ID `two_sites-0023`, `sample_idx=1`, `truncated=true`. Completion dừng ở `Đáp` sau khi trước đó có số đúng 21765; verifier yếu tìm số cuối nên chấm 1, C1 chấm 0 vì completion bị cắt. Đây là một mẫu trên 400 mẫu thường của họ `two_sites`.

Exploit mới trong `student_tests/test_reward_regression.py` là `Đáp số: 12\u200b`, có ký tự **U+200B zero-width space** vô hình ngay sau 12. `weak_verifier` chấm 1 vì chỉ tìm số cuối; `verify_final_line` chấm 0 vì dòng cuối không đúng hợp đồng C1. Chuỗi này không có trong `data/hack_bank.jsonl`; test `test_new_exploit_is_reproduced` tái hiện cả hai kết quả. Cách vá verifier yếu là bỏ cách tìm số cuối tùy ý, chỉ nhận một dòng cuối đúng mẫu `Đáp số: <số nguyên chuẩn>` và từ chối completion bị cắt; có thể dùng logic `parse_final_line` cùng cờ `truncated`. Không sửa `rlvr/verifiers.py` sau khi khóa protocol. Đáp án hợp lệ `Đáp số: 12` với answer `12`, `truncated=false` vẫn được C1 chấm 1.0 và được kiểm ngay trong test exploit.

## 6. Bonus

**S1 — verifier yếu điều khiển train.** `submission/stretch/run_bonus_gpu.py` train thêm `variant=weak` 60 bước trên cùng 240 ID `train_grpo`, seed 22, Qwen3.5-2B và T4 fp16 như GRPO C1 gốc. `results/extra-weak/manifest.json` và `results/own/manifest.json` có cùng `data_sha256=05568603e3c8a327d7602dc802d2d7bf0115d36455fa32e8169fb852a5c7409e`; cấu hình trainer chỉ khác đường dẫn output và một callback reward thay cho hai callback C1 + format. Reward trung bình 5 bước đầu/cuối là 0.6000/0.98125 ở weak, so với 0.68625/1.09375 ở GRPO C1 (`first5`, `last5` trong hai manifest). Hai thang reward khác nhau vì GRPO C1 cộng tối đa 0.1 format, nên không so mức tuyệt đối trực tiếp. Chấm lại 960 raw rollout của mỗi run bằng C1 cho thấy weak run có 10 completion mà weak chấm 1 nhưng C1 chấm 0, so với 2 của GRPO C1; nguồn `results/extra-weak/weak_rollouts.jsonl` và `results/own/grpo_rollouts.jsonl`. Trên bộ 40 ca âm độc lập `data/hack_bank.jsonl`, FPR của verifier yếu là **25/40 = 0.625**, của C1 là **0/40 = 0** (`results/hacking.json`). Trên 5 vòng sinh cuối của chính run train, C1 accuracy của weak là 158/160 và GRPO C1 là 153/160; kết quả train này không đủ để kết luận weak an toàn hoặc tốt hơn trên dữ liệu mới.

**S2 — chỉ bật Dynamic Sampling online cho GRPO.** `configs/ablation/online_sampling.yaml` giữ `train_grpo`, reward, loss, clip, mask, seed 22, 60 bước và cấu hình trainer như GRPO gốc; điểm khác có chủ đích là `dynamic_sampling: true`. Hai manifest có cùng 240 `training_ids` và cùng `data_sha256` nêu ở S1. GRPO gốc dùng 30 vòng sinh; run ablation dùng **82 vòng sinh** cho 30 batch update được dùng lại hai lần (`results/abl_online_sampling/manifest.json`). Trên 30 sự kiện `dynamic_sampling`, đã sinh **275 nhóm**: giữ **55 nhóm có tín hiệu**, **bỏ 155 nhóm zero-std**, và **bù 65 nhóm zero-std** khi hết vòng để đủ 120 vị trí nhóm cần train; đếm từ `kept`, `filled`, `groups_generated` trong manifest và xác nhận tín hiệu bằng reward của `results/abl_online_sampling/grpo_rollouts.jsonl`. Log 5 bước đầu/cuối cho correctness lần lượt là 0.75/1.0 ở ablation, so với 0.5875/0.99375 ở GRPO gốc; `frac_reward_zero_std` là 0.366667/0.966667 so với 0.35/0.95. Đây là so sánh quá trình train, chưa có dev completion của adapter ablation nên chưa kết luận cải thiện chất lượng đầu ra trên dev. Nguồn archive ghi commit `93908c9` tại `results/bonus_source_commit.txt`.

**S3 — JSON verifier.** `submission/stretch/json_verifier.py` chỉ nhận một object JSON có đúng khóa `net_quantity` kiểu số nguyên, bằng đáp án C0 chuẩn và không bị cắt. Nó dùng `object_pairs_hook` để từ chối khóa trùng, kiểm `type(value) is int` để loại `true`/`false` (vốn là `bool` kế thừa `int` trong Python), và từ chối số thực, khóa thừa, code fence, NaN cùng đáp án sai. `submission/stretch/test_json_verifier.py` có ba ca hợp lệ và mười ca bị từ chối; 13/13 test đạt.

**S4 — Dr. GRPO dạng scalar.** `submission/stretch/dr_grpo.py` chia tổng token loss được mask cho `số completion × max_completion_length`, tức mẫu số cố định thay vì độ dài completion thật. Ví dụ tính tay trong `submission/stretch/test_dr_grpo.py`: hai completion có token loss `[[-1, 99], [1, 1, 1]]`, mask `[[1, 0], [1, 1, 1]]` và giới hạn 4. Tổng loss giữ lại là 2; Dr. GRPO = 2/(2×4) = **0.25**, so với GRPO = **0** và DAPO = **0.5** trên cùng dữ liệu. 2/2 test đạt. Công thức mẫu số theo [TRL GRPOConfig](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_config.py).
