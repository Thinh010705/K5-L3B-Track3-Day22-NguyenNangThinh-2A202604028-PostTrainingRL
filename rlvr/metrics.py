"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if (type(n) is not int or type(c) is not int or type(k) is not int
            or n < 1 or not 0 <= c <= n or not 1 <= k <= n):
        raise ValueError("n, c hoặc k ngoài miền")
    if n - c < k:
        return 1.0
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if (not isinstance(a, dict) or not isinstance(b, dict)
            or not isinstance(families, dict) or not a
            or a.keys() != b.keys() or a.keys() != families.keys()
            or type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("Đầu vào bootstrap không hợp lệ")
    if any(not isinstance(task_id, str) or not task_id for task_id in a):
        raise ValueError("ID bootstrap không hợp lệ")
    grouped = defaultdict(list)
    for task_id in sorted(a):
        left, right, family = a[task_id], b[task_id], families[task_id]
        if (type(left) not in (int, float) or not math.isfinite(left)
                or type(right) not in (int, float) or not math.isfinite(right)
                or not isinstance(family, str) or not family):
            raise ValueError("ID, giá trị hoặc family không hợp lệ")
        grouped[family].append(left - right)

    ordered = [grouped[family] for family in sorted(grouped)]
    size = len(a)
    estimate = sum(sum(group) for group in ordered) / size
    rng = random.Random(seed)
    samples = []
    for _ in range(iters):
        total = 0.0
        for group in ordered:
            total += sum(group[rng.randrange(len(group))] for _ in group)
        samples.append(total / size)
    samples.sort()
    return (estimate, samples[math.ceil(0.025 * iters) - 1],
            samples[math.ceil(0.975 * iters) - 1])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if (not isinstance(k_list, (list, tuple))
            or any(type(k) is not int or k < 1 for k in k_list)
            or len(set(k_list)) != len(k_list) or not isinstance(rows, list)):
        raise ValueError("rows hoặc k_list không hợp lệ")
    if not rows:
        return {}

    by_pair = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Dòng completion không phải dict")
        checkpoint, family, task_id = (row.get(key) for key in
                                       ("checkpoint", "family", "id"))
        if (any(not isinstance(value, str) or not value
                for value in (checkpoint, family, task_id))
                or type(row.get("sample_idx")) is not int or row["sample_idx"] < 0
                or any(type(row.get(key)) is not bool
                       for key in ("greedy", "formatted", "truncated"))
                or type(row.get("correct")) is not int or row["correct"] not in (0, 1)
                or type(row.get("length")) is not int or row["length"] < 0):
            raise ValueError("Schema completion không hợp lệ")
        by_pair[checkpoint, task_id].append(row)

    for pair_rows in by_pair.values():
        if (len({row["family"] for row in pair_rows}) != 1
                or len({row["sample_idx"] for row in pair_rows}) != len(pair_rows)
                or sum(row["greedy"] for row in pair_rows) != 1):
            raise ValueError("Mỗi checkpoint/ID cần một họ, một greedy và sample_idx riêng")
        ordinary = sum(not row["greedy"] for row in pair_rows)
        if ordinary < 1 or any(k > ordinary for k in k_list):
            raise ValueError("Không đủ mẫu thường cho pass@k")

    def summary(pairs):
        """Gộp một tập cặp checkpoint/ID thành các chỉ số yêu cầu."""
        all_rows = [row for pair_rows in pairs for row in pair_rows]
        greedy_rows = [row for row in all_rows if row["greedy"]]
        result = {}
        for k in k_list:
            result[f"pass_at_{k}"] = sum(
                pass_at_k(sum(not row["greedy"] for row in pair_rows),
                          sum(row["correct"] for row in pair_rows if not row["greedy"]), k)
                for pair_rows in pairs
            ) / len(pairs)
        result["greedy_accuracy"] = sum(row["correct"] for row in greedy_rows) / len(greedy_rows)
        result["format_rate"] = sum(row["formatted"] for row in all_rows) / len(all_rows)
        result["truncation_rate"] = sum(row["truncated"] for row in all_rows) / len(all_rows)
        result["mean_length"] = sum(row["length"] for row in all_rows) / len(all_rows)
        return result

    checkpoints = sorted({checkpoint for checkpoint, _ in by_pair})
    result = {}
    for checkpoint in checkpoints:
        pairs = [pair_rows for (name, _), pair_rows in by_pair.items() if name == checkpoint]
        families = sorted({pair_rows[0]["family"] for pair_rows in pairs})
        by_family = {
            family: summary([pair_rows for pair_rows in pairs
                             if pair_rows[0]["family"] == family])
            for family in families
        }
        result[checkpoint] = summary(pairs) | {"by_family": by_family}
    return result
