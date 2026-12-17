"""
ext3 - Điều kiện chỉ lộ mẫu (không có khóa): thay một lần thử bằng nhiều khóa ngẫu nhiên.

Với mỗi danh tính i, kẻ tấn công có mẫu T_i (tạo bằng khóa thật) và 158 embedding ứng viên.
Mỗi lần thử, kẻ tấn công bốc một khóa ngẫu nhiên khác, biến đổi toàn bộ ứng viên bằng khóa đó,
rồi xếp hạng ứng viên theo độ tương đồng với T_i. Khóa thật được dùng làm đối chứng.

Chỉ số: hạng trung bình (ngẫu nhiên thuần túy: (N+1)/2), tỷ lệ Rank-1 chặt (hòa tính là sai),
tỷ lệ nằm trong top-5%.
"""
import argparse
from pathlib import Path

import numpy as np

from common import (add_common_args, bio_bits, bio_key, load_lfw, make_keys, make_templates,
                    mean_template, print_table, rp_key, summarize, unit, write_csv)


def ranks_from_similarity(S):
    """S[i, j]: độ tương đồng giữa mẫu i và ứng viên j. Trả về (hạng trung bình, rank1 chặt)."""
    n = S.shape[0]
    diag = S[np.arange(n), np.arange(n)][:, None]
    greater = (S > diag).sum(axis=1)
    equal_other = (S == diag).sum(axis=1) - 1
    rank_avg = 1.0 + greater + 0.5 * equal_other
    rank1_strict = (greater + equal_other) == 0
    return rank_avg, rank1_strict


def similarity(method, T_stack, C, key):
    """Biến đổi ứng viên C bằng 'key' rồi tính S[i, j] với các mẫu T_stack."""
    if method == "rp":
        return T_stack @ unit(C @ key).T
    Cb = bio_bits(C, key)
    return (T_stack[:, None, :] == Cb[None, :, :]).mean(axis=2)


def run_seed(data, seed, n_wrong_keys):
    E, P = data["E"], data["P"]
    n = len(E)
    C = np.stack([mean_template(p) for p in P])              # ứng viên: embedding độc lập
    rows = []
    for method in ("rp", "bio"):
        true_keys = make_keys(method, seed, n, version=1)
        T = np.stack(make_templates(method, true_keys, E))
        # Đối chứng: khóa đúng của từng danh tính (mỗi danh tính một khóa riêng)
        ranks, r1 = [], []
        for i in range(n):
            s = similarity(method, T[i:i + 1], C, true_keys[i])      # (1, n)
            greater = (s > s[0, i]).sum(); eq = (s == s[0, i]).sum() - 1
            ranks.append(1.0 + greater + 0.5 * eq); r1.append(greater + eq == 0)
        rows.append(dict(seed=seed, method=method, condition="khóa đúng",
                         mean_rank=float(np.mean(ranks)), rank1=float(np.mean(r1)),
                         top5pct=float(np.mean(np.array(ranks) <= 0.05 * n)), trials=n))
        # Khóa ngẫu nhiên: mỗi lần thử dùng một khóa mới, độc lập với khóa thật
        kf = rp_key if method == "rp" else bio_key
        ranks, r1 = [], []
        for t in range(n_wrong_keys):
            wrong = kf(seed, 5000 + t, 0)
            ra, rs = ranks_from_similarity(similarity(method, T, C, wrong))
            ranks.append(ra); r1.append(rs)
        ranks, r1 = np.concatenate(ranks), np.concatenate(r1)
        rows.append(dict(seed=seed, method=method, condition="khóa ngẫu nhiên",
                         mean_rank=float(ranks.mean()), rank1=float(r1.mean()),
                         top5pct=float((ranks <= 0.05 * n).mean()), trials=int(ranks.size)))
        print(f"[done] seed={seed} method={method}")
    return rows


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawTextHelpFormatter))
    ap.add_argument("--wrong-keys", type=int, default=20, help="số khóa ngẫu nhiên thử cho mỗi seed")
    args = ap.parse_args()
    data = load_lfw(args.root, args.enroll_value, not args.all_images)
    n = len(data["E"])

    rows = []
    for seed in args.seeds:
        rows += run_seed(data, seed, args.wrong_keys)
    out = Path(args.root) / "results" / "tables"
    write_csv(out / "ext3_template_only_wrongkey.csv", rows)
    summ = summarize(rows, ["method", "condition"], ["mean_rank", "rank1", "top5pct"])
    write_csv(out / "ext3_template_only_wrongkey_summary.csv", summ)
    print(f"\n=== Tổng hợp. Ngẫu nhiên thuần túy: hạng TB = {(n + 1) / 2:.1f}, Rank-1 = {1 / n:.4f} ===")
    print_table(summ, ["method", "condition", "mean_rank_mean", "mean_rank_std",
                       "rank1_mean", "rank1_std", "top5pct_mean"])
    print(f"Số lượt thử/seed (khóa ngẫu nhiên): {args.wrong_keys} x {n} danh tính")


if __name__ == "__main__":
    main()
