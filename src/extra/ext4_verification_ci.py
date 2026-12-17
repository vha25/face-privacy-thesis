"""
ext4 - Hiệu năng xác thực với Holdout tách theo DANH TÍNH và khoảng tin cậy bootstrap.

  * Chia 158 danh tính thành hai nửa: nửa hiệu chỉnh ngưỡng và nửa kiểm thử (khác người hoàn toàn).
  * Ngưỡng = phân vị 99,9% điểm impostor của nửa hiệu chỉnh (FMR mục tiêu 0,1%).
  * Bootstrap theo danh tính trên nửa kiểm thử (1000 lần) cho khoảng tin cậy 95% của FMR, FNMR.
  * So sánh hai chế độ khóa: 'shared' (một khóa cho mọi danh tính, như Kịch bản 1 cũ)
    và 'per_identity' (mỗi danh tính một khóa riêng, đúng như hệ thống thật).
"""
import argparse
from pathlib import Path

import numpy as np

from common import (add_common_args, eer, load_lfw, make_keys, make_templates, print_table,
                    score_matrix, stack_queries, summarize, threshold_at_fmr, write_csv)


def bootstrap_ci(S, y, test_ids, tau, n_boot, rng):
    """CI 95% cho FMR/FNMR khi lấy mẫu lại các danh tính kiểm thử (ngưỡng giữ cố định)."""
    k = len(test_ids)
    Np = np.array([(y == a).sum() for a in test_ids], dtype=float)
    FA = np.zeros((k, k))                                  # FA[a, b]: số truy vấn của a bị mẫu b chấp nhận
    for ia, a in enumerate(test_ids):
        FA[ia] = (S[np.ix_(y == a, test_ids)] > tau).sum(axis=0)
    rej = np.array([(S[y == a, a] <= tau).sum() for a in test_ids], dtype=float)

    fmrs, fnmrs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, k, size=k)
        mask = idx[:, None] != idx[None, :]                # bỏ cặp trùng danh tính khi lấy mẫu lặp
        fmrs.append((FA[np.ix_(idx, idx)] * mask).sum() / (Np[idx][:, None] * mask).sum())
        fnmrs.append(rej[idx].sum() / Np[idx].sum())
    q = lambda a: tuple(np.percentile(a, [2.5, 97.5]))
    return q(fmrs), q(fnmrs)


def run_seed(data, seed, method, key_mode, n_boot):
    E, P = data["E"], data["P"]
    n = len(E)
    XP, yP = stack_queries(P)
    keys = make_keys(method, seed, n, version=1, shared=(key_mode == "shared"))
    temps = make_templates(method, keys, E)
    S = score_matrix(method, XP, keys, temps)              # S[p, i]

    perm = np.random.default_rng(seed).permutation(n)      # chia danh tính theo seed
    cal, test = np.sort(perm[: n // 2]), np.sort(perm[n // 2:])

    in_cal = np.isin(yP, cal)
    imp_cal = S[np.ix_(in_cal, cal)][yP[in_cal][:, None] != cal[None, :]]
    tau = threshold_at_fmr(imp_cal)

    in_test = np.isin(yP, test)
    St, yt = S[in_test], yP[in_test]
    is_gen = yt[:, None] == test[None, :]
    St_sub = St[:, test]
    gen, imp = St_sub[is_gen], St_sub[~is_gen]
    fmr, fnmr = float((imp > tau).mean()), float((gen <= tau).mean())
    (fmr_lo, fmr_hi), (fn_lo, fn_hi) = bootstrap_ci(S, yP, test, tau, n_boot,
                                                    np.random.default_rng(seed + 1))
    return dict(seed=seed, method=method, key_mode=key_mode, tau=tau,
                n_genuine=int(gen.size), n_impostor=int(imp.size),
                FMR=fmr, FMR_lo=fmr_lo, FMR_hi=fmr_hi,
                FNMR=fnmr, FNMR_lo=fn_lo, FNMR_hi=fn_hi, EER=eer(gen, imp))


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawTextHelpFormatter))
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    data = load_lfw(args.root, args.enroll_value, not args.all_images)

    rows = []
    for seed in args.seeds:
        rows.append(run_seed(data, seed, "baseline", "none", args.n_boot))
        for method in ("rp", "bio"):
            for mode in ("shared", "per_identity"):
                rows.append(run_seed(data, seed, method, mode, args.n_boot))
        print(f"[done] seed={seed}")

    out = Path(args.root) / "results" / "tables"
    write_csv(out / "ext4_verification_ci.csv", rows)
    summ = summarize(rows, ["method", "key_mode"],
                     ["FMR", "FMR_lo", "FMR_hi", "FNMR", "FNMR_lo", "FNMR_hi", "EER"])
    write_csv(out / "ext4_verification_ci_summary.csv", summ)
    print("\n=== Tổng hợp qua các seed (mỗi seed = một cách chia danh tính + bộ khóa khác) ===")
    print_table(summ, ["method", "key_mode", "FMR_mean", "FMR_lo_mean", "FMR_hi_mean",
                       "FNMR_mean", "FNMR_lo_mean", "FNMR_hi_mean", "EER_mean"], fmt="{:.5f}")
    print("CI = khoảng tin cậy bootstrap 95% theo danh tính, lấy trung bình qua các seed.")


if __name__ == "__main__":
    main()
