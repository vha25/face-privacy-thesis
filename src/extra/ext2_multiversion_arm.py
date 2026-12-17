"""
ext2 - Tấn công đa bản ghi (ARM): ghép khóa của m phiên bản rồi khôi phục embedding.

Mỗi danh tính được cấp lại tối đa V lần (V phiên bản, khóa độc lập, cùng tập ảnh Enrollment).
Kẻ tấn công có mẫu + khóa của m phiên bản đầu và khôi phục x_hat bằng giải chung.
m = 1 chính là tấn công khôi phục ở mục 3.3.3 (có thêm chỉ số tỷ lệ tấn công thành công).

Chỉ số:
  cos_template : cosine giữa x_hat và mẫu Baseline (trung bình embedding Enrollment)
  cos_probe    : cosine giữa x_hat và embedding trung bình của các ảnh Probe (ảnh độc lập)
  rank1        : tỷ lệ nhận dạng đúng Rank-1 trong tập 158 ứng viên (embedding Probe)
  ASR          : tỷ lệ x_hat vượt ngưỡng xác thực Baseline (FMR 0,1%) so với mẫu Baseline
  theory_rp    : giá trị lý thuyết sqrt(min(1, m*k/n)) cho Random Projection

Lưu ý: với giả nghịch đảo thuần (--ridge 0), kết quả sập tại m=4 vì m*k = n (hệ vuông, kém điều kiện).
Dùng nghiệm có chính quy hóa (mặc định 0,1) để tránh artifact số học này.
"""
import argparse
from pathlib import Path

import numpy as np

from common import (K_OUT, N_DIM, RIDGE, add_common_args, bio_reconstruct, load_lfw, make_keys,
                    make_templates, mean_template, print_table, rp_reconstruct, save_fig,
                    stack_queries, summarize, threshold_at_fmr, unit, write_csv)


def run_seed(data, seed, max_versions, ridge):
    E, P = data["E"], data["P"]
    n = len(E)
    Xbar = np.stack([mean_template(e) for e in E])          # mẫu Baseline
    Pbar = np.stack([mean_template(p) for p in P])          # embedding độc lập (ứng viên)

    # Ngưỡng của hệ thống Baseline (FMR 0,1%): truy vấn Probe đối với mẫu Baseline người khác
    XP, yP = stack_queries(P)
    S = XP @ Xbar.T
    tau_base = threshold_at_fmr(S[yP[:, None] != np.arange(n)[None, :]])

    rows = []
    for method, rec in (("rp", rp_reconstruct), ("bio", bio_reconstruct)):
        keys = [make_keys(method, seed, n, version=v) for v in range(1, max_versions + 1)]
        temps = [make_templates(method, keys[v], E) for v in range(max_versions)]
        for m in range(1, max_versions + 1):
            Xhat = np.stack([rec([temps[v][i] for v in range(m)], [keys[v][i] for v in range(m)], ridge)
                             for i in range(n)])
            cos_t = (Xhat * Xbar).sum(axis=1)
            cos_p = (Xhat * Pbar).sum(axis=1)
            rank1 = float((np.argmax(Xhat @ Pbar.T, axis=1) == np.arange(n)).mean())
            rows.append(dict(
                seed=seed, method=method, m=m,
                cos_template=float(cos_t.mean()), cos_probe=float(cos_p.mean()),
                rank1=rank1, ASR=float((cos_t > tau_base).mean()), tau_base=tau_base,
                theory_rp=float(np.sqrt(min(1.0, m * K_OUT / N_DIM))) if method == "rp" else float("nan"),
            ))
        print(f"[done] seed={seed} method={method}")
    return rows


def plot_curve(summ, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] không có matplotlib, bỏ qua hình vẽ")
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for method, label, mk in (("rp", "Random Projection", "o"), ("bio", "BioHashing", "s")):
        rs = sorted((r for r in summ if r["method"] == method), key=lambda r: r["m"])
        ms = [r["m"] for r in rs]
        mean = np.array([r["cos_template_mean"] for r in rs])
        std = np.array([r["cos_template_std"] for r in rs])
        ax.errorbar(ms, mean, yerr=std, marker=mk, capsize=3, label=label)
    ms = sorted({r["m"] for r in summ})
    ax.plot(ms, [np.sqrt(min(1.0, m * K_OUT / N_DIM)) for m in ms], "k--", lw=1,
            label=r"Lý thuyết RP: $\sqrt{\min(1, mk/n)}$")
    ax.set_xlabel("Số phiên bản bị lộ (m)")
    ax.set_ylabel("Cosine giữa embedding khôi phục và mẫu Baseline")
    ax.set_xticks(ms); ax.set_ylim(0, 1.05); ax.legend(); ax.grid(alpha=0.3)
    save_fig(fig, path)


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawTextHelpFormatter))
    ap.add_argument("--max-versions", type=int, default=5)
    ap.add_argument("--ridge", type=float, default=RIDGE,
                    help="hệ số chính quy hóa (0 = giả nghịch đảo thuần, sẽ sập tại m*128 = 512)")
    args = ap.parse_args()
    data = load_lfw(args.root, args.enroll_value, not args.all_images)

    rows = []
    for seed in args.seeds:
        rows += run_seed(data, seed, args.max_versions, args.ridge)

    out = Path(args.root) / "results"
    write_csv(out / "tables" / "ext2_multiversion_arm.csv", rows)
    summ = summarize(rows, ["method", "m"], ["cos_template", "cos_probe", "rank1", "ASR"])
    write_csv(out / "tables" / "ext2_multiversion_arm_summary.csv", summ)
    print("\n=== Tổng hợp (trung bình qua các seed) ===")
    print_table(summ, ["method", "m", "cos_template_mean", "cos_template_std",
                       "cos_probe_mean", "rank1_mean", "ASR_mean"])
    plot_curve(summ, out / "figures" / "ext2_multiversion_arm.png")


if __name__ == "__main__":
    main()
