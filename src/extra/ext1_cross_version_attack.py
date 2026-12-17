"""
ext1 - Thu hồi có thực sự vô hiệu hóa dữ liệu bị rò rỉ không?

Kẻ tấn công nắm (mẫu v1 + khóa v1) của một danh tính, khôi phục embedding x_hat rồi
đưa x_hat như một truy vấn vào hệ thống đã cấp lại (v2, khóa mới độc lập).
Đối chứng:
  - Tấn công vào chính v1 (trước khi cấp lại);
  - Dùng vector tấn công của NGƯỜI KHÁC để chắc rằng thành công không do ngưỡng quá lỏng.

Hai biến thể dữ liệu cho v2:
  same_images : v2 tạo từ cùng ảnh Enrollment (như mục 3.3.4 d), truy vấn = Probe
  new_images  : v2 tạo từ ảnh Probe (giống thực tế: người dùng chụp ảnh mới), truy vấn = Enrollment
"""
import argparse
from pathlib import Path

import numpy as np

from common import (METHODS, add_common_args, attack_vectors, evaluate_system, load_lfw,
                    make_keys, make_templates, print_table, save_fig, stack_queries,
                    summarize, write_csv)


def run_seed(data, seed, variant):
    E, P = data["E"], data["P"]
    n = len(E)
    XP, yP = stack_queries(P)
    XE, yE = stack_queries(E)
    if variant == "new_images":
        src2, Xq2, yq2 = P, XE, yE
    else:
        src2, Xq2, yq2 = E, XP, yP

    rows, plot = [], {}
    for method in METHODS:
        k1 = make_keys(method, seed, n, version=1)
        k2 = make_keys(method, seed, n, version=2)         # khóa mới, độc lập với k1
        T1 = make_templates(method, k1, E)
        T2 = make_templates(method, k2, src2)
        Xatk = attack_vectors(method, T1, k1)              # chỉ dùng dữ liệu rò rỉ của v1

        systems = {"v1": (k1, T1, XP, yP), "v2": (k2, T2, Xq2, yq2)}
        for ver, (keys, temps, Xq, yq) in systems.items():
            metrics, arrays = evaluate_system(method, Xq, yq, keys, temps, Xatk)
            rows.append(dict(seed=seed, variant=variant, method=method, system=ver, **metrics))
            plot[(method, ver)] = (arrays, metrics["tau"])
    return rows, plot


def plot_scores(plot, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] không có matplotlib, bỏ qua hình vẽ")
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, method, name in zip(axes, METHODS, ("Baseline", "Random Projection", "BioHashing")):
        (gen, imp, atk), tau = plot[(method, "v2")]
        ax.hist(imp, bins=80, density=True, alpha=0.5, label="Impostor")
        ax.hist(gen, bins=40, density=True, alpha=0.5, label="Genuine")
        ax.hist(atk, bins=40, density=True, alpha=0.6, label="Vector tấn công (từ rò rỉ v1)")
        ax.axvline(tau, color="k", ls="--", label="Ngưỡng (FMR 0,1%)")
        ax.set_title(name); ax.set_xlabel("Điểm tương đồng")
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    save_fig(fig, path)


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawTextHelpFormatter))
    args = ap.parse_args()
    data = load_lfw(args.root, args.enroll_value, not args.all_images)

    rows, first_plot = [], None
    for variant in ("same_images", "new_images"):
        for seed in args.seeds:
            r, plot = run_seed(data, seed, variant)
            rows += r
            if variant == "new_images" and first_plot is None:
                first_plot = plot
            print(f"[done] {variant} seed={seed}")

    out = Path(args.root) / "results"
    write_csv(out / "tables" / "ext1_cross_version_attack.csv", rows)
    summ = summarize(rows, ["variant", "method", "system"],
                     ["tau", "TAR", "FMR_emp", "ASR", "ASR_control", "mean_attack"])
    write_csv(out / "tables" / "ext1_cross_version_attack_summary.csv", summ)

    print("\n=== Tổng hợp (trung bình qua các seed) ===")
    print_table(summ, ["variant", "method", "system", "tau_mean", "TAR_mean",
                       "ASR_mean", "ASR_std", "ASR_control_mean"])
    print("\nASR = tỷ lệ danh tính mà vector tấn công (từ rò rỉ v1) được hệ thống chấp nhận.")
    print("ASR_control phải xấp xỉ FMR mục tiêu 0,001; nếu cao hơn nhiều thì ngưỡng có vấn đề.")
    if first_plot:
        plot_scores(first_plot, out / "figures" / "ext1_cross_version_attack.png",
                    "Vector tấn công từ rò rỉ v1 đối với hệ thống v2 (ảnh mới)")


if __name__ == "__main__":
    main()
