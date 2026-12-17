"""
common.py - hàm dùng chung cho các thí nghiệm bổ sung ext1 .. ext4.

Cài đặt lại đúng các công thức ở mục 3.2.2 (Random Projection) và 3.2.3 (BioHashing)
để thí nghiệm chạy độc lập với giao diện web, chỉ cần các tệp embedding đã trích xuất.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

N_DIM, K_OUT = 512, 128
SHARED_ID = 10**6                      # id "ảo": dùng chung một khóa cho mọi danh tính
RIDGE = 0.1                            # hệ số chính quy hóa của tấn công ghép khóa (chọn trước, xem README)
ROOT_DEFAULT = Path(__file__).resolve().parents[2]
METHODS = ("baseline", "rp", "bio")


# ----------------------------------------------------------------------------
# 1. Tiện ích vector
# ----------------------------------------------------------------------------
def unit(x, eps=1e-12):
    """Chuẩn hóa L2 theo hàng cuối cùng."""
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def _as_f32(a):
    """Mô phỏng khóa được lưu dưới dạng float32."""
    return a.astype(np.float32).astype(np.float64)


# ----------------------------------------------------------------------------
# 2. Sinh khóa (xác định theo seed, danh tính, phiên bản)
# ----------------------------------------------------------------------------
def rp_key(seed, ident, version):
    """Ma trận chiếu R (512x128), R_ij ~ N(0, 1/128)."""
    rng = np.random.default_rng([seed, ident, version, 0])
    return _as_f32(rng.standard_normal((N_DIM, K_OUT)) / np.sqrt(K_OUT))


def bio_key(seed, ident, version):
    """Ma trận Q (512x128) có các cột trực chuẩn, thu được từ phân rã QR rút gọn."""
    rng = np.random.default_rng([seed, ident, version, 1])
    q, _ = np.linalg.qr(rng.standard_normal((N_DIM, K_OUT)))
    return _as_f32(q)


def make_keys(method, seed, n_id, version, shared=False):
    if method == "baseline":
        return [None] * n_id
    f = rp_key if method == "rp" else bio_key
    return [f(seed, SHARED_ID if shared else i, version) for i in range(n_id)]


# ----------------------------------------------------------------------------
# 3. Tạo mẫu và đối sánh
# ----------------------------------------------------------------------------
def mean_template(E):
    """Mẫu Baseline: trung bình các embedding đăng ký rồi chuẩn hóa L2."""
    return unit(E.mean(axis=0))


def rp_template(E, R):
    """T_RP = unit( sum_i unit(x_i R) )."""
    return unit(unit(E @ R).sum(axis=0))


def bio_bits(X, Q):
    return (X @ Q > 0).astype(np.uint8)


def bio_template(E, Q):
    """Biểu quyết đa số tại từng bit (với 5 ảnh: >= 3 phiếu; hòa -> bit 0)."""
    votes = bio_bits(E, Q).sum(axis=0)
    return (votes * 2 > len(E)).astype(np.uint8)


def make_templates(method, keys, sets):
    if method == "baseline":
        return [mean_template(s) for s in sets]
    f = rp_template if method == "rp" else bio_template
    return [f(s, k) for s, k in zip(sets, keys)]


def score_one(method, X, key, T):
    """Điểm tương đồng của các truy vấn X với một mẫu T (cosine hoặc tỷ lệ bit trùng)."""
    if method == "baseline":
        return X @ T
    if method == "rp":
        return unit(X @ key) @ T
    return (bio_bits(X, key) == T).mean(axis=1)


def score_matrix(method, X, keys, temps):
    """S[p, i] = điểm của truy vấn p với mẫu của danh tính i (dùng khóa của danh tính i)."""
    return np.stack([score_one(method, X, k, t) for k, t in zip(keys, temps)], axis=1)


# ----------------------------------------------------------------------------
# 4. Tấn công khôi phục embedding (một hoặc nhiều phiên bản)
# ----------------------------------------------------------------------------
def _ridge_solve(A, t, lam):
    """Nghiệm của min ||A^T x - t||^2 + lam*||x||^2 qua SVD (lam = 0 trở thành giả nghịch đảo).
    Chính quy hóa tránh khuếch đại sai số khi hệ gần vuông (m*k ~ n)."""
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    return U @ ((S / (S ** 2 + lam)) * (Vt @ t))


def rp_reconstruct(templates, keys, ridge=RIDGE):
    """Khôi phục từ mẫu RP. Với 1 phiên bản và ridge nhỏ, kết quả trùng unit((R^T)^+ T)
    (giả nghịch đảo Moore-Penrose). Với m phiên bản: ghép các khóa R_v theo cột rồi giải chung
    (tấn công đa bản ghi)."""
    R_all = np.hstack(keys)                              # (512, m*128)
    T_all = np.concatenate(templates).astype(np.float64) # (m*128,)
    return unit(_ridge_solve(R_all, T_all, ridge))


def bio_reconstruct(templates, keys, ridge=RIDGE):
    """Khôi phục từ mẫu BioHashing. Với 1 phiên bản: chiếu ngược vector dấu unit(Q (2T-1)).
    Với m phiên bản: bình phương tối thiểu trên toàn bộ ràng buộc dấu của các khóa ghép."""
    Q_all = np.hstack(keys)
    s = 2.0 * np.concatenate(templates).astype(np.float64) - 1.0
    return unit(_ridge_solve(Q_all, s, ridge))


def attack_vectors(method, temps, keys):
    """Vector đầu vào mà kẻ tấn công thu được từ dữ liệu rò rỉ (mẫu + khóa) của từng danh tính."""
    if method == "baseline":
        return np.stack(temps)           # lộ mẫu Baseline = lộ luôn embedding trung bình
    rec = rp_reconstruct if method == "rp" else bio_reconstruct
    return np.stack([rec([t], [k]) for t, k in zip(temps, keys)])


# ----------------------------------------------------------------------------
# 5. Đánh giá một hệ thống xác thực (ngưỡng hiệu chỉnh theo FMR mục tiêu)
# ----------------------------------------------------------------------------
def threshold_at_fmr(impostor_scores, fmr=1e-3):
    """Ngưỡng = phân vị (1 - FMR) của phân bố điểm impostor; chấp nhận khi điểm > ngưỡng."""
    return float(np.quantile(impostor_scores, 1.0 - fmr))


def evaluate_system(method, Xq, yq, keys, temps, Xatk, fmr=1e-3):
    """Xq, yq: truy vấn và nhãn danh tính. Xatk[j]: vector tấn công của danh tính j.
    Trả về: các chỉ số và (genuine, impostor, attack_target) để vẽ hình."""
    n_id = len(temps)
    S = score_matrix(method, Xq, keys, temps)
    is_gen = yq[:, None] == np.arange(n_id)[None, :]
    gen, imp = S[is_gen], S[~is_gen]
    tau = threshold_at_fmr(imp, fmr)

    A = score_matrix(method, Xatk, keys, temps)          # A[j, i]: vector tấn công j vs mẫu i
    diag = np.diag(A)
    off = A[~np.eye(n_id, dtype=bool)]                   # vector tấn công của người khác (đối chứng)
    metrics = dict(
        tau=tau,
        TAR=float((gen > tau).mean()),
        FMR_emp=float((imp > tau).mean()),
        ASR=float((diag > tau).mean()),                  # tỷ lệ tấn công thành công
        ASR_control=float((off > tau).mean()),           # đối chứng: dùng vector của người khác
        mean_genuine=float(gen.mean()),
        mean_impostor=float(imp.mean()),
        mean_attack=float(diag.mean()),
    )
    return metrics, (gen, imp, diag)


def eer(gen, imp):
    g, i = np.sort(gen), np.sort(imp)
    thr = np.concatenate([g, i])
    fnmr = np.searchsorted(g, thr, side="right") / len(g)
    fmr = 1.0 - np.searchsorted(i, thr, side="right") / len(i)
    k = np.argmin(np.abs(fnmr - fmr))
    return float((fnmr[k] + fmr[k]) / 2)


# ----------------------------------------------------------------------------
# 6. Nạp dữ liệu LFW đã trích xuất embedding
# ----------------------------------------------------------------------------
def load_lfw(root, enroll_value=None, use_curated=True):
    """Trả về dict: names, E (list các mảng (m_i,512) tập Enrollment), P (tập Probe)."""
    d = Path(root) / "embeddings" / ("curated" if use_curated else "")
    X = unit(np.load(d / "normalized_embeddings.npy").astype(np.float64))
    labels = np.load(d / "labels.npy", allow_pickle=True)
    splits = np.load(d / "splits.npy", allow_pickle=True)
    assert len(X) == len(labels) == len(splits), "độ dài embeddings/labels/splits không khớp"

    s = splits.astype(str)
    vals, cnts = np.unique(s, return_counts=True)
    print(f"[data] splits.npy: {dict(zip(vals.tolist(), cnts.tolist()))}")
    if enroll_value is not None:
        is_enroll = s == str(enroll_value)
    else:
        low = np.char.lower(s)
        has_enr = np.char.find(low, "enr") >= 0
        if has_enr.any():
            is_enroll = has_enr
        elif (np.char.find(low, "gallery") >= 0).any():
            is_enroll = np.char.find(low, "gallery") >= 0
        else:
            is_enroll = s == vals[0]                     # giá trị đứng đầu (vd '0') = enrollment
            print(f"[data] CẢNH BÁO: đoán '{vals[0]}' là Enrollment; nếu ngược lại dùng --enroll-value")
    print(f"[data] Enrollment={int(is_enroll.sum())}, Probe={int((~is_enroll).sum())} "
          f"(kỳ vọng khoảng 785 / 786 với tập curated)")

    uniq, yi = np.unique(labels.astype(str), return_inverse=True)
    names, E, P = [], [], []
    for i, name in enumerate(uniq):
        e, p = X[(yi == i) & is_enroll], X[(yi == i) & ~is_enroll]
        if len(e) and len(p):
            names.append(name); E.append(e); P.append(p)
    print(f"[data] {len(names)} danh tính; embedding {X.shape[1]} chiều")
    return dict(names=names, E=E, P=P)


def stack_queries(sets):
    """Gộp danh sách mảng theo danh tính thành (X, y) với y là chỉ số danh tính."""
    X = np.concatenate(sets)
    y = np.concatenate([np.full(len(s), i) for i, s in enumerate(sets)])
    return X, y


# ----------------------------------------------------------------------------
# 7. Tiện ích CLI, thống kê, ghi tệp
# ----------------------------------------------------------------------------
def add_common_args(parser):
    parser.add_argument("--root", default=str(ROOT_DEFAULT), help="thư mục gốc dự án")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--enroll-value", default=None,
                        help="giá trị trong splits.npy ứng với tập Enrollment (nếu tự đoán sai)")
    parser.add_argument("--all-images", action="store_true",
                        help="dùng embeddings/ thay vì embeddings/curated/")
    return parser


def write_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"[out] đã ghi {path}")


def summarize(rows, group_keys, value_keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in group_keys)].append(r)
    out = []
    for key, rs in g.items():
        d = dict(zip(group_keys, key)); d["n_seeds"] = len(rs)
        for v in value_keys:
            a = np.array([r[v] for r in rs], dtype=float)
            d[v + "_mean"] = float(a.mean())
            d[v + "_std"] = float(a.std(ddof=1)) if len(a) > 1 else 0.0
        out.append(d)
    return out


def print_table(rows, cols, fmt="{:.4f}"):
    cells = [[(fmt.format(r[c]) if isinstance(r[c], float) else str(r[c])) for c in cols] for r in rows]
    w = [max(len(c), *(len(row[j]) for row in cells)) for j, c in enumerate(cols)]
    print("  ".join(c.ljust(w[j]) for j, c in enumerate(cols)))
    for row in cells:
        print("  ".join(row[j].ljust(w[j]) for j in range(len(cols))))


def save_fig(fig, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"[out] đã ghi {path}")
