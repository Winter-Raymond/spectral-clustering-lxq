"""
谱聚类图像分割 —— 手动实现版 (v2)
预处理管线与 sklearn 版完全一致 (build_features + auto_weights + StandardScaler + 通道权重)。
核心算法手工实现: 相似图 + 幂法 + k-means (PDF合规, 禁用特征值库)。

运行: python3 spectral_segment_mannual.py [manual_config.yaml]
"""
import numpy as np
from PIL import Image
from scipy import sparse
from scipy.ndimage import gaussian_filter, label as cc_label, binary_dilation, generate_binary_structure
from sklearn.preprocessing import StandardScaler
import os, sys, time, yaml


# ============================================================
# 配置加载
# ============================================================

def load_config(path="manual_config.yaml"):
    if os.path.exists(path):
        with open(path) as f:
            return yaml.safe_load(f)
    return {
        "io": {"raw_dir": "raw", "out_dir": "output_manual", "mask_dir": "mask_manual"},
        "clustering": {"downsample_size": [100, 100], "alpha": 3.0, "n_neighbors": 20,
                       "n_clusters": 2, "random_state": 42},
        "color_space": {
            "mode": "LAB",
            "lab_weights": [0.5, 1.0, 10.0], "rgb_weights": [1.0, 1.0, 1.0], "hsv_weights": [1.0, 1.0, 1.0],
            "rgb_fix": True, "rgb_chroma_floor": 0.08,
            "auto_weights": True, "auto_center_ratio": 0.20, "auto_border_width": 0.20,
            "auto_threshold": 0.05, "auto_min_std": 0.02,
            "auto_high_weight": 2.0, "auto_low_weight": 0.2,
        },
        "graph": {"n_neighbors": 20, "sigma": 1.0, "threshold": 0.01},
        "solver": {"max_iters": 10000, "tol": 1e-8, "seed": 42},
        "postprocess": {"min_area_ratio": 0.003, "dilate_radius": 6, "clean_mode": "morphology"},
        "runtime": {"files": [], "save_intermediate": True},
    }


# ============================================================
# 预处理管线 (与 sklearn 版完全一致)
# ============================================================

def rgb_to_lab(img_array):
    R = img_array[..., 0] / 255.0
    G = img_array[..., 1] / 255.0
    B = img_array[..., 2] / 255.0
    mask = R > 0.04045; R[mask] = ((R[mask] + 0.055) / 1.055) ** 2.4; R[~mask] /= 12.92
    mask = G > 0.04045; G[mask] = ((G[mask] + 0.055) / 1.055) ** 2.4; G[~mask] /= 12.92
    mask = B > 0.04045; B[mask] = ((B[mask] + 0.055) / 1.055) ** 2.4; B[~mask] /= 12.92
    X = 0.4124564 * R + 0.3575761 * G + 0.1804375 * B
    Y = 0.2126729 * R + 0.7151522 * G + 0.0721750 * B
    Z = 0.0193339 * R + 0.1191920 * G + 0.9503041 * B
    X /= 0.950456; Z /= 1.088754
    def f(t):
        m = t > 0.008856; o = np.empty_like(t)
        o[m] = np.cbrt(t[m]); o[~m] = 7.787 * t[~m] + 16.0 / 116.0
        return o
    L = 116.0 * f(Y) - 16.0; a = 500.0 * (f(X) - f(Y)); b_lab = 200.0 * (f(Y) - f(Z))
    return np.stack([L, a, b_lab], axis=-1)


def rgb_to_hsv(img):
    r = img[..., 0] / 255.0; g = img[..., 1] / 255.0; b = img[..., 2] / 255.0
    cmax = np.maximum(np.maximum(r, g), b); cmin = np.minimum(np.minimum(r, g), b); delta = cmax - cmin
    H = np.zeros_like(r)
    mr, mg, mb = cmax == r, cmax == g, cmax == b
    H[mr] = 60.0 * (((g[mr] - b[mr]) / (delta[mr] + 1e-8)) % 6)
    H[mg] = 60.0 * (((b[mg] - r[mg]) / (delta[mg] + 1e-8)) + 2)
    H[mb] = 60.0 * (((r[mb] - g[mb]) / (delta[mb] + 1e-8)) + 4)
    S = np.where(cmax > 0, delta / (cmax + 1e-8), 0.0); V = cmax
    return np.stack([H, S, V], axis=-1)


def build_features(img_array, alpha, color_space, rgb_fix, chroma_floor):
    h, w = img_array.shape[:2]
    if color_space == "LAB":
        lab = rgb_to_lab(img_array).reshape(-1, 3)
        lab[:, 0] /= 100.0; lab[:, 1] = (lab[:, 1] + 128.0) / 256.0; lab[:, 2] = (lab[:, 2] + 128.0) / 256.0
        color = lab
    elif color_space == "HSV":
        hsv = rgb_to_hsv(img_array).reshape(-1, 3); hsv[:, 0] /= 360.0; color = hsv
    else:
        rgb = img_array.reshape(-1, 3).astype(np.float64) / 255.0
        if rgb_fix:
            m = rgb > 0.04045; rgb[m] = ((rgb[m] + 0.055) / 1.055) ** 2.4; rgb[~m] /= 12.92
            total = np.maximum(rgb.sum(axis=1, keepdims=True), chroma_floor); color = rgb / total
        else:
            color = rgb
    xs, ys = np.meshgrid(np.arange(w), np.arange(h)); xs = xs.ravel().astype(np.float64) / w; ys = ys.ravel().astype(np.float64) / h
    spatial = alpha * np.column_stack([xs, ys])
    return np.hstack([color, spatial]), (h, w)


def compute_auto_weights(features, h, w, cs):
    fmaps = features.reshape(h, w, -1)
    c_ratio = cs.get("auto_center_ratio", 0.20); b_width = cs.get("auto_border_width", 0.20)
    threshold = cs.get("auto_threshold", 0.05); min_std = cs.get("auto_min_std", 0.02)
    high = cs.get("auto_high_weight", 2.0); low = cs.get("auto_low_weight", 0.2)
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij"); ys = ys.astype(np.float64); xs = xs.astype(np.float64)
    cr = max(1.0, h * c_ratio / 2); cc = max(1.0, w * c_ratio / 2)
    center_mask = (np.abs(xs - w / 2) < cc) & (np.abs(ys - h / 2) < cr)
    border_px = max(1.0, min(h, w) * b_width)
    border_mask = (xs < border_px) | (xs >= w - border_px) | (ys < border_px) | (ys >= h - border_px)
    center_mean = fmaps[center_mask].mean(axis=0)[:3]; border_mean = fmaps[border_mask].mean(axis=0)[:3]
    diffs = np.abs(center_mean - border_mean); best = int(np.argmax(diffs))
    if diffs[best] >= threshold and np.std(diffs) >= min_std:
        weights = np.full(3, low); weights[best] = high
    else:
        weights = np.array([1.0, 1.0, 1.0])
    return weights, diffs


# ============================================================
# 问题1: 下采样 + 高斯模糊
# ============================================================

def problem1_load_downsample(image_path, size, blur_sigma):
    img = Image.open(image_path).convert("RGB"); original_size = img.size
    img_small = img.resize((size, size), Image.LANCZOS); arr = np.asarray(img_small, dtype=np.float64)
    if blur_sigma > 0:
        img01 = arr / 255.0
        for c in range(3): img01[:, :, c] = gaussian_filter(img01[:, :, c], sigma=blur_sigma)
        arr = img01 * 255.0
    return arr, original_size


# ============================================================
# 问题2: 构建相似图 (局部窗口, 支持环绕)
# ============================================================

def problem2_build_graph(features, h, w, sigma, n_neighbors, threshold):
    """构建KNN相似图。每像素连特征空间最近k邻，RBF权重，忽略 w<t。"""
    from sklearn.neighbors import NearestNeighbors
    n = h * w
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="euclidean")
    nn.fit(features)
    dists, indices = nn.kneighbors(features)
    dists = dists[:, 1:]; indices = indices[:, 1:]
    weights = np.exp(-dists ** 2 / (sigma ** 2))
    src = np.repeat(np.arange(n), n_neighbors)
    keep = weights.ravel() >= threshold
    cols_arr = indices.ravel()[keep]; rows_arr = src[keep]; vals_arr = weights.ravel()[keep]
    A_u = sparse.csr_matrix((vals_arr, (rows_arr, cols_arr)), shape=(n, n))
    A = A_u + A_u.T; A.setdiag(0); A.eliminate_zeros()
    print(f"  [问题2] 边数 = {A.nnz//2}, 平均度 = {A.nnz/n:.2f} (K={n_neighbors})")
    return A


# ============================================================
# 问题3: 归一化拉普拉斯 + 幂法
# ============================================================

def problem3_power_method(A, cfg3):
    n = A.shape[0]; max_iters = cfg3["max_iters"]; tol = cfg3["tol"]; seed = cfg3.get("seed", 42)
    d = np.asarray(A.sum(axis=1)).ravel(); ds = np.maximum(d, 1e-12); dis = 1.0 / np.sqrt(ds)
    def apply_M(v): return v + dis * (A @ (dis * v))
    v1 = np.sqrt(ds); v1 /= np.linalg.norm(v1)
    rng = np.random.default_rng(seed); v = rng.standard_normal(n); v -= v1 * np.dot(v1, v); v /= np.linalg.norm(v)
    prev = None; conv = max_iters
    for it in range(1, max_iters + 1):
        w2 = apply_M(v); w2 -= v1 * np.dot(v1, w2); vn = w2 / np.linalg.norm(w2)
        ray = float(vn @ apply_M(vn)); cs = abs(float(vn @ v)); v = vn
        if prev is not None and abs(ray - prev) < tol and (1 - cs) < tol: conv = it; break
        prev = ray
    lam_L = 2.0 - (prev if prev is not None else ray)
    print(f"  [问题3] k={conv}/{max_iters}, λ2(L)≈{lam_L:.6f}, {'收敛' if conv < max_iters else '达上限'}")
    return v, conv


# ============================================================
# 问题4: k-means 聚类
# ============================================================

def problem4_kmeans_1d(vec, max_iter=100, seed=42):
    vec = np.asarray(vec, dtype=np.float64).ravel()
    c0, c1 = np.percentile(vec, 25), np.percentile(vec, 75)
    labels = np.zeros(len(vec), dtype=np.int32)
    for _ in range(max_iter):
        new_l = (np.abs(vec - c1) < np.abs(vec - c0)).astype(np.int32)
        if _ > 0 and np.array_equal(new_l, labels): break
        labels = new_l
        m0, m1 = labels == 0, labels == 1
        if m0.sum() == 0 or m1.sum() == 0: break
        nc0, nc1 = vec[m0].mean(), vec[m1].mean()
        if abs(nc0 - c0) < 1e-12 and abs(nc1 - c1) < 1e-12: break
        c0, c1 = nc0, nc1
    return labels


# ============================================================
# 后处理与可视化
# ============================================================

def determine_foreground(labels_2d):
    h, w = labels_2d.shape
    border = np.concatenate([labels_2d[0, :], labels_2d[-1, :], labels_2d[:, 0], labels_2d[:, -1]])
    vals, cnts = np.unique(border, return_counts=True)
    if len(vals) == 2:
        bg = vals[np.argmax(cnts)]
        return 1 - bg
    # 边缘只有一个标签 → 用中心像素判定
    return labels_2d[h // 2, w // 2]


def clean_mask(mask2d, min_area_ratio, dilate_radius, erode_radius=0):
    mask = (mask2d > 0).astype(np.uint8); h, w = mask.shape; min_area = max(1, int(h * w * min_area_ratio))
    if dilate_radius > 0:
        se = generate_binary_structure(2, 1)
        for _ in range(dilate_radius):
            mask = binary_dilation(mask, structure=se).astype(np.uint8)
    lab, num = cc_label(mask); sizes = np.bincount(lab.ravel())
    for i in range(1, num + 1):
        if sizes[i] < min_area: mask[lab == i] = 0
    bg = (mask == 0).astype(np.uint8); lab_b, num_b = cc_label(bg); sizes_b = np.bincount(lab_b.ravel())
    for i in range(1, num_b + 1):
        if sizes_b[i] < min_area: mask[lab_b == i] = 1
    if erode_radius > 0:
        se_e = generate_binary_structure(2, 1)
        for _ in range(erode_radius):
            mask = binary_dilation((mask == 0).astype(np.uint8), structure=se_e).astype(np.uint8)
            mask = (mask == 0).astype(np.uint8)
    return mask


def save_fiedler_image(fiedler, h, w, out_path):
    fmap = np.abs(fiedler).reshape(h, w); fmap = (fmap - fmap.min()) / (fmap.max() - fmap.min() + 1e-12)
    Image.fromarray((fmap * 255).astype(np.uint8)).save(out_path)


def save_segmentation(img_u8, labels_2d, fg_label, original_size, out_dir, name):
    arr = img_u8.astype(np.uint8); h, w = labels_2d.shape
    mask = (labels_2d == fg_label).astype(np.uint8)
    overlay = arr.copy().astype(np.float64); fg = mask > 0
    overlay[fg, 1] = np.clip(overlay[fg, 1] * 0.4 + 150, 0, 255); overlay = overlay.astype(np.uint8)
    mask_rgb = np.stack([mask * 255] * 3, axis=-1).astype(np.uint8)
    border = np.zeros((h, 4, 3), dtype=np.uint8)
    composite = np.hstack([arr, border, overlay, border, mask_rgb])
    Image.fromarray(composite).save(os.path.join(out_dir, f"{name}_seg.png"))
    return np.asarray(Image.fromarray(mask * 255).resize(original_size, Image.NEAREST))


# ============================================================
# 主流程: 预处理→图→幂法→k-means→后处理
# ============================================================

def segment_one(image_path, name, cfg):
    io = cfg["io"]; cl = cfg["clustering"]; cs = cfg["color_space"]
    gf = cfg["graph"]; sv = cfg["solver"]; pp = cfg["postprocess"]; rt = cfg.get("runtime", {})

    size = cl["downsample_size"][0]; blur = 0  # 无高斯模糊 (与 sklearn 一致)

    # 问题1
    img, original_size = problem1_load_downsample(image_path, size, blur)
    h, w = img.shape[:2]
    if rt.get("save_intermediate", True):
        Image.fromarray(img.astype(np.uint8)).save(os.path.join(io["out_dir"], f"{name}_p1_down.png"))

    # 预处理 (与 sklearn 版完全一致)
    features, (h, w) = build_features(img, cl["alpha"], cs["mode"], cs["rgb_fix"], cs["rgb_chroma_floor"])
    features_raw = features.copy()

    wmap = {"LAB": list(cs["lab_weights"]), "RGB": list(cs["rgb_weights"]), "HSV": list(cs["hsv_weights"])}
    if cs.get("auto_weights", False):
        auto_w, diffs = compute_auto_weights(features_raw, h, w, cs)
        wmap[cs["mode"]] = auto_w.tolist()
        print(f"  [auto] {name}: diffs={diffs.round(4).tolist()} std={np.std(diffs):.4f} weights={auto_w.round(3).tolist()}")

    features = StandardScaler().fit_transform(features)
    weights = wmap[cs["mode"]]
    features[:, 0] *= weights[0]; features[:, 1] *= weights[1]; features[:, 2] *= weights[2]

    # 问题2-4
    t0 = time.time()
    A = problem2_build_graph(features, h, w, gf["sigma"], gf["n_neighbors"], gf["threshold"])
    fiedler, k_used = problem3_power_method(A, sv)
    labels = problem4_kmeans_1d(fiedler, 100, sv.get("seed", 42))
    t_cluster = time.time() - t0

    if rt.get("save_intermediate", True):
        save_fiedler_image(fiedler, h, w, os.path.join(io["out_dir"], f"{name}_p3_fiedler.png"))

    labels_2d = labels.reshape(h, w)
    fg = determine_foreground(labels_2d)
    mask2d = (labels_2d == fg).astype(np.uint8)

    # 保存后处理前的原始掩码
    mask_raw = mask2d.copy()
    mask_raw_full = Image.fromarray(mask_raw * 255).resize(original_size, Image.NEAREST)
    mask_raw_full.save(os.path.join(io["out_dir"], f"{name}_mask_raw.png"))

    # 后处理分步: 膨胀连接 → 面积过滤 → 腐蚀收紧
    h, w = mask2d.shape
    min_area = max(1, int(h * w * pp["min_area_ratio"]))
    dilate_r = pp.get("dilate_radius", 0)         # 先膨胀连接碎片
    erode_r = pp.get("erode_radius", 0)            # 后腐蚀收紧边缘

    # 步骤1: 膨胀 (连接碎片)
    mask_dilate = mask2d.copy()
    if dilate_r > 0:
        se = generate_binary_structure(2, 1)
        for _ in range(dilate_r):
            mask_dilate = binary_dilation(mask_dilate, structure=se).astype(np.uint8)
    mask_dilate_full = Image.fromarray(mask_dilate * 255).resize(original_size, Image.NEAREST)
    mask_dilate_full.save(os.path.join(io["out_dir"], f"{name}_mask_dilate.png"))

    # 步骤2: 面积过滤 (前景小块 + 背景小洞)
    mask_area = mask_dilate.copy()
    lab, num = cc_label(mask_area); sizes = np.bincount(lab.ravel())
    for i in range(1, num + 1):
        if sizes[i] < min_area: mask_area[lab == i] = 0
    bg = (mask_area == 0).astype(np.uint8); lab_b, num_b = cc_label(bg); sizes_b = np.bincount(lab_b.ravel())
    for i in range(1, num_b + 1):
        if sizes_b[i] < min_area: mask_area[lab_b == i] = 1
    mask_area_full = Image.fromarray(mask_area * 255).resize(original_size, Image.NEAREST)
    mask_area_full.save(os.path.join(io["out_dir"], f"{name}_mask_area.png"))

    # 步骤3: 腐蚀 (收紧膨胀造成的边缘外扩)
    mask_clean = mask_area.copy()
    if erode_r > 0:
        se = generate_binary_structure(2, 1)
        for _ in range(erode_r):
            bg = (mask_clean == 0).astype(np.uint8)
            mask_clean = binary_dilation(bg, structure=se).astype(np.uint8)
            mask_clean = (mask_clean == 0).astype(np.uint8)

    labels_clean = np.where(mask_clean > 0, fg, 1 - fg)
    mask_full = save_segmentation(img, labels_clean, fg, original_size, io["out_dir"], name)

    # 保存后处理前/后对比图 (原始 | 膨胀 | 面积过滤 | 腐蚀)
    from PIL import Image as PILImage
    def to_rgb(arr): return np.stack([arr]*3, axis=-1).astype(np.uint8)
    def resize(m): return np.asarray(PILImage.fromarray(m*255).resize(original_size, PILImage.NEAREST))
    r_raw = to_rgb(resize(mask_raw))
    r_dil = to_rgb(resize(mask_dilate))
    r_area = to_rgb(resize(mask_area))
    r_final = to_rgb(mask_full)
    sep = np.zeros((r_raw.shape[0], 3, 3), dtype=np.uint8)
    cmp = np.hstack([r_raw, sep, r_dil, sep, r_area, sep, r_final])
    PILImage.fromarray(cmp).save(os.path.join(io["out_dir"], f"{name}_mask_cmp.png"))

    Image.fromarray(mask_full.astype(np.uint8)).save(os.path.join(io["mask_dir"], f"{name}_mask.png"))

    # SAM 精修 (可选)
    if cfg.get("sam", {}).get("enabled", False):
        try:
            from sam_refine import sam_refine
            mask_path = os.path.join(io["mask_dir"], f"{name}_mask.png")
            sam_refine(image_path, mask_path, mask_path, cfg["sam"]["checkpoint"])
            mask_full = np.asarray(Image.open(mask_path))
        except Exception as e:
            print(f"  [SAM] 精修失败: {e}")

    fg_pct = (mask_full > 127).mean() * 100
    print(f"  [完成] {name}: 前景={fg_pct:.1f}% | 总耗时={time.time() - t0 + 0.0:.2f}s\n")


def main():
    cfg_file = sys.argv[1] if len(sys.argv) > 1 else "manual_config.yaml"
    cfg = load_config(cfg_file); io = cfg["io"]; rt = cfg.get("runtime", {})
    os.makedirs(io["out_dir"], exist_ok=True); os.makedirs(io["mask_dir"], exist_ok=True)
    files = rt.get("files", [])
    if not files: files = sorted(os.listdir(io["raw_dir"]))
    for fname in files:
        if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")): continue
        path = os.path.join(io["raw_dir"], fname)
        if not os.path.isfile(path): continue
        print(f"处理 {fname} ...")
        segment_one(path, os.path.splitext(fname)[0], cfg)


if __name__ == "__main__":
    main()
