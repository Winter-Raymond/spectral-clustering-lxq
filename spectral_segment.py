import numpy as np
from PIL import Image, ImageDraw
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from itertools import combinations
from math import factorial
import os
import sys
import time
import yaml


def load_config(path="config.yaml"):
    if os.path.exists(path):
        with open(path) as f:
            return yaml.safe_load(f)
    return {
        "io": {"raw_dir": "raw", "mask_dir": "mask", "out_dir": "output"},
        "clustering": {
            "downsample_size": [100, 100], "alpha": 3.0, "n_neighbors": 20,
            "n_clusters": 2, "affinity": "rbf", "eigen_solver": "arpack",
            "assign_labels": "kmeans", "random_state": 42,
        },
        "color_space": {
            "mode": "LAB",
            "lab_weights": [0.5, 1.0, 10.0],
            "rgb_weights": [1.0, 1.0, 1.0],
            "hsv_weights": [1.0, 1.0, 1.0],
            "rgb_fix": True, "rgb_chroma_floor": 0.08,
            "auto_weights": False,
            "auto_center_ratio": 0.05, "auto_border_width": 0.10,
            "auto_threshold": 0.05, "auto_min_std": 0.02,
            "auto_high_weight": 2.0, "auto_low_weight": 0.2,
        },
        "postprocess": {
            "min_area_ratio": 0.003, "dilate_radius": 6,
            "clean_mode": "morphology",
        },
        "runtime": {"files": [], "diagnostics": True},
    }


def load_and_preprocess(image_path, target_size):
    img = Image.open(image_path).convert("RGB")
    original_size = img.size
    img_small = img.resize(target_size, Image.LANCZOS)
    img_array = np.array(img_small, dtype=np.float32)
    return img_array, img, original_size


def rgb_to_lab(img_array):
    R = img_array[..., 0] / 255.0
    G = img_array[..., 1] / 255.0
    B = img_array[..., 2] / 255.0

    mask = R > 0.04045
    R[mask] = ((R[mask] + 0.055) / 1.055) ** 2.4
    R[~mask] /= 12.92
    mask = G > 0.04045
    G[mask] = ((G[mask] + 0.055) / 1.055) ** 2.4
    G[~mask] /= 12.92
    mask = B > 0.04045
    B[mask] = ((B[mask] + 0.055) / 1.055) ** 2.4
    B[~mask] /= 12.92

    X = 0.4124564 * R + 0.3575761 * G + 0.1804375 * B
    Y = 0.2126729 * R + 0.7151522 * G + 0.0721750 * B
    Z = 0.0193339 * R + 0.1191920 * G + 0.9503041 * B

    X /= 0.950456
    Z /= 1.088754

    def f(t):
        mask = t > 0.008856
        out = np.empty_like(t)
        out[mask] = np.cbrt(t[mask])
        out[~mask] = 7.787 * t[~mask] + 16.0 / 116.0
        return out

    L = 116.0 * f(Y) - 16.0
    a = 500.0 * (f(X) - f(Y))
    b = 200.0 * (f(Y) - f(Z))
    return np.stack([L, a, b], axis=-1)


def rgb_to_hsv(img):
    r = img[..., 0] / 255.0
    g = img[..., 1] / 255.0
    b = img[..., 2] / 255.0

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    H = np.zeros_like(r)
    mask_r = cmax == r
    mask_g = cmax == g
    mask_b = cmax == b
    H[mask_r] = 60.0 * (((g[mask_r] - b[mask_r]) / (delta[mask_r] + 1e-8)) % 6)
    H[mask_g] = 60.0 * (((b[mask_g] - r[mask_g]) / (delta[mask_g] + 1e-8)) + 2)
    H[mask_b] = 60.0 * (((r[mask_b] - g[mask_b]) / (delta[mask_b] + 1e-8)) + 4)

    S = np.where(cmax > 0, delta / (cmax + 1e-8), 0.0)
    V = cmax
    return np.stack([H, S, V], axis=-1)


def build_features(img_array, alpha, color_space, rgb_fix, chroma_floor):
    h, w, _ = img_array.shape

    if color_space == "LAB":
        lab = rgb_to_lab(img_array).reshape(-1, 3)
        lab[:, 0] /= 100.0
        lab[:, 1] = (lab[:, 1] + 128.0) / 256.0
        lab[:, 2] = (lab[:, 2] + 128.0) / 256.0
        color = lab
    elif color_space == "HSV":
        hsv = rgb_to_hsv(img_array).reshape(-1, 3)
        hsv[:, 0] /= 360.0
        color = hsv
    else:
        rgb = img_array.reshape(-1, 3).astype(np.float32) / 255.0
        if rgb_fix:
            mask = rgb > 0.04045
            rgb[mask] = ((rgb[mask] + 0.055) / 1.055) ** 2.4
            rgb[~mask] /= 12.92
            total = np.maximum(rgb.sum(axis=1, keepdims=True), chroma_floor)
            color = rgb / total
        else:
            color = rgb

    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    xs = xs.reshape(-1).astype(np.float32) / w
    ys = ys.reshape(-1).astype(np.float32) / h

    spatial = alpha * np.column_stack([xs, ys])
    features = np.hstack([color, spatial])
    return features, (h, w)


def determine_foreground(labels_2d):
    h, w = labels_2d.shape

    cy, cx = h // 2, w // 2
    window_radius = max(3, min(h, w) // 20)
    y0, y1 = max(0, cy - window_radius), min(h, cy + window_radius + 1)
    x0, x1 = max(0, cx - window_radius), min(w, cx + window_radius + 1)
    center_region = labels_2d[y0:y1, x0:x1]
    vals, cnts = np.unique(center_region, return_counts=True)
    fg_by_center = vals[np.argmax(cnts)]

    border_pixels = np.concatenate([
        labels_2d[0, :], labels_2d[-1, :],
        labels_2d[:, 0], labels_2d[:, -1]
    ])
    vals, cnts = np.unique(border_pixels, return_counts=True)
    bg_by_border = vals[np.argmax(cnts)] if len(vals) == 2 else -1
    fg_by_border = 1 - bg_by_border if bg_by_border >= 0 else fg_by_center

    if fg_by_center == fg_by_border:
        return fg_by_center
    return fg_by_border


def remove_small_regions(mask, min_area):
    mask = mask.astype(np.uint8)

    fg_labeled, fg_num = ndimage.label(mask)
    fg_sizes = np.bincount(fg_labeled.ravel())
    for i in range(1, fg_num + 1):
        if fg_sizes[i] < min_area:
            mask[fg_labeled == i] = 0

    bg_mask = (mask == 0).astype(np.uint8)
    bg_labeled, bg_num = ndimage.label(bg_mask)
    bg_sizes = np.bincount(bg_labeled.ravel())
    for i in range(1, bg_num + 1):
        if bg_sizes[i] < min_area:
            mask[bg_labeled == i] = 255

    return mask


def morphology_clean(mask, dilate_radius, min_area_ratio):
    def make_se(radius):
        se = ndimage.generate_binary_structure(2, 1)
        for _ in range(radius):
            se = ndimage.binary_dilation(se)
        return se

    mask_bool = mask > 127
    dilated = ndimage.binary_dilation(mask_bool, structure=make_se(dilate_radius))
    mask_u8 = (dilated.astype(np.uint8)) * 255

    h, w = mask_u8.shape
    min_area = max(1, int(h * w * min_area_ratio))
    return remove_small_regions(mask_u8, min_area)


def upsample_mask(mask_2d, original_size):
    mask_img = Image.fromarray((mask_2d * 255).astype(np.uint8))
    mask_img = mask_img.resize(original_size, Image.NEAREST)
    return np.array(mask_img)


def make_overlay(original_img, mask_fullres):
    arr = np.array(original_img)
    mask_bool = mask_fullres > 127

    overlay = arr.copy().astype(np.float32)
    overlay[mask_bool, 1] = np.clip(overlay[mask_bool, 1] * 0.5 + 128, 0, 255)
    overlay = overlay.astype(np.uint8)

    mask_rgb = np.stack([mask_fullres] * 3, axis=-1)

    h, w = arr.shape[:2]
    border = np.zeros((h, 4, 3), dtype=np.uint8)
    composite = np.hstack([arr, border, overlay, border, mask_rgb])
    return Image.fromarray(composite)


# ===================== 自动权重 =====================

def compute_auto_weights(features, h, w, cs):
    """Compute per-channel weights from center vs border contrast.
    Only the channel with largest center-border diff gets high weight.
    If max diff < threshold, keep all weights at 1.0 (no override)."""
    fmaps = features.reshape(h, w, -1)

    c_ratio = cs.get("auto_center_ratio", 0.05)
    b_width = cs.get("auto_border_width", 0.10)
    threshold = cs.get("auto_threshold", 0.05)
    min_std = cs.get("auto_min_std", 0.02)
    high = cs.get("auto_high_weight", 2.0)
    low = cs.get("auto_low_weight", 0.2)

    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    ys = ys.astype(np.float32)
    xs = xs.astype(np.float32)

    cr = max(1.0, h * c_ratio / 2)
    cc = max(1.0, w * c_ratio / 2)
    center_mask = (np.abs(xs - w / 2) < cc) & (np.abs(ys - h / 2) < cr)

    border = max(1.0, min(h, w) * b_width)
    border_mask = (xs < border) | (xs >= w - border) | (ys < border) | (ys >= h - border)

    center_mean = fmaps[center_mask].mean(axis=0)[:3]
    border_mean = fmaps[border_mask].mean(axis=0)[:3]

    diffs = np.abs(center_mean - border_mean)
    best = int(np.argmax(diffs))
    if diffs[best] >= threshold and np.std(diffs) >= min_std:
        weights = np.full(3, low)
        weights[best] = high
    else:
        weights = np.array([1.0, 1.0, 1.0])

    return weights, diffs


# ===================== 诊断可视化 =====================

CHANNEL_NAMES = {
    "LAB": ["L ", "A ", "B ", "x", "y"],
    "RGB": ["R", "G", "B", "x", "y"],
    "HSV": ["H", "S", "V", "x", "y"],
}

CHANNEL_LABELS = {
    "LAB": ["L (Lightness)", "A (Green-Red)", "B (Blue-Yellow)", "x coordinate", "y coordinate"],
    "RGB": ["R (Red)", "G (Green)", "B (Blue)", "x coordinate", "y coordinate"],
    "HSV": ["H (Hue)", "S (Saturation)", "V (Value)", "x coordinate", "y coordinate"],
}


def cluster_sep_score(features, labels):
    """Fisher-like cluster separation: ratio of between/within scatter."""
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return 0.0

    overall_mean = features.mean(axis=0)
    between, within = 0.0, 0.0
    for lbl in uniq:
        mask = labels == lbl
        cl_mean = features[mask].mean(axis=0)
        n_k = mask.sum()
        between += n_k * np.sum((cl_mean - overall_mean) ** 2)
        within += np.sum((features[mask] - cl_mean) ** 2)

    return between / (within + 1e-8)


def compute_shapley(features, labels):
    """Shapley values for 5 features using cluster_sep_score as value fn."""
    n_features = features.shape[1]
    shapley = np.zeros(n_features)

    precomputed = {}
    for r in range(n_features + 1):
        for S in combinations(range(n_features), r):
            idx = sorted(S)
            key = tuple(idx)
            if key not in precomputed:
                precomputed[key] = cluster_sep_score(features[:, idx], labels) if idx else 0.0

    for i in range(n_features):
        total = 0.0
        for r in range(n_features):
            for S in combinations([j for j in range(n_features) if j != i], r):
                key_without = tuple(sorted(S))
                key_with = tuple(sorted(S + (i,)))
                margin = precomputed[key_with] - precomputed[key_without]
                weight = factorial(r) * factorial(n_features - r - 1) / factorial(n_features)
                total += weight * margin
        shapley[i] = total

    return shapley


def compute_separation_scores(features, labels):
    """Per-channel separation: normalized |mu0 - mu1| / (sigma0 + sigma1)."""
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return np.zeros(features.shape[1])

    mask0, mask1 = labels == uniq[0], labels == uniq[1]
    m0, s0 = features[mask0].mean(axis=0), features[mask0].std(axis=0)
    m1, s1 = features[mask1].mean(axis=0), features[mask1].std(axis=0)

    return np.abs(m0 - m1) / (s0 + s1 + 1e-8)


def plot_feature_histograms(features, labels, ch_names, ch_full, out_path):
    """Per-channel overlaid histograms of cluster 0 vs cluster 1."""
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return
    n = features.shape[1]
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.0))
    if n == 1:
        axes = [axes]

    colors = ["#e74c3c", "#3498db"]
    for i in range(n):
        ax = axes[i]
        for j, lbl in enumerate(uniq):
            vals = features[labels == lbl, i]
            ax.hist(vals, bins=40, alpha=0.5, color=colors[j], density=True,
                    label=f"cluster {lbl}")
        ax.set_title(ch_names[i], fontsize=12, fontweight="bold")
        ax.tick_params(labelsize=8)

    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Feature Distributions by Cluster", fontsize=13, y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def plot_spectral_embedding(features, labels, ch_full, out_path):
    """2D scatter of the two most separable feature dims."""
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return

    sep = compute_separation_scores(features, labels)
    top2 = np.argsort(sep)[-2:][::-1]
    x, y = top2[0], top2[1]

    fig, ax = plt.subplots(figsize=(8, 7))

    sample = min(5000, len(features))
    idx = np.random.choice(len(features), sample, replace=False)
    colors = ["#e74c3c", "#3498db"]

    for j, lbl in enumerate(uniq):
        mask = labels[idx] == lbl
        ax.scatter(features[idx][mask, x], features[idx][mask, y],
                   s=3, alpha=0.5, color=colors[j], label=f"cluster {lbl}")

    ax.set_xlabel(ch_full[x], fontsize=11)
    ax.set_ylabel(ch_full[y], fontsize=11)
    ax.set_title("Spectral Embedding (Top-2 Separable Dims)", fontsize=12)
    ax.legend(fontsize=10, markerscale=3)
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_importance(features, labels, ch_names, ch_full, out_path):
    """Grouped bar chart: separation scores vs Shapley values."""
    sep = compute_separation_scores(features, labels)
    shap = compute_shapley(features, labels)
    shap_norm = shap / (np.abs(shap).sum() + 1e-8)

    x = np.arange(len(ch_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars1 = ax.bar(x - width / 2, sep, width, label="Separation Score", color="#2ecc71")
    bars2 = ax.bar(x + width / 2, shap_norm, width, label="Shapley (norm)", color="#9b59b6")

    ax.set_xticks(x)
    ax.set_xticklabels(ch_full, fontsize=9, rotation=15, ha="right")
    ax.set_ylabel("Importance", fontsize=11)
    ax.set_title("Channel Importance", fontsize=13)
    ax.legend(fontsize=10)
    ax.tick_params(labelsize=9)

    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., h + max(sep) * 0.02,
                f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., h + max(abs(shap_norm)) * 0.02,
                f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_channel_maps(features, labels, h, w, ch_names, out_path):
    """2x3 grid: 5 channel heatmaps + cluster label map in spatial layout."""
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return

    fmaps = features.reshape(h, w, -1)
    lmap = labels.reshape(h, w)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()

    # 5 channel heatmaps
    for i in range(5):
        ax = axes[i]
        im = ax.imshow(fmaps[:, :, i], cmap="viridis", origin="upper",
                       aspect="equal")
        ax.set_title(ch_names[i], fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # cluster label map
    ax = axes[5]
    cmap = plt.matplotlib.colors.ListedColormap(["#e74c3c", "#3498db"])
    ax.imshow(lmap, cmap=cmap, origin="upper", aspect="equal")
    ax.set_title("Cluster Labels", fontsize=11, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    # legend
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#e74c3c", label=f"cluster {uniq[0]}"),
        Patch(color="#3498db", label=f"cluster {uniq[1]}"),
    ], loc="upper right", fontsize=8, framealpha=0.8)

    fig.suptitle("Per-Pixel Channel Maps & Cluster Assignment", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def plot_diagnostics(features, labels, h, w, color_space, name, out_dir):
    uniq = np.unique(labels)
    if len(uniq) < 2:
        print(f"  [diag] {name}: only one cluster, skipping diagnostics")
        return

    ch_names = CHANNEL_NAMES.get(color_space, CHANNEL_NAMES["LAB"])
    ch_full  = CHANNEL_LABELS.get(color_space, CHANNEL_LABELS["LAB"])
    base = os.path.join(out_dir, name)

    # plot_feature_histograms(features, labels, ch_names, ch_full, f"{base}_hist.png")
    # plot_spectral_embedding(features, labels, ch_full, f"{base}_embed.png")
    # plot_importance(features, labels, ch_names, ch_full, f"{base}_importance.png")
    plot_channel_maps(features, labels, h, w, ch_names, f"{base}_channels.png")
    print(f"  [diag] saved: {base}_hist.png | _embed.png | _importance.png | _channels.png")


# ===================== 主流程 =====================

def spectral_segment(image_path, name, cfg):
    io = cfg["io"]
    cl = cfg["clustering"]
    cs = cfg["color_space"]
    pp = cfg["postprocess"]

    target_size = tuple(cl["downsample_size"])
    alpha = cl["alpha"]
    n_neighbors = cl["n_neighbors"]
    color_space = cs["mode"]
    rgb_fix = cs["rgb_fix"]
    chroma_floor = cs["rgb_chroma_floor"]

    img_array, original_img, original_size = load_and_preprocess(image_path, target_size)
    features, (h, w) = build_features(img_array, alpha, color_space, rgb_fix, chroma_floor)
    features_raw = features.copy()

    wmap = {"LAB": list(cs["lab_weights"]), "RGB": list(cs["rgb_weights"]), "HSV": list(cs["hsv_weights"])}
    if cs.get("auto_weights", False):
        auto_w, diffs = compute_auto_weights(features_raw, h, w, cs)
        wmap[color_space] = auto_w.tolist()
        print(f"  [auto] {name}: diffs = {diffs.round(4).tolist()} std = {np.std(diffs):.4f} | weights = {auto_w.round(3).tolist()}")
    
    features = StandardScaler().fit_transform(features)
    weights = wmap[color_space]
    features[:, 0] *= weights[0]
    features[:, 1] *= weights[1]
    features[:, 2] *= weights[2]

    clustering = SpectralClustering(
        n_clusters=cl["n_clusters"],
        affinity=cl["affinity"],
        n_neighbors=n_neighbors,
        eigen_solver=cl["eigen_solver"],
        assign_labels=cl["assign_labels"],
        random_state=cl["random_state"],
    )
    t0 = time.time()
    labels = clustering.fit_predict(features)
    t_cluster = time.time() - t0

    lbl_2d = labels.reshape(h, w)
    label_vis = Image.fromarray((lbl_2d * 255).astype(np.uint8))
    label_vis = label_vis.resize(original_size, Image.NEAREST)
    label_vis.save(os.path.join(io["out_dir"], f"{name}_clusters.png"))

    fg_label = determine_foreground(labels.reshape(h, w))
    mask_2d = (labels == fg_label).astype(np.uint8).reshape(h, w)

    mask_fullres = upsample_mask(mask_2d, original_size)

    # 保存后处理前原始掩码
    mask_raw = Image.fromarray((mask_2d * 255).astype(np.uint8)).resize(original_size, Image.NEAREST)
    mask_raw.save(os.path.join(io["out_dir"], f"{name}_mask_raw.png"))

    n_pixels = original_size[0] * original_size[1]
    if pp["clean_mode"] == "morphology":
        mask_fullres = morphology_clean(mask_fullres, pp["dilate_radius"], pp["min_area_ratio"])
    else:
        min_area = max(1, int(n_pixels * pp["min_area_ratio"]))
        mask_fullres = remove_small_regions(mask_fullres, min_area)

    # 保存后处理前/后对比图
    mask_raw_arr = np.array(mask_raw)
    mask_clean_arr = mask_fullres
    border_strip = np.zeros((mask_clean_arr.shape[0], 4, 3), dtype=np.uint8)
    mask_raw_rgb = np.stack([mask_raw_arr]*3, axis=-1).astype(np.uint8)
    mask_clean_rgb = np.stack([mask_clean_arr]*3, axis=-1).astype(np.uint8)
    cmp = np.hstack([mask_raw_rgb, border_strip, mask_clean_rgb])
    Image.fromarray(cmp).save(os.path.join(io["out_dir"], f"{name}_mask_cmp.png"))

    mask_img = Image.fromarray(mask_fullres)
    mask_img.save(os.path.join(io["mask_dir"], f"{name}_mask.png"))
    mask_img.save(os.path.join(io["out_dir"], f"{name}_mask.png"))

    viz = make_overlay(original_img, mask_fullres)
    viz.save(os.path.join(io["out_dir"], f"{name}_viz.png"))

    t_post = time.time() - t0 - t_cluster

    fg_pct = mask_fullres.mean() / 255.0 * 100
    print(f"  [{color_space}] {name}: fg={fg_pct:.1f}% | cluster={t_cluster:.2f}s post={t_post:.2f}s")

    if cfg.get("runtime", {}).get("diagnostics", False):
        plot_diagnostics(features, labels, h, w, color_space, name, io["out_dir"])

    return mask_fullres


def main():
    cfg_file = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    cfg = load_config(cfg_file)
    io = cfg["io"]
    rt = cfg.get("runtime", {})

    os.makedirs(io["mask_dir"], exist_ok=True)
    os.makedirs(io["out_dir"], exist_ok=True)

    target_files = rt.get("files", [])
    if target_files:
        file_list = target_files
    else:
        file_list = sorted(os.listdir(io["raw_dir"]))

    for fname in file_list:
        if not fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            continue
        name = os.path.splitext(fname)[0]
        input_path = os.path.join(io["raw_dir"], fname)
        if not os.path.isfile(input_path):
            print(f"  [warn] file not found: {input_path}")
            continue
        print(f"Processing {fname}...")
        spectral_segment(input_path, name, cfg)


if __name__ == "__main__":
    main()
