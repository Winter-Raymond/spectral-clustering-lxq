import numpy as np
from PIL import Image, ImageDraw
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from scipy import ndimage
import os
import time

RAW_DIR = "raw"
MASK_DIR = "mask"
OUT_DIR = "output"
DOWNLOAD_SIZE = (100, 100)
ALPHA = 0.5
N_NEIGHBORS = 20
L_WEIGHT = 0.5
A_WEIGHT = 1.0
B_WEIGHT = 10.0
MIN_AREA_RATIO = 0.003
DILATE_RADIUS = 6
CLEAN_MODE = "morphology"  # "morphology" 或者 "components"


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

    # Linearize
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


def build_features(img_array, alpha=2.0):
    h, w, _ = img_array.shape
    lab = rgb_to_lab(img_array).reshape(-1, 3)
    lab[:, 0] /= 100.0
    lab[:, 1] = (lab[:, 1] + 128.0) / 256.0
    lab[:, 2] = (lab[:, 2] + 128.0) / 256.0

    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    xs = xs.reshape(-1).astype(np.float32) / w
    ys = ys.reshape(-1).astype(np.float32) / h

    spatial = alpha * np.column_stack([xs, ys])
    features = np.hstack([lab, spatial])
    return features, (h, w)


def estimate_gamma(features):
    n = min(50, len(features) - 1)
    nn = NearestNeighbors(n_neighbors=n, metric='euclidean')
    nn.fit(features)
    distances, _ = nn.kneighbors(features)
    sigma = np.median(distances[:, -1])
    sigma = max(sigma, 1e-3)
    return 1.0 / (2.0 * sigma ** 2)


def determine_foreground(labels_2d):
    h, w = labels_2d.shape

    # both heuristics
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

    # Decide: if both heuristics agree, use that; else prefer border
    if fg_by_center == fg_by_border:
        return fg_by_center

    # Disagree — center region is ambiguous (mix of both clusters)
    # Trust border heuristic more: object rarely touches all 4 borders
    return fg_by_border


def remove_small_regions(mask, min_area):
    """Remove small connected components from both foreground and background.
    A foreground region smaller than min_area is flipped to background (black).
    A background hole smaller than min_area is flipped to foreground (white)."""
    mask = mask.astype(np.uint8)

    # Remove tiny foreground speckles
    fg_labeled, fg_num = ndimage.label(mask)
    fg_sizes = np.bincount(fg_labeled.ravel())
    for i in range(1, fg_num + 1):
        if fg_sizes[i] < min_area:
            mask[fg_labeled == i] = 0

    # Remove tiny background holes (small holes in the foreground)
    bg_mask = (mask == 0).astype(np.uint8)
    bg_labeled, bg_num = ndimage.label(bg_mask)
    bg_sizes = np.bincount(bg_labeled.ravel())
    for i in range(1, bg_num + 1):
        if bg_sizes[i] < min_area:
            mask[bg_labeled == i] = 255

    return mask


def morphology_clean(mask, dilate_radius, min_area_ratio):
    """Dilate to connect fragments, then remove small noise blobs.
    Dilation only (no erosion): aggressively bridges gaps.
    Connected-component area filter: removes spurious speckles afterward."""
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
    cleaned = remove_small_regions(mask_u8, min_area)

    return cleaned


def upsample_mask(mask_2d, original_size):
    mask_img = Image.fromarray((mask_2d * 255).astype(np.uint8))
    mask_img = mask_img.resize(original_size, Image.NEAREST)
    return np.array(mask_img)


def make_overlay(original_img, mask_fullres):
    """Create a visualization: original | mask overlay | mask"""
    arr = np.array(original_img)
    mask_bool = mask_fullres > 127

    # Overlay: green tint for foreground
    overlay = arr.copy().astype(np.float32)
    overlay[mask_bool, 1] = np.clip(overlay[mask_bool, 1] * 0.5 + 128, 0, 255)
    overlay = overlay.astype(np.uint8)

    # Raw mask as 3-channel
    mask_rgb = np.stack([mask_fullres] * 3, axis=-1)

    # Concatenate horizontally
    h, w = arr.shape[:2]
    border = np.zeros((h, 4, 3), dtype=np.uint8)
    composite = np.hstack([arr, border, overlay, border, mask_rgb])
    return Image.fromarray(composite)


def spectral_segment(image_path, name,
                     target_size=DOWNLOAD_SIZE, alpha=ALPHA,
                     n_neighbors=N_NEIGHBORS):
    img_array, original_img, original_size = load_and_preprocess(image_path, target_size)
    features, (h, w) = build_features(img_array, alpha)

    features = StandardScaler().fit_transform(features)
    features[:, 0] *= L_WEIGHT
    features[:, 1] *= A_WEIGHT
    features[:, 2] *= B_WEIGHT

    clustering = SpectralClustering(
        n_clusters=2,
        affinity='rbf',
        n_neighbors=n_neighbors,
        eigen_solver='arpack',
        assign_labels='kmeans',
        random_state=42
    )
    t0 = time.time()
    labels = clustering.fit_predict(features)
    t_cluster = time.time() - t0

    # Save cluster labels for debugging (resized to full)
    lbl_2d = labels.reshape(h, w)
    label_vis = Image.fromarray((lbl_2d * 255).astype(np.uint8))
    label_vis = label_vis.resize(original_size, Image.NEAREST)
    label_vis.save(os.path.join(OUT_DIR, f"{name}_clusters.png"))

    fg_label = determine_foreground(labels.reshape(h, w))
    mask_2d = (labels == fg_label).astype(np.uint8).reshape(h, w)

    mask_fullres = upsample_mask(mask_2d, original_size)

    n_pixels = original_size[0] * original_size[1]
    if CLEAN_MODE == "morphology":
        mask_fullres = morphology_clean(mask_fullres, DILATE_RADIUS, MIN_AREA_RATIO)
    else:
        min_area = max(1, int(n_pixels * MIN_AREA_RATIO))
        mask_fullres = remove_small_regions(mask_fullres, min_area)
    mask_img = Image.fromarray(mask_fullres)
    mask_img.save(os.path.join(MASK_DIR, f"{name}_mask.png"))
    mask_img.save(os.path.join(OUT_DIR, f"{name}_mask.png"))

    # Visualization
    viz = make_overlay(original_img, mask_fullres)
    viz.save(os.path.join(OUT_DIR, f"{name}_viz.png"))

    t_post = time.time() - t0 - t_cluster

    fg_pct = mask_fullres.mean() / 255.0 * 100
    print(f"  {name}: fg={fg_pct:.1f}% | cluster={t_cluster:.2f}s post={t_post:.2f}s")
    return mask_fullres


def main():
    os.makedirs(MASK_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    for fname in sorted(os.listdir(RAW_DIR)):
        if not fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            continue
        name = os.path.splitext(fname)[0]
        input_path = os.path.join(RAW_DIR, fname)
        print(f"Processing {fname}...")
        spectral_segment(input_path, name)


if __name__ == "__main__":
    main()
