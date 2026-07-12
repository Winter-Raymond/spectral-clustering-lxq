"""
色彩空间可视化调节工具 — 支持 LAB / RGB / HSV 三种色彩空间
通过滑块调整各通道权重，实时查看原始图与加权效果对比
"""
import numpy as np
from PIL import Image
import gradio as gr
import os

RAW_DIR = "raw"


# ============ RGB <-> LAB ============

def rgb_to_lab(img):
    """RGB float32 [0,255] -> LAB float32"""
    R = img[..., 0] / 255.0
    G = img[..., 1] / 255.0
    B = img[..., 2] / 255.0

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


def lab_to_rgb(lab):
    """LAB float32 -> RGB uint8 [0,255]"""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]

    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0

    def finv(t):
        t3 = t ** 3
        mask = t3 > 0.008856
        out = np.empty_like(t)
        out[mask] = t3[mask]
        out[~mask] = (t[~mask] - 16.0 / 116.0) / 7.787
        return out

    X = 0.950456 * finv(fx)
    Y = finv(fy)
    Z = 1.088754 * finv(fz)

    R =  3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z
    G = -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z
    B =  0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z

    def gamma_correct(t):
        mask = t > 0.0031308
        out = np.empty_like(t)
        out[mask] = 1.055 * (t[mask] ** (1.0 / 2.4)) - 0.055
        out[~mask] = 12.92 * t[~mask]
        return np.clip(out, 0, 1)

    rgb = np.stack([gamma_correct(R), gamma_correct(G), gamma_correct(B)], axis=-1)
    return (rgb * 255).astype(np.uint8)


# ============ RGB <-> HSV ============

def rgb_to_hsv(img):
    """RGB uint8 [0,255] -> HSV float32 (H:0-360, S:0-1, V:0-1)"""
    r = img[..., 0].astype(np.float32) / 255.0
    g = img[..., 1].astype(np.float32) / 255.0
    b = img[..., 2].astype(np.float32) / 255.0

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


def hsv_to_rgb(hsv):
    """HSV float32 -> RGB uint8 [0,255]"""
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    Hnorm = H / 60.0
    C = V * S
    X = C * (1 - np.abs(Hnorm % 2 - 1))
    m = V - C

    m0 = (Hnorm >= 0) & (Hnorm < 1)
    m1 = (Hnorm >= 1) & (Hnorm < 2)
    m2 = (Hnorm >= 2) & (Hnorm < 3)
    m3 = (Hnorm >= 3) & (Hnorm < 4)
    m4 = (Hnorm >= 4) & (Hnorm < 5)
    m5 = (Hnorm >= 5) & (Hnorm < 6)

    R = np.where(m0, C, np.where(m1, X, np.where(m2, 0, np.where(m3, 0, np.where(m4, X, C)))))
    G = np.where(m0, X, np.where(m1, C, np.where(m2, C, np.where(m3, X, np.where(m4, 0, 0)))))
    B = np.where(m0, 0, np.where(m1, 0, np.where(m2, X, np.where(m3, C, np.where(m4, C, X)))))

    rgb = np.stack([(R + m), (G + m), (B + m)], axis=-1) * 255
    return np.clip(rgb, 0, 255).astype(np.uint8)


# ============ 可视化辅助 ============

def ch_vis(channel):
    """单通道 min-max 归一化到灰度图 [0,255]"""
    c = channel.astype(np.float32)
    rng = c.max() - c.min() + 1e-8
    gray = ((c - c.min()) / rng * 255).astype(np.uint8)
    return np.stack([gray] * 3, axis=-1)


def load_arr(image_path):
    if image_path is None:
        return None
    img = Image.open(image_path).convert("RGB")
    return np.array(img, dtype=np.float32)


# ============ 三套 process 函数 ============

def process_lab(image_path, w1, w2, w3):
    arr = load_arr(image_path)
    if arr is None:
        return [ch_vis(np.zeros((64, 64)))] * 5

    lab = rgb_to_lab(arr)
    lab_w = np.stack([
        np.clip(lab[..., 0] * w1, 0, 100),
        np.clip(lab[..., 1] * w2, -128, 127),
        np.clip(lab[..., 2] * w3, -128, 127),
    ], axis=-1)
    rgb_rec = lab_to_rgb(lab_w)

    return [arr.astype(np.uint8), rgb_rec,
            ch_vis(lab[..., 0]), ch_vis(lab[..., 1]), ch_vis(lab[..., 2])]


def process_rgb(image_path, w1, w2, w3):
    arr = load_arr(image_path)
    if arr is None:
        return [ch_vis(np.zeros((64, 64)))] * 5

    arr_w = np.stack([
        np.clip(arr[..., 0] * w1, 0, 255),
        np.clip(arr[..., 1] * w2, 0, 255),
        np.clip(arr[..., 2] * w3, 0, 255),
    ], axis=-1)

    return [arr.astype(np.uint8), arr_w.astype(np.uint8),
            ch_vis(arr[..., 0]), ch_vis(arr[..., 1]), ch_vis(arr[..., 2])]


def process_hsv(image_path, w1, w2, w3):
    arr = load_arr(image_path)
    if arr is None:
        return [ch_vis(np.zeros((64, 64)))] * 5

    hsv = rgb_to_hsv(arr)
    hsv_w = np.stack([
        np.clip(hsv[..., 0] * w1, 0, 360),
        np.clip(hsv[..., 1] * w2, 0, 1),
        np.clip(hsv[..., 2] * w3, 0, 1),
    ], axis=-1)
    rgb_rec = hsv_to_rgb(hsv_w)

    return [arr.astype(np.uint8), rgb_rec,
            ch_vis(hsv[..., 0]), ch_vis(hsv[..., 1]), ch_vis(hsv[..., 2])]


# ============ UI ============

def build_tab(name, ch_labels, process_fn):
    """构建一个色彩空间的 tab 面板"""
    with gr.Column():
        with gr.Row():
            with gr.Column(scale=1):
                s1 = gr.Slider(0, 3, value=1.0, step=0.01, label=ch_labels[0])
                s2 = gr.Slider(0, 3, value=1.0, step=0.01, label=ch_labels[1])
                s3 = gr.Slider(0, 3, value=1.0, step=0.01, label=ch_labels[2])

            with gr.Column(scale=4):
                with gr.Row():
                    orig = gr.Image(label="原图", width=320)
                    recon = gr.Image(label=f"{name} 加权重建", width=320)
                with gr.Row():
                    v1 = gr.Image(label=ch_labels[0], width=210)
                    v2 = gr.Image(label=ch_labels[1], width=210)
                    v3 = gr.Image(label=ch_labels[2], width=210)

    inputs = [s1, s2, s3]
    outputs = [orig, recon, v1, v2, v3]
    return inputs, outputs, process_fn


def build_demo():
    image_files = []
    if os.path.isdir(RAW_DIR):
        for f in sorted(os.listdir(RAW_DIR)):
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_files.append(os.path.join(RAW_DIR, f))

    with gr.Blocks(title="色彩空间可视化") as demo:
        gr.Markdown("""
        # 色彩空间实时可视化调节

        在三个色彩空间 (LAB / RGB / HSV) 中独立调整各通道权重，对比原始图与加权重建效果。

        | 色彩空间 | 通道 | 说明 |
        |----------|------|------|
        | **LAB** | L A B | 亮度 / 绿↔红 / 蓝↔黄 |
        | **RGB** | R G B | 红 / 绿 / 蓝 |
        | **HSV** | H S V | 色调 / 饱和度 / 明度 |
        """)

        img_selector = gr.Dropdown(
            label="选择图片",
            choices=image_files,
            value=image_files[0] if image_files else None,
        )

        with gr.Tabs():
            with gr.TabItem("LAB"):
                lab_inputs, lab_outputs, lab_fn = build_tab("LAB",
                    ["L 权重 (亮度)", "A 权重 (绿↔红)", "B 权重 (蓝↔黄)"],
                    process_lab)

            with gr.TabItem("RGB"):
                rgb_inputs, rgb_outputs, rgb_fn = build_tab("RGB",
                    ["R 权重 (红)", "G 权重 (绿)", "B 权重 (蓝)"],
                    process_rgb)

            with gr.TabItem("HSV"):
                hsv_inputs, hsv_outputs, hsv_fn = build_tab("HSV",
                    ["H 权重 (色调)", "S 权重 (饱和度)", "V 权重 (明度)"],
                    process_hsv)

        for inputs, outputs, fn in [
            (lab_inputs, lab_outputs, lab_fn),
            (rgb_inputs, rgb_outputs, rgb_fn),
            (hsv_inputs, hsv_outputs, hsv_fn),
        ]:
            full_inputs = [img_selector] + inputs
            for c in (inputs + [img_selector]):
                c.change(fn=lambda *a, f=fn: f(*a), inputs=full_inputs, outputs=outputs)
            demo.load(fn=lambda *a, f=fn: f(*a), inputs=full_inputs, outputs=outputs)

    return demo


if __name__ == "__main__":
    build_demo().launch(share=False)
