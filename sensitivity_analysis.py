"""
参数敏感性分析: n_neighbors, sigma, threshold, auto_low_weight, auto_high_weight
对每张测试图, 固定其他参数, 扫描目标参数的多个取值, 记录前景占比。
输出: output_manual/sensitivity_*.png (独立 PNG 折线图)
"""
import numpy as np
import yaml
import os, sys, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral_segment_mannual import *


BASE_CFG = "manual_config.yaml"
SWEEP_CFG = "/tmp/sensitivity_sweep.yaml"
OUT_DIR = "output_manual"
IMAGES = ["aircraft.png", "bear.png", "sheep.png"]


def sweep_param(param_name, values, base_cfg, images, label_fn=None):
    """扫描单个参数, 返回 {img: {val: fg%}} 和 耗时 {img: [seconds]}."""
    if label_fn is None:
        label_fn = lambda v: v

    results = {img: {} for img in images}
    times   = {img: []  for img in images}

    for v in values:
        cfg = yaml.safe_load(open(base_cfg))
        # 根据参数名写入对应位置
        if param_name == "n_neighbors":
            cfg["graph"]["n_neighbors"] = int(v)
        elif param_name == "sigma":
            cfg["graph"]["sigma"] = float(v)
        elif param_name == "threshold":
            cfg["graph"]["threshold"] = float(v)
        elif param_name == "auto_low_weight":
            cfg["color_space"]["auto_low_weight"] = float(v)
        elif param_name == "auto_high_weight":
            cfg["color_space"]["auto_high_weight"] = float(v)
        else:
            raise ValueError(f"Unknown param: {param_name}")

        cfg["runtime"]["files"] = images
        cfg["sam"]["enabled"] = False  # 关 SAM 纯测参数
        with open(SWEEP_CFG, "w") as f:
            yaml.dump(cfg, f)

        for img_name in images:
            os.makedirs(cfg["io"]["out_dir"], exist_ok=True)
            os.makedirs(cfg["io"]["mask_dir"], exist_ok=True)
            t0 = time.time()
            segment_one(os.path.join(cfg["io"]["raw_dir"], img_name),
                       os.path.splitext(img_name)[0], cfg)
            elapsed = time.time() - t0

            mask_path = os.path.join(cfg["io"]["mask_dir"],
                                     f"{os.path.splitext(img_name)[0]}_mask.png")
            m = np.array(Image.open(mask_path))
            fg_pct = (m > 127).mean() * 100
            results[img_name][v] = fg_pct
            times[img_name].append(elapsed)

        # 清理中间文件
        import shutil
        for d in [cfg["io"]["out_dir"], cfg["io"]["mask_dir"]]:
            if os.path.exists(d):
                shutil.rmtree(d, ignore_errors=True)

    return results, times


def plot_sensitivity(param_name, values, results, out_path, xlabel=None):
    """画折线图: x=参数值, y=前景% (三张图不同颜色)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"aircraft.png": "#e74c3c", "bear.png": "#f39c12", "sheep.png": "#3498db"}
    markers = {"aircraft.png": "o", "bear.png": "s", "sheep.png": "^"}

    for img in IMAGES:
        ys = [results[img][v] for v in values]
        ax.plot(values, ys, color=colors[img], marker=markers[img],
                markersize=6, linewidth=2, label=img.replace(".png", ""))

    ax.set_xlabel(xlabel if xlabel else param_name, fontsize=12)
    ax.set_ylabel("Foreground %", fontsize=12)
    ax.set_title(f"Sensitivity: {param_name}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ─── 1. n_neighbors ───
    print("\n=== Sweep: n_neighbors ===")
    vals = [3, 5, 10, 15, 20, 30, 40, 50]
    res, _ = sweep_param("n_neighbors", vals, BASE_CFG, IMAGES)
    plot_sensitivity("n_neighbors", vals, res,
                     os.path.join(OUT_DIR, "sensitivity_n_neighbors.png"),
                     "n_neighbors (KNN)")

    # ─── 2. sigma ───
    print("\n=== Sweep: sigma ===")
    vals = [0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0]
    res, _ = sweep_param("sigma", vals, BASE_CFG, IMAGES)
    plot_sensitivity("sigma", vals, res,
                     os.path.join(OUT_DIR, "sensitivity_sigma.png"),
                     "sigma (RBF bandwidth)")

    # ─── 3. threshold ───
    print("\n=== Sweep: threshold ===")
    vals = [0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 0.9]
    res, _ = sweep_param("threshold", vals, BASE_CFG, IMAGES)
    plot_sensitivity("threshold", vals, res,
                     os.path.join(OUT_DIR, "sensitivity_threshold.png"),
                     "threshold (edge weight cutoff)")

    # ─── 4. auto_low_weight ───
    print("\n=== Sweep: auto_low_weight ===")
    vals = [0.001, 0.01, 0.1, 0.2, 0.5, 0.8, 1.0]
    res, _ = sweep_param("auto_low_weight", vals, BASE_CFG, IMAGES)
    plot_sensitivity("auto_low_weight", vals, res,
                     os.path.join(OUT_DIR, "sensitivity_auto_low.png"),
                     "auto_low_weight")

    # ─── 5. auto_high_weight ───
    print("\n=== Sweep: auto_high_weight ===")
    vals = [1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0]
    res, _ = sweep_param("auto_high_weight", vals, BASE_CFG, IMAGES)
    plot_sensitivity("auto_high_weight", vals, res,
                     os.path.join(OUT_DIR, "sensitivity_auto_high.png"),
                     "auto_high_weight")

    print(f"\n所有敏感性图表已保存至 {OUT_DIR}/")


if __name__ == "__main__":
    main()
