"""
SAM (Segment Anything) 精修模块。
将谱聚类生成的粗掩码作为 box prompt 输入 SAM，输出精细掩码。

用法:
    python3 sam_refine.py <原图路径> <粗掩码路径> <输出路径>

或在代码中调用:
    from sam_refine import sam_refine
    sam_refine("raw/aircraft.png", "mask_manual/aircraft_mask.png",
               "mask_manual/aircraft_mask.png", model_path)
"""
import numpy as np
import cv2
import torch
import os
import sys


_model_cache = None   # 模型单例缓存


def get_sam(model_path, device="cuda"):
    global _model_cache
    if _model_cache is not None:
        return _model_cache

    from segment_anything import sam_model_registry, SamPredictor

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"SAM 权重文件不存在: {model_path}")

    if device == "cuda" and not torch.cuda.is_available():
        print("  [SAM] CUDA 不可用, 降级到 CPU")
        device = "cpu"

    sam = sam_model_registry["vit_b"](checkpoint=model_path)
    sam.to(device=device)
    _model_cache = SamPredictor(sam)
    return _model_cache


def largest_contour_bbox(mask_u8):
    """从二值掩码提取最大连通域的 bounding box，失败则返回 None."""
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    best = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(best)
    if area < 10:
        return None
    x, y, w, h = cv2.boundingRect(best)
    return np.array([[x, y, x + w - 1, y + h - 1]], dtype=np.float32)


def sam_refine(image_path, mask_path, output_path, model_path, device="cuda"):
    """用 SAM 精修粗掩码。

    Args:
        image_path:  原始图片路径
        mask_path:   粗掩码路径 (0-255 单通道)
        output_path: 输出掩码路径
        model_path:  SAM 权重路径
        device:      "cuda" 或 "cpu"
    """
    predictor = get_sam(model_path, device)

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"图片不存在: {image_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"掩码不存在: {mask_path}")

    predictor.set_image(image_rgb)

    # 用粗掩码最大连通域作为 box prompt
    input_box = largest_contour_bbox(mask)
    if input_box is None:
        print("  [SAM] 未找到有效连通域, 跳过精修")
        return

    masks, scores, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_box,
        multimask_output=False,
    )

    refined = (masks[0].astype(np.uint8)) * 255
    cv2.imwrite(output_path, refined)

    # 打印变化量
    raw_pct = (mask > 127).mean() * 100
    new_pct = (refined > 127).mean() * 100
    print(f"  [SAM] {os.path.basename(mask_path)}: {raw_pct:.1f}% -> {new_pct:.1f}% (score={scores[0]:.3f})")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("用法: python3 sam_refine.py <原图> <粗掩码> <输出掩码> [模型路径]")
        sys.exit(1)
    img = sys.argv[1]
    msk = sys.argv[2]
    out = sys.argv[3]
    mdl = sys.argv[4] if len(sys.argv) > 4 else "models/sam_vit_b_01ec64.pth"
    sam_refine(img, msk, out, mdl)
