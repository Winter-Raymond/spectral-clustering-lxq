# 基于谱聚类的图像前景分割

使用谱聚类（Spectral Clustering）从图片中分离前景目标，生成二值掩码。支持手工幂法（PDF 合规）和 sklearn ARPACK 两种求解器，共享同一预处理管线。可通过 SAM (Segment Anything) 精修边界。

## 快速开始

```bash
pip install numpy scipy scikit-learn Pillow pyyaml matplotlib

# 放入图片到 raw/，然后：
python3 spectral_segment.py          # sklearn 版 (ARPACK, 快速精确)
python3 spectral_segment_mannual.py  # 手动版 (幂法, PDF合规, 用 yolo 环境)

# SAM 精修（需 torch + segment-anything，用 yolo 环境）
# 在 manual_config.yaml 中设 sam.enabled: true
```

**推荐配置**：RGB 色彩空间 + 色度归一化 + 自动权重 + SAM 精修。

## 两个版本

| 版本 | 文件 | 配置 | 核心算法 | 环境 |
|------|------|------|---------|------|
| sklearn 版 | `spectral_segment.py` | `config.yaml` | sklearn + ARPACK + KNN 图 | base |
| 手动版 | `spectral_segment_mannual.py` | `manual_config.yaml` | 幂法 + 手动 k-means + KNN 图 | yolo |

两个版本共用预处理管线：`build_features` + `auto_weights` + `StandardScaler` + 通道权重，仅核心求解器不同。结果对标（均关闭 SAM）：

| 图片 | sklearn (ARPACK) | manual (幂法) | 差异 |
|------|-----------------|---------------|------|
| aircraft | fg=8.8% | fg=8.7% | −0.1% |
| bear | fg=28.6% | fg=28.1% | −0.5% |
| sheep | fg=13.2% | fg=12.6% | −0.6% |

## 算法流程

```
原始图片 → 降采样 → 色彩特征向量 [c0, c1, c2, αx, αy]
    → StandardScaler → 通道权重缩放(含auto_weights)
    → KNN图 + 谱聚类(RBF核, n_clusters=2)
    → 前景判定(中心+边缘启发式)
    → 后处理: 膨胀→面积过滤→腐蚀
    → [可选] SAM精修
    → 保存掩码
```

每个像素映射为 5 维特征向量：3 个色彩通道 + 2 个空间坐标。

## 色彩空间与消融结果

| 模式 | 特征 | 适用场景 |
|------|------|---------|
| `RGB + rgb_fix` | r,g,b 色度坐标（亮度无关） | **推荐**：auto_weights 配合使用 |
| `LAB` | L, A, B (亮度, 绿-红, 蓝-黄) | 颜色差异为主 |
| `HSV` | H, S, V (色调, 饱和度, 明度) | 色相差异为主 |

### 消融实验：`auto_weights` × `rgb_fix`

| auto_weights | rgb_fix | aircraft | bear | sheep |
|-------------|---------|----------|------|-------|
| ✗ | ✗ | 47.1% ❌ | 29.9% | 9.3% |
| ✗ | ✓ | 8.0% | 28.7% | 12.2% |
| ✓ | ✗ | 98.3% ❌ | 30.0% | 10.2% |
| ✓ | ✓ | **8.7%** ✓ | **28.1%** ✓ | **12.6%** ✓ |

**结论**：`rgb_fix` 是稳定前提，关闭即崩溃；`auto_weights` 在色度空间上做微调增强。二者同时开启是最佳配置。

## 自动权重系统

不再手动为每张图调权重。算法自动分析：

```
1. 取图像中心 20% 区域 → 前景参考值
2. 取图像边缘 20% 条带 → 背景参考值
3. 每通道计算 |center_mean - border_mean| = diff[c]
4. 选出 diff 最大的通道 best = argmax(diff)
5. 若 diff[best] ≥ threshold 且 std(diffs) ≥ min_std：
     weights[best] = high, 其余 = low
   否则：weights = [1.0, 1.0, 1.0]
```

当前运行输出：
```
aircraft: diffs=[0.077, 0.035, 0.201] → weights=[0.2, 0.2, 2.0] (B通道主导)
bear:     diffs=[0.135, 0.243, 0.212] → weights=[0.2, 2.0, 0.2] (A通道主导)
sheep:    diffs=[0.005, 0.155, 0.150] → weights=[0.2, 2.0, 0.2] (A通道主导)
```

## 后处理流水线

```
原始掩码 → 膨胀(连接碎片) → 面积过滤(消噪+填洞) → 腐蚀(收紧边缘) → 最终掩码
```

## SAM (Segment Anything) 精修

将谱聚类粗掩码作为 box prompt 输入 Meta SAM，输出边缘极细的掩码：

| 图片 | 谱聚类 | SAM 精修 | score | 改善 |
|------|--------|---------|-------|------|
| aircraft | 8.7% | 7.9% | 0.949 | 边界微调 |
| bear | 28.1% | 27.2% | 0.986 | 几乎不变 |
| sheep | 12.6% | 8.2% | 0.844 | 切掉草地边界 |

配置：`manual_config.yaml` → `sam.enabled: true`，需下载 `models/sam_vit_b_01ec64.pth`（358MB）。

## 参数敏感性分析

基于 aircraft.png 的 5 参数扫描（折线图见 `sensitivity_output/`）：

| 参数 | 稳定区间 | 崩溃值 | 敏感度 |
|------|---------|--------|--------|
| `n_neighbors` | [10, 50] | <5（图过稀疏） | **高** |
| `sigma` | [0.4, 3.0] | ≤0.2（图碎裂） | **高** |
| `threshold` | [0.01, 0.5] | 0.9（图碎裂） | 低 |
| `auto_low_weight` | [0.001, 0.8] | — | 极低 |
| `auto_high_weight` | [2.0, 10.0] | 1.0（无区分度） | **中** |

## 诊断可视化

手动版每张图输出（`output_manual/`）：

| 文件 | 内容 | 用途 |
|------|------|------|
| `*_mask_raw.png` | 聚类直出的原始掩码 | 后处理前基准 |
| `*_mask_dilate.png` | 仅膨胀后的掩码 | 看碎片连接效果 |
| `*_mask_area.png` | 膨胀+面积过滤后的掩码 | 看去噪效果 |
| `*_mask_cmp.png` | 四合一对比（raw \| dilate \| area \| final） | 每步效果对比 |
| `*_p1_down.png` | 问题1：下采样图 | 100×100 输入 |
| `*_p3_fiedler.png` | 问题3：Fiedler 强度图 | 特征向量可视化 |
| `*_seg.png` | 问题4：三合一分割图 | 原图\|高亮\|掩码 |

## 文件结构

```
CS_Homework/
├── config.yaml                    # sklearn 版配置文件
├── spectral_segment.py            # sklearn 版主脚本
├── manual_config.yaml             # 手动版配置文件
├── spectral_segment_mannual.py    # 手动版主脚本 (幂法, PDF合规)
├── sam_refine.py                  # SAM 精修模块
├── sensitivity_analysis.py        # 参数敏感性扫描脚本
├── lab_viewer.py                  # LAB/RGB/HSV 色彩空间调试器
├── models/
│   └── sam_vit_b_01ec64.pth       # SAM vit_b 权重 (358MB)
├── raw/                           # 输入：原始图片
├── mask_manual/                   # 手动版输出：二值掩码
├── output_manual/                 # 手动版输出：中间图+分割三合一
├── sensitivity_output/            # 敏感性/消融实验图表
├── report_assets/                 # 实验报告附件图片
├── readme.txt                     # PDF 提交说明
├── 实验报告.md                    # 完整实验报告 (Markdown)
└── README.md
```

## 配置参数参考

### `io` — 输入输出

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `raw_dir` | `raw` | 输入图片目录 |
| `mask_dir` | `mask_manual` | 掩码输出目录 |
| `out_dir` | `output_manual` | 可视化/诊断输出目录 |

### `clustering` — 预处理与聚类

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `downsample_size` | `[100, 100]` | 降采样分辨率 |
| `alpha` | `3.0` | 空间坐标权重 |
| `n_neighbors` | `20` | KNN 近邻数 |
| `n_clusters` | `2` | 聚类数 |
| `random_state` | `42` | 随机种子 |

### `color_space` — 色彩空间与自动权重

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `mode` | `RGB` | `LAB` / `RGB` / `HSV` |
| `rgb_fix` | `true` | 色度归一化开关（**消融证明必须开启**） |
| `rgb_chroma_floor` | `0.08` | 暗像素底限 |
| `auto_weights` | `true` | 自动权重开关 |
| `auto_center_ratio` | `0.20` | 中心采样比例 |
| `auto_border_width` | `0.20` | 边缘采样宽度 |
| `auto_threshold` | `0.05` | diff 门限 |
| `auto_min_std` | `0.02` | diff 标准差下限 |
| `auto_high_weight` | `2.0` | 最优通道高权重 |
| `auto_low_weight` | `0.2` | 其余通道低权重 |

### `graph` — 图构建（手动版）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `n_neighbors` | `20` | KNN 近邻数（敏感性：K≥10 才稳定） |
| `sigma` | `1.0` | RBF 核带宽（敏感性：σ≥0.4 才稳定） |
| `threshold` | `0.01` | 边权重下限（不敏感，0.01~0.5 均可） |

### `postprocess` — 后处理

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `dilate_radius` | `4` | 膨胀半径（弥合碎片） |
| `erode_radius` | `1` | 腐蚀半径（收紧边缘） |
| `min_area_ratio` | `0.005` | 面积过滤阈值 |

### `solver` — 幂法参数（手动版）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `max_iters` | `20000` | 最大迭代数 |
| `tol` | `1e-8` | 收敛容差 |
| `seed` | `42` | 随机种子 |

### `sam` — SAM 精修（需 yolo 环境）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `enabled` | `true` | SAM 精修开关 |
| `checkpoint` | `models/sam_vit_b_01ec64.pth` | 模型权重路径 |

### `runtime` — 运行控制

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `files` | `[]` | 空=处理全部；填文件名只处理指定图片 |
| `save_intermediate` | `true` | 保存问题1/3中间图 |

## License

MIT
