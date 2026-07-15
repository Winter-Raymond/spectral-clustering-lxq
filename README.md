# 基于谱聚类的图像前景分割

使用谱聚类（Spectral Clustering）从图片中分离前景目标，生成二值掩码。所有参数集中在 `config.yaml` 中进行管理。

## 快速开始

```bash
pip install numpy scipy scikit-learn Pillow pyyaml matplotlib

# 放入图片到 raw/，然后：
python3 spectral_segment.py          # sklearn 版 (ARPACK, 快速精确)
python3 spectral_segment_mannual.py  # 手动版 (幂法, PDF合规)
```

**推荐配置**：RGB 色彩空间 + 色度归一化 + 自动权重 = 开箱即用。

## 两个版本

| 版本 | 文件 | 配置 | 核心算法 | 用途 |
|------|------|------|---------|------|
| sklearn 版 | `spectral_segment.py` | `config.yaml` | sklearn + ARPACK + KNN 图 | 快速实验、参数调优 |
| 手动版 | `spectral_segment_mannual.py` | `manual_config.yaml` | 幂法 + 手动 k-means + KNN 图 | 课程作业 (禁用特征值库) |

### 手动版对应 PDF 四个问题

| 问题 | 函数 | 说明 |
|------|------|------|
| **问题1** | `problem1_load_downsample` | 下采样到 100×100 + 高斯模糊 |
| **问题2** | `problem2_build_graph` | 构建 KNN 相似图 (RBF 核 + 标准化特征) |
| **问题3** | `problem3_power_method` | 幂法求第二小特征值对应向量 (去膨胀, 收敛保证) |
| **问题4** | `problem4_kmeans_1d` | 对 Fiedler 向量做 k-means(k=2) 聚类 |

两个版本共用预处理管线：`build_features` + `auto_weights` + `StandardScaler` + 通道权重，仅核心求解器不同。结果对标：

| 图片 | sklearn (ARPACK) | manual (幂法) |
|------|-----------------|---------------|
| aircraft | fg=8.8% | fg=10.8% |
| bear | fg=28.6% | fg=31.4% |
| sheep | fg=13.2% | fg=15.2% |

## 算法流程

```
原始图片 → 降采样 → 色彩特征向量 [c0, c1, c2, αx, αy]
    → StandardScaler → 通道权重缩放
    → 谱聚类 (RBF + KNN + ARPACK, n_clusters=2)
    → 前景判定 (中心+边缘启发式)
    → 形态学膨胀去噪 → 上采样 → 保存掩码
```

每个像素映射为 5 维特征向量：3 个色彩通道 + 2 个空间坐标。

## 色彩空间

支持三种色彩空间，通过 `config.yaml` → `color_space.mode` 切换：

| 模式 | 特征 | 适用场景 |
|------|------|---------|
| `LAB` | L, A, B (亮度, 绿-红, 蓝-黄) | 颜色差异为主的分割 |
| `RGB` | R, G, B（可选色度归一化） | **推荐**：通用场景 + auto_weights |
| `HSV` | H, S, V (色调, 饱和度, 明度) | 色相差异为主的分割 |

### RGB 色度归一化 (`rgb_fix: true`)

将原始 RGB 转为亮度无关的色度坐标：

```
(r, g, b) = (R, G, B) / (R+G+B)
```

先做 sRGB 反 gamma 线性化，再除以像素总亮度，得到纯颜色方向信息。暗像素（R+G+B 接近 0）有 `rgb_chroma_floor` 底限保护，防止除零噪声。

## 自动权重系统 (`auto_weights: true`)

不再手动为每张图调权重。算法自动分析：

```
1. 取图像中心 auto_center_ratio 区域 → 前景参考值
2. 取图像边缘 auto_border_width 条带 → 背景参考值
3. 每通道计算 |center_mean - border_mean| = diff[c]
4. 选出 diff 最大的通道 best = argmax(diff)
5. 若 diff[best] ≥ threshold 且 std(diffs) ≥ min_std：
     weights[best] = high, 其余 = low    （放大最优通道）
   否则：
     weights = [1.0, 1.0, 1.0]          （差异不够大，不干预）
```

输出示例：
```
[auto] aircraft: diffs = [0.104, 0.020, 0.164] std = 0.0590 | weights = [0.2, 0.2, 2.0]
```

## 诊断可视化 (`runtime.diagnostics: true`)

每张图聚类后生成 4 张诊断图到 `output/`：

| 文件 | 内容 | 用途 |
|------|------|------|
| `*_channels.png` | 5 通道 + 标签的 2×3 像素级热力图 | 看每个像素空间位置的特征值与聚类关系 |
| `*_hist.png` | 每通道两个聚类分布的叠加直方图 | 重叠多 = 无用通道 |
| `*_embed.png` | Top-2 可分离维度散点图 | 点聚两团 = 聚类成功 |
| `*_importance.png` | Separation Score + Shapley 值柱状图 | 量化各通道贡献 |

读法：对照 `_channels.png`，看哪个通道的亮暗分布和标签图最像 → 那个通道在主导分类。

## 文件结构

```
CS_Homework/
├── config.yaml              # sklearn 版配置文件
├── spectral_segment.py      # sklearn 版主脚本
├── manual_config.yaml       # 手动版配置文件
├── spectral_segment_mannual.py  # 手动版主脚本 (幂法, PDF合规)
├── lab_viewer.py            # LAB/RGB/HSV 色彩空间可视化调试器
├── raw/                     # 输入：原始图片
├── mask/                    # sklearn 版输出：二值掩码
├── output/                  # sklearn 版输出：可视化 + 诊断图
├── mask_manual/             # 手动版输出：二值掩码
├── output_manual/           # 手动版输出：中间图 + 分割三合一
├── readme.txt               # PDF 提交说明
└── README.md
```

## 配置参数参考

### `io` — 输入输出路径

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `raw_dir` | `raw` | 输入图片目录 |
| `mask_dir` | `mask` | 掩码输出目录 |
| `out_dir` | `output` | 可视化/诊断输出目录 |

### `clustering` — 聚类参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `downsample_size` | `[100, 100]` | 降采样分辨率，越大越精细越慢 |
| `alpha` | `3.0` | 空间坐标权重，越大分割越连续 |
| `n_neighbors` | `20` | KNN 近邻数（稀疏相似度图） |
| `n_clusters` | `2` | 聚类数（前/背景 = 2） |
| `affinity` | `rbf` | 相似度核类型 |
| `eigen_solver` | `arpack` | 特征分解方法 |
| `assign_labels` | `kmeans` | 标签分配方法 |
| `random_state` | `42` | 随机种子 |

### `color_space` — 色彩空间与权重

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `mode` | `RGB` | `LAB` / `RGB` / `HSV` |
| `lab_weights` | `[0.5, 1.0, 10.0]` | LAB 模式下的 L,A,B 权重 |
| `rgb_weights` | `[1.0, 1.0, 1.0]` | RGB 模式下的 R,G,B 权重（auto_weights=false 时生效） |
| `hsv_weights` | `[1.0, 1.0, 1.0]` | HSV 模式下的 H,S,V 权重 |
| `rgb_fix` | `true` | RGB 色度归一化开关 |
| `rgb_chroma_floor` | `0.08` | 暗像素底限（防止除零） |

### `color_space` — 自动权重

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `auto_weights` | `true` | 开启逐图自动计算权重 |
| `auto_center_ratio` | `0.20` | 中心前景采样区域占比 |
| `auto_border_width` | `0.20` | 边缘背景采样条带宽度 |
| `auto_threshold` | `0.05` | 最大 diff 必须超过的门限 |
| `auto_min_std` | `0.02` | diff 间标准差下限（防止通道间差异过小） |
| `auto_high_weight` | `2.0` | 最优通道的高权重值 |
| `auto_low_weight` | `0.2` | 其余通道的低权重值 |

### `postprocess` — 后处理

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `min_area_ratio` | `0.003` | 最小连通域面积比例 |
| `dilate_radius` | `6` | 形态学膨胀半径（弥合碎片） |
| `clean_mode` | `morphology` | 去噪模式：`morphology` / `components` |

### `runtime` — 运行控制

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `files` | `[]` | 空=处理全部；填文件名只处理指定图片 |
| `diagnostics` | `true` | 生成诊断图表（可关掉提速） |

## 调试工具

`lab_viewer.py` 提供滑块实时调节 L/A/B（或 R/G/B、H/S/V）权重，预览加权效果：

```bash
conda run -n base python3 lab_viewer.py
# 浏览器打开 http://127.0.0.1:7860
```

## License

MIT
