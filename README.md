# 基于谱聚类的图像前景分割

使用谱聚类（Spectral Clustering）从图片中分离前景目标，生成二值掩码。

## 算法流程

```
原始图片 → 降采样 → LAB 特征向量 → StandardScaler → 权重缩放
    → 谱聚类 (RBF + KNN) → 前景判定 → 低分辨率膨胀去噪
    → 上采样 → 保存掩码
```

每个像素被映射为 5 维特征向量：

```
[α_L · L,  α_A · a,  α_B · b,  α · x,  α · y]
```

- **L a b** — 标准化后的 LAB 色彩（感知均匀）
- **(x, y)** — 归一化空间坐标，权重 α 控制空间连续性
- **α_L, α_A, α_B** — 可调通道权重，0 则完全忽略该通道

谱聚类使用 scikit-learn 的 `SpectralClustering`，RBF 核 + KNN 稀疏相似度图 + ARPACK 特征分解，二分类后通过图像中心和边缘启发式判定前景/背景。

## 环境依赖

```
Python 3.10+
numpy  scipy  scikit-learn  Pillow
```

```bash
pip install numpy scipy scikit-learn Pillow
```

## 文件结构

```
CS_Homework/
├── raw/                     # 输入：原始图片
│   ├── aircraft.png
│   ├── bear.png
│   └── sheep.png
├── mask/                    # 输出：二值掩码
│   ├── aircraft_mask.png
│   ├── bear_mask.png
│   └── sheep_mask.png
├── output/                  # 输出：可视化与调试文件
│   ├── *_viz.png            # 三合一对比图（原图 | 叠加 | 掩码）
│   ├── *_clusters.png       # 原始聚类标签
│   └── *_mask.png           # 掩码副本
├── spectral_segment.py      # 谱聚类分割主脚本
├── lab_viewer.py            # LAB/RGB/HSV 色彩空间可视化调试器
└── README.md
```

## 使用方法

### 1. 生成掩码

将待分割图片放入 `raw/`，然后运行：

```bash
python3 spectral_segment.py
```

掩码输出到 `mask/`，可视化输出到 `output/`。

### 2. 色彩空间调试

```bash
conda run -n base python3 lab_viewer.py
```

浏览器打开 `http://127.0.0.1:7860`，拖动 L/A/B 权重滑块实时观察加权效果，找准参数后抄到 `spectral_segment.py` 顶部。

## 参数说明

`spectral_segment.py` 顶部可调参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `DOWNLOAD_SIZE` | `(100, 100)` | 聚类降采样分辨率；越大越精细但越慢 |
| `ALPHA` | `0.5` | 空间坐标权重；越大分割越连续 |
| `N_NEIGHBORS` | `20` | KNN 近邻数；构建稀疏相似度图 |
| `L_WEIGHT` | `0.5` | LAB 亮度通道权重；0 忽略亮度 |
| `A_WEIGHT` | `1.0` | LAB 色度 A（绿↔红）权重 |
| `B_WEIGHT` | `10.0` | LAB 色度 B（蓝↔黄）权重 |
| `DILATE_RADIUS` | `6` | 形态学膨胀半径（低分辨率上弥合碎片） |
| `MIN_AREA_RATIO` | `0.003` | 面积过滤阈值；小于此比例的区域被剔除 |
| `CLEAN_MODE` | `"morphology"` | 去噪模式：`"morphology"` 或 `"components"` |

> **注意**：L/A/B 权重施加在 StandardScaler **之后**，因此 `0.0` 表示该通道严格归零，而非归一化后再缩小。

### CLEAN_MODE 两种模式

- **`"morphology"`**（推荐）：低分辨率上膨胀弥合碎片，再依据 `MIN_AREA_RATIO` 过滤小斑块
- **`"components"`**：全分辨率连通域面积过滤，不膨胀

## 耗时参考

100×100 聚类分辨率，三张 300×300 图片：

```
aircraft:  聚类 ~30s   后处理 ~0.03s
bear:      聚类 ~15s   后处理 ~0.03s
sheep:     聚类 ~27s   后处理 ~0.03s
```

## License

MIT
