# Spectral Clustering Image Segmentation

基于谱聚类（Spectral Clustering）的前背景分割工具，从图片中提取目标并生成二值掩码。

## 原理

```
原始图片 → 降采样 → 像素特征向量 → 标准化 → 谱聚类 → 前背景判定 → 去噪 → 二值掩码
```

- **特征空间**：LAB 颜色 + 空间坐标 `[L, a, b, αx, αy]`
- **相似度图**：RBF 高斯核 + KNN 稀疏化
- **谱聚类**：`sklearn.cluster.SpectralClustering`，n_clusters=2
- **前背景判定**：图像中心窗口 + 边界占比双重启发式
- **去噪**：连通域过滤 / 形态学开闭运算

## 环境依赖

```
numpy scipy scikit-learn Pillow
```

安装：

```bash
pip install numpy scipy scikit-learn Pillow
```

## 使用方法

1. 将待分割图片放入 `raw/` 目录
2. 运行：

```bash
python3 spectral_segment.py
```

3. 结果输出：

| 目录 | 内容 |
|------|------|
| `mask/` | 二值掩码图（白=前景，黑=背景） |
| `output/` | 可视化图（原图\|叠加\|掩码）+ 调试聚类标签 |

## 参数配置

脚本顶部变量：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `DOWNLOAD_SIZE` | `(100, 100)` | 聚类降采样分辨率，越大越精细但越慢 |
| `ALPHA` | `2.0` | 空间坐标权重，越大分割越连续 |
| `N_NEIGHBORS` | `20` | KNN 近邻数，构建稀疏相似度图 |
| `CLEAN_MODE` | `"components"` | 去噪方式 |

### 去噪方式

两种可选，通过 `CLEAN_MODE` 切换：

**`"components"`** — 连通域面积过滤

- 移除面积小于 `MIN_AREA_RATIO` 倍总像素的前景斑块
- 填充面积小于阈值的背景孔洞（即前景中的小空洞）
- 调节 `MIN_AREA_RATIO` 控制过滤强度（默认 0.005）

**`"morphology"`** — 形态学开闭运算

- 开运算（腐蚀→膨胀）：去除前景噪点
- 闭运算（膨胀→腐蚀）：填充背景孔洞
- 调节 `MORPH_RADIUS` 控制结构元大小（默认 3）

## 文件结构

```
CS_Homework/
├── raw/                  # 输入：原始图片
│   ├── aircraft.png
│   ├── bear.png
│   └── sheep.png
├── mask/                 # 输出：二值掩码
│   ├── aircraft_mask.png
│   ├── bear_mask.png
│   └── sheep_mask.png
├── output/               # 输出：可视化 + 调试
│   ├── *_viz.png
│   ├── *_clusters.png
│   └── *_mask.png
└── spectral_segment.py   # 主脚本
```
