谱聚类图像分割 —— 手动实现版 readme
====================================================

一、运行方法
----------------------------------------------------
环境依赖: python3, numpy, scipy, Pillow, pyyaml
安装:     pip install numpy scipy Pillow pyyaml

运行:
    python3 spectral_segment_mannual.py                    # 用默认 manual_config.yaml
    python3 spectral_segment_mannual.py manual_config.yaml # 指定配置文件

输入图片放在 raw/ 目录下。输出:
    output_manual/  各问题中间图 (下采样图、Fiedler向量强度图、分割三合一图)
    mask_manual/    最终二值掩码


二、四个问题的实现 (严格对应PDF)
----------------------------------------------------
问题1  problem1_load_downsample()
       读取PNG -> LANCZOS下采样到100x100 -> 逐通道高斯模糊(sigma=1.0)

问题2  problem2_build_graph()
       每像素表示为点 (r,g,b,x,y)，均归一化到[0,1]。
       边权 w(u,v)=exp(-||pu-pv||^2 / sigma^2)。
       仅连接 ±5 行列邻域；忽略权重 < t(=0.9) 的边；
       考虑环绕(toroidal)边界(顶部连底部, 左连右)。
       打印图的边数与平均度。

问题3  problem3_power_method()
       归一化拉普拉斯 L = I - D^(-1/2) A D^(-1/2)。
       因幂法求最大特征值，故作用于 M = 2I - L = I + D^(-1/2) A D^(-1/2)。
       M 的最大特征向量为 v1 = D^(1/2)·1，对应 L 的最小特征值0；
       每次迭代对 v1 做去膨胀(deflation)，使幂法收敛到 M 的第二大特征向量，
       即 L 的第二小特征值对应的 Fiedler 向量。
       完全不使用任何特征值/特征向量库(仅用矩阵向量乘法)。
       收敛判据: Rayleigh商变化 < tol 且 向量方向稳定。打印迭代次数k与λ2。

问题4  problem4_kmeans_1d()
       对1维Fiedler向量做k-means(k=2)。1D情形等价阈值划分, 保证收敛。
       用边缘占比判定前景/背景, 去小区域+膨胀弥合, 高亮显示分割结果。


三、收敛性说明
----------------------------------------------------
- 幂法带去膨胀, 数学上收敛到第二大特征向量。经验证不同随机种子
  收敛到同一Fiedler向量(方向一致, 符号可能相反), λM稳定到小数点后8位。
- 收敛判据双重: Rayleigh商变化<tol(1e-9) 且 1-|cos(vn,v)|<tol。
- 若达到max_iters(3000)上限仍未满足容差, 程序仍输出当前最优近似。
- 相似图连通(单连通分量)保证Fiedler向量有意义。


四、参数调节 (manual_config.yaml)
----------------------------------------------------
problem2.sigma          RBF核带宽, 越小颜色区分越敏感 (默认0.3)
problem2.threshold      边权下限t (PDF建议0.9)
problem2.spatial_scale  空间坐标缩放, <1使颜色特征更主导 (默认0.5)
problem3.max_iters      幂法最大迭代 (默认3000)
problem3.tol            收敛容差 (默认1e-9)

注: 不同图片最优sigma略有差异。sigma=0.3对三张测试图均能收敛并给出
合理分割。如某图分割不佳, 微调sigma(0.2~0.5)或spatial_scale即可。


五、运行结果 (三张测试图, 每张<1.2秒, 满足10秒限制)
----------------------------------------------------
aircraft: 边数518604 平均度103.7 收敛@1017 λ2=0.00345
bear:     边数319108 平均度63.8  收敛@1458 λ2=0.00024
sheep:    边数410976 平均度82.2  收敛@1552 λ2=0.00231
