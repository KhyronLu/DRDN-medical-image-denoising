# DRDN: A Method for Low Resolution Medical Image Denoising

> **DRDN（稠密残差去噪网络）—— 面向低分辨率医学图像的深度学习去噪方法**
>
> 基于 RDN（Residual Dense Network，残差密集网络）改进，用于低分辨率、含噪医学图像的去噪。
> 论文发表于 **IEEE BDICN 2022**（International Conference on Big Data, Information and Computer Network），EI Compendex / Scopus 收录。

---

## 1. 项目简介

医学成像由于成像原理、技术限制与生物环境等不可控因素，不可避免地会产生噪声；部分场景下甚至只能获取**低分辨率且噪声较大**的图像，导致现有去噪算法效果不佳。因此，**提升低分辨率医学图像的信噪比（SNR）** 成为关键问题。

本文提出 **DRDN**（Dense Residual Denoising Network）：在 RDN 基础上，利用**残差密集块（RDB）** 与**稠密连接**充分提取各层特征，结合**局部特征融合 + 全局特征融合**，并通过**残差学习**预测噪声，实现对低分辨率医学图像的高效去噪与细节恢复。

实验在医学 CT MNIST 数据集上，分别施加噪声等级 10 / 20 / 50 的高斯白噪声，与 DnCNN、高斯滤波、RED-Net、中值/均值滤波等经典方法对比，DRDN 在 PSNR 与 SSIM 上均取得最优结果。

---

## 2. 方法与技术

| 技术点 | 说明 |
|---|---|
| **RDN 骨干** | Residual Dense Network，残差密集网络 |
| **残差密集块（RDB）** | 稠密连接 + 局部特征融合 + 局部残差学习 |
| **稠密连接（Dense Connection）** | 同一块内任意两层直接相连，充分复用特征 |
| **全局特征融合（GFF）** | 融合所有 RDB 的输出特征 |
| **残差学习** | 网络预测噪声残差，而非直接输出干净图 |
| **损失函数** | L1 损失 |
| **对比基线** | DnCNN、Gauss 高斯滤波、RED-Net、Median 中值、Mean 均值 |

---

## 3. 实验结果

在测试集 350 张医学图像上（噪声等级 10 / 20 / 50）：

| 模型 | noiseL10 PSNR / SSIM | noiseL20 PSNR / SSIM | noiseL50 PSNR / SSIM |
|---|---|---|---|
| **DRDN（本文）** | **40.21 / 0.965** | **35.55 / 0.917** | **31.09 / 0.835** |
| DnCNN | 30.14 / 0.883 | 30.52 / 0.897 | 16.97 / 0.306 |
| REDNet10 | 33.67 / 0.817 | 25.24 / 0.436 | 17.39 / 0.158 |
| Gauss 高斯滤波 | 30.14 / 0.861 | 29.37 / 0.804 | 26.34 / 0.594 |
| Median 中值滤波 | 27.44 / 0.747 | 29.38 / 0.803 | 25.36 / 0.561 |
| Mean 均值滤波 | 27.64 / 0.792 | 27.40 / 0.765 | 25.96 / 0.634 |

去噪效果示例（左：原图 → 中：加噪 → 右：DRDN 去噪）：

| 原图 | 加噪（noise 10） | DRDN 去噪 |
|---|---|---|
| ![原图](results/images/000417.jpeg) | ![加噪](results/images/000417_addNoise_noise10.jpeg) | ![去噪](results/images/000417_addNoise_rdn_noise10.jpeg) |

---

## 4. 目录结构

```
DRDN-medical-image-denoising/
├── README.md                      # 本文件
├── LICENSE                        # MIT 许可
├── .gitignore
├── paper/
│   └── DRDN_Low_Resolution_Medical_Image_Denoising.pdf   # 论文原文
├── src/                           # 主源码（DRDN）
│   ├── models_denoise.py          # RDN/DRDN 模型定义（RDB、稠密连接、特征融合）
│   ├── datasets.py                # 数据加载
│   ├── train_denoising.py         # 训练脚本
│   ├── test_denoising_addnoise.py # 测试（加噪图像）
│   ├── test_denoising_Original.py # 测试（原始图像）
│   ├── prepare.py                 # 数据预处理
│   ├── prepare-denoising.py       # 数据预处理（去噪）
│   ├── utils.py                   # 工具函数
│   └── wavelet-model.py           # 小波去噪模型（对比方法）
├── baselines/                     # 对比基线（第三方开源实现）
│   ├── RedNet-master/             # RED-Net 官方实现
│   └── REDNet-pytorch-master/     # RED-Net PyTorch 实现
├── docs/
│   └── backbone/                  # 骨干网络参考论文
│       ├── DenseNet.pdf
│       ├── ResNet.pdf
│       ├── VGG.pdf
│       └── GoogLeNet.pdf
├── results/
│   ├── 各模型PSNR_and_SSIM.xlsx    # 各模型 PSNR/SSIM 完整结果表
│   └── images/                    # 去噪效果示例图
└── data/                          # 数据集（见下方说明，未随仓库提供）
```

---

## 5. 运行环境与依赖

| 项 | 版本 |
|---|---|
| Python | ≥ 3.8 |
| PyTorch | ≥ 1.8（建议 CUDA 11.x） |
| 硬件 | 论文实验使用 NVIDIA RTX 3060 |

依赖安装：

```bash
pip install torch torchvision numpy opencv-python PyWavelets torchsummary matplotlib
```

> `PyWavelets` 用于 `wavelet-model.py`（小波去噪对比方法），`torchsummary` 用于打印模型结构。

---

## 6. 使用说明

### 6.1 数据准备

数据集为医学 CT MNIST 图像（论文实验选取 500 张，按 7:2:1 划分训练/验证/测试集）。**因体积较大（约 1.2 GB），本仓库不包含原始数据**。

> 说明：论文用到的 ChestXRay2017（胸部 X 光）数据集及处理后数据位于原始工作目录的 `ChestXRay2017/` 与 `data/` 下，如需要请自行从公开来源获取，或联系作者。

将数据组织好后，运行：

```bash
python src/prepare.py            # 或 prepare-denoising.py
```

### 6.2 训练

```bash
python src/train_denoising.py
```

主要超参数（论文实验）：`learning rate = 0.001`、`epoch = 100`、`batch size = 8`、`device = RTX 3060`、损失函数 `L1`。

### 6.3 测试

```bash
# 对加噪图像测试
python src/test_denoising_addnoise.py --weights-file path/to/best.pth --image-file path/to/noisy.jpg

# 对原始图像测试
python src/test_denoising_Original.py --weights-file path/to/best.pth --image-file path/to/test.jpg
```

> 训练好的模型权重（`best_noiseL10/20/50.pth`，共约 252 MB）未随仓库提供，需自行训练或联系作者获取。

---

## 7. 许可说明（LICENSE）

- 本项目主源码（`src/`）为作者在 RDN 基础上实现，以 **MIT 许可** 开源，见 [LICENSE](LICENSE)。
- 对比基线 `baselines/` 下的 **RED-Net 实现**来自第三方开源仓库，其版权归原作者所有，请遵循各自仓库的许可。
- `docs/backbone/` 下的 DenseNet / ResNet / VGG / GoogLeNet 论文 PDF 版权归原作者所有，仅作学习参考。
- 论文原文（`paper/`）版权归作者与 IEEE 所有。

## 8. 参考文献

- Y. Zhang et al., "Residual Dense Network for Image Super-Resolution," CVPR 2018.（RDN 骨干）
- K. Zhang et al., "Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising," IEEE TIP 2017.（DnCNN 基线）
- X. Mao et al., "Image Restoration Using Very Deep Convolutional Encoder-Decoder Networks with Symmetric Skip Connections," NeurIPS 2016.（RED-Net 基线）
