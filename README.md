# HG-SemiSeg: 基于高频引导特征细化的半监督超声图像分割

本项目是 **HG-SemiSeg** 的官方 PyTorch 实现。HG-SemiSeg 是一个结合了大视觉模型（DINOv3）与**高频组件增强（HFCE）**的半监督超声图像分割框架，专门用于解决超声图像中由于强散斑噪声和低对比度导致的边界模糊问题。

## 📖 项目简介
在半监督超声图像分割中，高级语义定位与精确边界描绘之间存在固有的权衡。虽然像 DINOv3 这样的视觉基础模型提供了强大的全局表示，但其高度抽象的特征往往会丢失细粒度的空间细节。

为了解决这一痛点，本项目构建了基于 `UNet` 的核心模型（详见 `model/Unetdinov3anyupdwt.py`），采用冻结的 DINOv3 编码器和 AnyUp 特征无关上采样模块，并创新性地引入了 **HFCE（高频组件增强）模块**。该模块利用离散小波变换（DWT）提取并增强包含形态学边缘的高频分量，为特征细化提供结构引导。

## 📈 实验结果 (Results)
我们在三大公开超声数据集 (CCAUI, BUS-BRA, PSFHS) 上评估了 HG-SemiSeg 的性能。实验表明，仅使用 **1\%** 或 **3\%** 的标签数据，HG-SemiSeg 均取得了最佳表现 (SOTA)。

**相比于强基线 UniMatch，在 1\% 标签设定下，本方法在 CCAUI、BUS-BRA 和 PSFHS 数据集上的 DSC 分别平均提升了 +1.68\%、+2.05\% 和 +1.50\%，同时显著降低了边界误差。**

### 核心指标概览 (Ours)

| 数据集 (Dataset) | 标签比例 | DSC (%) ↑ | HD95 ↓ | ASD ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **CCAUI** (颈动脉) | 1\% | **91.65** ±0.20 | **3.66** | **1.55** |
| | 3\% | **92.78** ±0.07 | **4.92** | **1.93** |
| **BUS-BRA** (乳腺肿瘤) | 1\% | **78.45** ±4.36 | **32.15** | **10.46** |
| | 3\% | **80.00** ±4.94 | **21.57** | **6.34** |
| **PSFHS** (胎儿头与耻骨联合)| 1\% | **87.69** ±0.93 | **11.54** | **4.34** |
| | 3\% | **88.30** ±1.03 | **10.73** | **3.96** |

*(详细的消融实验、可视化对比及其他基线方法的数据，请参考我们的原论文。)*

## 🗂️ 目录结构
- `train.py` —— 半监督训练入口
- `test.py` —— 推理、测试与可视化入口
- `configs/` —— YAML 配置文件（如 `configs/busbra.yaml`）
- `dataset/busbrasemi.py` —— 半监督数据集加载与增强逻辑
- `model/Unetdinov3anyupdwt.py` —— 核心模型实现（UNet + DINOv3 + AnyUp + DWT）
- `splits/` —— 数据集划分文件（提供训练、验证、测试的 ID 列表）
- `wimmerth/anyup-main/` —— AnyUp 本地上采样模块依赖

## ⚙️ 依赖环境
建议在 Python 3.8+ 和 PyTorch 2.0+ 环境下运行。主要依赖包括：
- `torch`, `torchvision`, `numpy`, `PyYAML`, `tensorboard`, `Pillow`, `opencv-python`, `medpy`, `tqdm`
- `pytorch-wavelets`（用于离散小波变换）

**注意：** 模型代码中还依赖以下本地库，请确保路径正确：
- 本地的 **DINOv3** 代码库路径（需在 `model/Unetdinov3anyupdwt.py` 中配置）
- 本地的 **AnyUp** 模块路径（位于 `wimmerth/anyup-main`）

## 📂 数据准备

### 数据路径配置
在 `configs/busbra.yaml` 中，将 `data_root` 指向原始图像与标签所在的根目录：
```yaml
data_root: /path/to/dataset
