# HG-SemiSeg

## 项目简介

HG-SemiSeg 是一个基于半监督语义分割的项目，主要用于 BUSBRA 数据集。项目核心模型为 `model/Unetdinov3anyupdwt.py` 中的 `UNet`，结合了 DINOv3 编码器和特殊的上采样增强机制。

项目包含：
- `train.py`：半监督训练脚本
- `test.py`：测试与可视化脚本
- `configs/busbra.yaml`：训练配置文件
- `dataset/busbrasemi.py`：数据集加载与增强逻辑
- `model/Unetdinov3anyupdwt.py`：UNet+DINOv3 模型结构
- `splits/`：数据集划分文件
- `wimmerth/anyup-main`：AnyUp 本地上采样模块

## 目录结构

- `train.py` - 训练入口
- `test.py` - 推理 / 评估入口
- `configs/` - YAML 配置文件
- `dataset/busbrasemi.py` - SemiDataset 数据接口
- `model/` - 模型实现目录
- `splits/` - 训练/验证/测试ID划分
- `wimmerth/anyup-main/` - AnyUp 本地依赖

## 依赖环境

建议使用 Python 3.8+，主要依赖包括：

- `torch`
- `torchvision`
- `numpy`
- `PyYAML`
- `tensorboard`
- `Pillow`
- `opencv-python`
- `medpy`
- `pytorch-wavelets`
- `tqdm`

此外，模型代码中还依赖：
- 本地 DINOv3 代码库路径（`model/Unetdinov3anyupdwt.py` 中使用）
- 本地 AnyUp 模块路径 `wimmerth/anyup-main`

## 数据准备

### 数据路径配置

`configs/busbra.yaml` 中的 `data_root` 指向原始图像与标签所在根目录，例如：

```yaml
data_root: /path/to/dataset
```

### 数据格式

`dataset/busbrasemi.py` 期望每一行包含一对路径：

```text
image_path mask_path
```

- `train_l` / `train_u` 使用用户传入的 ID 列表文件
- `val` 使用 `splits/busbra/val.txt`
- `test` 使用 `splits/busbra/test.txt`

### 样本划分

- `train_l`：有标签样本
- `train_u`：无标签样本（实际上仍需提供图片与标签对列表，但训练时只使用伪标签机制）
- `val`：验证集
- `test`：测试集

## 训练使用

基本训练命令：

```bash
python train.py \
  --config configs/busbra.yaml \
  --labeled-id-path path/to/train_l.txt \
  --unlabeled-id-path path/to/train_u.txt \
  --save-path ./output
```

### 参数说明

- `--config`：训练配置文件
- `--labeled-id-path`：有标签训练样本列表路径
- `--unlabeled-id-path`：无标签训练样本列表路径
- `--save-path`：日志与 checkpoint 保存目录
- `--local_rank`：分布式训练时指定本地 GPU ID
- `--port`：分布式训练端口

### 训练逻辑

- 使用 `SemiDataset` 加载有标签和无标签样本
- 无标签数据采用 weak/strong augmentation、cutmix 和伪标签机制
- 默认使用 `UNet(in_chns=1, class_num=2, use_dinov3=True, freeze_dinov3=True)`
- 支持 `CELoss` 和 `OHEM` 两种损失函数
- 若存在 `latest.pth`，会尝试从 checkpoint 恢复训练

## 测试使用

基本测试命令：

```bash
python test.py \
  --config configs/busbra.yaml \
  --weight-path path/to/best.pth \
  --vis-path ./result/busbra \
  --num-classes 2
```

### 参数说明

- `--weight-path`：模型权重文件路径
- `--save-vis`：是否保存可视化结果（默认开启）
- `--vis-path`：可视化结果保存目录
- `--num-classes`：类别数
- `--spacing`：像素间距，用于指标计算

### 输出结果

- 可视化保存目录包含预测结果图像
- 生成 `metrics_per_case.csv`，记录每张图像的 Dice / HD95 / ASD 等指标

## 关键实现说明

- `dataset/busbrasemi.py`：包含训练时的图像增强、随机翻转、cutmix 和伪标签处理
- `model/Unetdinov3anyupdwt.py`：实现了 DINOv3 编码器、AnyUp 上采样、U-Net 解码器
- `train.py`：半监督一致性训练框架，包含有标签/无标签混合训练、置信度过滤和多分支损失
- `test.py`：测试推理、指标计算与可视化输出

## 注意事项

- 当前模型代码中 `model/Unetdinov3anyupdwt.py` 使用了本地 DINOv3 和 AnyUp 模块路径，若路径不同请根据实际环境修改。
- 如果出现 `import` 问题，请先确认 `dinov3/` 和 `wimmerth/anyup-main` 可被 Python 访问。
- 若单 GPU 环境，请确保 `CUDA_VISIBLE_DEVICES` 和 `torch.cuda` 可用；若多 GPU 环境，当前训练脚本保留分布式逻辑，但并未完全启用 DDP。

## 进一步扩展

- 可根据 `configs/busbra.yaml` 调整学习率、批大小、裁剪大小、损失函数和置信度阈值。
- 若需要支持更多数据集，可扩展 `dataset/busbrasemi.py` 中的 `SemiDataset`。
- 如需更强的可视化，可在 `test.py` 中添加结果叠加、伪彩色输出或分割边界显示。
