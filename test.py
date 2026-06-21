import argparse
import os
import csv
import logging
import time
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import yaml
from medpy import metric
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.busbrasemi import SemiDataset
from model.Unetdinov3anyupdwt import UNet
from util.utils import init_log, count_params

# ===================== 配置 =====================
# 设置设备：优先用GPU
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
cudnn.enabled = True
cudnn.benchmark = True

# ===================== 工具函数 =====================
def calculate_metric_percase(
    pred: np.ndarray, 
    gt: np.ndarray, 
    spacing: Tuple[float, float] = (1.0, 1.0)
) -> Tuple[float, float, float]:
    """
    计算单类别指标
    
    Args:
        pred: 预测二值掩码
        gt: 真实二值掩码
        spacing: 像素间距
    
    Returns:
        (dice, hd95, asd) 指标元组
    """
    pred_bin = np.where(pred > 0, 1, 0)
    gt_bin = np.where(gt > 0, 1, 0)

    # 检查是否有有效区域
    if pred_bin.sum() > 0 and gt_bin.sum() > 0:
        dice = metric.dc(pred_bin, gt_bin)
        asd = metric.asd(pred_bin, gt_bin, voxelspacing=spacing)
        hd95 = metric.hd95(pred_bin, gt_bin, voxelspacing=spacing)
    else:
        dice = 0.0
        hd95 = 100.0
        asd = 20.0

    return dice, hd95, asd


def visualize_prediction(pred_mask: np.ndarray) -> np.ndarray:
    """
    生成透明背景的粉色分割图
    - 类别1: 粉色 [255, 0, 255, 255] (完全不透明)
    - 类别0: 全透明 [0, 0, 0, 0]
    
    Args:
        pred_mask: 预测掩码 [H, W]，值为1表示类别1
    
    Returns:
        RGBA图像 [H, W, 4]
    """
    # 1. 确保输入为2D
    pred_mask = np.squeeze(pred_mask)
    
    # 2. 确保是uint8类型
    pred_mask = pred_mask.astype(np.uint8)
    
    # 3. 获取尺寸
    H, W = pred_mask.shape[:2]
    
    # 4. 创建RGBA图像（4通道）
    # 初始化为全透明
    result = np.zeros((H, W, 4), dtype=np.uint8)
    
    # 5. 将类别1的区域设为粉色（完全不透明）
    # RGBA: [R, G, B, A]
    # 粉色: R=255, G=0, B=255, A=255（完全不透明）
    result[pred_mask == 1] = [255, 0, 255, 255]
    
    return result


def load_model_weights(model: nn.Module, weight_path: str, logger: logging.Logger) -> None:
    """
    加载模型权重
    
    Args:
        model: 要加载权重的模型
        weight_path: 权重文件路径
        logger: 日志记录器
    """
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f'权重文件不存在: {weight_path}')
    
    checkpoint = torch.load(weight_path, map_location='cpu', weights_only=False)
    
    # 尝试不同的键名
    state_dict = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
    
    # 移除可能的'module.'前缀
    if all(key.startswith('module.') for key in state_dict.keys()):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    
    # 加载权重
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    
    if missing_keys:
        logger.warning(f'缺失的键: {missing_keys}')
    if unexpected_keys:
        logger.warning(f'意外的键: {unexpected_keys}')
    
    logger.info(f'成功加载权重: {weight_path}')


def save_metrics_to_csv(
    csv_path: str,
    case_name: str,
    metric_list: List[Tuple[float, float, float]],
    num_classes: int,
    inference_time: float = 0.0,
    gpu_memory: float = 0.0
) -> None:
    """
    保存单病例指标到CSV
    
    Args:
        csv_path: CSV文件路径
        case_name: 病例名称
        metric_list: 指标列表
        num_classes: 类别数
        inference_time: 推理时间（秒）
        gpu_memory: GPU 峰值显存（MB）
    """
    with open(csv_path, mode='a', newline='') as csv_file:
        csv_writer = csv.writer(csv_file)
        row = [case_name]
        for cls_metrics in metric_list:
            dice_pct = cls_metrics[0] * 100
            hd95_val = cls_metrics[1]
            asd_val = cls_metrics[2]
            row.extend([f"{dice_pct:.4f}%", f"{hd95_val:.4f}", f"{asd_val:.4f}"])
        row.extend([f"{inference_time:.4f}", f"{gpu_memory:.2f}"])
        csv_writer.writerow(row)


def save_summary_to_csv(
    csv_path: str,
    dice_per_class: List[List[float]],
    hd95_per_class: List[List[float]],
    asd_per_class: List[List[float]],
    num_classes: int
) -> Tuple[float, float, float, float, float]:
    """
    保存汇总统计到CSV并返回全局指标
    
    Returns:
        (global_dice_mean, global_dice_var, global_dice_std, 
         global_hd95_mean, global_asd_mean)
    """
    summary_metrics = {}
    
    with open(csv_path, mode='a', newline='') as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([])
        csv_writer.writerow(["===== 所有图片指标汇总统计 ====="])
        
        for cls_idx, (dice_list, hd95_list, asd_list) in enumerate(
            zip(dice_per_class, hd95_per_class, asd_per_class), start=1
        ):
            dice_array = np.array(dice_list)
            dice_mean = np.mean(dice_array) * 100
            dice_var = np.var(dice_array) * 10000  # 方差×10000
            dice_std = np.std(dice_array) * 100
            hd95_mean = np.mean(hd95_list)
            asd_mean = np.mean(asd_list)
            
            summary_metrics[cls_idx] = {
                'dice_mean': dice_mean,
                'dice_var': dice_var,
                'dice_std': dice_std,
                'hd95_mean': hd95_mean,
                'asd_mean': asd_mean
            }
            
            csv_writer.writerow([f"Class {cls_idx}"])
            csv_writer.writerow([
                "Dice均值", f"{dice_mean:.4f}%",
                "Dice方差", f"{dice_var:.4f}",
                "Dice标准差", f"{dice_std:.4f}%"
            ])
            csv_writer.writerow([
                "HD95均值", f"{hd95_mean:.4f} pix",
                "ASD均值", f"{asd_mean:.4f} pix"
            ])
            csv_writer.writerow([])
    
    # 计算全局指标（多类别时取平均）
    if summary_metrics:
        global_dice_mean = np.mean([m['dice_mean'] for m in summary_metrics.values()])
        global_dice_var = np.mean([m['dice_var'] for m in summary_metrics.values()])
        global_dice_std = np.mean([m['dice_std'] for m in summary_metrics.values()])
        global_hd95_mean = np.mean([m['hd95_mean'] for m in summary_metrics.values()])
        global_asd_mean = np.mean([m['asd_mean'] for m in summary_metrics.values()])
    else:
        global_dice_mean = global_dice_var = global_dice_std = 0.0
        global_hd95_mean = global_asd_mean = 0.0
    
    return (global_dice_mean, global_dice_var, global_dice_std,
            global_hd95_mean, global_asd_mean)


def smooth_upsample(pred_prob_np, target_size, threshold=0.5):
    """使用双线性插值平滑上采样"""
    H, W = target_size
    pred_prob_resized = cv2.resize(
        pred_prob_np.astype(np.float32), 
        (W, H), 
        interpolation=cv2.INTER_LINEAR
    )
    return (pred_prob_resized > threshold).astype(np.uint8)


def postprocess_mask(mask, kernel_size=3):
    """后处理：形态学操作平滑边缘"""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    
    # 开运算（先腐蚀后膨胀）去除小噪点
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # 闭运算（先膨胀后腐蚀）填充小孔洞
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    return mask


# ===================== 主函数 =====================
def main():
    parser = argparse.ArgumentParser(description='UniMatch busbra 测试推理脚本')
    parser.add_argument('--config', type=str, default='configs/busbra.yaml', 
                       help='配置文件路径')
    parser.add_argument('--weight-path', type=str, 
                       default="/home/wxm/code/UniMatch-main/exp/busbra/unimatch-busbra-anyupdwt/unimatch/13/best.pth",
                       help='训练权重路径')
    parser.add_argument('--save-vis', action='store_true', default=True,
                       help='保存可视化图')
    parser.add_argument('--vis-path', type=str, 
                       default='./result/busbra/13/unimatch-anyupdwt/test_vis',
                       help='可视化保存路径')
    parser.add_argument('--num-classes', type=int, default=2,
                       help='类别数')
    parser.add_argument('--spacing', type=float, nargs=2, default=[1.0, 1.0],
                       help='2D像素间距')
    args = parser.parse_args()

    # ========== 初始化 ==========
    # 加载配置
    with open(args.config, "r") as f:
        cfg = yaml.load(f, Loader=yaml.Loader)
    
    # 初始化日志
    logger = init_log('global', logging.INFO)
    logger.propagate = 0
    logger.info(f'使用设备: {device}')
    logger.info(f'配置文件: {args.config}')

    # ========== 模型初始化 ==========
    model = UNet(
        in_chns=1,
        class_num=args.num_classes,
        use_dinov3=True,
        freeze_dinov3=True
    )
    logger.info(f'模型参数量: {count_params(model):.1f}M')
    
    model = model.to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        logger.info(f'使用 {torch.cuda.device_count()} 个GPU')

    # 加载权重
    load_model_weights(model, args.weight_path, logger)

    # ========== 数据准备 ==========
    testset = SemiDataset(cfg['dataset'], cfg['data_root'], 'test')
    testloader = DataLoader(
        testset, 
        batch_size=1, 
        pin_memory=True, 
        num_workers=4,
        drop_last=False
    )
    logger.info(f'测试集样本数: {len(testset)}')

    # 创建保存目录
    if args.save_vis:
        os.makedirs(args.vis_path, exist_ok=True)
        logger.info(f'可视化保存路径: {args.vis_path}')

    # ========== 推理准备 ==========
    model.eval()
    spacing = tuple(args.spacing)
    metric_array = np.zeros((len(testloader), args.num_classes - 1, 3))
    inference_times = []
    memory_usage = []  # GPU peak memory usage per sample (bytes)
    
    # 初始化CSV文件
    csv_path = os.path.join(args.vis_path, "metrics_per_case.csv")
    with open(csv_path, mode='w', newline='') as csv_file:
        csv_writer = csv.writer(csv_file)
        header = ["Case"]
        for c in range(1, args.num_classes):
            header.extend([
                f"Dice_class{c}(%)", 
                f"HD95_class{c}(pix)", 
                f"ASD_class{c}(pix)"
            ])
        header.extend(["InferenceTime(s)", "GPU_Memory(MB)"])
        csv_writer.writerow(header)
    logger.info(f'指标文件: {csv_path}')

    # ========== 推理循环 ==========
    logger.info('开始推理...')
    with torch.no_grad():
        for idx, batch in enumerate(tqdm(testloader, desc="推理")):
            # 根据你的dataset返回的数据结构进行调整
            # 通常SemiDataset返回 (img, mask, name) 或 (img, mask, id)
            if len(batch) == 3:
                img, gt_mask, name_or_id = batch
                # 获取图像名称
                if isinstance(name_or_id, torch.Tensor):
                    # 如果是张量，转换为字符串
                    img_name = f"image_{name_or_id.item():04d}"
                elif isinstance(name_or_id, list) and len(name_or_id) > 0:
                    # name_or_id[0] 格式: "val_png/202201121748100022VAS_slice_1108_image.png val_png/202201121748100022VAS_slice_1108_label.png"
                    full_path = name_or_id[0]
                    
                    # 提取图像文件名
                    if ' ' in full_path:
                        # 取第一部分（图像路径）
                        image_path_part = full_path.split(' ')[0]
                    else:
                        image_path_part = full_path
                    
                    # 获取纯文件名
                    img_name = os.path.basename(image_path_part)  # "202201121748100022VAS_slice_1108_image.png"
                else:
                    img_name = str(name_or_id)
            elif len(batch) == 2:
                img, gt_mask = batch
                img_name = f"test_{idx:04d}"
            else:
                raise ValueError(f"批次数据长度不正确: {len(batch)}")
            
            # 数据转移到设备
            img, gt_mask = img.to(device), gt_mask.to(device)
            
            # ========== 关键修改：使用softmax概率而不是argmax ==========
            torch.cuda.synchronize(device) if device.type == 'cuda' else None
            start_time = time.time()

            pred = model(img)
            
            # 获取softmax概率
            pred_softmax = torch.softmax(pred, dim=1)
            pred_prob = pred_softmax[:, 1, :, :].squeeze(0)  # 类别1的概率
            pred_prob_np = pred_prob.cpu().numpy()

            torch.cuda.synchronize(device) if device.type == 'cuda' else None
            elapsed = time.time() - start_time
            inference_times.append(elapsed)
            if device.type == 'cuda':
                memory_usage.append(torch.cuda.max_memory_allocated(device))
                torch.cuda.reset_peak_memory_stats(device)
            else:
                memory_usage.append(0)
            
            # 获取GT尺寸和真实标签
            gt_mask_np = gt_mask.squeeze(0).cpu().numpy().astype(np.uint8)
            H, W = gt_mask_np.shape
            
            # ========== 平滑处理 ==========
            # 如果预测概率图尺寸与GT不同，平滑上采样
            if pred_prob_np.shape != (H, W):
                # 使用双线性插值上采样
                pred_mask_np = smooth_upsample(pred_prob_np, (H, W), threshold=0.5)
            else:
                # 直接阈值化
                pred_mask_np = (pred_prob_np > 0.5).astype(np.uint8)
            
            # 形态学后处理平滑边缘
            pred_mask_np = postprocess_mask(pred_mask_np, kernel_size=3)
            
            # 原图处理（用于可视化，如果需要）
            img_np = img.squeeze(0).squeeze(0).cpu().numpy()
            img_resized = cv2.resize(
                img_np, (W, H), interpolation=cv2.INTER_LINEAR  # 原图也用双线性
            )
            
            # 计算指标
            metric_list = []
            for cls in range(1, args.num_classes):
                pred_cls = (pred_mask_np == cls)  # 使用平滑后的预测结果
                gt_cls = (gt_mask_np == cls)
                metric_list.append(
                    calculate_metric_percase(pred_cls, gt_cls, spacing=spacing)
                )
            metric_array[idx, ...] = metric_list
            
            # 保存指标 - 使用图像名称（去掉扩展名）
            case_name = os.path.splitext(img_name)[0]  # 去掉扩展名
            
            # 可选：进一步去掉"_image"后缀
            # case_name = case_name.replace('_image', '')
            
            gpu_mem_mb = memory_usage[-1] / 1024.0 / 1024.0 if device.type == 'cuda' else 0.0
            save_metrics_to_csv(
                csv_path,
                case_name,
                metric_list,
                args.num_classes,
                inference_time=elapsed,
                gpu_memory=gpu_mem_mb,
            )
            
            # 保存可视化 - 使用图像名称
            if args.save_vis:
                vis_img = visualize_prediction(pred_mask_np)  # 使用平滑后的预测结果
                
                # 保存为RGBA格式
                pil_img = Image.fromarray(vis_img, 'RGBA')
                save_path = os.path.join(args.vis_path, f'{case_name}.png')
                print(f"保存路径: {save_path}")
                pil_img.save(save_path)
                
                # 调试信息
                logger.debug(f'保存图像: {save_path}, 粉色区域像素数: {(pred_mask_np == 1).sum()}')

    # ========== 统计汇总 ==========
    # 整理各类别指标
    dice_per_class = [[] for _ in range(args.num_classes - 1)]
    hd95_per_class = [[] for _ in range(args.num_classes - 1)]
    asd_per_class = [[] for _ in range(args.num_classes - 1)]
    
    for row in metric_array:
        for cls_idx in range(args.num_classes - 1):
            dice_per_class[cls_idx].append(row[cls_idx][0])
            hd95_per_class[cls_idx].append(row[cls_idx][1])
            asd_per_class[cls_idx].append(row[cls_idx][2])
    
    # 保存汇总统计
    global_metrics = save_summary_to_csv(
        csv_path, dice_per_class, hd95_per_class, asd_per_class, args.num_classes
    )
    
    # 控制台输出
    global_dice_mean, global_dice_var, global_dice_std, \
    global_hd95_mean, global_asd_mean = global_metrics

    if inference_times:
        mean_time = float(np.mean(inference_times))
        max_time = float(np.max(inference_times))
        median_time = float(np.median(inference_times))
        fps = 1.0 / mean_time if mean_time > 0 else 0.0
    else:
        mean_time = max_time = median_time = fps = 0.0

    if memory_usage and device.type == 'cuda':
        mean_memory = float(np.mean(memory_usage)) / 1024.0 / 1024.0
        max_memory = float(np.max(memory_usage)) / 1024.0 / 1024.0
    else:
        mean_memory = max_memory = 0.0
    
    logger.info('\n' + '='*60)
    logger.info('测试集分割指标汇总')
    logger.info('='*60)
    logger.info(f'Dice 均值   : {global_dice_mean:.4f} %')
    logger.info(f'Dice 方差   : {global_dice_var:.4f}')
    logger.info(f'Dice 标准差 : {global_dice_std:.4f} %')
    logger.info(f'HD95 均值   : {global_hd95_mean:.4f} pix')
    logger.info(f'ASD 均值    : {global_asd_mean:.4f} pix')
    logger.info('='*60)
    logger.info('推理性能统计')
    logger.info(f'平均推理时间       : {mean_time:.4f} s')
    logger.info(f'中位数推理时间     : {median_time:.4f} s')
    logger.info(f'最大推理时间       : {max_time:.4f} s')
    logger.info(f'平均 FPS 估计      : {fps:.2f}')
    if device.type == 'cuda':
        logger.info(f'平均 GPU 峰值显存   : {mean_memory:.2f} MB')
        logger.info(f'最大 GPU 峰值显存   : {max_memory:.2f} MB')
    logger.info('实时可行性参考     : ' + (
        '可能可达实时（30FPS）' if fps >= 30 else '未达到实时（30FPS）参考'
    ))
    logger.info('='*60)
    
    # 分类别详细输出
    for cls_idx in range(args.num_classes - 1):
        if dice_per_class[cls_idx]:
            dice_mean = np.mean(dice_per_class[cls_idx]) * 100
            logger.info(f'Class {cls_idx+1} - Dice: {dice_mean:.2f}%')
    
    logger.info(f'\n所有结果保存至: {args.vis_path}')
    logger.info('推理完成！')


if __name__ == '__main__':
    main()