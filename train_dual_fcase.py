"""
Dual-Branch Knowledge Distillation Training Script with FCANet
双分支知识蒸馏训练脚本（FCANet版本）

核心思想：
    分支1（频域分支）：FCANet通道注意力 + 加权特征对齐损失
    分支2（空间分支）：随机通道掩码（MGD） + 生成器恢复 + 空间域对齐损失
    
训练目标：
    L_total = L_KD + α_freq * L_freq + α_spatial * L_spatial
    
示例命令：
D  python /home/yuyan/smm/KD/train_dual_fca.py \
  --data_root "/home/yuyan/smm/KD/datasets/SDNET/datasetD" \
  --teacher_name resnet101 \
  --student_name mobilenetv2 \
  --teacher_checkpoint "/home/yuyan/smm/KD/datasets/SDNET/runs/D/resnet101/20251030_095018/best_resnet101.pt" \
  --epochs 200 \
  --batch_size 64 \
  --frequency_channels 256 \
  --lr 1e-3 \
  --alpha_kd 0.7 \
  --alpha_freq 1.0 \
  --alpha_spatial 1.0 \
  --alpha_mgd 1.0 \
  --temperature 4.0 \
  --lambda_mask 0.15 \
  --fca_reduction 16 \
  --output "/home/yuyan/smm/KD/datasets/SDNET/runs/D/mobilenetv2fromresnet101_dual_fca" \
  --no_pretrain \
  --amp

 python /home/yuyan/smm/KD/train_dual_fca.py \
  --data_root "/home/yuyan/smm/KD/datasets/SDNET/datasetD" \
  --teacher_name mobilenet_v3_large \
  --student_name mobilenetv2 \
  --teacher_checkpoint "/home/yuyan/smm/KD/datasets/SDNET/runs/D/mobilenet_v3_large/20251030_131509/best_mobilenet_v3_large.pt" \
  --epochs 200 \
  --batch_size 64 \
  --frequency_channels 256 \
  --lr 1e-3 \
  --alpha_kd 0.7 \
  --alpha_freq 1.0 \
  --alpha_spatial 1.0 \
  --alpha_mgd 1.0 \
  --temperature 4.0 \
  --lambda_mask 0.15 \
  --fca_reduction 16 \
  --output "/home/yuyan/smm/KD/datasets/SDNET/runs/D/mobilenetv2frommobilenet_v3_large_dual_fca" \
  --no_pretrain \
  --amp

 python /home/yuyan/smm/KD/train_dual_fcase.py \
  --data_root "/home/yuyan/smm/KD/datasets/SDNET/datasetD" \
  --teacher_name vgg11_bn \
  --student_name vgg8_bn \
  --teacher_checkpoint "/home/yuyan/smm/KD/datasets/SDNET/runs/D/vgg11_bn/20251030_163018/best_vgg11_bn.pt" \
  --epochs 200 \
  --output "/home/yuyan/smm/KD/datasets/SDNET/runs/D/vgg8_bnfromvgg11_bn_dual_fcase" \
  --no_pretrain \
  --amp

W  python /home/yuyan/smm/KD/train_dual_fcase.py \
  --data_root "/home/yuyan/smm/KD/datasets/SDNET/datasetW" \
  --teacher_name resnet101 \
  --student_name mobilenet_v3_small \
  --teacher_checkpoint "/home/yuyan/smm/KD/datasets/SDNET/runs/W/resnet101/20251030_105452/best_resnet101.pt" \
  --epochs 200 \
  --batch_size 64 \
  --frequency_channels 256 \
  --lr 1e-3 \
  --alpha_kd 0.7 \
  --alpha_freq 1.0 \
  --alpha_spatial 1.0 \
  --alpha_mgd 1.0 \
  --temperature 4.0 \
  --lambda_mask 0.15 \
  --fca_reduction 16 \
  --output "/home/yuyan/smm/KD/datasets/SDNET/runs/W/mobilenetv3smallfromresnet101_dual_fca" \
  --no_pretrain \
  --amp

 python /home/yuyan/smm/KD/train_dual_fca.py \
  --data_root "/home/yuyan/smm/KD/datasets/SDNET/datasetW" \
  --teacher_name resnet101 \
  --student_name wrn_16_2 \
  --teacher_checkpoint "/home/yuyan/smm/KD/datasets/SDNET/runs/W/resnet101/20251030_105452/best_resnet101.pt" \
  --epochs 200 \
  --batch_size 64 \
  --frequency_channels 256 \
  --lr 1e-3 \
  --alpha_kd 0.7 \
  --alpha_freq 1.0 \
  --alpha_spatial 1.0 \
  --alpha_mgd 1.0 \
  --temperature 4.0 \
  --lambda_mask 0.15 \
  --fca_reduction 16 \
  --output "/home/yuyan/smm/KD/datasets/SDNET/runs/W/wrn_16_2fromresnet101_dual_fca" \
  --no_pretrain \
  --amp

 python /home/yuyan/smm/KD/train_dual_fca.py \
  --data_root "/home/yuyan/smm/KD/datasets/SDNET/datasetW" \
  --teacher_name resnet18 \
  --student_name mobilenet_v3_small \
  --teacher_checkpoint "/home/yuyan/smm/KD/datasets/SDNET/runs/W/resnet18/20251113_121835/best_resnet18.pt" \
  --epochs 200 \
  --batch_size 64 \
  --frequency_channels 256 \
  --lr 1e-3 \
  --alpha_kd 0.7 \
  --alpha_freq 1.0 \
  --alpha_spatial 1.0 \
  --alpha_mgd 1.0 \
  --temperature 4.0 \
  --lambda_mask 0.15 \
  --fca_reduction 16 \
  --output "/home/yuyan/smm/KD/datasets/SDNET/runs/W/mobilenetv3smallfromresnet18_dual_fca" \
  --no_pretrain \
  --amp

 python /home/yuyan/smm/KD/train_dual_fca.py \
  --data_root "/home/yuyan/smm/KD/datasets/SDNET/datasetW" \
  --teacher_name mobilenet_v3_large \
  --student_name mobilenet_v3_small \
  --teacher_checkpoint "/home/yuyan/smm/KD/datasets/SDNET/runs/W/mobilenet_v3_large/20251112_154456/best_mobilenet_v3_large.pt" \
  --epochs 200 \
  --batch_size 64 \
  --frequency_channels 256 \
  --lr 1e-3 \
  --alpha_kd 0.7 \
  --alpha_freq 1.0 \
  --alpha_spatial 1.0 \
  --alpha_mgd 1.0 \
  --temperature 4.0 \
  --lambda_mask 0.15 \
  --fca_reduction 16 \
  --output "/home/yuyan/smm/KD/datasets/SDNET/runs/W/mobilenetv3smallfrommobilenetv3large_dual_fca" \
  --no_pretrain \
  --amp

 python /home/yuyan/smm/KD/train_dual_fca.py \
  --data_root "/home/yuyan/smm/KD/datasets/SDNET/datasetW" \
  --teacher_name resnet14 \
  --student_name resnet8 \
  --teacher_checkpoint "/home/yuyan/smm/KD/datasets/SDNET/runs/W/resnet14/20251117_174925/best_resnet14.pt" \
  --epochs 200 \
  --batch_size 64 \
  --frequency_channels 256 \
  --lr 1e-3 \
  --alpha_kd 0.7 \
  --alpha_freq 1.0 \
  --alpha_spatial 1.0 \
  --alpha_mgd 1.0 \
  --temperature 4.0 \
  --lambda_mask 0.15 \
  --fca_reduction 16 \
  --output "/home/yuyan/smm/KD/datasets/SDNET/runs/W/resnet14fromresnet8_dual_fca" \
  --no_pretrain \
  --amp

DC  python /root/autodl-tmp/smm/KD/train_dual_fcase.py \
  --data_root "/root/autodl-tmp/smm/KD/datasets/DC/dataset" \
  --teacher_name mobilenet_v3_large \
  --student_name mobilenetv2 \
  --teacher_checkpoint "/root/autodl-tmp/smm/KD/datasets/DC/runs/mobilenet_v3_large/20251022_163715/best_mobilenet_v3_large.pt" \
  --output "/root/autodl-tmp/smm/KD/datasets/DC/runs/mobilenetv2_from_mobilenetv3large_dual_fcase" \
  --no_pretrain \
  --amp

 python /home/yuyan/smm/KD/train_dual_fca.py \
  --data_root "/home/yuyan/smm/KD/datasets/DC/dataset" \
  --teacher_name mobilenet_v3_large \
  --student_name mobilenet_v3_small \
  --teacher_checkpoint "/home/yuyan/smm/KD/datasets/DC/runs/mobilenet_v3_large/20251022_163715/best_mobilenet_v3_large.pt" \
  --epochs 200 \
  --batch_size 64 \
  --frequency_channels 256 \
  --lr 1e-3 \
  --alpha_kd 0.7 \
  --alpha_freq 1.0 \
  --alpha_spatial 1.0 \
  --alpha_mgd 1.0 \
  --temperature 4.0 \
  --lambda_mask 0.15 \
  --fca_reduction 16 \
  --output "/home/yuyan/smm/KD/datasets/DC/runs/mobilenetv3small_from_mobilenetv3large_dual_fca" \
  --no_pretrain \
  --amp

 python /home/yuyan/smm/KD/train_dual_fca.py \
  --data_root "/home/yuyan/smm/KD/datasets/DC/dataset" \
  --teacher_name resnet14 \
  --student_name resnet8 \
  --teacher_checkpoint "/home/yuyan/smm/KD/datasets/DC/runs/resnet14/20251218_225722/best_resnet14.pt" \
  --epochs 200 \
  --batch_size 64 \
  --frequency_channels 256 \
  --lr 1e-3 \
  --alpha_kd 0.7 \
  --alpha_freq 1.0 \
  --alpha_spatial 1.0 \
  --alpha_mgd 1.0 \
  --temperature 4.0 \
  --lambda_mask 0.15 \
  --fca_reduction 16 \
  --output "/home/yuyan/smm/KD/datasets/DC/runs/resnet8_fromresnet14_dual_fca" \
  --no_pretrain \
  --amp

 python /root/autodl-tmp/smm/KD/train_dual_fcase.py \
  --data_root "/root/autodl-tmp/smm/KD/datasets/DC/dataset" \
  --teacher_name resnet101 \
  --student_name mobilenetv2 \
  --teacher_checkpoint "/root/autodl-tmp/smm/KD/datasets/DC/runs/resnet101/20251021_153735/best_resnet101.pt" \
  --output "/root/autodl-tmp/smm/KD/datasets/DC/runs/mobilenetv2_from_resnet101_dual_fcase" \
  --no_pretrain \
  --amp

 python /root/autodl-tmp/smm/KD/train_dual_fcase.py \
  --data_root "/root/autodl-tmp/smm/KD/datasets/DC/dataset" \
  --teacher_name resnet101 \
  --student_name resnet18 \
  --teacher_checkpoint "/root/autodl-tmp/smm/KD/datasets/DC/runs/resnet101/20251021_153735/best_resnet101.pt" \
  --output "/root/autodl-tmp/smm/KD/datasets/DC/runs/resnet18_from_resnet101_dual_fcase" \
  --no_pretrain \
  --amp
  python /root/autodl-tmp/smm/KD/train_dual_fcase.py \
  --data_root "/root/autodl-tmp/smm/KD/datasets/DC/dataset" \
  --teacher_name resnet101 \
  --student_name resnet8 \
  --teacher_checkpoint "/root/autodl-tmp/smm/KD/datasets/DC/runs/resnet101/20251021_153735/best_resnet101.pt" \
  --output "/root/autodl-tmp/smm/KD/datasets/DC/runs/resnet8_from_resnet101_dual_fcase" \
  --no_pretrain \
  --amp
  python /root/autodl-tmp/smm/KD/train_dual_fcase.py \
  --data_root "/root/autodl-tmp/smm/KD/datasets/DC/dataset" \
  --teacher_name resnet50 \
  --student_name resnet14 \
  --teacher_checkpoint "/root/autodl-tmp/smm/KD/datasets/DC/runs/resnet50/20260107_164535/best_resnet50.pt" \
  --output "/root/autodl-tmp/smm/KD/datasets/DC/runs/resnet14_from_resnet50_dual_fcase" \
  --no_pretrain \
  --amp
 python /root/autodl-tmp/smm/KD/train_dual_fcase.py \
  --data_root "/root/autodl-tmp/smm/KD/datasets/DC/dataset" \
  --teacher_name resnet18 \
  --student_name mobilenetv2 \
  --teacher_checkpoint "/root/autodl-tmp/smm/KD/datasets/DC/runs/resnet18/20251209_173726/best_resnet18.pt" \
  --output "/root/autodl-tmp/smm/KD/datasets/DC/runs/mobilenetv2_from_resnet18_dual_fcase" \
  --no_pretrain \
  --amp

 python /root/autodl-tmp/smm/KD/train_dual_fcase.py \
  --data_root "/root/autodl-tmp/smm/KD/datasets/DC/dataset" \
  --teacher_name resnet18 \
  --student_name mobilenet_v3_small \
  --teacher_checkpoint "/root/autodl-tmp/smm/KD/datasets/DC/runs/resnet18/20251209_173726/best_resnet18.pt" \
  --output "/root/autodl-tmp/smm/KD/datasets/DC/runs/mobilenetv3small_from_resnet18_dual_fcase" \
  --no_pretrain \
  --amp

CQU python /home/yuyan/smm/KD/train_dual_fcase.py \
  --data_root "/home/yuyan/smm/KD/datasets/CQU/dataset1" \
  --teacher_name resnet101 \
  --student_name mobilenet_v3_large \
  --teacher_checkpoint "/home/yuyan/smm/KD/datasets/CQU/runs1/resnet101/20251222_220218/best_resnet101.pt" \
  --output "/home/yuyan/smm/KD/datasets/CQU/runs1/mobilenetv3large_from_resnet101_dual_fcase" \
  --no_pretrain \
  --amp

 python /home/yuyan/smm/KD/train_dual_fcase.py \
 --data_root /home/yuyan/smm/KD/datasets/CQU/dataset1 \
 --teacher_name resnet101 --student_name resnet18 \
 --teacher_checkpoint /home/yuyan/smm/KD/datasets/CQU/runs1/resnet101/20251222_220218/best_resnet101.pt \
 --output /home/yuyan/smm/KD/datasets/CQU/runs1/resnet18_from_resnet101_dual_fcase \
 --no_pretrain \
 --amp \
 --seed 4
python /home/yuyan/smm/KD/tool/train_vkd.py \
--data_root /home/yuyan/smm/KD/datasets/CQU/dataset1 \
--teacher_name resnet101 --student_name resnet18 \
--teacher_checkpoint /home/yuyan/smm/KD/datasets/CQU/runs1/resnet101/20251222_220218/best_resnet101.pt \
--output /home/yuyan/smm/KD/datasets/CQU/runs1/resnet18_from_resnet101_vkd \
--no_pretrain \
--amp \
--seed 1
 python /home/yuyan/smm/KD/train_dual_fca.py \
  --data_root "/home/yuyan/smm/KD/datasets/CQU/dataset" \
  --teacher_name mobilenet_v3_large \
  --student_name mobilenetv2 \
  --teacher_checkpoint "/home/yuyan/smm/KD/datasets/CQU/runs/mobilenet_v3_large/20251219_154337/best_mobilenet_v3_large.pt" \
  --epochs 200 \
  --batch_size 64 \
  --frequency_channels 256 \
  --lr 1e-3 \
  --alpha_kd 0.7 \
  --alpha_freq 1.0 \
  --alpha_spatial 1.0 \
  --alpha_mgd 1.0 \
  --temperature 4.0 \
  --lambda_mask 0.15 \
  --fca_reduction 16 \
  --output "/home/yuyan/smm/KD/datasets/CQU/runs/mobilenetv2_from_mobilenet_v3_large_dual_fca" \
  --no_pretrain \
  --amp

P python /home/yuyan/smm/KD/train_dual_fca.py \
  --data_root "/home/yuyan/smm/KD/datasets/SDNET/datasetP" \
  --teacher_name mobilenet_v3_large \
  --student_name mobilenetv2 \
  --teacher_checkpoint "/home/yuyan/smm/KD/datasets/SDNET/runs/P/mobilenet_v3_large/20251030_124146/best_mobilenet_v3_large.pt" \
  --epochs 200 \
  --batch_size 64 \
  --frequency_channels 256 \
  --lr 1e-3 \
  --alpha_kd 0.7 \
  --alpha_freq 1.0 \
  --alpha_spatial 1.0 \
  --alpha_mgd 1.0 \
  --temperature 4.0 \
  --lambda_mask 0.15 \
  --fca_reduction 16 \
  --output "/home/yuyan/smm/KD/datasets/SDNET/runs/P/mobilenetv2_from_mobilenet_v3_large_dual_fca" \
  --no_pretrain \
  --amp

 python /home/yuyan/smm/KD/train_dual_fca.py \
  --data_root "/home/yuyan/smm/KD/datasets/SDNET/datasetP" \
  --teacher_name resnet101 \
  --student_name mobilenetv2 \
  --teacher_checkpoint "/home/yuyan/smm/KD/datasets/SDNET/runs/P/resnet101/20251030_094024/best_resnet101.pt" \
  --epochs 200 \
  --batch_size 64 \
  --frequency_channels 256 \
  --lr 1e-3 \
  --alpha_kd 0.7 \
  --alpha_freq 1.0 \
  --alpha_spatial 1.0 \
  --alpha_mgd 1.0 \
  --temperature 4.0 \
  --lambda_mask 0.15 \
  --fca_reduction 16 \
  --output "/home/yuyan/smm/KD/datasets/SDNET/runs/P/mobilenetv2_from_resnet101_dual_fca" \
  --no_pretrain \
  --amp

 python /home/yuyan/smm/KD/tool/train_kd.py \
  --data_root "/home/yuyan/smm/KD/datasets/SDNET/datasetP" \
  --teacher_name resnet101 \
  --student_name resnet8 \
  --teacher_checkpoint "/home/yuyan/smm/KD/datasets/SDNET/runs/P/ts/resnet101/20251030_094024/best_resnet101.pt" \
  --output "/home/yuyan/smm/KD/datasets/SDNET/runs/P/resnet8_from_resnet101_kd" \
  --no_pretrain \
  --amp
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import OrderedDict
from datetime import datetime
from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset_utils import make_dataloaders, set_seed, evaluate
from models import build_model
from multi_scale_feature import (
    MultiScaleFeatureAdapter,
)
from util import (
    atomic_torch_save,
    get_model_summary,
    load_teacher_checkpoint,
    print_section,
)


# 尝试导入torch_dct库
try:
    import torch_dct
    _HAS_TORCH_DCT = True
except ImportError:
    _HAS_TORCH_DCT = False
    logging.warning("⚠️ torch_dct库未安装，请安装: pip install torch-dct")
    raise ImportError("torch_dct is required for FCANet")


def dct_2d(x: torch.Tensor) -> torch.Tensor:
    """
    2D离散余弦变换 (DCT-II) - 使用torch_dct库
    
    Args:
        x: 输入张量 [B, C, H, W]
    
    Returns:
        DCT系数 [B, C, H, W]
    """
    # cuFFT在half precision下不支持非2的幂次方维度，需要转换为float32
    original_dtype = x.dtype
    needs_conversion = original_dtype == torch.float16
    
    if needs_conversion:
        x = x.float()
    
    # 使用torch_dct库的2D DCT-II
    B, C, H, W = x.shape
    x_reshaped = x.view(B * C, H, W).unsqueeze(1)  # [B*C, 1, H, W]
    x_dct = torch_dct.dct_2d(x_reshaped, norm='ortho')  # [B*C, 1, H, W]
    x_dct = x_dct.view(B, C, H, W)
    
    if needs_conversion:
        x_dct = x_dct.to(original_dtype)
    
    return x_dct


def get_freq_indices(method='top16'):
    """获取频率分量的索引位置"""
    assert method in ['top1','top2','top4','top8','top16','top32',
                      'bot1','bot2','bot4','bot8','bot16','bot32',
                      'low1','low2','low4','low8','low16','low32']
    num_freq = int(method[3:])
    if 'top' in method:
        all_top_indices_x = [0,0,6,0,0,1,1,4,5,1,3,0,0,0,3,2,4,6,3,5,5,2,6,5,5,3,3,4,2,2,6,1]
        all_top_indices_y = [0,1,0,5,2,0,2,0,0,6,0,4,6,3,5,2,6,3,3,3,5,1,1,2,4,2,1,1,3,0,5,3]
        mapper_x = all_top_indices_x[:num_freq]
        mapper_y = all_top_indices_y[:num_freq]
    elif 'low' in method:
        all_low_indices_x = [0,0,1,1,0,2,2,1,2,0,3,4,0,1,3,0,1,2,3,4,5,0,1,2,3,4,5,6,1,2,3,4]
        all_low_indices_y = [0,1,0,1,2,0,1,2,2,3,0,0,4,3,1,5,4,3,2,1,0,6,5,4,3,2,1,0,6,5,4,3]
        mapper_x = all_low_indices_x[:num_freq]
        mapper_y = all_low_indices_y[:num_freq]
    elif 'bot' in method:
        all_bot_indices_x = [6,1,3,3,2,4,1,2,4,4,5,1,4,6,2,5,6,1,6,2,2,4,3,3,5,5,6,2,5,5,3,6]
        all_bot_indices_y = [6,4,4,6,6,3,1,4,4,5,6,5,2,2,5,1,4,3,5,0,3,1,1,2,4,2,1,1,5,3,3,3]
        mapper_x = all_bot_indices_x[:num_freq]
        mapper_y = all_bot_indices_y[:num_freq]
    else:
        raise NotImplementedError
    return mapper_x, mapper_y


class MultiSpectralDCTLayer(nn.Module):
    """生成DCT滤波器并提取多频谱特征"""
    def __init__(self, height, width, mapper_x, mapper_y, channel):
        super().__init__()
        
        assert len(mapper_x) == len(mapper_y)
        assert channel % len(mapper_x) == 0

        self.num_freq = len(mapper_x)
        
        # 固定的DCT滤波器（使用register_buffer，不参与梯度更新）
        self.register_buffer('weight', self.get_dct_filter(height, width, mapper_x, mapper_y, channel))

    def forward(self, x):
        assert len(x.shape) == 4, 'x must be 4 dimensions, but got ' + str(len(x.shape))
        
        # 应用DCT滤波器
        x = x * self.weight
        
        # 对空间维度求和，得到每个通道的频率响应
        result = torch.sum(x, dim=[2,3])  # [B, C]
        return result

    def build_filter(self, pos, freq, POS):
        """构建DCT-II基函数"""
        result = torch.cos(torch.tensor(torch.pi * freq * (pos + 0.5) / POS)) / torch.sqrt(torch.tensor(POS, dtype=torch.float32))
        if freq == 0:
            return result
        else:
            return result * torch.sqrt(torch.tensor(2.0))
    
    def get_dct_filter(self, tile_size_x, tile_size_y, mapper_x, mapper_y, channel):
        """生成完整的DCT滤波器"""
        dct_filter = torch.zeros(channel, tile_size_x, tile_size_y)

        c_part = channel // len(mapper_x)

        for i, (u_x, v_y) in enumerate(zip(mapper_x, mapper_y)):
            for t_x in range(tile_size_x):
                for t_y in range(tile_size_y):
                    dct_filter[i * c_part: (i+1)*c_part, t_x, t_y] = \
                        self.build_filter(t_x, u_x, tile_size_x) * self.build_filter(t_y, v_y, tile_size_y)
                        
        return dct_filter


class FCANetAttention(nn.Module):
    """
    FCANet: Frequency Channel Attention Networks (官方实现)
    
    参考: Qin et al., "FcaNet: Frequency Channel Attention Networks" (ICCV 2021)
    GitHub: https://github.com/cfzd/FcaNet
    
    核心思想:
        1. 使用预定义的DCT滤波器提取多个频率分量
        2. 对频率响应进行通道注意力建模
        3. 自适应加权不同频率分量的重要性
    """
    
    def __init__(self, channels: int, h: int, w: int, reduction: int = 16, freq_sel_method: str = 'top16'):
        """
        Args:
            channels: 输入通道数
            h: 特征图高度
            w: 特征图宽度
            reduction: SE模块的降维比例
            freq_sel_method: 频率选择方法（'top16'表示选择16个最重要的频率）
        """
        super().__init__()
        self.reduction = reduction
        self.dct_h = h
        self.dct_w = w

        mapper_x, mapper_y = get_freq_indices(freq_sel_method)
        self.num_split = len(mapper_x)
        
        # 映射到实际尺寸（假设基准是7x7）
        mapper_x = [temp_x * (h // 7) for temp_x in mapper_x] 
        mapper_y = [temp_y * (w // 7) for temp_y in mapper_y]

        self.dct_layer = MultiSpectralDCTLayer(h, w, mapper_x, mapper_y, channels)
        
        # SE模块：通道注意力
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入特征 [B, C, H, W]
        
        Returns:
            加权后的特征 [B, C, H, W]
        """
        n, c, h, w = x.shape
        x_pooled = x
        
        # 如果尺寸不匹配，自适应池化到目标尺寸
        if h != self.dct_h or w != self.dct_w:
            x_pooled = F.adaptive_avg_pool2d(x, (self.dct_h, self.dct_w))
        
        # DCT层提取频率特征
        y = self.dct_layer(x_pooled)  # [B, C]

        # SE模块生成通道注意力
        y = self.fc(y).view(n, c, 1, 1)  # [B, C, 1, 1]
        
        # 应用注意力到原始特征
        return x * y.expand_as(x)


class FeatureExtractor(nn.Module):
    """特征提取器：通过前向钩子提取模型中间层特征"""

    def __init__(self, model: nn.Module, feature_layers: Iterable[str]):
        super().__init__()
        self.model = model
        self.feature_layers = list(OrderedDict.fromkeys(feature_layers))
        self.features: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        if not self.feature_layers:
            return

        def save_activation(name):
            def hook(_module, _input, output):
                if isinstance(output, tuple):
                    for item in output:
                        if torch.is_tensor(item):
                            self.features[name] = item
                            break
                else:
                    self.features[name] = output
            return hook

        available = dict(self.model.named_modules())
        for layer in self.feature_layers:
            module = available.get(layer, None)
            if module is None:
                available_layers = [name for name, _ in self.model.named_modules() if name]
                logging.error(f"❌ 未找到特征层 '{layer}'")
                logging.error(f"可用的层: {', '.join(sorted(available_layers)[:20])}...")
                raise ValueError(f"特征层 '{layer}' 不存在于模型中！")
            self.hooks.append(module.register_forward_hook(save_activation(layer)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        self.features.clear()
        logits = self.model(x)
        return logits, OrderedDict((k, self.features.get(k, None)) for k in self.feature_layers)

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()




class KDLoss(nn.Module):
    """经典知识蒸馏损失（Hinton et al., 2015）"""

    def __init__(self, alpha: float = 0.7, temperature: float = 4.0):
        super().__init__()
        self.alpha = float(alpha)
        self.temperature = float(temperature)
        self.kl_div = nn.KLDivLoss(reduction="batchmean")

    def forward(self, student_logits, teacher_logits, targets):
        hard_loss = F.cross_entropy(student_logits, targets)
        T = self.temperature
        soft_student = F.log_softmax(student_logits / T, dim=1)
        soft_teacher = F.softmax(teacher_logits / T, dim=1)
        soft_loss = self.kl_div(soft_student, soft_teacher) * (T * T)
        loss = (1.0 - self.alpha) * hard_loss + self.alpha * soft_loss
        return loss, hard_loss.item(), soft_loss.item()


class DualBranchDistillationLoss(nn.Module):
    """
    双分支蒸馏损失模块
    
    关键设计：教师中间层特征不进行多尺度融合，只有学生特征进行多尺度融合
    
    分支1 - 频域分支（FCANet）：
        学生特征 → 多尺度适配 → FCANet通道注意力 → 频域对齐损失
        教师特征 → 不进行多尺度融合，直接使用原始特征
        
    分支2 - 空间分支（基于MGD官方实现）：
        学生特征 → 多尺度适配 → 随机通道掩码 → 生成器恢复 → 空间域对齐损失
        教师特征 → 不进行多尺度融合，直接使用原始特征
    
    总损失：
        L = α_freq * L_freq + α_spatial * (α_mgd * L_mgd)
        
    权重机制：
        - α_mgd (内部权重，默认0.00007): 将MGD损失缩放到合理范围，与官方一致
        - α_spatial (外部权重): 调整空间分支相对于频域分支的重要性
    
    参考：
        - FCANet: Qin et al., "FcaNet: Frequency Channel Attention Networks" (ICCV 2021)
        - MGD官方实现：MGD-master/cls/mmcls/distillation/losses/mgd.py
    """

    def __init__(
        self,
        ms_channels: int = 256,
        fca_reduction: int = 16,
        lambda_mask: float = 0.15,
        freq_h: int = 7,
        freq_w: int = 7,
    ):
        """
        Args:
            ms_channels: 多尺度适配后的统一通道数
            fca_reduction: FCANet降维比例（默认16）
            lambda_mask: MGD随机掩码比例
            freq_h: FCANet的DCT高度（默认7）
            freq_w: FCANet的DCT宽度（默认7）
        """
        super().__init__()
        
        self.ms_channels = ms_channels
        
        # 学生多尺度特征适配器（可训练）
        self.student_adapter = MultiScaleFeatureAdapter(ms_channels, trainable=True)
        
        # 教师特征：只做通道对齐，不做多尺度融合
        # 延迟初始化（根据实际教师通道数创建）
        self.teacher_align_conv = None
        
        # 分支1：频域分支（FCANet通道注意力）
        self.fcanet_student = FCANetAttention(
            channels=ms_channels,
            h=freq_h,
            w=freq_w,
            reduction=fca_reduction,
            freq_sel_method='top16'
        )
        
        # 分支2：空间分支（MGD）
        self.lambda_mask = lambda_mask
        self.generation = nn.Sequential(
            nn.Conv2d(ms_channels, ms_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ms_channels, ms_channels, kernel_size=3, padding=1)
        )

    @staticmethod
    def _sample_seed(sample_id: str, mask_seed: int) -> int:
        payload = f"{sample_id}:{mask_seed}".encode("utf-8")
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)

    def _build_mask(
        self,
        feature: torch.Tensor,
        sample_ids=None,
        fixed_mask_seed=None,
    ) -> torch.Tensor:
        n, c, _, _ = feature.shape
        if fixed_mask_seed is None:
            return (torch.rand((n, c, 1, 1), device=feature.device) >= self.lambda_mask).to(feature.dtype)
        if sample_ids is None or len(sample_ids) != n:
            raise ValueError("固定 Mask 时必须提供与 batch 等长的 sample_ids")

        masks = []
        for sample_id in sample_ids:
            generator = torch.Generator(device=feature.device)
            generator.manual_seed(self._sample_seed(str(sample_id), int(fixed_mask_seed)))
            random_map = torch.rand((c, 1, 1), generator=generator, device=feature.device)
            masks.append((random_map >= self.lambda_mask).to(feature.dtype))
        return torch.stack(masks, dim=0)

    def forward(
        self,
        student_feature: torch.Tensor,
        teacher_feature: torch.Tensor,
        return_analysis_features: bool = False,
        fixed_mask_seed=None,
        sample_ids=None,
    ):
        """
        计算双分支蒸馏损失
        
        关键：教师特征不进行多尺度融合，只对学生特征进行多尺度融合后与教师原始特征对齐
        
        Args:
            student_feature: 学生中间层特征 [B, C_s, H_s, W_s]
            teacher_feature: 教师中间层特征 [B, C_t, H_t, W_t]（不进行多尺度融合）
        
        Returns:
            freq_loss: 频域对齐损失
            spatial_loss: 空间域对齐损失
        """
        if student_feature is None or teacher_feature is None:
            device = student_feature.device if student_feature is not None else (
                teacher_feature.device if teacher_feature is not None else torch.device("cpu")
            )
            logging.warning("⚠️ 特征为None，返回0损失")
            return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)

        with torch.no_grad():
            teacher_feature = teacher_feature.detach()

        # 空间尺寸对齐：将学生特征插值到教师特征的空间尺寸
        if student_feature.shape[2:] != teacher_feature.shape[2:]:
            student_feature = F.interpolate(
                student_feature,
                size=teacher_feature.shape[2:],
                mode="bilinear",
                align_corners=False,
            )

        # 学生特征：多尺度适配
        student_feat_ms = self.student_adapter(student_feature, key="student")  # [B, ms_channels, H, W]
        
        # 教师特征：只做通道对齐，不做多尺度融合
        if self.teacher_align_conv is None:
            teacher_channels = teacher_feature.shape[1]
            if teacher_channels != self.ms_channels:
                self.teacher_align_conv = nn.Conv2d(
                    teacher_channels, self.ms_channels, kernel_size=1, bias=False
                ).to(teacher_feature.device)
                nn.init.kaiming_normal_(self.teacher_align_conv.weight, mode='fan_out')
            else:
                self.teacher_align_conv = nn.Identity()
        
        with torch.no_grad():
            teacher_feat_aligned = self.teacher_align_conv(teacher_feature)  # [B, ms_channels, H, W]

        # ========== 分支1：频域分支（FCANet）==========
        # 学生特征通过FCANet（包含DCT + 频率选择 + SE注意力）
        student_feat_fca = self.fcanet_student(student_feat_ms)  # [B, C, H, W]
        
        # 计算频域损失：学生FCANet加权特征 vs 教师对齐特征
        freq_loss = F.mse_loss(student_feat_fca, teacher_feat_aligned, reduction='mean')
        
        # ========== 分支2：空间分支（MGD）==========
        N, C, H, W = student_feat_ms.shape
        device = student_feat_ms.device
        
        # 生成随机通道掩码
        mat = torch.rand((N, C, 1, 1), device=device)
        mat = torch.where(mat < self.lambda_mask, 0.0, 1.0)
        
        # 应用掩码
        masked_fea = student_feat_ms * mat  # [N, C, H, W]
        
        # 生成器恢复
        new_fea = self.generation(masked_fea)  # [N, C, H, W]
        
        # 计算空间损失：生成特征 vs 教师对齐特征
        spatial_loss = F.mse_loss(new_fea, teacher_feat_aligned, reduction='mean')
        
        return freq_loss, spatial_loss


def get_default_feature_layers(net_name: str) -> str:
    """获取模型的默认特征提取层"""
    net_name = net_name.lower()
    
    if net_name.startswith("resnet"):
        if any(net_name == f"resnet{n}" for n in [8, 14, 20, 32, 44, 56, 110]) or "x4" in net_name:
            return "layer3"
        else:
            return "layer4"
    
    if net_name.startswith("wrn"):
        return "block3"
    
    if net_name.startswith("vgg") and net_name not in {"vgg8", "vgg8_bn"}:
        if "vgg11" in net_name:
            return "features.19"
        elif "vgg13" in net_name:
            return "features.22"
        elif "vgg16" in net_name:
            return "features.29"
        elif "vgg19" in net_name:
            return "features.35"
        else:
            return "features.29"
    
    if net_name in {"vgg8", "vgg8_bn"}:
        # VGG8: 返回最后一个卷积层
        if "bn" in net_name:
            return "features.16"  # Conv2d
        else:
            return "features.10"  # Conv2d
    
    if net_name.startswith("mobilenet"):
        if "v3" in net_name:
            return "features.12"
        else:
            return "features.18"
    
    if net_name == "alexnet":
        return "features.11"
    
    if net_name.startswith("shufflev1") or net_name.startswith("shufflev2"):
        return "layer3"
    
    if net_name.startswith("efficientnet"):
        return "features.8"
    
    if net_name.startswith("densenet"):
        return "features.norm5"
    
    return ""


def main():
    """双分支蒸馏训练主函数"""
    parser = argparse.ArgumentParser(description="双分支知识蒸馏训练脚本（频域 + 空间域）")

    # 模型参数
    parser.add_argument("--teacher_name", type=str, required=True, help="教师模型名称")
    parser.add_argument("--student_name", type=str, required=True, help="学生模型名称")
    parser.add_argument("--teacher_checkpoint", type=str, required=True, help="教师模型权重路径")
    parser.add_argument("--no_pretrain", action="store_true", help="学生模型不使用预训练权重")

    # 数据参数
    parser.add_argument("--data_root", type=str, required=True, help="数据集根目录")
    parser.add_argument("--img_size", type=int, default=224, help="输入图像尺寸")
    parser.add_argument("--batch_size", type=int, default=64, help="批次大小")
    parser.add_argument("--num_workers", type=int, default=4, help="数据加载线程数")

    # 蒸馏参数
    parser.add_argument("--alpha_kd", type=float, default=0.7, help="KD软损失权重")
    parser.add_argument("--alpha_freq", type=float, default=1.0, help="频域损失权重")
    parser.add_argument("--alpha_spatial", type=float, default=0.5, help="空间域损失权重")
    parser.add_argument("--temperature", type=float, default=4.0, help="知识蒸馏温度参数")
    
    # 频域分支参数（FCANet）
    parser.add_argument("--fca_reduction", type=int, default=16, help="FCANet降维比例")
    parser.add_argument("--frequency_channels", type=int, default=256, help="多尺度适配后的统一通道数")
    
    # 空间分支参数（MGD）
    parser.add_argument("--lambda_mask", type=float, default=0.15, help="MGD随机通道掩码比例")
    
    # 特征层
    parser.add_argument("--teacher_layer", type=str, default=None, help="教师特征层名称")
    parser.add_argument("--student_layer", type=str, default=None, help="学生特征层名称")

    # 优化参数
    parser.add_argument("--epochs", type=int, default=200, help="训练轮数")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="权重衰减")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--output", type=str, default=None, help="输出目录")
    parser.add_argument("--amp", action="store_true", help="使用混合精度训练")

    args = parser.parse_args()

    if args.output is None:
        args.output = f"outputs/{args.student_name}_dual_from_{args.teacher_name}"

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    param_str = f"bs{args.batch_size}_lr{args.lr}_kd{args.alpha_kd}_freq{args.alpha_freq}_sp{args.alpha_spatial}_T{args.temperature}"
    run_dir = os.path.join(args.output, f"{timestamp}_{param_str}")
    os.makedirs(run_dir, exist_ok=True)

    log_file = os.path.join(run_dir, "training.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger(__name__)

    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    command = "python " + " ".join(sys.argv)
    with open(os.path.join(run_dir, "command.txt"), "w") as f:
        f.write(command)

    print_section("加载数据", logger=logger)
    train_loader, val_loader, test_loader, class_to_idx = make_dataloaders(
        args.data_root, args.img_size, args.batch_size, args.num_workers
    )
    num_classes = len(class_to_idx)
    logger.info(f"类别数: {num_classes}")

    print_section(f"构建教师模型: {args.teacher_name}", logger=logger)
    teacher = build_model(
        args.teacher_name, num_classes,
        pretrained=(args.teacher_checkpoint is None),
        input_size=args.img_size,
    ).to(device)
    teacher = load_teacher_checkpoint(args.teacher_checkpoint, teacher, device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    logger.info(get_model_summary(teacher))

    print_section(f"构建学生模型: {args.student_name}", logger=logger)
    student = build_model(
        args.student_name, num_classes,
        pretrained=not args.no_pretrain,
        input_size=args.img_size,
    ).to(device)
    logger.info(get_model_summary(student))

    teacher_layer = (
        args.teacher_layer.strip() if args.teacher_layer
        else get_default_feature_layers(args.teacher_name)
    )
    student_layer = (
        args.student_layer.strip() if args.student_layer
        else get_default_feature_layers(args.student_name)
    )
    logger.info(f"特征层: teacher={teacher_layer}, student={student_layer}")

    teacher_extractor = FeatureExtractor(teacher, [teacher_layer])
    student_extractor = FeatureExtractor(student, [student_layer])

    dual_loss = DualBranchDistillationLoss(
        ms_channels=args.frequency_channels,
        fca_reduction=args.fca_reduction,
        lambda_mask=args.lambda_mask,
        freq_h=7,  # FCANet DCT尺寸
        freq_w=7,
    ).to(device)
    
    kd_loss_fn = KDLoss(alpha=args.alpha_kd, temperature=args.temperature)
    ce_criterion = nn.CrossEntropyLoss()

    # 构建优化器参数列表（只包含可训练的部分）
    optimizer_params = (
        list(student.parameters()) +
        list(dual_loss.student_adapter.parameters()) +
        list(dual_loss.fcanet_student.parameters()) +
        list(dual_loss.generation.parameters())
    )
    # teacher_align_conv会在第一次forward时延迟初始化，这里不包含
    
    optimizer = optim.AdamW(
        optimizer_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    try:
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    except (TypeError, ValueError):
        scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    best_val_acc = 0.0
    best_epoch = 0
    best_path = os.path.join(run_dir, f"best_{args.student_name}_dual.pt")

    print_section("开始训练", logger=logger)
    logger.info(f"双分支策略（教师只做对齐，不做多尺度融合）:")
    logger.info(f"  分支1（频域-FCANet）: 学生多尺度融合 → FCANet(DCT+频率选择+SE) → 与教师对齐特征对齐")
    logger.info(f"  分支2（空间-MGD）: 学生多尺度融合 → 随机掩码(λ={args.lambda_mask}) → 生成器 → 与教师对齐特征对齐")
    logger.info(f"总损失: L = L_KD(α={args.alpha_kd}) + α_freq*L_freq + α_spatial*L_spatial")
    logger.info(f"  其中: α_freq={args.alpha_freq}, α_spatial={args.alpha_spatial}")
    
    for epoch in range(1, args.epochs + 1):
        student.train()
        teacher.eval()

        train_total_loss = 0.0
        train_kd_loss = 0.0
        train_ce_loss = 0.0
        train_kl_loss = 0.0
        train_freq_loss = 0.0
        train_spatial_loss = 0.0
        train_correct = 0
        train_total = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)

            autocast_ctx = torch.amp.autocast if hasattr(torch, "amp") else torch.cuda.amp.autocast

            with autocast_ctx(device_type="cuda" if torch.cuda.is_available() else "cpu", enabled=args.amp):
                with torch.no_grad():
                    teacher_logits, teacher_feats = teacher_extractor(inputs)

                student_logits, student_feats = student_extractor(inputs)

                # KD 损失
                kd_total, ce_value, kl_value = kd_loss_fn(student_logits, teacher_logits, targets)
                
                # 双分支损失
                freq_value, spatial_value = dual_loss(
                    student_feats[student_layer],
                    teacher_feats[teacher_layer],
                )
                
                # 总损失
                total_loss = kd_total + args.alpha_freq * freq_value + args.alpha_spatial * spatial_value

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size = inputs.size(0)
            train_total_loss += total_loss.item() * batch_size
            train_kd_loss += kd_total.item() * batch_size
            train_ce_loss += ce_value * batch_size
            train_kl_loss += kl_value * batch_size
            train_freq_loss += freq_value.item() * batch_size
            train_spatial_loss += spatial_value.item() * batch_size
            
            preds = student_logits.argmax(dim=1)
            train_correct += preds.eq(targets).sum().item()
            train_total += batch_size

        scheduler.step()

        train_total_loss /= max(train_total, 1)
        train_kd_loss /= max(train_total, 1)
        train_ce_loss /= max(train_total, 1)
        train_kl_loss /= max(train_total, 1)
        train_freq_loss /= max(train_total, 1)
        train_spatial_loss /= max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        val_loss, val_acc = evaluate(student, val_loader, ce_criterion, device)

        log_msg = (
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss: {train_total_loss:.4f} "
            f"(KD:{train_kd_loss:.4f}[CE:{train_ce_loss:.4f}+KL:{train_kl_loss:.4f}] "
            f"Freq:{train_freq_loss:.4f} Spatial:{train_spatial_loss:.4f}) | "
            f"train_acc: {train_acc:.4f} | val_loss: {val_loss:.4f} | val_acc: {val_acc:.4f}"
        )
        logger.info(log_msg)

        checkpoint = {
            "epoch": epoch,
            "student_model": student.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "val_acc": val_acc,
            "class_to_idx": class_to_idx,
            "args": vars(args),
        }

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            atomic_torch_save(checkpoint, best_path)
            logger.info(f"✓ 更新最佳模型: val_acc={val_acc:.4f}")

    if test_loader is not None:
        print_section("测试评估", logger=logger)
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        student.load_state_dict(checkpoint["student_model"])
        test_loss, test_acc = evaluate(student, test_loader, ce_criterion, device)
        logger.info(f"测试结果 - loss: {test_loss:.4f} acc: {test_acc:.4f}")
        
        with open(os.path.join(run_dir, "test_results.json"), "w", encoding="utf-8") as f:
            json.dump({
                "test_loss": test_loss,
                "test_accuracy": test_acc,
                "best_val_accuracy": best_val_acc,
                "best_epoch": best_epoch,
            }, f, indent=2, ensure_ascii=False)

    print_section("训练完成", logger=logger)
    logger.info(f"最佳验证准确率: {best_val_acc:.4f} (epoch {best_epoch})")
    logger.info(f"最佳模型路径: {best_path}")


if __name__ == "__main__":
    main()
