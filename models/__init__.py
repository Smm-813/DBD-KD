"""
统一的模型构建接口
支持ImageNet预训练模型和自定义轻量级模型
"""

from .wrn import wrn_16_1, wrn_16_2, wrn_40_1, wrn_40_2
from .vgg import vgg8, vgg8_bn
from .resnet import (
    resnet8, resnet14, resnet20, resnet32, resnet44, 
    resnet56, resnet110, resnet8x4, resnet32x4
)
from .ShuffleNetv1 import ShuffleV1
from .ShuffleNetv2 import ShuffleV2
from .imagenet_models import build_imagenet_model, IMAGENET_MODELS


def build_model(net_name, num_classes, pretrained=True, input_size=224):
    """
    统一的模型构建函数
    
    参数:
        net_name: 网络名称
        num_classes: 分类数量
        pretrained: 是否使用预训练权重（仅对ImageNet模型有效）
        input_size: 输入图像尺寸（所有模型都支持任意尺寸）
    
    返回:
        model: 构建的模型
    
    支持的模型:
        1. ImageNet预训练模型:
           - ResNet系列: resnet18, resnet34, resnet50, resnet101, resnet152
           - VGG系列: vgg11, vgg13, vgg16, vgg19 (包含_bn版本)
           - MobileNet系列: mobilenetv2, mobilenet_v3_small, mobilenet_v3_large
           - EfficientNet系列: efficientnet_b0, efficientnet_b1, efficientnet_b2
           - DenseNet系列: densenet121, densenet169
           - AlexNet: alexnet
        
        2. 轻量级模型（无预训练权重，支持任意输入尺寸）:
           - ResNet系列: resnet8, resnet14, resnet20, resnet32, resnet44, 
                        resnet56, resnet110, resnet8x4, resnet32x4
           - WideResNet: wrn_16_1, wrn_16_2, wrn_40_1, wrn_40_2
           - VGG: vgg8, vgg8_bn
           - ShuffleNet: ShuffleV1, ShuffleV2
    """
    net_name_lower = net_name.lower()
    
    # 首先检查是否是ImageNet预训练模型
    if net_name_lower in IMAGENET_MODELS:
        return build_imagenet_model(net_name, num_classes, pretrained)
    
    # 检查轻量级模型
    lightweight_models = {
        # ResNet系列
        'resnet8': resnet8,
        'resnet14': resnet14,
        'resnet20': resnet20,
        'resnet32': resnet32,
        'resnet44': resnet44,
        'resnet56': resnet56,
        'resnet110': resnet110,
        'resnet8x4': resnet8x4,
        'resnet32x4': resnet32x4,
        # WideResNet系列
        'wrn_16_1': wrn_16_1,
        'wrn_16_2': wrn_16_2,
        'wrn_40_1': wrn_40_1,
        'wrn_40_2': wrn_40_2,
        # VGG系列
        'vgg8': vgg8,
        'vgg8_bn': vgg8_bn,
        # ShuffleNet系列
        'shufflev1': ShuffleV1,
        'shufflev2': ShuffleV2,
    }
    
    # 检查模型名称（不区分大小写）
    net_name_key = net_name.lower()
    if net_name_key in lightweight_models:
        if pretrained:
            print(f"警告: 轻量级模型 {net_name} 不支持预训练权重，将使用随机初始化")
        
        model = lightweight_models[net_name_key](num_classes=num_classes)
        return model
    
    # 如果都不匹配，抛出错误
    available_models = list(IMAGENET_MODELS) + list(lightweight_models.keys())
    raise ValueError(f"不支持的网络架构: {net_name}。\n支持的模型: {available_models}")
