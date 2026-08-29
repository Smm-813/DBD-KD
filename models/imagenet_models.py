"""
ImageNet预训练模型支持
支持标准的torchvision模型，适用于一般的图像分类任务
"""

import torch.nn as nn
from torchvision import models


def build_imagenet_model(net_name, num_classes, pretrained=True):
    """
    构建ImageNet预训练模型
    
    参数:
        net_name: 网络名称
        num_classes: 分类数量
        pretrained: 是否使用预训练权重
    
    返回:
        model: 构建的模型
    """
    net_name = net_name.lower()
    weights = None
    
    # 如果使用预训练权重，尝试获取最新的权重
    if pretrained:
        try:
            if net_name == 'resnet18':
                weights = models.ResNet18_Weights.IMAGENET1K_V1
            elif net_name == 'resnet34':
                weights = models.ResNet34_Weights.IMAGENET1K_V1
            elif net_name == 'resnet50':
                weights = models.ResNet50_Weights.IMAGENET1K_V2
            elif net_name == 'resnet101':
                weights = models.ResNet101_Weights.IMAGENET1K_V2
            elif net_name == 'resnet152':
                weights = models.ResNet152_Weights.IMAGENET1K_V2
            elif net_name == 'vgg11':
                weights = models.VGG11_Weights.IMAGENET1K_V1
            elif net_name == 'vgg11_bn':
                weights = models.VGG11_BN_Weights.IMAGENET1K_V1
            elif net_name == 'vgg13':
                weights = models.VGG13_Weights.IMAGENET1K_V1
            elif net_name == 'vgg13_bn':
                weights = models.VGG13_BN_Weights.IMAGENET1K_V1
            elif net_name == 'vgg16':
                weights = models.VGG16_Weights.IMAGENET1K_V1
            elif net_name == 'vgg16_bn':
                weights = models.VGG16_BN_Weights.IMAGENET1K_V1
            elif net_name == 'vgg19':
                weights = models.VGG19_Weights.IMAGENET1K_V1
            elif net_name == 'vgg19_bn':
                weights = models.VGG19_BN_Weights.IMAGENET1K_V1
            elif net_name == 'mobilenetv2':
                weights = models.MobileNet_V2_Weights.IMAGENET1K_V2
            elif net_name == 'mobilenet_v3_small':
                weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            elif net_name == 'mobilenet_v3_large':
                weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
            elif net_name == 'alexnet':
                weights = models.AlexNet_Weights.IMAGENET1K_V1
            elif net_name == 'efficientnet_b0':
                weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
            elif net_name == 'efficientnet_b1':
                weights = models.EfficientNet_B1_Weights.IMAGENET1K_V2
            elif net_name == 'efficientnet_b2':
                weights = models.EfficientNet_B2_Weights.IMAGENET1K_V1
            elif net_name == 'densenet121':
                weights = models.DenseNet121_Weights.IMAGENET1K_V1
            elif net_name == 'densenet169':
                weights = models.DenseNet169_Weights.IMAGENET1K_V1
        except Exception as e:
            print(f"警告: 无法加载 {net_name} 的预训练权重: {e}")
            print("将使用随机初始化权重")
    
    # 构建模型
    model = None
    
    # ResNet系列
    if net_name == 'resnet18':
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif net_name == 'resnet34':
        model = models.resnet34(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif net_name == 'resnet50':
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif net_name == 'resnet101':
        model = models.resnet101(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif net_name == 'resnet152':
        model = models.resnet152(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    
    # VGG系列
    elif net_name == 'vgg11':
        model = models.vgg11(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif net_name == 'vgg11_bn':
        model = models.vgg11_bn(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif net_name == 'vgg13':
        model = models.vgg13(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif net_name == 'vgg13_bn':
        model = models.vgg13_bn(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif net_name == 'vgg16':
        model = models.vgg16(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif net_name == 'vgg16_bn':
        model = models.vgg16_bn(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif net_name == 'vgg19':
        model = models.vgg19(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif net_name == 'vgg19_bn':
        model = models.vgg19_bn(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    
    # MobileNet系列
    elif net_name == 'mobilenetv2':
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif net_name == 'mobilenet_v3_small':
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif net_name == 'mobilenet_v3_large':
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    
    # AlexNet
    elif net_name == 'alexnet':
        model = models.alexnet(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    
    # EfficientNet系列
    elif net_name == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif net_name == 'efficientnet_b1':
        model = models.efficientnet_b1(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif net_name == 'efficientnet_b2':
        model = models.efficientnet_b2(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    
    # DenseNet系列
    elif net_name == 'densenet121':
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
    elif net_name == 'densenet169':
        model = models.densenet169(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
    
    else:
        raise ValueError(f"不支持的ImageNet网络架构: {net_name}")
    
    return model


# 支持的ImageNet模型列表
IMAGENET_MODELS = [
    # ResNet系列
    'resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152',
    # VGG系列
    'vgg11', 'vgg11_bn', 'vgg13', 'vgg13_bn', 'vgg16', 'vgg16_bn', 'vgg19', 'vgg19_bn',
    # MobileNet系列
    'mobilenetv2', 'mobilenet_v3_small', 'mobilenet_v3_large',
    # AlexNet
    'alexnet',
    # EfficientNet系列
    'efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2',
    # DenseNet系列
    'densenet121', 'densenet169',
]
