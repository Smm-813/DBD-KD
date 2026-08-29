"""
VGG8 和 VGG8_BN 轻量级模型
支持任意输入尺寸的通用实现
"""
import torch.nn as nn
import math


__all__ = ['vgg8', 'vgg8_bn']


class VGG(nn.Module):
    """
    VGG网络结构
    使用自适应池化，支持任意输入尺寸
    """
    def __init__(self, cfg, batch_norm=False, num_classes=1000):
        super(VGG, self).__init__()
        self.features = self._make_layers(cfg, batch_norm)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)
        self._initialize_weights()

    def _make_layers(self, cfg, batch_norm):
        layers = []
        in_channels = 3
        for v in cfg:
            if v == 'M':
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
                if batch_norm:
                    layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                else:
                    layers += [conv2d, nn.ReLU(inplace=True)]
                in_channels = v
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()


# VGG8配置: [64, M, 128, M, 256, M, 512, M, 512]
# 5个卷积层 + 3个池化层 = VGG8
cfg_vgg8 = [64, 'M', 128, 'M', 256, 'M', 512, 'M', 512]


def vgg8(num_classes=1000, **kwargs):
    """
    VGG 8-layer model
    
    参数:
        num_classes: 分类数量
    
    返回:
        VGG模型
    """
    model = VGG(cfg_vgg8, batch_norm=False, num_classes=num_classes)
    return model


def vgg8_bn(num_classes=1000, **kwargs):
    """
    VGG 8-layer model with batch normalization
    
    参数:
        num_classes: 分类数量
    
    返回:
        VGG模型（带BN）
    """
    model = VGG(cfg_vgg8, batch_norm=True, num_classes=num_classes)
    return model


if __name__ == '__main__':
    import torch
    
    # 测试不同输入尺寸
    for size in [32, 64, 224]:
        print(f"\n测试输入尺寸: {size}x{size}")
        x = torch.randn(2, 3, size, size)
        
        # 测试VGG8
        net = vgg8(num_classes=100)
        out = net(x)
        print(f"VGG8 输出形状: {out.shape}")
        print(f"参数量: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M")
        
        # 测试VGG8-BN
        net_bn = vgg8_bn(num_classes=100)
        out_bn = net_bn(x)
        print(f"VGG8-BN 输出形状: {out_bn.shape}")
        print(f"参数量: {sum(p.numel() for p in net_bn.parameters()) / 1e6:.2f}M")
