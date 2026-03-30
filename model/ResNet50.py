import torch
import torch.nn as nn
import torch.nn.functional as F

class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        return F.relu(out)

class ResNetFL(nn.Module):
    """
    针对联邦学习优化的 ResNet50
    is_tiny: True 为 Tiny ImageNet (64x64), False 为 CIFAR-10 (32x32)
    """
    def __init__(self, block, num_blocks, num_classes=10, is_tiny=False):
        super(ResNetFL, self).__init__()
        self.in_planes = 64
        self.is_tiny = is_tiny

        # --- 初始层 (Stem) 适配 ---
        if is_tiny:
            # Tiny ImageNet: 64x64 -> 32x32
            # 增加 stride 减少后续计算量，适合 FL 中的边缘设备
            self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        else:
            # CIFAR-10: 32x32 -> 32x32
            self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            
        self.bn1 = nn.BatchNorm2d(64)
        
        # ResNet 核心层
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        
        # 全局平均池化与全连接
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.linear(out)
        return out

def ResNet50_CIFAR10():
    return ResNetFL(Bottleneck, [3, 4, 6, 3], num_classes=10, is_tiny=False)

def ResNet50_TinyImageNet():
    return ResNetFL(Bottleneck, [3, 4, 6, 3], num_classes=200, is_tiny=True)

class VGG_FL(nn.Module):
    """
    针对联邦学习优化的 VGG 系列模型
    适合 CIFAR-10 (32x32)
    """
    def __init__(self, vgg_name, num_classes=10):
        super(VGG_FL, self).__init__()
        self.cfg = {
            'VGG11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
            'VGG13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
            'VGG16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
            'VGG19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M'],
        }
        self.features = self._make_layers(self.cfg[vgg_name])
        
        # 针对 32x32 图像，经过 5 次 'M' (MaxPooling) 后特征图尺寸变为 1x1
        # 使用 AdaptiveAvgPool2d 确保即便输入尺寸略有变化也能正常输出
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 分类器：去除了冗余的 4096 节点全连接层，直接映射到类别
        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        out = self.features(x)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.classifier(out)
        return out

    def _make_layers(self, cfg):
        layers = []
        in_channels = 3
        for x in cfg:
            if x == 'M':
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                layers += [
                    nn.Conv2d(in_channels, x, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(x), # 联邦学习中 BatchNorm 对收敛至关重要
                    nn.ReLU(inplace=True)
                ]
                in_channels = x
        return nn.Sequential(*layers)

# --- 常用 Baseline 模型接口 ---

def VGG11_CIFAR10():
    return VGG_FL('VGG11', num_classes=10)

def VGG16_CIFAR10():
    """这是最常用的 VGG Baseline"""
    return VGG_FL('VGG16', num_classes=10)

def VGG19_CIFAR10():
    return VGG_FL('VGG19', num_classes=10)