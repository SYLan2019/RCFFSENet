import torch
import torch.nn as nn



# 通道注意力机制（SE模块）
class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))  # 平均池化分支
        max_out = self.fc(self.max_pool(x))  # 最大池化分支
        out = self.sigmoid(avg_out + max_out)  # 将两者相加后进行加权
        return out


# 空间注意力机制（CBAM）
class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()
        self.conv1x1 = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1x1(x))

class EdgeExtraction(nn.Module):
    """
    提取融合特征中的纹理和边缘信息。
    """
    def __init__(self):
        super(EdgeExtraction, self).__init__()
        # 使用随机初始化的卷积核以提取边缘信息，权重将参与学习
        self.sobel_x = nn.Conv2d(256, 256, kernel_size=3, padding=1, groups=256, bias=False)
        self.sobel_y = nn.Conv2d(256, 256, kernel_size=3, padding=1, groups=256, bias=False)

    def forward(self, x):
        edge_x = self.sobel_x(x)
        edge_y = self.sobel_y(x)
        edges = torch.sqrt(edge_x ** 2 + edge_y ** 2)
        return edges

class FeatureEnhancement(nn.Module):
    """
    增强融合后的特征，保留更多的底层细节信息。
    """
    def __init__(self, channels):
        super(FeatureEnhancement, self).__init__()
        self.residual_block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        return x + self.residual_block(x)  # 残差连接用于增强细节



class FSSM(nn.Module):
    def __init__(self, in_channels, reduction=16, kernel_size=7, num_layers=3):
        super(FSSM, self).__init__()
        self.edge_extraction = EdgeExtraction()
        self.feature_enhancement = FeatureEnhancement(256)
        self.channel_attention = SEBlock(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
        self.conv1 = nn.Conv2d(512, 256, 1, 1, 0)

    def forward(self, x):
        edge_features = self.edge_extraction(x)
        edge_features = torch.sigmoid(edge_features) * x
        # 增强融合后的特征
        enhanced_features = self.feature_enhancement(edge_features)
        enhanced_features = enhanced_features + x
        channel_att = self.channel_attention(enhanced_features)
        spatial_att = self.spatial_attention(enhanced_features)
        # x_mlp = self.mlp(x)
        # weights = F.softmax(self.fusion_weights, dim=0)
        # fused = weights[0] * channel_att + weights[1] * spatial_att
        # out = self.reconstruction_layer3(fused)
        out = self.conv1(torch.cat((channel_att, spatial_att), dim=1))
        return out

class DualChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super(DualChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))  # 平均池化分支
        max_out = self.fc(self.max_pool(x))  # 最大池化分支
        out = self.sigmoid(avg_out + max_out)  # 将两者相加后进行加权
        return x * out

class SA(nn.Module):
    def __init__(self):
        super(SA, self).__init__()
        # self.spatial_attention = nn.Sequential(
        #     nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
        #     nn.Sigmoid()
        # )
        self.conv3_3 = nn.Conv2d(3, 1, 3, 1, 1)
        self.conv3 = nn.Conv2d(2, 1, 3, 1, 1)
        self.conv5 = nn.Conv2d(2, 1, 5, 1, 2)
        self.conv7 = nn.Conv2d(2, 1, 7, 1, 3)
        self.Sigmod = nn.Sigmoid()
        self.relu = nn.ReLU()


    def forward(self, x):
        _, _, h, w = x.size()
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        spatial_attention = torch.cat([max_pool, avg_pool], dim=1)
        spatial_attention3 = self.conv3(spatial_attention)
        spatial_attention5 = self.conv5(spatial_attention)
        spatial_attention7 = self.conv7(spatial_attention)
        spatial_attention = self.conv3_3(torch.cat((spatial_attention3, spatial_attention5, spatial_attention7), dim=1))
        x = x * self.Sigmod(spatial_attention)
        return x




