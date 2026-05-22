import torch
import torch.nn as nn
import torch.nn.functional as F

from attention.FSSM import SpatialAttention, SEBlock


class MultiBandSpectralExtractor(nn.Module):

    def __init__(self, in_channels, reduced_dim=64):
        super(MultiBandSpectralExtractor, self).__init__()
        self.reduce_conv = nn.Conv2d(in_channels, reduced_dim, 1)
        self.freq_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        B, C, H, W = x.shape
        x_red = self.reduce_conv(x)

        x_fft = torch.fft.rfft2(x_red, norm='ortho')
        amp = torch.abs(x_fft)

        h_freq, w_freq = amp.shape[2], amp.shape[3]

        # 定义低频截止频率 (取低频的 1/2 区域)
        h_cut = h_freq // 2
        w_cut = w_freq // 2

        # 1. 提取低频能量 (Low Freq Context)
        amp_low = amp[:, :, :h_cut, :w_cut]
        ctx_low = self.freq_pool(amp_low).view(B, -1)

        # 2. 提取全频段能量 (Full Band Context)
        ctx_full = self.freq_pool(amp).view(B, -1)

        return torch.cat([ctx_low, ctx_full], dim=1)  # [B, 2*reduced_dim]


class EchoDynamicConv(nn.Module):


    def __init__(self, in_channels, kernel_size=3, group=4):
        super(EchoDynamicConv, self).__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.group = group
        self.padding = kernel_size // 2

        ctx_dim = 128

        self.num_gen_params = (in_channels // group) * kernel_size * kernel_size
        self.kernel_generator = nn.Sequential(
            nn.Linear(ctx_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.num_gen_params)
        )

        self.kernel_calibrator = nn.Sequential(
            nn.Linear(ctx_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, in_channels // group),  # 对应每个分组的通道
            nn.Sigmoid()  # 输出 0~1 的系数
        )

        self.proj = nn.Conv2d(in_channels, in_channels, 1)
        self.norm = nn.GroupNorm(8, in_channels)
        self.act = nn.GELU()

    def forward(self, x, freq_context):
        B, C, H, W = x.shape
        k = self.kernel_size

        # 1. 生成基础卷积核: [B, (C//g)*k*k]
        raw_weight = self.kernel_generator(freq_context)
        raw_weight = raw_weight.view(B, C // self.group, k * k)

        # 2. 生成校准系数: [B, C//g] -> [B, C//g, 1]
        calib_factor = self.kernel_calibrator(freq_context).unsqueeze(-1)

        # 3. 执行校准 (Calibration)
        calibrated_weight = raw_weight * calib_factor

        # 4. Unfold 动态卷积
        w = calibrated_weight.view(B, 1, C // self.group, k * k, 1, 1)

        # 展开特征图: [B, g, C//g, k*k, H, W]
        x_unfold = F.unfold(x, k, padding=self.padding)
        x_unfold = x_unfold.view(B, self.group, C // self.group, k * k, H, W)

        # 动态加权求和
        out = x_unfold * w
        out = out.sum(dim=3).view(B, C, H, W)

        out = self.act(self.norm(self.proj(out)))
        return out + x  # 残差连接


class LocalVarianceAttention(nn.Module):

    def __init__(self, in_channels):
        super(LocalVarianceAttention, self).__init__()
        # 用于计算局部均值
        self.avg_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

        self.att_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 4, in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        mean = self.avg_pool(x)

        mean_sq = self.avg_pool(x * x)

        variance = torch.relu(mean_sq - mean * mean)

        return self.att_conv(variance)


class HSEM(nn.Module):

    def __init__(self, in_channels):
        super(HSEM, self).__init__()

        self.freq_extractor = MultiBandSpectralExtractor(in_channels)

        self.echo_conv = EchoDynamicConv(in_channels)

        self.variance_att = LocalVarianceAttention(in_channels)

        self.fusion = nn.Conv2d(in_channels, in_channels, 1)
        self.norm = nn.GroupNorm(8, in_channels)
        self.act = nn.GELU()

    def forward(self, x):
        residual = x

        freq_ctx = self.freq_extractor(x)

        feat_dyn = self.echo_conv(x, freq_ctx)

        echo_map = self.variance_att(feat_dyn)

        feat_final = feat_dyn * (1 + echo_map)

        out = self.act(self.norm(self.fusion(feat_final)))

        return residual + out















