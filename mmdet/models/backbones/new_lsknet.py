import torch
import torch.nn as nn
from torch.nn.modules.utils import _pair as to_2tuple
from mmcv.cnn.utils.weight_init import (constant_init, normal_init,
                                        trunc_normal_init)
from mmcv.cnn import build_norm_layer
from mmcv.runner import BaseModule
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import math
from functools import partial
import warnings

try:
    from ..builder import BACKBONES
except ImportError:
    from mmcv.utils import Registry

    BACKBONES = Registry('backbones')


# =========================================================================
#  Part 1: 基础组件 (保持不变)
# =========================================================================

class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x):
        x = self.dwconv(x)
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class LSKblock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv_spatial = nn.Conv2d(dim, dim, 7, stride=1, padding=9, groups=dim, dilation=3)
        self.conv1 = nn.Conv2d(dim, dim // 2, 1)
        self.conv2 = nn.Conv2d(dim, dim // 2, 1)
        self.conv_squeeze = nn.Conv2d(2, 2, 7, padding=3)
        self.conv = nn.Conv2d(dim // 2, dim, 1)

    def forward(self, x):
        attn1 = self.conv0(x)
        attn2 = self.conv_spatial(attn1)

        attn1 = self.conv1(attn1)
        attn2 = self.conv2(attn2)

        attn = torch.cat([attn1, attn2], dim=1)
        avg_attn = torch.mean(attn, dim=1, keepdim=True)
        max_attn, _ = torch.max(attn, dim=1, keepdim=True)
        agg = torch.cat([avg_attn, max_attn], dim=1)
        sig = self.conv_squeeze(agg).sigmoid()
        attn = attn1 * sig[:, 0, :, :].unsqueeze(1) + attn2 * sig[:, 1, :, :].unsqueeze(1)
        attn = self.conv(attn)
        return x * attn


class Attention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.proj_1 = nn.Conv2d(d_model, d_model, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = LSKblock(d_model)
        self.proj_2 = nn.Conv2d(d_model, d_model, 1)

    def forward(self, x):
        shorcut = x.clone()
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.spatial_gating_unit(x)
        x = self.proj_2(x)
        x = x + shorcut
        return x


class Block(nn.Module):
    def __init__(self, dim, mlp_ratio=4., drop=0., drop_path=0., act_layer=nn.GELU, norm_cfg=None):
        super().__init__()
        if norm_cfg:
            self.norm1 = build_norm_layer(norm_cfg, dim)[1]
            self.norm2 = build_norm_layer(norm_cfg, dim)[1]
        else:
            self.norm1 = nn.BatchNorm2d(dim)
            self.norm2 = nn.BatchNorm2d(dim)
        self.attn = Attention(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        layer_scale_init_value = 1e-2
        self.layer_scale_1 = nn.Parameter(
            layer_scale_init_value * torch.ones((dim)), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(
            layer_scale_init_value * torch.ones((dim)), requires_grad=True)

    def forward(self, x):
        x = x + self.drop_path(self.layer_scale_1.unsqueeze(-1).unsqueeze(-1) * self.attn(self.norm1(x)))
        x = x + self.drop_path(self.layer_scale_2.unsqueeze(-1).unsqueeze(-1) * self.mlp(self.norm2(x)))
        return x


# =========================================================================
#  Part 2: BTRD 核心模块 (Boundary Transitional Region-enhanced Downsampling)
# =========================================================================

class BTRD_Branch(nn.Module):
    """
    [Paper Implementation] Boundary Transitional Region-enhanced Downsampling
    基于论文公式 11-14 实现
    """

    def __init__(self, in_chans, embed_dim, kernel_size=3, stride=2):
        super(BTRD_Branch, self).__init__()

        # 为了计算 F_max 和 F_avg，我们需要保持尺寸不变
        # 论文没有明确说 Pooling 的 kernel size，通常设为 3，padding=1 以保持尺寸
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.avg_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

        # Eq. 14: 最终的下采样卷积
        # 这一步将增强后的特征进行下采样
        # 注意: LSKNet 的 PatchEmbed 使用的 kernel_size 通常是 7 或 3
        # 这里我们与 ParallelOverlapPatchEmbed 里的 Path A 保持一致的配置
        padding = kernel_size // 2
        self.downsample_conv = nn.Conv2d(in_chans, embed_dim, kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        # --- Eq. 11: Calculate Difference Map ---
        # F_diff = MaxPool(x) - AvgPool(x)
        # 这捕捉了边界过渡区域
        f_max = self.max_pool(x)
        f_avg = self.avg_pool(x)
        f_diff = f_max - f_avg

        # --- Eq. 12 & 13: Feature Enhancement ---
        # F_en = F * (1 + tanh(F_diff))
        # 利用 tanh 将差异值映射到 (-1, 1)，作为增强权重
        # 这样边界区域会被放大，平滑区域相对保持
        enhancement_weight = 1 + torch.tanh(f_diff)
        f_en = x * enhancement_weight

        # --- Eq. 14: Downsampling ---
        # 对增强后的特征进行卷积下采样
        out = self.downsample_conv(f_en)

        return out


class ParallelOverlapPatchEmbed(nn.Module):
    """
    [平行旁路策略] Path A: 原始Conv + Path B: BTRD
    """

    def __init__(self, img_size=224, patch_size=7, stride=4, in_chans=3, embed_dim=768, norm_cfg=None):
        super().__init__()
        patch_size = to_2tuple(patch_size)

        # --- Path A: 原始 LSKNet 路径 (完全保留，权重Key不变) ---
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size[0] // 2, patch_size[1] // 2))

        if norm_cfg:
            self.norm = build_norm_layer(norm_cfg, embed_dim)[1]
        else:
            self.norm = nn.BatchNorm2d(embed_dim)

        # --- Path B: BTRD 平行旁路 (仅在 stride=2 时启用) ---
        # Stage 1 (stride=4) 不启用，Stage 2,3,4 (stride=2) 启用
        self.use_parallel = (stride == 2)
        if self.use_parallel:
            # 这里的 kernel_size 和 stride 必须与 self.proj 对应
            # patch_size 在 LSKNet 后面的 stage 是 3，stride 是 2
            self.btrd_branch = BTRD_Branch(
                in_chans=in_chans,
                embed_dim=embed_dim,
                kernel_size=patch_size[0],  # 使用相同的 kernel size
                stride=stride
            )

            # 初始化 alpha 为 0，保证初始状态与原始 LSKNet 完全一致
            self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # 1. Path A (Original) - 加载预训练权重
        x_orig = self.proj(x)

        # 2. Path B (Parallel BTRD) - 随机初始化，学习边界增强
        if self.use_parallel:
            x_btrd = self.btrd_branch(x)
            # 融合: 原有语义 + alpha * 边界增强特征
            x_out = x_orig + self.alpha * x_btrd
        else:
            x_out = x_orig

        _, _, H, W = x_out.shape
        x_out = self.norm(x_out)
        return x_out, H, W


# =========================================================================
#  Part 3: NewLSKNet 主类
# =========================================================================

@BACKBONES.register_module()
class NewLSKNet(BaseModule):
    """
    [NewLSKNet] Integrated with BTRD (Boundary Transitional Region-enhanced Downsampling)
    """

    def __init__(self, img_size=224, in_chans=3, embed_dims=[64, 128, 256, 512],
                 mlp_ratios=[8, 8, 4, 4], drop_rate=0., drop_path_rate=0., norm_layer=partial(nn.LayerNorm, eps=1e-6),
                 depths=[3, 4, 6, 3], num_stages=4,
                 pretrained=None,
                 init_cfg=None,
                 norm_cfg=None):
        super().__init__(init_cfg=init_cfg)

        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be set at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is not None:
            raise TypeError('pretrained must be a str or None')
        self.depths = depths
        self.num_stages = num_stages

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0

        for i in range(num_stages):
            # 使用 ParallelOverlapPatchEmbed (内含 BTRD)
            patch_embed = ParallelOverlapPatchEmbed(
                img_size=img_size if i == 0 else img_size // (2 ** (i + 1)),
                patch_size=7 if i == 0 else 3,
                stride=4 if i == 0 else 2,
                in_chans=in_chans if i == 0 else embed_dims[i - 1],
                embed_dim=embed_dims[i],
                norm_cfg=norm_cfg
            )

            block = nn.ModuleList([Block(
                dim=embed_dims[i], mlp_ratio=mlp_ratios[i], drop=drop_rate, drop_path=dpr[cur + j], norm_cfg=norm_cfg)
                for j in range(depths[i])])
            norm = norm_layer(embed_dims[i])
            cur += depths[i]

            setattr(self, f"patch_embed{i + 1}", patch_embed)
            setattr(self, f"block{i + 1}", block)
            setattr(self, f"norm{i + 1}", norm)

    def init_weights(self):
        print('init cfg', self.init_cfg)
        if self.init_cfg is None:
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    trunc_normal_init(m, std=.02, bias=0.)
                elif isinstance(m, nn.LayerNorm):
                    constant_init(m, val=1.0, bias=0.)
                elif isinstance(m, nn.Conv2d):
                    fan_out = m.kernel_size[0] * m.kernel_size[
                        1] * m.out_channels
                    fan_out //= m.groups
                    normal_init(
                        m, mean=0, std=math.sqrt(2.0 / fan_out), bias=0)
        else:
            # MMCV 自动处理 strict=False
            super(NewLSKNet, self).init_weights()

    def freeze_patch_emb(self):
        self.patch_embed1.requires_grad = False

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed1', 'pos_embed2', 'pos_embed3', 'pos_embed4', 'cls_token'}

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x):
        B = x.shape[0]
        outs = []
        for i in range(self.num_stages):
            patch_embed = getattr(self, f"patch_embed{i + 1}")
            block = getattr(self, f"block{i + 1}")
            norm = getattr(self, f"norm{i + 1}")

            x, H, W = patch_embed(x)

            for blk in block:
                x = blk(x)
            x = x.flatten(2).transpose(1, 2)
            x = norm(x)
            x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)
        return outs

    def forward(self, x):
        x = self.forward_features(x)
        return x