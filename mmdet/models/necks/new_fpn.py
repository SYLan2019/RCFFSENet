import torch.nn as nn
import torch
import torch.nn.functional as F
from mmcv.cnn import ConvModule, xavier_init, constant_init
from mmcv.runner import BaseModule, auto_fp16
from attention.FSSM import SA, DualChannelAttention, SEBlock, SpatialAttention
import matplotlib.pyplot as plt
import matplotlib
import cv2
import numpy as np
import os
from ..builder import NECKS


# ==========================================
# RCDF
# ==========================================
class RCDF(nn.Module):

    def __init__(self, in_channels, reduction=16):
        super(RCDF, self).__init__()

        # --- 1. 预处理与对齐 ---
        self.conv_align = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            # nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        # --- 2. 语义引导 ---
        self.sem_guide = SEBlock(in_channels, reduction=reduction)

        # --- 3. 区域解耦组件 ---
        self.spatial_att_high = SpatialAttention()
        self.spatial_att_low = SpatialAttention()

        # --- 4. 双流增强组件 ---

        # Stream A: 共振流 (主体)
        self.resonance_enhancer = nn.Sequential(
            # nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=2, dilation=2, groups=in_channels),
            # nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=1)
        )

        # Stream B: 互补流 (细节) -> 空间注意力二次过滤
        self.spatial_att = SpatialAttention()
        self.complement_enhancer = nn.Sequential(
            # Depthwise
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
            # Pointwise
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            # nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )
        # --- 5. 最终融合 ---
        self.final_fusion = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, f_low, f_high):
        """
        f_low: 浅层特征 (High Res), e.g., P3
        f_high: 深层特征 (Low Res), e.g., P4
        """
        # 0. 上采样 f_high 并对齐
        f_high_up = F.interpolate(f_high, size=f_low.shape[2:], mode='bilinear', align_corners=True)
        f_high_up = self.conv_align(f_high_up)

        sem_weights = self.sem_guide(f_high_up)
        f_low_reactivated = f_low * sem_weights + f_low
        f_sum = f_high_up + f_low_reactivated

        # 分别计算高低层的空间热图 (B, 1, H, W)
        sa_high = self.spatial_att_high(f_high_up)
        sa_low = self.spatial_att_low(f_low_reactivated)

        mask_res = sa_high * sa_low

        mask_comp = torch.abs(sa_high - sa_low)


        feat_res = f_sum * mask_res
        feat_res_enhanced = self.resonance_enhancer(feat_res)

        feat_comp = f_sum * mask_comp

        enhance_feat = self.complement_enhancer(feat_comp)
        s_mask = self.spatial_att(enhance_feat)
        feat_comp_enhanced = enhance_feat + enhance_feat * s_mask

        f_out = feat_res_enhanced + feat_comp_enhanced

        return self.final_fusion(f_out) + f_low_reactivated


@NECKS.register_module()
class NewFPN(BaseModule):
    r"""Feature Pyramid Network.

    This is an implementation of paper `Feature Pyramid Networks for Object
    Detection <https://arxiv.org/abs/1612.03144>`_.

    Args:
        in_channels (List[int]): Number of input channels per scale.
        out_channels (int): Number of output channels (used at each scale)
        num_outs (int): Number of output scales.
        start_level (int): Index of the start input backbone level used to
            build the feature pyramid. Default: 0.
        end_level (int): Index of the end input backbone level (exclusive) to
            build the feature pyramid. Default: -1, which means the last level.
        add_extra_convs (bool | str): If bool, it decides whether to add conv
            layers on top of the original feature maps. Default to False.
            If True, it is equivalent to `add_extra_convs='on_input'`.
            If str, it specifies the source feature map of the extra convs.
            Only the following options are allowed

            - 'on_input': Last feat map of neck inputs (i.e. backbone feature).
            - 'on_lateral':  Last feature map after lateral convs.
            - 'on_output': The last output feature map after fpn convs.
        relu_before_extra_convs (bool): Whether to apply relu before the extra
            conv. Default: False.
        no_norm_on_lateral (bool): Whether to apply norm on lateral.
            Default: False.
        conv_cfg (dict): Config dict for convolution layer. Default: None.
        norm_cfg (dict): Config dict for normalization layer. Default: None.
        act_cfg (str): Config dict for activation layer in ConvModule.
            Default: None.
        upsample_cfg (dict): Config dict for interpolate layer.
            Default: `dict(mode='nearest')`
        init_cfg (dict or list[dict], optional): Initialization config dict.

    Example:
        >>> import torch
        >>> in_channels = [2, 3, 5, 7]
        >>> scales = [340, 170, 84, 43]
        >>> inputs = [torch.rand(1, c, s, s)
        ...           for c, s in zip(in_channels, scales)]
        >>> self = FPN(in_channels, 11, len(in_channels)).eval()
        >>> outputs = self.forward(inputs)
        >>> for i in range(len(outputs)):
        ...     print(f'outputs[{i}].shape = {outputs[i].shape}')
        outputs[0].shape = torch.Size([1, 11, 340, 340])
        outputs[1].shape = torch.Size([1, 11, 170, 170])
        outputs[2].shape = torch.Size([1, 11, 84, 84])
        outputs[3].shape = torch.Size([1, 11, 43, 43])
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_outs,
                 start_level=0,
                 end_level=-1,
                 add_extra_convs=False,
                 relu_before_extra_convs=False,
                 no_norm_on_lateral=False,
                 conv_cfg=None,
                 norm_cfg=None,
                 act_cfg=None,
                 upsample_cfg=dict(mode='nearest'),
                 init_cfg=dict(
                     type='Xavier', layer='Conv2d', distribution='uniform')):
        super(NewFPN, self).__init__(init_cfg)
        assert isinstance(in_channels, list)
        self.efc = nn.ModuleList(RCDF(256) for _ in range(len(in_channels) - 1))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.relu_before_extra_convs = relu_before_extra_convs
        self.no_norm_on_lateral = no_norm_on_lateral
        self.fp16_enabled = False
        self.upsample_cfg = upsample_cfg.copy()

        if end_level == -1:
            self.backbone_end_level = self.num_ins
            assert num_outs >= self.num_ins - start_level
        else:
            # if end_level < inputs, no extra level is allowed
            self.backbone_end_level = end_level
            assert end_level <= len(in_channels)
            assert num_outs == end_level - start_level
        self.start_level = start_level
        self.end_level = end_level
        self.add_extra_convs = add_extra_convs
        assert isinstance(add_extra_convs, (str, bool))
        if isinstance(add_extra_convs, str):
            # Extra_convs_source choices: 'on_input', 'on_lateral', 'on_output'
            assert add_extra_convs in ('on_input', 'on_lateral', 'on_output')
        elif add_extra_convs:  # True
            self.add_extra_convs = 'on_input'

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        for i in range(self.start_level, self.backbone_end_level):
            l_conv = ConvModule(
                in_channels[i],
                out_channels,
                1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg if not self.no_norm_on_lateral else None,
                act_cfg=act_cfg,
                inplace=False)
            fpn_conv = ConvModule(
                out_channels,
                out_channels,
                3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                inplace=False)

            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)

        # add extra conv layers (e.g., RetinaNet)
        extra_levels = num_outs - self.backbone_end_level + self.start_level
        if self.add_extra_convs and extra_levels >= 1:
            for i in range(extra_levels):
                if i == 0 and self.add_extra_convs == 'on_input':
                    in_channels = self.in_channels[self.backbone_end_level - 1]
                else:
                    in_channels = out_channels
                extra_fpn_conv = ConvModule(
                    in_channels,
                    out_channels,
                    3,
                    stride=2,
                    padding=1,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                    inplace=False)
                self.fpn_convs.append(extra_fpn_conv)

    @auto_fp16()
    def forward(self, inputs):
        """Forward function."""
        assert len(inputs) == len(self.in_channels)
        # build laterals
        laterals = [
            lateral_conv(inputs[i + self.start_level])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]
        # build top-down path
        used_backbone_levels = len(laterals)
        for i in range(used_backbone_levels - 1, 0, -1):
            prev_shape = laterals[i - 1].shape[2:]
            # high_feat_up = F.interpolate(
            #     laterals[i], size=prev_shape, **self.upsample_cfg)
            low_feat = laterals[i - 1]
            high_feat = laterals[i]
            fusion_feat = self.efc[i-1](low_feat, high_feat)
            laterals[i - 1] = fusion_feat

        # build outputs
        # part 1: from original levels
        outs = [
            self.fpn_convs[i](laterals[i]) for i in range(used_backbone_levels)
        ]
        # part 2: add extra levels
        if self.num_outs > len(outs):
            # use max pool to get more levels on top of outputs
            # (e.g., Faster R-CNN, Mask R-CNN)
            if not self.add_extra_convs:
                for i in range(self.num_outs - used_backbone_levels):
                    outs.append(F.max_pool2d(outs[-1], 1, stride=2))
            # add conv layers on top of original feature maps (RetinaNet)
            else:
                if self.add_extra_convs == 'on_input':
                    extra_source = inputs[self.backbone_end_level - 1]
                elif self.add_extra_convs == 'on_lateral':
                    extra_source = laterals[-1]
                elif self.add_extra_convs == 'on_output':
                    extra_source = outs[-1]
                else:
                    raise NotImplementedError
                outs.append(self.fpn_convs[used_backbone_levels](extra_source))
                for i in range(used_backbone_levels + 1, self.num_outs):
                    if self.relu_before_extra_convs:
                        outs.append(self.fpn_convs[i](F.relu(outs[-1])))
                    else:
                        outs.append(self.fpn_convs[i](outs[-1]))
        return tuple(outs)
