import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from mmcv.cnn import build_conv_layer, build_norm_layer, build_plugin_layer
from mmcv.runner import BaseModule
from torch.nn.modules.batchnorm import _BatchNorm

from ..builder import BACKBONES
from ..utils import ResLayer


# ============================================================================
# 创新模块: SCRD (Space-to-Channel Redistribution Downsampling)
# ============================================================================

class SCRD_Downsample(BaseModule):
    """
    [创新点实现] SCRD: 空间-通道无损重组下采样
    原理:
    1. 传统下采样(Stride=2)会丢弃75%的空间像素，这对小目标是致命的。
    2. 本模块引入 Space-to-Depth (PixelUnshuffle) 机制，将 2x2 邻域内的像素
       全部搬运到通道维度，实现物理信息零丢失。
    3. 通过 1x1 卷积在通道维度上进行特征融合与筛选，替代空间维度的粗暴采样。
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 stride=2,
                 padding=1,
                 dilation=1,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 init_cfg=None):
        super(SCRD_Downsample, self).__init__(init_cfg)
        self.stride = stride

        # --- 分支 A: 经典下采样路径 (保持语义连续性) ---
        # 保留 ResNet 原本的 3x3, stride=2 卷积，用于提取宏观语义特征
        # 这部分可以加载预训练权重
        self.main_conv = build_conv_layer(
            conv_cfg,
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=False)
        self.main_bn_name, main_bn = build_norm_layer(norm_cfg, out_channels, postfix='_main')
        self.add_module(self.main_bn_name, main_bn)

        # --- 分支 B: 无损细节重组路径 (Detail Redistribution Path) ---
        # 1. Space-to-Depth 后通道数变为 in_channels * (stride^2)
        #    对于 stride=2, 通道数 x4
        self.expanded_channels = in_channels * (stride ** 2)

        # 2. 特征融合与压缩
        #    输入: (B, 4*Cin, H/2, W/2)
        #    操作: 学习 2x2 邻域内像素的重要性，并压缩到目标维度
        self.detail_fusion = nn.Sequential(
            # 先用 1x1 卷积感知跨通道(即局部空间)的关联
            build_conv_layer(
                conv_cfg,
                self.expanded_channels,
                out_channels,  # 压缩回目标通道
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False),
            build_norm_layer(norm_cfg, out_channels)[1],
            nn.ReLU(inplace=True)
        )

        # 3. 门控机制 (可选): 动态决定细节路径的权重
        # 简单起见，我们使用直接相加，或者使用一个可学习的缩放因子
        self.fusion_weight = nn.Parameter(torch.ones(1) * 0.5)

    @property
    def main_norm(self):
        return getattr(self, self.main_bn_name)

    def forward(self, x):
        # --- Path A: Standard Downsampling ---
        out_main = self.main_conv(x)
        out_main = self.main_norm(out_main)

        # --- Path B: Lossless Redistribution ---
        # 1. Pixel Unshuffle (Space to Depth)
        # x: (B, C, H, W) -> (B, C*4, H/2, W/2)
        # 该操作没有参数，不丢失任何信息
        out_detail = F.pixel_unshuffle(x, self.stride)

        # 2. Channel Fusion
        # 网络在这里学习：对于每一个位置，原始2x2区域内的哪个像素是小目标，哪个是背景
        out_detail = self.detail_fusion(out_detail)

        # --- Fusion ---
        # 结合宏观语义(Main)和微观细节(Detail)
        return out_main + out_detail * self.fusion_weight


# ============================================================================
# 原有 ResNet 组件
# ============================================================================

class BasicBlock(BaseModule):
    expansion = 1

    def __init__(self,
                 inplanes,
                 planes,
                 stride=1,
                 dilation=1,
                 downsample=None,
                 style='pytorch',
                 with_cp=False,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 dcn=None,
                 plugins=None,
                 init_cfg=None):
        super(BasicBlock, self).__init__(init_cfg)
        assert dcn is None, 'Not implemented yet.'
        assert plugins is None, 'Not implemented yet.'

        self.norm1_name, norm1 = build_norm_layer(norm_cfg, planes, postfix=1)
        self.norm2_name, norm2 = build_norm_layer(norm_cfg, planes, postfix=2)

        self.conv1 = build_conv_layer(
            conv_cfg,
            inplanes,
            planes,
            3,
            stride=stride,
            padding=dilation,
            dilation=dilation,
            bias=False)
        self.add_module(self.norm1_name, norm1)
        self.conv2 = build_conv_layer(
            conv_cfg, planes, planes, 3, padding=1, bias=False)
        self.add_module(self.norm2_name, norm2)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation
        self.with_cp = with_cp

    @property
    def norm1(self):
        """nn.Module: normalization layer after the first convolution layer"""
        return getattr(self, self.norm1_name)

    @property
    def norm2(self):
        """nn.Module: normalization layer after the second convolution layer"""
        return getattr(self, self.norm2_name)

    def forward(self, x):
        """Forward function."""

        def _inner_forward(x):
            identity = x

            out = self.conv1(x)
            out = self.norm1(out)
            out = self.relu(out)

            out = self.conv2(out)
            out = self.norm2(out)

            if self.downsample is not None:
                identity = self.downsample(x)

            out += identity

            return out

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(_inner_forward, x)
        else:
            out = _inner_forward(x)

        out = self.relu(out)

        return out


class Bottleneck(BaseModule):
    expansion = 4

    def __init__(self,
                 inplanes,
                 planes,
                 stride=1,
                 dilation=1,
                 downsample=None,
                 style='pytorch',
                 with_cp=False,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 dcn=None,
                 plugins=None,
                 init_cfg=None,
                 # 新增参数控制 SCRD
                 use_scrd=True):
        super(Bottleneck, self).__init__(init_cfg)
        assert style in ['pytorch', 'caffe']
        assert dcn is None or isinstance(dcn, dict)
        assert plugins is None or isinstance(plugins, list)
        if plugins is not None:
            allowed_position = ['after_conv1', 'after_conv2', 'after_conv3']
            assert all(p['position'] in allowed_position for p in plugins)

        self.inplanes = inplanes
        self.planes = planes
        self.stride = stride
        self.dilation = dilation
        self.style = style
        self.with_cp = with_cp
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.dcn = dcn
        self.with_dcn = dcn is not None
        self.plugins = plugins
        self.with_plugins = plugins is not None
        self.use_scrd = use_scrd

        if self.style == 'pytorch':
            self.conv1_stride = 1
            self.conv2_stride = stride
        else:
            self.conv1_stride = stride
            self.conv2_stride = 1

        self.norm1_name, norm1 = build_norm_layer(norm_cfg, planes, postfix=1)
        self.norm2_name, norm2 = build_norm_layer(norm_cfg, planes, postfix=2)
        self.norm3_name, norm3 = build_norm_layer(
            norm_cfg, planes * self.expansion, postfix=3)

        self.conv1 = build_conv_layer(
            conv_cfg,
            inplanes,
            planes,
            kernel_size=1,
            stride=self.conv1_stride,
            bias=False)
        self.add_module(self.norm1_name, norm1)
        self.fallback_on_stride = False

        # --------------------------------------------------------------------
        # [修改] 集成 SCRD 模块
        # 只有在发生下采样 (stride>1) 且没有使用 DCN 的情况下替换
        # --------------------------------------------------------------------
        if self.use_scrd and self.conv2_stride > 1 and not self.with_dcn:
            self.conv2 = SCRD_Downsample(
                planes,
                planes,
                kernel_size=3,
                stride=self.conv2_stride,
                padding=dilation,
                dilation=dilation,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg
            )
        else:
            self.conv2 = build_conv_layer(
                conv_cfg,
                planes,
                planes,
                kernel_size=3,
                stride=self.conv2_stride,
                padding=dilation,
                dilation=dilation,
                bias=False)
        # --------------------------------------------------------------------

        self.add_module(self.norm2_name, norm2)
        self.conv3 = build_conv_layer(
            conv_cfg,
            planes,
            planes * self.expansion,
            kernel_size=1,
            bias=False)
        self.add_module(self.norm3_name, norm3)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

        if self.with_plugins:
            self.after_conv1_plugin_names = self.make_block_plugins(
                planes, plugins, 'after_conv1')
            self.after_conv2_plugin_names = self.make_block_plugins(
                planes, plugins, 'after_conv2')
            self.after_conv3_plugin_names = self.make_block_plugins(
                planes * self.expansion, plugins, 'after_conv3')

    def make_block_plugins(self, in_channels, plugins, position):
        assert plugins is not None
        plugin_names = []
        for plugin in plugins:
            plugin = plugin.copy()
            p_position = plugin.pop('position')
            if position == p_position:
                plugin.update(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg)
                plugin_layer = build_plugin_layer(plugin)[1]
                plugin_name = f'{plugin["type"]}_{position}'
                self.add_module(plugin_name, plugin_layer)
                plugin_names.append(plugin_name)
        return plugin_names

    def forward_plugin(self, x, plugin_names):
        out = x
        for name in plugin_names:
            plugin_layer = getattr(self, name)
            out = plugin_layer(out)
        return out

    @property
    def norm1(self):
        """nn.Module: normalization layer after the first convolution layer"""
        return getattr(self, self.norm1_name)

    @property
    def norm2(self):
        """nn.Module: normalization layer after the second convolution layer"""
        return getattr(self, self.norm2_name)

    @property
    def norm3(self):
        """nn.Module: normalization layer after the third convolution layer"""
        return getattr(self, self.norm3_name)

    def forward(self, x):
        """Forward function."""

        def _inner_forward(x):
            identity = x

            out = self.conv1(x)
            out = self.norm1(out)
            out = self.relu(out)

            if self.with_plugins:
                out = self.forward_plugin(out, self.after_conv1_plugin_names)

            # -------------------------------------------------------
            # [修改] SCRD 前向调用逻辑
            # -------------------------------------------------------
            if isinstance(self.conv2, SCRD_Downsample):
                out = self.conv2(out)
            else:
                out = self.conv2(out)
                out = self.norm2(out)
            # -------------------------------------------------------

            out = self.relu(out)

            if self.with_plugins:
                out = self.forward_plugin(out, self.after_conv2_plugin_names)

            out = self.conv3(out)
            out = self.norm3(out)

            if self.with_plugins:
                out = self.forward_plugin(out, self.after_conv3_plugin_names)

            if self.downsample is not None:
                identity = self.downsample(x)

            out += identity

            return out

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(_inner_forward, x)
        else:
            out = _inner_forward(x)

        out = self.relu(out)

        return out


# ============================================================================
# NewResNet 主类
# ============================================================================

@BACKBONES.register_module()
class NewResNet(BaseModule):
    """
    NewResNet: 继承自标准 ResNet，集成了 SCRD (Space-to-Channel Redistribution Downsampling) 模块。
    """
    arch_settings = {
        18: (BasicBlock, (2, 2, 2, 2)),
        34: (BasicBlock, (3, 4, 6, 3)),
        50: (Bottleneck, (3, 4, 6, 3)),
        101: (Bottleneck, (3, 4, 23, 3)),
        152: (Bottleneck, (3, 8, 36, 3))
    }

    def __init__(self,
                 depth,
                 in_channels=3,
                 stem_channels=None,
                 base_channels=64,
                 num_stages=4,
                 strides=(1, 2, 2, 2),
                 dilations=(1, 1, 1, 1),
                 out_indices=(0, 1, 2, 3),
                 style='pytorch',
                 deep_stem=False,
                 avg_down=False,
                 frozen_stages=-1,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', requires_grad=True),
                 norm_eval=True,
                 dcn=None,
                 stage_with_dcn=(False, False, False, False),
                 plugins=None,
                 with_cp=False,
                 zero_init_residual=True,
                 pretrained=None,
                 init_cfg=None,
                 # [新增] SCRD 开关
                 use_scrd=True):
        super(NewResNet, self).__init__(init_cfg)
        self.zero_init_residual = zero_init_residual
        if depth not in self.arch_settings:
            raise KeyError(f'invalid depth {depth} for resnet')

        self.depth = depth
        if stem_channels is None:
            stem_channels = base_channels
        self.stem_channels = stem_channels
        self.base_channels = base_channels
        self.num_stages = num_stages
        assert num_stages >= 1 and num_stages <= 4
        self.strides = strides
        self.dilations = dilations
        assert len(strides) == len(dilations) == num_stages
        self.out_indices = out_indices
        assert max(out_indices) < num_stages
        self.style = style
        self.deep_stem = deep_stem
        self.avg_down = avg_down
        self.frozen_stages = frozen_stages
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.with_cp = with_cp
        self.norm_eval = norm_eval
        self.dcn = dcn
        self.stage_with_dcn = stage_with_dcn
        if dcn is not None:
            assert len(stage_with_dcn) == num_stages
        self.plugins = plugins
        self.block, stage_blocks = self.arch_settings[depth]
        self.stage_blocks = stage_blocks[:num_stages]
        self.inplanes = stem_channels
        self.use_scrd = use_scrd  # 记录

        self._make_stem_layer(in_channels, stem_channels)

        self.res_layers = []
        for i, num_blocks in enumerate(self.stage_blocks):
            stride = strides[i]
            dilation = dilations[i]
            dcn = self.dcn if self.stage_with_dcn[i] else None
            if plugins is not None:
                stage_plugins = self.make_stage_plugins(plugins, i)
            else:
                stage_plugins = None
            planes = base_channels * 2 ** i
            res_layer = self.make_res_layer(
                block=self.block,
                inplanes=self.inplanes,
                planes=planes,
                num_blocks=num_blocks,
                stride=stride,
                dilation=dilation,
                style=self.style,
                avg_down=self.avg_down,
                with_cp=with_cp,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                dcn=dcn,
                plugins=stage_plugins,
                # 传递 use_scrd
                use_scrd=self.use_scrd)

            self.inplanes = planes * self.block.expansion
            layer_name = f'layer{i + 1}'
            self.add_module(layer_name, res_layer)
            self.res_layers.append(layer_name)

        self._freeze_stages()

        self.feat_dim = self.block.expansion * base_channels * 2 ** (
                self.num_stages - 1)

    def make_stage_plugins(self, plugins, stage_idx):
        stage_plugins = []
        for plugin in plugins:
            plugin = plugin.copy()
            stages = plugin.pop('stages', None)
            assert stages is None or len(stages) == self.num_stages
            if stages is None or stages[stage_idx]:
                stage_plugins.append(plugin)
        return stage_plugins

    def make_res_layer(self, **kwargs):
        """Pack all blocks for the same stage."""
        block = kwargs['block']
        inplanes = kwargs['inplanes']
        planes = kwargs['planes']
        num_blocks = kwargs['num_blocks']
        stride = kwargs['stride']
        dilation = kwargs['dilation']
        style = kwargs['style']
        avg_down = kwargs['avg_down']
        with_cp = kwargs['with_cp']
        conv_cfg = kwargs['conv_cfg']
        norm_cfg = kwargs['norm_cfg']
        dcn = kwargs['dcn']
        plugins = kwargs['plugins']
        # 获取 use_scrd
        use_scrd = kwargs.get('use_scrd', False)

        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = []
            conv_stride = stride
            if avg_down:
                conv_stride = 1
                downsample.append(
                    nn.AvgPool2d(
                        kernel_size=stride,
                        stride=stride,
                        ceil_mode=True,
                        count_include_pad=False))
            downsample.extend([
                build_conv_layer(
                    conv_cfg,
                    inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=conv_stride,
                    bias=False),
                build_norm_layer(norm_cfg, planes * block.expansion)[1]
            ])
            downsample = nn.Sequential(*downsample)

        layers = []
        layers.append(
            block(
                inplanes=inplanes,
                planes=planes,
                stride=stride,
                dilation=dilation,
                downsample=downsample,
                style=style,
                with_cp=with_cp,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                dcn=dcn,
                plugins=plugins,
                use_scrd=use_scrd))  # 传递给 Block

        inplanes = planes * block.expansion
        for i in range(1, num_blocks):
            layers.append(
                block(
                    inplanes=inplanes,
                    planes=planes,
                    stride=1,
                    dilation=dilation,
                    style=style,
                    with_cp=with_cp,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    dcn=dcn,
                    plugins=plugins,
                    # 后续 block stride=1, 不会触发 SCRD 逻辑
                    use_scrd=use_scrd))
        return nn.Sequential(*layers)

    # ------------------------------------------------------------------
    # 添加 norm1 属性 (之前 ResNet 类中的标准实现)
    # ------------------------------------------------------------------
    @property
    def norm1(self):
        """nn.Module: the normalization layer named "norm1" """
        return getattr(self, self.norm1_name)

    def _make_stem_layer(self, in_channels, stem_channels):
        if self.deep_stem:
            self.stem = nn.Sequential(
                build_conv_layer(
                    self.conv_cfg,
                    in_channels,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels)[1],
                nn.ReLU(inplace=True))
        else:
            self.conv1 = build_conv_layer(
                self.conv_cfg,
                in_channels,
                stem_channels,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False)
            self.norm1_name, norm1 = build_norm_layer(
                self.norm_cfg, stem_channels, postfix=1)
            self.add_module(self.norm1_name, norm1)
            self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            if self.deep_stem:
                self.stem.eval()
                for param in self.stem.parameters():
                    param.requires_grad = False
            else:
                self.norm1.eval()
                for m in [self.conv1, self.norm1]:
                    for param in m.parameters():
                        param.requires_grad = False

        for i in range(1, self.frozen_stages + 1):
            m = getattr(self, f'layer{i}')
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

    def init_weights(self):
        """Initialize the weights"""
        super(NewResNet, self).init_weights()

        # 针对 SCRD 模块的自定义初始化
        for m in self.modules():
            if isinstance(m, SCRD_Downsample):
                # 初始化新加入的 detail_fusion 层
                for sub_m in m.detail_fusion.modules():
                    if isinstance(sub_m, nn.Conv2d):
                        nn.init.kaiming_normal_(sub_m.weight, mode='fan_out', nonlinearity='relu')

                # 确保主干卷积有初始化
                nn.init.kaiming_normal_(m.main_conv.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        """Forward function."""
        if self.deep_stem:
            x = self.stem(x)
        else:
            x = self.conv1(x)
            x = self.norm1(x)
            x = self.relu(x)
        x = self.maxpool(x)
        outs = []
        for i, layer_name in enumerate(self.res_layers):
            res_layer = getattr(self, layer_name)
            x = res_layer(x)
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs)

    def train(self, mode=True):
        """Convert the model into training mode while keep normalization layer
        freezed."""
        super(NewResNet, self).train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, _BatchNorm):
                    m.eval()


@BACKBONES.register_module()
class NewResNetV1d(NewResNet):  # [关键修改] 注册新名字 NewResNetV1d
    r"""ResNetV1d variant described in `Bag of Tricks
    <https://arxiv.org/pdf/1812.01187.pdf>`_.

    Compared with default ResNet(ResNetV1b), ResNetV1d replaces the 7x7 conv in
    the input stem with three 3x3 convs. And in the downsampling block, a 2x2
    avg_pool with stride 2 is added before conv, whose stride is changed to 1.
    """

    def __init__(self, **kwargs):
        super(NewResNetV1d, self).__init__(
            deep_stem=True, avg_down=True, **kwargs)