import warnings
import torch
import torch.nn as nn
import torch.fft
from mmcv.runner import auto_fp16
import torch

from ..builder import DETECTORS, build_backbone, build_head, build_neck
from .base import BaseDetector


class SpectralAdversarialBlock(nn.Module):
    """
    频域对抗模块 (SAM):
    - 训练时：主动注入频域扰动，抑制小目标关键频率，迫使模型学习鲁棒特征。
    - 推理时：作为自适应滤波器，增强小目标特征。
    """

    def __init__(self, in_channels, reduction=8, noise_scale=0.1):
        super(SpectralAdversarialBlock, self).__init__()
        self.noise_scale = noise_scale

        # 干扰器 (Jammer): 预测每个通道的重要性权重
        self.jammer = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 兼容混合精度训练，FFT 需要 float32
        dtype = x.dtype
        x_complex = x.float()

        # 1. FFT 变换 (空域 -> 频域)
        # rfft2 只计算正频率部分，效率更高
        x_fft = torch.fft.rfft2(x_complex, norm='ortho')
        amp = torch.abs(x_fft)
        phase = torch.angle(x_fft)

        # 2. 计算频域重要性 (Jammer Prediction)
        importance = self.jammer(x)  # [B, C, 1, 1]

        if self.training:
            # --- 训练阶段 (对抗扰动注入) ---
            # 逻辑：越重要的通道，受到的干扰（随机噪声）越大
            noise = torch.randn_like(amp) * self.noise_scale * importance

            # 对抗性幅度抑制: 模拟小目标被背景淹没的情况
            amp_processed = amp * (1 - noise)

            # 关键点：保持相位不变 (Phase Preserving)，保护几何结构信息
            x_fft_processed = torch.polar(amp_processed, phase)
        else:
            # --- 推理阶段 (自适应增强) ---
            # 反向利用 Jammer：增强重要频率的幅度
            amp_processed = amp * (1 + importance * 0.1)
            x_fft_processed = torch.polar(amp_processed, phase)

        # 3. iFFT 变换 (频域 -> 空域)
        x_out = torch.fft.irfft2(x_fft_processed, s=x.shape[-2:], norm='ortho')

        return x_out.to(dtype), phase


class PhaseGuidedResonance(nn.Module):
    """
    相位引导共振模块 (PGR):
    利用相位信息的结构稳定性（光照/对比度不变性），修复并筛选特征。
    """

    def __init__(self, in_channels):
        super(PhaseGuidedResonance, self).__init__()

        # 相位结构提取器
        self.phase_gate = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.Sigmoid()  # 生成结构门控 (0~1)
        )

        # 空域修复卷积
        self.spatial_restore = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels),  # Depthwise
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, in_channels, 1)  # Pointwise
        )

    def forward(self, x_adv, phase):
        # x_adv: 经过频域处理后的特征 [B, C, H, W]
        # phase: 原始特征的相位谱 [B, C, H, W_half]
        dtype = x_adv.dtype

        # 1. 相位重构 (Phase Reconstruction)
        # 仅利用相位，将幅度设为 1.0，重建纯结构图
        # 这张图包含了物体最本质的轮廓，不受光照/对比度影响
        dummy_amp = torch.ones_like(phase)
        x_structure_complex = torch.fft.irfft2(
            torch.polar(dummy_amp, phase),
            s=x_adv.shape[-2:],
            norm='ortho'
        )
        x_structure = x_structure_complex.to(dtype)

        # 2. 生成结构门控
        # 逻辑：相位结构清晰的地方（前景边缘），Gate 值高
        gate = self.phase_gate(x_structure)

        # 3. 空域修复与共振
        # 对特征进行卷积修复
        x_restored = self.spatial_restore(x_adv)

        # 共振：只有 (修复后的特征) AND (相位结构支持) 的地方被保留
        x_resonant = x_restored * gate

        return x_resonant


class SARMBlock(nn.Module):
    """
    SARM 单层完整实现：SAM + PGR + Residual
    """

    def __init__(self, in_channels):
        super(SARMBlock, self).__init__()
        self.sam = SpectralAdversarialBlock(in_channels)
        self.pgr = PhaseGuidedResonance(in_channels)
        # 残差融合层
        self.fusion = nn.Conv2d(in_channels, in_channels, 1)

        # 零初始化：确保初始状态下模块等同于恒等映射 (Identity)，训练更稳定
        nn.init.constant_(self.fusion.weight, 0)
        nn.init.constant_(self.fusion.bias, 0)

    def forward(self, x):
        identity = x

        # 1. 频域对抗/增强
        x_adv, phase = self.sam(x)

        # 2. 相位引导修复
        x_out = self.pgr(x_adv, phase)

        # 3. 残差连接
        return identity + self.fusion(x_out)


class MultiLevelSARM(nn.Module):
    """
    多尺度 SARM 封装：处理 FPN 输出的 Tuple(P2, P3, P4, P5)
    """

    def __init__(self, in_channels=256, levels=5):
        super(MultiLevelSARM, self).__init__()
        # 为每一层特征金字塔创建一个独立的 SARM Block
        self.blocks = nn.ModuleList([
            SARMBlock(in_channels) for _ in range(levels)
        ])

    def forward(self, feats):
        # feats: tuple of tensor (P2, P3, P4, P5, ...)
        enhanced_feats = []
        for i, x in enumerate(feats):
            if i < len(self.blocks):
                # 应用对应层级的 SARM
                enhanced_feats.append(self.blocks[i](x))
            else:
                # 如果层级超出定义（极少情况），原样返回
                enhanced_feats.append(x)
        return tuple(enhanced_feats)


@DETECTORS.register_module()
class DGRTwoStageDetector(BaseDetector):
    """Base class for two-stage detectors.

    Two-stage detectors typically consisting of a region proposal network and a
    task-specific regression head.
    """

    def __init__(self,
                 backbone,
                 neck=None,
                 rpn_head=None,
                 roi_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None):
        super(DGRTwoStageDetector, self).__init__(init_cfg)
        if pretrained:
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            backbone.pretrained = pretrained
        self.backbone = build_backbone(backbone)

        if neck is not None:
            self.neck = build_neck(neck)

        if rpn_head is not None:
            rpn_train_cfg = train_cfg.rpn if train_cfg is not None else None
            rpn_head_ = rpn_head.copy()
            rpn_head_.update(train_cfg=rpn_train_cfg, test_cfg=test_cfg.rpn)
            self.rpn_head = build_head(rpn_head_)

        if roi_head is not None:
            # update train and test cfg here for now
            # TODO: refactor assigner & sampler
            rcnn_train_cfg = train_cfg.rcnn if train_cfg is not None else None
            roi_head.update(train_cfg=rcnn_train_cfg)
            roi_head.update(test_cfg=test_cfg.rcnn)
            roi_head.pretrained = pretrained
            self.roi_head = build_head(roi_head)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.sarm = MultiLevelSARM(in_channels=256, levels=5)

    @property
    def with_rpn(self):
        """bool: whether the detector has RPN"""
        return hasattr(self, 'rpn_head') and self.rpn_head is not None

    @property
    def with_roi_head(self):
        """bool: whether the detector has a RoI head"""
        return hasattr(self, 'roi_head') and self.roi_head is not None

    def extract_feat(self, img):
        """Directly extract features from the backbone+neck."""
        x = self.backbone(img)
        if self.with_neck:
            x = self.neck(x)
        x = self.sarm(x)
        return x

    def forward_dummy(self, img):
        """Used for computing network flops.

        See `mmdetection/tools/analysis_tools/get_flops.py`
        """
        outs = ()
        # backbone
        x = self.extract_feat(img)
        # rpn
        if self.with_rpn:
            rpn_outs = self.rpn_head(x)
            outs = outs + (rpn_outs, )
        proposals = torch.randn(1000, 4).to(img.device)
        # roi_head
        roi_outs = self.roi_head.forward_dummy(x, proposals)
        outs = outs + (roi_outs, )
        return outs

    def forward_train(self,
                      img,
                      img_metas,
                      gt_bboxes,
                      gt_labels,
                      gt_bboxes_ignore=None,
                      gt_masks=None,
                      proposals=None,
                      **kwargs):
        """
        Args:
            img (Tensor): of shape (N, C, H, W) encoding input images.
                Typically these should be mean centered and std scaled.

            img_metas (list[dict]): list of image info dict where each dict
                has: 'img_shape', 'scale_factor', 'flip', and may also contain
                'filename', 'ori_shape', 'pad_shape', and 'img_norm_cfg'.
                For details on the values of these keys see
                `mmdet/datasets/pipelines/formatting.py:Collect`.

            gt_bboxes (list[Tensor]): Ground truth bboxes for each image with
                shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.

            gt_labels (list[Tensor]): class indices corresponding to each box

            gt_bboxes_ignore (None | list[Tensor]): specify which bounding
                boxes can be ignored when computing the loss.

            gt_masks (None | Tensor) : true segmentation masks for each box
                used if the architecture supports a segmentation task.

            proposals : override rpn proposals with custom proposals. Use when
                `with_rpn` is False.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """
        x = self.extract_feat(img)

        losses = dict()

        # RPN forward and loss
        if self.with_rpn:
            proposal_cfg = self.train_cfg.get('rpn_proposal',
                                              self.test_cfg.rpn)
            rpn_losses, proposal_list = self.rpn_head.forward_train(
                x,
                img_metas,
                gt_bboxes,
                gt_labels=None,
                gt_bboxes_ignore=gt_bboxes_ignore,
                proposal_cfg=proposal_cfg)
            losses.update(rpn_losses)
        else:
            proposal_list = proposals

        roi_losses = self.roi_head.forward_train(x, img_metas, proposal_list,
                                                 gt_bboxes, gt_labels,
                                                 gt_bboxes_ignore, gt_masks,
                                                 **kwargs)
        losses.update(roi_losses)

        return losses

    async def async_simple_test(self,
                                img,
                                img_meta,
                                proposals=None,
                                rescale=False):
        """Async test without augmentation."""
        assert self.with_bbox, 'Bbox head must be implemented.'
        x = self.extract_feat(img)

        if proposals is None:
            proposal_list = await self.rpn_head.async_simple_test_rpn(
                x, img_meta)
        else:
            proposal_list = proposals

        return await self.roi_head.async_simple_test(
            x, proposal_list, img_meta, rescale=rescale)

    def simple_test(self, img, img_metas, proposals=None, rescale=False):
        """Test without augmentation."""

        assert self.with_bbox, 'Bbox head must be implemented.'
        x = self.extract_feat(img)
        if proposals is None:
            proposal_list = self.rpn_head.simple_test_rpn(x, img_metas)
        else:
            proposal_list = proposals

        return self.roi_head.simple_test(
            x, proposal_list, img_metas, rescale=rescale)

    def aug_test(self, imgs, img_metas, rescale=False):
        """Test with augmentations.

        If rescale is False, then returned bboxes and masks will fit the scale
        of imgs[0].
        """
        x = self.extract_feats(imgs)
        proposal_list = self.rpn_head.aug_test_rpn(x, img_metas)
        return self.roi_head.aug_test(
            x, proposal_list, img_metas, rescale=rescale)

    def onnx_export(self, img, img_metas):

        img_shape = torch._shape_as_tensor(img)[2:]
        img_metas[0]['img_shape_for_onnx'] = img_shape
        x = self.extract_feat(img)
        proposals = self.rpn_head.onnx_export(x, img_metas)
        return self.roi_head.onnx_export(x, proposals, img_metas)
