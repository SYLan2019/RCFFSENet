import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..builder import DETECTORS, build_backbone, build_head, build_neck
from .base import BaseDetector
# 假设你的 attention 模块在这里
from attention.FSSM import SEBlock, SpatialAttention
from attention.custom import HSEM
import matplotlib.pyplot as plt
import matplotlib
import cv2
import numpy as np
import os


class PixelUnshuffleDownsample(nn.Module):

    def __init__(self, in_channels, out_channels, downscale_factor=2):
        super(PixelUnshuffleDownsample, self).__init__()
        self.downscale_factor = downscale_factor
        # PixelUnshuffle 后通道变为 C * r^2
        expanded_channels = in_channels * (downscale_factor ** 2)

        # 融合层: 调整通道数
        self.fusion = nn.Sequential(
            nn.Conv2d(expanded_channels, out_channels, kernel_size=1, bias=False),
            # nn.BatchNorm2d(out_channels), # 可选
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        b, c, h, w = x.size()
        r = self.downscale_factor

        # 尺寸对齐保护 (防止 P2 尺寸是奇数)
        if h % r != 0 or w % r != 0:
            out = F.interpolate(x, scale_factor=((int)((h + 1) / 2), (int)((w + 1) / 2)), mode='bilinear',
                                align_corners=False)
            return out

        x = F.pixel_unshuffle(x, r)

        return self.fusion(x)



class FeatureSelfReconstructionDifference_v2(nn.Module):
    def __init__(self, in_channels=256, bottleneck_ratio=8):
        super(FeatureSelfReconstructionDifference_v2, self).__init__()
        reduced_channels = max(in_channels // bottleneck_ratio, 16)
        self.down_sample = nn.AvgPool2d(kernel_size=2, stride=2)

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, reduced_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            # 这里可以用大卷积核进一步平滑
            nn.Conv2d(reduced_channels, reduced_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(reduced_channels, in_channels, kernel_size=1),
            nn.ReLU(inplace=True)
        )

        self.up_sample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        self.diff_projector = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.channel_se = SEBlock(in_channels)  # 假设你有 SEBlock
        self.spatial_att = SpatialAttention()  # 新增空间注意力

        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        x_down = self.down_sample(x)
        feat_low_freq = self.decoder(self.encoder(x_down))
        feat_rec = self.up_sample(feat_low_freq)

        if feat_rec.size() != x.size():
            feat_rec = F.interpolate(feat_rec, size=x.shape[2:], mode='bilinear', align_corners=False)

        diff = x - feat_rec

        diff_proj = self.diff_projector(diff)

        diff_proj = self.channel_se(diff_proj) * diff_proj

        spatial_mask = self.spatial_att(diff_proj)
        diff_clean = diff_proj * spatial_mask

        return diff_clean



@DETECTORS.register_module()
class GFRETwoStageDetector(BaseDetector):
    def __init__(self,
                 backbone,
                 neck=None,
                 rpn_head=None,
                 roi_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None):
        super(GFRETwoStageDetector, self).__init__(init_cfg)
        if pretrained:
            warnings.warn('DeprecationWarning: pretrained is deprecated, please use "init_cfg" instead')
            backbone.pretrained = pretrained

        self.backbone = build_backbone(backbone)
        if neck is not None:
            self.neck = build_neck(neck)

        self.with_fsrd = True

        # FPN 输出通道通常为 256
        fpn_channels = 256

        self.fsrd_extractor = FeatureSelfReconstructionDifference_v2(in_channels=fpn_channels)
        # 将 P2 的差异图下采样并传递给 P3
        self.propagator_p2_to_p3 = PixelUnshuffleDownsample(
            in_channels=fpn_channels,
            out_channels=fpn_channels,
            downscale_factor=2
        )
        self.P2_enhance = HSEM(256)
        self.P3_enhance = HSEM(256)
        self.fusers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            ),
            nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True)
            )
        ])

        if rpn_head is not None:
            rpn_train_cfg = train_cfg.rpn if train_cfg is not None else None
            rpn_head_ = rpn_head.copy()
            rpn_head_.update(train_cfg=rpn_train_cfg, test_cfg=test_cfg.rpn)
            self.rpn_head = build_head(rpn_head_)

        if roi_head is not None:
            rcnn_train_cfg = train_cfg.rcnn if train_cfg is not None else None
            roi_head.update(train_cfg=rcnn_train_cfg)
            roi_head.update(test_cfg=test_cfg.rcnn)
            roi_head.pretrained = pretrained
            self.roi_head = build_head(roi_head)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

    @property
    def with_rpn(self):
        return hasattr(self, 'rpn_head') and self.rpn_head is not None

    @property
    def with_roi_head(self):
        return hasattr(self, 'roi_head') and self.roi_head is not None

    def extract_feat(self, img, gt_bboxes=None):
        # 1. Backbone
        x = self.backbone(img)

        # 2. Neck (FPN) -> (P2, P3, P4, P5, P6)
        if self.with_neck:
            x = self.neck(x)
        # 3. 增强逻辑 (P2 & P3)
        if self.with_fsrd:
            enhanced_feats = []

            # --- P2 增强 ---
            p2_feat = x[0]
            diff_signal_p2 = self.fsrd_extractor(p2_feat)
            p2_fused = self.fusers[0](p2_feat + diff_signal_p2)
            p2_final = self.P2_enhance(p2_fused)  # 简化版，直接使用融合特征
            enhanced_feats.append(p2_final)

            p3_feat = x[1]

            diff_signal_p3 = self.propagator_p2_to_p3(diff_signal_p2)

            p3_fused = self.fusers[1](p3_feat + diff_signal_p3)
            p3_final = self.P3_enhance(p3_fused)
            enhanced_feats.append(p3_final)

            enhanced_feats.append(x[2])
            enhanced_feats.append(x[3])
            enhanced_feats.append(x[4])
            x = tuple(enhanced_feats)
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

    def forward_train(self, img, img_metas, gt_bboxes, gt_labels, gt_bboxes_ignore=None, gt_masks=None, proposals=None,
                      **kwargs):
        x = self.extract_feat(img, gt_bboxes)
        losses = dict()
        if self.with_rpn:
            proposal_cfg = self.train_cfg.get('rpn_proposal', self.test_cfg.rpn)
            rpn_losses, proposal_list = self.rpn_head.forward_train(
                x, img_metas, gt_bboxes, gt_labels=None,
                gt_bboxes_ignore=gt_bboxes_ignore, proposal_cfg=proposal_cfg)
            losses.update(rpn_losses)
        else:
            proposal_list = proposals
        roi_losses = self.roi_head.forward_train(x, img_metas, proposal_list, gt_bboxes, gt_labels, gt_bboxes_ignore,
                                                 gt_masks, **kwargs)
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