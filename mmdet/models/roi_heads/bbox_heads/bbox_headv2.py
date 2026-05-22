import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule, auto_fp16, force_fp32
from torch.nn.modules.utils import _pair

from mmdet.core import build_bbox_coder, multi_apply, multiclass_nms
from mmdet.models.builder import HEADS, build_loss
from mmdet.models.losses import accuracy
from mmdet.models.utils import build_linear_layer


class SFGWDLoss(nn.Module):
    """
    Scale-Adaptive Focal Gaussian Wasserstein Distance Loss (SF-GWD)
    Designed for Tiny Object Detection.

    Args:
        constant (float): NWD normalization constant. Default: 12.8
        alpha (float): Focal power parameter to focus on hard samples. Default: 2.0
        reduction (str): Loss reduction method.
        loss_weight (float): Weight of the loss.
    """

    def __init__(self,
                 constant=12.8,
                 alpha=2.0,
                 reduction='mean',
                 loss_weight=1.0):
        super(SFGWDLoss, self).__init__()
        self.constant = constant
        self.alpha = alpha
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self, pred_bboxes, target_bboxes, weight=None, avg_factor=None):
        """
        Args:
            pred_bboxes (Tensor): Decoded predicted bboxes (N, 4) in [x, y, w, h] or [x1, y1, x2, y2]
            target_bboxes (Tensor): Decoded ground truth bboxes (N, 4)
            weight (Tensor, optional): Sample weights.
        """
        # 确保输入是 (cx, cy, w, h) 格式，如果是 (x1, y1, x2, y2) 需要转换
        # 这里假设输入已经是解码后的 coordinates，我们需要统一格式
        # 通常 mmdet 的 decode 输出是 (x1, y1, x2, y2)

        # 转换 x1y1x2y2 -> cxcywh
        pred_cx = (pred_bboxes[:, 0] + pred_bboxes[:, 2]) * 0.5
        pred_cy = (pred_bboxes[:, 1] + pred_bboxes[:, 3]) * 0.5
        pred_w = pred_bboxes[:, 2] - pred_bboxes[:, 0]
        pred_h = pred_bboxes[:, 3] - pred_bboxes[:, 1]

        target_cx = (target_bboxes[:, 0] + target_bboxes[:, 2]) * 0.5
        target_cy = (target_bboxes[:, 1] + target_bboxes[:, 3]) * 0.5
        target_w = target_bboxes[:, 2] - target_bboxes[:, 0]
        target_h = target_bboxes[:, 3] - target_bboxes[:, 1]

        # 1. 计算 Wasserstein Distance (D^2)
        # D^2 = ||mu1 - mu2||^2 + ||sigma1^0.5 - sigma2^0.5||^2
        # Sigma^0.5 对于 bbox 来说就是 w/2 和 h/2

        center_distance_sq = (pred_cx - target_cx).pow(2) + (pred_cy - target_cy).pow(2)
        wh_distance_sq = ((pred_w - target_w) * 0.5).pow(2) + ((pred_h - target_h) * 0.5).pow(2)

        wasserstein_dist_sq = center_distance_sq + wh_distance_sq
        wasserstein_dist = torch.sqrt(torch.clamp(wasserstein_dist_sq, min=1e-6))

        # 2. 计算 Normalized Wasserstein Distance (NWD)
        # 使用常数 C 进行非线性映射
        nwd = torch.exp(-wasserstein_dist / self.constant)

        # 3. 计算 Focal SF-GWD Loss
        # Loss = 1 - NWD^alpha
        # alpha > 1 时，对于 NWD 接近 1 (易样本) 的 loss 衰减更快
        # alpha < 1 时，梯度更平缓
        loss = 1 - nwd.pow(self.alpha)

        # 4. Apply Weights (Masking background samples)
        if weight is not None:
            # weight shape 通常是 (N, 4)，我们只需要 (N,)
            if weight.dim() > 1:
                weight = weight.mean(dim=1)
            loss = loss * weight

        # 5. Reduction
        if avg_factor is None:
            avg_factor = max(loss.numel(), 1)

        if self.reduction == 'mean':
            return self.loss_weight * loss.sum() / avg_factor
        elif self.reduction == 'sum':
            return self.loss_weight * loss.sum()
        else:
            return self.loss_weight * loss


@HEADS.register_module()
class BBoxHead(BaseModule):
    """Modified BBoxHead with SF-GWD Loss Support."""

    def __init__(self,
                 with_avg_pool=False,
                 with_cls=True,
                 with_reg=True,
                 roi_feat_size=7,
                 in_channels=256,
                 num_classes=80,
                 bbox_coder=dict(
                     type='DeltaXYWHBBoxCoder',
                     clip_border=True,
                     target_means=[0., 0., 0., 0.],
                     target_stds=[0.1, 0.1, 0.2, 0.2]),
                 reg_class_agnostic=False,
                 reg_decoded_bbox=False,
                 reg_predictor_cfg=dict(type='Linear'),
                 cls_predictor_cfg=dict(type='Linear'),
                 loss_cls=dict(
                     type='CrossEntropyLoss',
                     use_sigmoid=False,
                     loss_weight=1.0),
                 loss_bbox=dict(
                     type='L1Loss',
                     loss_weight=1.0),
                 # 新增参数：是否启用 GWD 逻辑
                 use_gwd_loss=False,
                 init_cfg=None):
        super(BBoxHead, self).__init__(init_cfg)
        self.with_avg_pool = with_avg_pool
        self.with_cls = with_cls
        self.with_reg = with_reg
        self.roi_feat_size = _pair(roi_feat_size)
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.reg_class_agnostic = reg_class_agnostic
        self.reg_decoded_bbox = reg_decoded_bbox
        self.use_gwd_loss = use_gwd_loss  # 开关

        self.bbox_coder = build_bbox_coder(bbox_coder)

        # 构建分类损失
        self.loss_cls = build_loss(loss_cls)

        # 构建回归损失
        # 如果配置里指定了 SFGWDLoss，这里会根据 type 构建
        # 或者我们可以在 forward 里硬编码调用
        if loss_bbox['type'] == 'SFGWDLoss':
            self.loss_bbox = SFGWDLoss(**{k: v for k, v in loss_bbox.items() if k != 'type'})
            self.use_gwd_loss = True  # 强制开启 GWD 模式
        else:
            self.loss_bbox = build_loss(loss_bbox)

        # 构建全连接层 (与原代码保持一致)
        if self.with_cls or self.with_reg:
            self.fc_cls = build_linear_layer(
                cls_predictor_cfg,
                in_features=self.in_channels,
                out_features=self.num_classes + 1) if self.with_cls else None
            out_dim_reg = (4 if self.reg_class_agnostic else 4 *
                                                             self.num_classes)
            self.fc_reg = build_linear_layer(
                reg_predictor_cfg,
                in_features=self.in_channels,
                out_features=out_dim_reg) if self.with_reg else None

    # ... (forward 函数保持不变，省略) ...
    def forward(self, x):
        if self.with_avg_pool:
            if x.numel() > 0:
                x = self.avg_pool(x)
                x = x.view(x.size(0), -1)
            else:
                x = x.view(0, -1)
        cls_score = self.fc_cls(x) if self.with_cls else None
        bbox_pred = self.fc_reg(x) if self.with_reg else None
        return cls_score, bbox_pred

    def _get_target_single(self, pos_bboxes, neg_bboxes, pos_gt_bboxes,
                           pos_gt_labels, cfg):
        # ... (此函数通常不需要修改，保持原样) ...
        # 这里为了节省篇幅省略，假设与原 mmdet 实现一致
        pass

    def get_targets(self, sampling_results, gt_bboxes, gt_labels,
                    rcnn_train_cfg, concat=True):
        # ... (此函数通常不需要修改，保持原样) ...
        # 注意：get_targets 返回的是 encoded targets (deltas)
        pass

    @force_fp32(apply_to=('cls_score', 'bbox_pred'))
    def loss(self,
             cls_score,
             bbox_pred,
             rois,
             labels,
             label_weights,
             bbox_targets,
             bbox_weights,
             reduction_override=None):
        """
        Modified loss function.
        **关键修改**：增加了 `rois` 参数。因为 GWD Loss 需要解码后的绝对坐标，
        而不仅是偏移量 (deltas)。

        Args:
            cls_score (Tensor): (N, num_classes+1)
            bbox_pred (Tensor): (N, 4) or (N, 4*num_classes) - Predicted Deltas
            rois (Tensor): (N, 5) [batch_ind, x1, y1, x2, y2] - Proposals/Anchors
            bbox_targets (Tensor): (N, 4) - Ground Truth Deltas
            ...
        """
        losses = dict()
        if cls_score is not None:
            avg_factor = max(torch.sum(label_weights > 0).float().item(), 1.)
            if cls_score.numel() > 0:
                loss_cls_ = self.loss_cls(
                    cls_score,
                    labels,
                    label_weights,
                    avg_factor=avg_factor,
                    reduction_override=reduction_override)
                if isinstance(loss_cls_, dict):
                    losses.update(loss_cls_)
                else:
                    losses['loss_cls'] = loss_cls_

        if bbox_pred is not None:
            bg_class_ind = self.num_classes
            # 0. 过滤掉背景样本 (pos_inds)
            pos_inds = (labels >= 0) & (labels < bg_class_ind)

            if pos_inds.any():
                # 1. 获取正样本的预测 delta 和 目标 delta
                if self.reg_class_agnostic:
                    pos_bbox_pred = bbox_pred.view(bbox_pred.size(0), 4)[pos_inds.type(torch.bool)]
                else:
                    pos_bbox_pred = bbox_pred.view(bbox_pred.size(0), -1,
                                                   4)[pos_inds.type(torch.bool),
                    labels[pos_inds]]

                pos_bbox_targets = bbox_targets[pos_inds.type(torch.bool)]
                pos_bbox_weights = bbox_weights[pos_inds.type(torch.bool)]  # 获取权重

                # -----------------------------------------------------------
                # 核心修改：如果使用 SF-GWD Loss，需要 Decode 回原图坐标
                # -----------------------------------------------------------
                if self.use_gwd_loss:
                    # 获取对应的 ROIs (Proposals)
                    pos_rois = rois[pos_inds.type(torch.bool)]

                    # 2. 解码 (Decode)
                    # rois 格式为 [batch_ind, x1, y1, x2, y2], decode 需要 [x1, y1, x2, y2]
                    # delta2bbox: (rois, deltas) -> bboxes
                    decoded_pred_bboxes = self.bbox_coder.decode(
                        pos_rois[:, 1:], pos_bbox_pred)

                    decoded_target_bboxes = self.bbox_coder.decode(
                        pos_rois[:, 1:], pos_bbox_targets)

                    # 3. 计算 SF-GWD Loss
                    losses['loss_bbox'] = self.loss_bbox(
                        decoded_pred_bboxes,
                        decoded_target_bboxes,
                        weight=pos_bbox_weights,  # 传入权重
                        avg_factor=bbox_targets.size(0)
                    )
                else:
                    # 传统的 L1/SmoothL1 计算 (基于 Deltas)
                    losses['loss_bbox'] = self.loss_bbox(
                        pos_bbox_pred,
                        pos_bbox_targets,
                        pos_bbox_weights,
                        avg_factor=bbox_targets.size(0),
                        reduction_override=reduction_override)
            else:
                losses['loss_bbox'] = bbox_pred.sum() * 0

        return losses