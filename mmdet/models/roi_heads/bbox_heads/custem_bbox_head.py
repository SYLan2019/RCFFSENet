import torch
import torch.nn.functional as F
import torch.nn as nn

from mmcv.cnn import ConvModule
from mmcv.runner import force_fp32
from mmdet.models.losses import accuracy
from mmdet.models.builder import HEADS, build_loss
from mmdet.models.utils import build_linear_layer
from mmdet.core.bbox.coder.delta_xywh_bbox_coder import DeltaXYWHBBoxCoder
from .bbox_head import BBoxHead
from mmdet.core import build_bbox_coder, bbox_overlaps
from mmdet.core.bbox.iou_calculators import build_iou_calculator
from .convfc_bbox_head import ConvFCBBoxHead, Shared2FCBBoxHead
from mmdet.core import build_bbox_coder, multi_apply, multiclass_nms

@HEADS.register_module()
class CustomShared2FCBBoxHead(Shared2FCBBoxHead):

    def __init__(self,
                 *args,
                 loss_aux=dict(
                     type='SimDAuxLoss',
                     mu=0.1,
                     nu=0.1,
                     loss_weight=1.0),  # 辅助损失权重
                 **kwargs):
        super(CustomShared2FCBBoxHead, self).__init__(*args, **kwargs)

        # 初始化辅助损失函数
        self.loss_aux = build_loss(loss_aux)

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

        # 1. 先计算原有的 Loss (Cls + SmoothL1)
        losses = super(CustomShared2FCBBoxHead, self).loss(
            cls_score,
            bbox_pred,
            rois,
            labels,
            label_weights,
            bbox_targets,
            bbox_weights,
            reduction_override)

        # 如果没有 bbox_pred 或者没有正样本，直接返回
        if bbox_pred is None:
            return losses

        bg_class_ind = self.num_classes
        # 0 ~ num_classes-1 是正样本
        pos_inds = (labels >= 0) & (labels < bg_class_ind)

        # 2. 计算辅助损失 (Auxiliary Loss)
        # 只有在有正样本时才计算
        if pos_inds.any():
            # A. 获取正样本的预测偏移量 (Deltas)
            if self.reg_class_agnostic:
                pos_bbox_pred = bbox_pred.view(
                    bbox_pred.size(0), 4)[pos_inds.type(torch.bool)]
            else:
                pos_bbox_pred = bbox_pred.view(
                    bbox_pred.size(0), -1, 4)[
                    pos_inds.type(torch.bool),
                    labels[pos_inds.type(torch.bool)]
                ]

            # B. 获取正样本的回归目标 (Targets Deltas)
            pos_bbox_targets = bbox_targets[pos_inds.type(torch.bool)]

            # =======================================================
            # 关键步骤：解码 (Decode)
            # SmoothL1 算的是 Deltas，但 SimD 需要绝对坐标 (x1, y1, x2, y2)
            # =======================================================

            # 对应的 Anchor/RoI
            pos_rois = rois[pos_inds.type(torch.bool)]

            # 解码预测框 (Deltas -> Absolute)
            if self.reg_decoded_bbox:
                # 如果已经是解码过的（极少见），直接用
                pred_bboxes_decoded = pos_bbox_pred
                target_bboxes_decoded = pos_bbox_targets
            else:
                # 正常情况：利用 bbox_coder 进行解码
                # 注意：rois 的第一列是 batch_ind，解码时取 [:, 1:]
                pred_bboxes_decoded = self.bbox_coder.decode(
                    pos_rois[:, 1:], pos_bbox_pred)

                # 同时也必须解码 Target，得到 Ground Truth 的绝对坐标
                # 这样才能计算 pred 和 GT 之间的 SimD
                target_bboxes_decoded = self.bbox_coder.decode(
                    pos_rois[:, 1:], pos_bbox_targets)

            # C. 计算辅助损失
            # 这里的 weight 可以复用 bbox_weights，也可以设为 None
            # 通常我们希望忽略那些被忽略的样本，所以复用权重
            pos_weights = bbox_weights[pos_inds.type(torch.bool)]
            if pos_weights.dim() > 1:
                pos_weights = pos_weights.mean(dim=-1)  # (N,)

            aux_loss_value = self.loss_aux(
                pred_bboxes_decoded,
                target_bboxes_decoded,
                weight=pos_weights,
                avg_factor=target_bboxes_decoded.size(0)
            )

            # 添加到总 Loss 中
            losses['loss_aux'] = aux_loss_value

        return losses


@HEADS.register_module()
class IoUAwareBBoxHead(Shared2FCBBoxHead):
    """
    IoU-Aware BBox Head for Tiny Object Detection.

    原理:
    1. 保留原本的 Reg分支 (SmoothL1) 和 Cls分支 (CE)。
    2. 新增 IoU分支: 预测当前框和 GT 的真实 IoU (0~1)。
    3. 推理时: Score = Cls_Score * Pred_IoU。

    Trick: 使用 self.latest_iou_score 缓存，骗过 CascadeRoIHead 的接口检查。
    """

    def __init__(self,
                 iou_branch_cfg=dict(type='Linear'),  # 不要在这里写 out_features
                 loss_iou=dict(
                     type='CrossEntropyLoss',
                     use_sigmoid=True,
                     loss_weight=1.0),
                 *args,
                 **kwargs):
        super(IoUAwareBBoxHead, self).__init__(*args, **kwargs)

        # 1. 初始化 IoU 预测分支
        # 接在 reg 分支的特征上 (x_reg)，因为 IoU 是几何属性
        if self.with_reg:
            self.fc_iou = build_linear_layer(
                iou_branch_cfg,
                in_features=self.fc_out_channels,
                out_features=1)  # 预测一个标量 0~1

        self.loss_iou_func = build_loss(loss_iou)

        # 缓存变量
        self.latest_iou_score = None

    def forward(self, x):
        # === 复用父类特征提取逻辑 ===
        if self.num_shared_convs > 0:
            for conv in self.shared_convs:
                x = conv(x)
        if self.num_shared_fcs > 0:
            if self.with_avg_pool:
                x = self.avg_pool(x)
            x = x.flatten(1)
            for fc in self.shared_fcs:
                x = self.relu(fc(x))

        x_cls = x
        x_reg = x

        for conv in self.cls_convs:
            x_cls = conv(x_cls)
        if x_cls.dim() > 2:
            if self.with_avg_pool:
                x_cls = self.avg_pool(x_cls)
            x_cls = x_cls.flatten(1)
        for fc in self.cls_fcs:
            x_cls = self.relu(fc(x_cls))

        for conv in self.reg_convs:
            x_reg = conv(x_reg)
        if x_reg.dim() > 2:
            if self.with_avg_pool:
                x_reg = self.avg_pool(x_reg)
            x_reg = x_reg.flatten(1)
        for fc in self.reg_fcs:
            x_reg = self.relu(fc(x_reg))

        cls_score = self.fc_cls(x_cls) if self.with_cls else None
        bbox_pred = self.fc_reg(x_reg) if self.with_reg else None

        # 2. 预测 IoU Score (Logits)
        iou_score = self.fc_iou(x_reg) if self.with_reg else None

        # === 关键：缓存到 self ===
        self.latest_iou_score = iou_score

        # 3. 只返回 2 个值
        return cls_score, bbox_pred

    @torch.no_grad()
    def _calculate_iou_target(self, pred_bboxes, gt_bboxes):
        """
        计算预测框与GT的真实IoU作为Target
        """
        # mmdet 自带的 bbox_overlaps 计算 IoU
        # pred_bboxes: [N, 4], gt_bboxes: [N, 4]
        # is_aligned=True 表示一一对应计算 (Row-wise)
        ious = bbox_overlaps(pred_bboxes, gt_bboxes, is_aligned=True)

        # Target 形状 [N, 1]
        return ious.unsqueeze(-1)

    def loss(self,
             cls_score,
             bbox_pred,
             # iou_score, <--- 删掉
             rois,
             labels,
             label_weights,
             bbox_targets,
             bbox_weights,
             reduction_override=None):

        # 读取缓存
        iou_score = self.latest_iou_score

        # 1. 父类 Loss (Cls + SmoothL1) - 保证基础性能不崩
        losses = super(IoUAwareBBoxHead, self).loss(
            cls_score, bbox_pred, rois, labels, label_weights,
            bbox_targets, bbox_weights, reduction_override)

        # 2. 计算 IoU Branch Loss
        if iou_score is not None:
            bg_class_ind = self.num_classes
            # 只对正样本训练 IoU 分支 (背景没有 IoU 概念)
            pos_inds = (labels >= 0) & (labels < bg_class_ind)

            if pos_inds.any():
                pos_iou_pred = iou_score[pos_inds]

                # A. 解码 BBox 以计算真实 IoU
                # 需要获取对应的 Delta 预测值和 RoI
                if self.reg_class_agnostic:
                    pos_bbox_pred = bbox_pred.view(bbox_pred.size(0), 4)[pos_inds]
                else:
                    pos_bbox_pred = bbox_pred.view(bbox_pred.size(0), -1, 4)[pos_inds, labels[pos_inds]]

                pos_bbox_targets = bbox_targets[pos_inds]
                pos_rois = rois[pos_inds]

                # B. 解码为绝对坐标 (x1, y1, x2, y2)
                if self.reg_decoded_bbox:
                    pred_bboxes_decoded = pos_bbox_pred
                    gt_bboxes_decoded = pos_bbox_targets
                else:
                    pred_bboxes_decoded = self.bbox_coder.decode(pos_rois[:, 1:], pos_bbox_pred)
                    gt_bboxes_decoded = self.bbox_coder.decode(pos_rois[:, 1:], pos_bbox_targets)

                # C. 计算 IoU Target
                # 这里的 Target 是真实 IoU (0~1)
                iou_targets = self._calculate_iou_target(pred_bboxes_decoded, gt_bboxes_decoded)

                # 限制在 [0, 1] 之间 (防止计算误差溢出)
                iou_targets = iou_targets.clamp(min=0.0, max=1.0)

                # D. 计算 Loss (BCE)
                # pos_iou_pred 是 Logits, loss_iou_func(use_sigmoid=True) 会自动做 Sigmoid
                loss_iou = self.loss_iou_func(pos_iou_pred, iou_targets)
                losses['loss_iou'] = loss_iou
            else:
                losses['loss_iou'] = iou_score.sum() * 0

        return losses

    def get_bboxes(self,
                   rois,
                   cls_score,
                   bbox_pred,
                   # iou_score, <--- 删掉
                   img_shape,
                   scale_factor,
                   rescale=False,
                   cfg=None):

        iou_score = self.latest_iou_score

        if self.custom_cls_channels:
            scores = self.loss_cls.get_activation(cls_score)
        else:
            scores = F.softmax(cls_score, dim=-1) if cls_score is not None else None

        # === 核心修改：IoU 加权 (Soft NMS 思想) ===
        if iou_score is not None:
            # 1. 拿到预测的 IoU (0~1)
            iou_quality = iou_score.sigmoid()

            # 2. 融合公式：Score = Cls_Score * Pred_IoU
            # 这样，分类分高但位置偏了(IoU低)的框，总分会降低
            # 位置准的框，总分会相对提升
            scores = scores * iou_quality

        # ... 后续解码逻辑 (完全复用) ...
        if bbox_pred is not None:
            bboxes = self.bbox_coder.decode(
                rois[..., 1:], bbox_pred, max_shape=img_shape)
        else:
            bboxes = rois[:, 1:].clone()
            if img_shape is not None:
                max_shape = bboxes.new_tensor(img_shape)[..., :2]
                min_xy = bboxes.new_tensor(0)
                max_xy = torch.cat(
                    [max_shape] * 2, dim=-1).flip(-1).unsqueeze(-2)
                bboxes = torch.where(bboxes < min_xy, min_xy, bboxes)
                bboxes = torch.where(bboxes > max_xy, max_xy, bboxes)

        if rescale and bboxes.size(0) > 0:
            scale_factor = bboxes.new_tensor(scale_factor)
            bboxes = (bboxes.view(bboxes.size(0), -1, 4) / scale_factor).view(
                bboxes.size()[0], -1)

        if cfg is None:
            return bboxes, scores
        else:
            det_bboxes, det_labels = multiclass_nms(bboxes, scores,
                                                    cfg.score_thr, cfg.nms,
                                                    cfg.max_per_img)
            return det_bboxes, det_labels


@HEADS.register_module()
class CascadeIntraRankHead(Shared2FCBBoxHead):
    """
    Cascade Head with Intra-GT SimD Ranking.
    """

    def __init__(self,
                 loss_aux=dict(
                     type='IntraGTSimDRankLoss',
                     margin=0.1,
                     loss_weight=0.5),
                 *args,
                 **kwargs):
        super(CascadeIntraRankHead, self).__init__(*args, **kwargs)
        self.loss_aux = build_loss(loss_aux)

    def loss(self,
             cls_score,
             bbox_pred,
             rois,
             labels,
             label_weights,
             bbox_targets,
             bbox_weights,
             reduction_override=None):

        # 1. 基础 Loss (保持不变)
        losses = super(CascadeIntraRankHead, self).loss(
            cls_score, bbox_pred, rois, labels, label_weights,
            bbox_targets, bbox_weights, reduction_override)

        # 2. 辅助 Loss (局部排序)
        if cls_score is not None and bbox_pred is not None:
            bg_class_ind = self.num_classes
            pos_inds = (labels >= 0) & (labels < bg_class_ind)
            num_pos = pos_inds.sum().item()

            # 只有当存在至少2个正样本时，才有可能进行排序
            if num_pos > 1:
                # --- A. 准备分类分数 ---
                pos_cls_score = cls_score[pos_inds]
                pos_labels = labels[pos_inds]
                pos_probs = F.softmax(pos_cls_score, dim=1)
                # 取出 GT 对应类别的分数
                target_scores = pos_probs[torch.arange(num_pos, device=pos_probs.device), pos_labels]

                # --- B. 准备预测框 (Pred) ---
                if self.reg_class_agnostic:
                    pos_bbox_pred = bbox_pred.view(bbox_pred.size(0), 4)[pos_inds]
                else:
                    bbox_pred_reshaped = bbox_pred.view(bbox_pred.size(0), -1, 4)
                    # 先通过 pos_inds 选出行，再通过 pos_labels 选出列
                    pos_bbox_pred = bbox_pred_reshaped[pos_inds, pos_labels]

                # 解码预测框 (Delta -> Absolute)
                pos_rois = rois[pos_inds]
                if self.reg_decoded_bbox:
                    decoded_preds = pos_bbox_pred
                else:
                    decoded_preds = self.bbox_coder.decode(pos_rois[:, 1:], pos_bbox_pred)

                # --- C. 准备真值框 (Target) ---
                # 注意：bbox_targets 通常是 Delta 形式，我们需要把它解码回绝对坐标
                # 这样才能判断哪几个 anchor 对应同一个 GT (因为同一个 GT 的绝对坐标是唯一的)
                pos_bbox_targets = bbox_targets[pos_inds]
                decoded_targets = self.bbox_coder.decode(pos_rois[:, 1:], pos_bbox_targets)

                # --- D. 计算 Loss ---
                # 传入 Loss 类进行内部计算
                loss_aux_value = self.loss_aux(target_scores, decoded_preds, decoded_targets)

                losses['loss_aux'] = loss_aux_value

        return losses

