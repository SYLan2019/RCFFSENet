import torch
import torch.nn as nn

from .smooth_l1_loss import SmoothL1Loss
from mmdet.models.builder import LOSSES
from .utils import weighted_loss


@LOSSES.register_module()
class SIFHDLoss(nn.Module):
    """
    Scale-Invariant Focal Hellinger Distance Loss (SI-FHD)

    优势:
    1. 无需超参数: 不需要像 NWD 那样设置 constant=12.8。
    2. 尺度不变性: 自动根据目标自身的 sigma 进行归一化。
    3. 形状解耦: 显式计算形状相似度，对小目标变形更敏感。

    Args:
        gamma (float): Focal 聚焦系数，用于挖掘难样本。默认 1.5。
        shape_weight (float): 额外加强形状(宽高)拟合的权重。默认 1.0 (不加强)。
                              对于小目标，建议设为 1.2 ~ 1.5。
        loss_weight (float): Loss 整体权重。建议 1.0 ~ 2.0。
    """

    def __init__(self,
                 gamma=1.5,
                 shape_weight=1.0,
                 reduction='mean',
                 loss_weight=1.0):
        super(SIFHDLoss, self).__init__()
        self.gamma = gamma
        self.shape_weight = shape_weight
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.smooth_l1 = SmoothL1Loss()

    def forward(self, pred_bboxes, target_bboxes, weight=None, avg_factor=None, reduction_override=None,
                **kwargs):
        """
        Args:
            pred_bboxes (Tensor): [x1, y1, x2, y2]
            target_bboxes (Tensor): [x1, y1, x2, y2]
        """
        # 1. 坐标转换: XYXY -> CXCYWH
        # 加上 clamp 防止 NaN (极小值保护)
        pred_cx = (pred_bboxes[:, 0] + pred_bboxes[:, 2]) * 0.5
        pred_cy = (pred_bboxes[:, 1] + pred_bboxes[:, 3]) * 0.5
        pred_w = (pred_bboxes[:, 2] - pred_bboxes[:, 0]).clamp(min=1e-4)
        pred_h = (pred_bboxes[:, 3] - pred_bboxes[:, 1]).clamp(min=1e-4)

        target_cx = (target_bboxes[:, 0] + target_bboxes[:, 2]) * 0.5
        target_cy = (target_bboxes[:, 1] + target_bboxes[:, 3]) * 0.5
        target_w = (target_bboxes[:, 2] - target_bboxes[:, 0]).clamp(min=1e-4)
        target_h = (target_bboxes[:, 3] - target_bboxes[:, 1]).clamp(min=1e-4)

        # 2. 定义高斯分布参数 (Sigma)
        # 对于 bbox，通常取 sigma = w/2, h/2
        p_sig_x = pred_w * 0.5
        p_sig_y = pred_h * 0.5
        t_sig_x = target_w * 0.5
        t_sig_y = target_h * 0.5

        # 3. 计算 Hellinger Affinity (Bhattacharyya Coefficient)
        # 公式: BC = sqrt(2*sig1*sig2 / (sig1^2 + sig2^2)) * exp(-0.25 * (mu1-mu2)^2 / (sig1^2+sig2^2))

        # --- X轴 ---
        var_sum_x = p_sig_x ** 2 + t_sig_x ** 2
        # 形状项 (Shape Term)
        shape_sim_x = torch.sqrt((2 * p_sig_x * t_sig_x) / (var_sum_x + 1e-7))
        # 位置项 (Position Term) - 包含了相对距离的概念
        pos_sim_x = torch.exp(-0.25 * (pred_cx - target_cx) ** 2 / (var_sum_x + 1e-7))

        # --- Y轴 ---
        var_sum_y = p_sig_y ** 2 + t_sig_y ** 2
        shape_sim_y = torch.sqrt((2 * p_sig_y * t_sig_y) / (var_sum_y + 1e-7))
        pos_sim_y = torch.exp(-0.25 * (pred_cy - target_cy) ** 2 / (var_sum_y + 1e-7))

        # 4. 融合 (应用 shape_weight)
        # 如果 shape_weight > 1.0，我们让形状项对最终相似度的影响更大
        # 意味着如果形状不对，相似度会降得更厉害 -> Loss 更大
        if self.shape_weight != 1.0:
            shape_sim_x = torch.pow(shape_sim_x, self.shape_weight)
            shape_sim_y = torch.pow(shape_sim_y, self.shape_weight)

        # 总相似度 (0 ~ 1)
        # BC_total = BC_x * BC_y
        bc_total = shape_sim_x * pos_sim_x * shape_sim_y * pos_sim_y

        # 截断保护
        bc_total = torch.clamp(bc_total, min=1e-6, max=1.0)

        # 5. 计算 Focal Loss
        # Loss = (1 - BC)^gamma
        loss = torch.pow(1 - bc_total, self.gamma)

        # 6. 权重处理与归一化
        if weight is not None:
            if weight.dim() > 1:
                weight = weight.mean(dim=1)
            loss = loss * weight

        if avg_factor is None:
            # 默认为正样本个数
            avg_factor = torch.sum(weight > 0).float().item() + 1e-6
        avg_factor = target_bboxes.size(0)
        if self.reduction == 'mean':
            return self.loss_weight * loss.sum() / avg_factor
        elif self.reduction == 'sum':
            return self.loss_weight * loss.sum()
        else:
            return self.loss_weight * loss

@LOSSES.register_module()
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
        self.smooth_l1 = SmoothL1Loss()

    def forward(self, pred_bboxes, target_bboxes, weight=None, avg_factor=None, reduction_override=None,
                **kwargs):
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
        avg_factor = target_bboxes.size(0)
        # 4. Apply Weights (Masking background samples)
        if weight is not None:
            # weight shape 通常是 (N, 4)，我们只需要 (N,)
            if weight.dim() > 1:
                weight = weight.mean(dim=1)
            loss = loss * weight

        # 5. Reduction
        if avg_factor is None:
            avg_factor = max(loss.numel(), 1)
        cur_loss = 0.0
        if self.reduction == 'mean':
            cur_loss = self.loss_weight * loss.sum() / avg_factor
        elif self.reduction == 'sum':
            cur_loss = self.loss_weight * loss.sum()
        else:
            cur_loss = self.loss_weight * loss
        return cur_loss



def decoupled_nwd_loss(pred_bboxes, gt_bboxes, C=12.8, alpha=0.6, eps=1e-7):
    """
    Decoupled Weighted NWD Loss (DW-NWD)

    创新点: 将中心对齐(Location)与形状匹配(Shape)解耦，并对中心对齐给予更高的非线性权重。
    适合小目标：位置偏差比尺寸偏差更致命。

    Args:
        pred_bboxes (Tensor): [N, 4] in (cx, cy, w, h) format
        gt_bboxes (Tensor): [N, 4] in (cx, cy, w, h) format
        C (float): 常数，控制灵敏度，小目标建议设为 12.0 左右
        alpha (float): 位置(Center)的权重，建议 0.6 ~ 0.8
    """
    # 1. 解包坐标
    pred_cx, pred_cy, pred_w, pred_h = pred_bboxes.unbind(-1)
    gt_cx, gt_cy, gt_w, gt_h = gt_bboxes.unbind(-1)

    # 2. 计算高斯分布参数 (Wasserstein Distance for 2D Gaussian)
    # 对于轴对齐高斯框，W2距离的平方可以拆解为:
    # W2^2 = ||m1 - m2||^2 + ||Sigma1^0.5 - Sigma2^0.5||_F^2

    # Part A: 中心点距离 (Location Term)
    # Center distance squared
    dist_center_sq = (pred_cx - gt_cx) ** 2 + (pred_cy - gt_cy) ** 2

    # Part B: 形状距离 (Shape Term)
    # Sigma = (w/2, h/2), so Sigma^0.5 is closely related to (w, h)
    # Simplified Wasserstein term for diagonal covariance:
    # term = ( (w1 - w2)/2 )^2 + ( (h1 - h2)/2 )^2
    dist_wh_sq = ((pred_w - gt_w) / 2) ** 2 + ((pred_h - gt_h) / 2) ** 2

    # 3. 计算解耦的 NWD 分数
    # 我们不直接相加，而是分别计算指数衰减

    # Location Score: 对中心偏移非常敏感
    # sqrt(dist) 就是欧氏距离
    score_loc = torch.exp(-torch.sqrt(dist_center_sq + eps) / C)

    # Shape Score: 对尺寸偏差敏感
    score_shape = torch.exp(-torch.sqrt(dist_wh_sq + eps) / C)

    # 4. 加权融合 (几何平均的变体)
    # S_final = S_loc^alpha * S_shape^(1-alpha)
    # 物理意义：如果 alpha > 0.5，则 Loss 更加惩罚中心偏移
    nwd_score = torch.pow(score_loc, alpha) * torch.pow(score_shape, 1 - alpha)

    # 5. Loss
    loss = 1 - nwd_score

    return loss

@LOSSES.register_module()
class DWNWDLoss(nn.Module):
    def __init__(self, C=12.8, alpha=0.7, loss_weight=2.0):
        super(DWNWDLoss, self).__init__()
        self.C = C
        self.alpha = alpha
        self.loss_weight = loss_weight

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None, **kwargs):
        """
        pred, target: (cx, cy, w, h) format
        """
        if weight is not None and not torch.any(weight > 0):
            return (pred * 0).sum()

        loss = decoupled_nwd_loss(pred, target, C=self.C, alpha=self.alpha)

        # MMDetection 标准 Loss 接口处理 (weight, reduction)
        if weight is not None:
            loss = loss * weight

        if avg_factor is not None:
            loss = loss.sum() / avg_factor
        else:
            loss = loss.mean()

        return loss * self.loss_weight




@weighted_loss
def gci_loss(pred, target, alpha=1.0, beta=1.0, eps=1e-6):
    """
    Gaussian-Contour Interaction Loss (GCI-Loss)
    Args:
        pred (Tensor): Predicted bboxes of shape (N, 4), [x1, y1, x2, y2]
        target (Tensor): Target bboxes of shape (N, 4), [x1, y1, x2, y2]
        alpha (float): Weight for the contour/shape term.
        beta (float): Weight for the overall loss.
    """
    # --- 1. 准备数据 (宽高中心点) ---
    b1_x1, b1_y1, b1_x2, b1_y2 = pred[..., 0], pred[..., 1], pred[..., 2], pred[..., 3]
    b2_x1, b2_y1, b2_x2, b2_y2 = target[..., 0], target[..., 1], target[..., 2], target[..., 3]

    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1
    cx1, cy1 = (b1_x1 + b1_x2) / 2, (b1_y1 + b1_y2) / 2
    cx2, cy2 = (b2_x1 + b2_x2) / 2, (b2_y1 + b2_y2) / 2

    # --- 2. NWD (Normalized Wasserstein Distance) 部分 ---
    # 将框建模为高斯分布，计算 Wasserstein 距离
    # 常数 C 根据数据集调整，对于小目标通常设为 12.0 左右效果较好
    C = 12.0

    dist_center = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2
    dist_wh = ((w1 - w2) / 2) ** 2 + ((h1 - h2) / 2) ** 2

    wasserstein_2 = dist_center + dist_wh
    nwd = torch.exp(-torch.sqrt(torch.clamp(wasserstein_2, min=1e-7)) / C)
    loss_nwd = 1.0 - nwd

    # --- 3. Contour Interaction (轮廓/形状惩罚) 部分 ---
    # 惩罚长宽比的差异。小目标对形状变形非常敏感。
    # 归一化形状差异
    shape_diff = ((w1 - w2) ** 2 + (h1 - h2) ** 2) / (w2 ** 2 + h2 ** 2 + eps)

    # 计算 IoU (用于动态调整形状惩罚的权重)
    inter_x1 = torch.max(b1_x1, b2_x1)
    inter_y1 = torch.max(b1_y1, b2_y1)
    inter_x2 = torch.min(b1_x2, b2_x2)
    inter_y2 = torch.min(b1_y2, b2_y2)
    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)
    union_area = w1 * h1 + w2 * h2 - inter_area
    iou = inter_area / (union_area + eps)

    # 当 IoU 越小（重叠越差），我们越不信任当前的形状预测，
    # 但为了避免梯度爆炸，我们用 exp(1-IoU) 来平滑引导。
    # 这里的 alpha 控制形状项的强度
    loss_shape = shape_diff * torch.exp(alpha * (1.0 - iou))

    # --- 4. 总 Loss ---
    loss = loss_nwd + beta * loss_shape

    return loss


@LOSSES.register_module()
class GCILoss(nn.Module):
    def __init__(self, alpha=1.0, beta=0.5, reduction='mean', loss_weight=1.0):
        super(GCILoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None):
        loss = self.loss_weight * gci_loss(
            pred, target,
            alpha=self.alpha,
            beta=self.beta,
            reduction=reduction_override or self.reduction,
            avg_factor=avg_factor
        )
        return loss

@weighted_loss
def sawf_loss(pred, target, alpha=0.8, gamma=0.5, eps=1e-6):
    """
    Scale-Adaptive Wasserstein Focal Loss (SAWF-Loss)
    """
    # 1. 解包坐标 (x1, y1, x2, y2)
    b1_x1, b1_y1, b1_x2, b1_y2 = pred[..., 0], pred[..., 1], pred[..., 2], pred[..., 3]
    b2_x1, b2_y1, b2_x2, b2_y2 = target[..., 0], target[..., 1], target[..., 2], target[..., 3]

    # 2. 计算宽高和中心点
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1
    cx1, cy1 = (b1_x1 + b1_x2) / 2, (b1_y1 + b1_y2) / 2
    cx2, cy2 = (b2_x1 + b2_x2) / 2, (b2_y1 + b2_y2) / 2

    # 3. 核心创新：计算自适应 C
    # 不再是固定的 12.0，而是根据 GT 的尺寸动态调整
    # torch.sqrt(w2 * h2) 代表目标的“特征尺度”
    # alpha 是调节系数，对于小目标建议 0.8 ~ 1.0
    # clamp 限制 C 的范围，防止极小目标导致除 0 爆炸，或极大目标导致梯度消失
    c_adapt = alpha * torch.clamp(torch.sqrt(w2 * h2), min=8.0, max=24.0)

    # 4. 计算 Wasserstein 距离
    dist_center = (cx1 - cx2)**2 + (cy1 - cy2)**2
    dist_wh = ((w1 - w2) / 2)**2 + ((h1 - h2) / 2)**2
    wasserstein_2 = dist_center + dist_wh

    # 5. 计算 NWD
    # 注意：这里分母变成了 c_adapt
    nwd = torch.exp(-torch.sqrt(torch.clamp(wasserstein_2, min=eps)) / c_adapt)

    # 6. Focal Modulation (聚焦机制)
    # 如果预测很准 (nwd -> 1)，loss 权重降低
    # 如果预测很差 (nwd -> 0)，保持高权重
    # gamma 控制聚焦程度，0.5 是比较温和的选择
    loss = torch.pow((1 - nwd), gamma) * (1 - nwd)

    return loss

@LOSSES.register_module()
class SAWFLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=0.5, reduction='mean', loss_weight=1.0):
        super(SAWFLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None):
        loss = self.loss_weight * sawf_loss(
            pred, target,
            alpha=self.alpha,
            gamma=self.gamma,
            reduction=reduction_override or self.reduction,
            avg_factor=avg_factor
        )
        return loss


@weighted_loss
def and_loss(pred, target, eps=1e-6):
    """
    Adaptive Normalized Distance Loss (AND-Loss)
    基于 SimD 论文设计的自适应归一化距离损失

    Args:
        pred (Tensor): Predicted bboxes of shape (N, 4), [x1, y1, x2, y2]
        target (Tensor): Target bboxes of shape (N, 4), [x1, y1, x2, y2]
        eps (float): 防止除零的微小量
    """
    # 1. 将坐标转换为中心点和宽高 (Center-x, Center-y, Width, Height)
    # pred: [x1, y1, x2, y2]
    p_x1, p_y1, p_x2, p_y2 = pred[..., 0], pred[..., 1], pred[..., 2], pred[..., 3]
    p_cx = (p_x1 + p_x2) / 2
    p_cy = (p_y1 + p_y2) / 2
    p_w = torch.clamp(p_x2 - p_x1, min=0)
    p_h = torch.clamp(p_y2 - p_y1, min=0)

    # target: [x1, y1, x2, y2]
    t_x1, t_y1, t_x2, t_y2 = target[..., 0], target[..., 1], target[..., 2], target[..., 3]
    t_cx = (t_x1 + t_x2) / 2
    t_cy = (t_y1 + t_y2) / 2
    t_w = t_x2 - t_x1
    t_h = t_y2 - t_y1

    # 2. 计算自适应归一化分母 (Adaptive Normalization Term)
    # 论文中 SimD 使用 (w_a + w_g) 作为分母
    # 这里我们使用预测框和真实框的尺寸之和，实现对不同尺度的自适应
    norm_w = p_w + t_w + eps
    norm_h = p_h + t_h + eps

    # 3. 计算 Location Loss (Sim_Location 变体)
    # 使用 L1 距离代替 Euclidean 距离以获得更稳定的梯度
    loss_loc_x = torch.abs(p_cx - t_cx) / norm_w
    loss_loc_y = torch.abs(p_cy - t_cy) / norm_h

    # 4. 计算 Shape Loss (Sim_Shape 变体)
    loss_shape_w = torch.abs(p_w - t_w) / norm_w
    loss_shape_h = torch.abs(p_h - t_h) / norm_h

    # 5. 总损失
    loss = loss_loc_x + loss_loc_y + loss_shape_w + loss_shape_h

    return loss


@LOSSES.register_module()
class ANDLoss(nn.Module):
    def __init__(self, reduction='mean', loss_weight=1.0, eps=1e-6):
        super(ANDLoss, self).__init__()
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.eps = eps

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None):
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        if weight is not None and weight.dim() > 1:
            # 检查最后一维是否为 4
            if weight.shape[-1] == 4:
                # 通常取均值即可，因为正样本的 weight 也是全 1.0
                weight = weight.mean(-1)
        # 计算 loss
        loss = self.loss_weight * and_loss(
            pred,
            target,
            eps=self.eps,
            weight=weight,
            reduction=reduction,
            avg_factor=avg_factor
        )
        return loss


@weighted_loss
def hybrid_and_loss(pred, target, alpha=0.5, eps=1e-6):
    """
    Hybrid AND-Loss: SmoothL1 + Alpha * AND-Loss
    """
    # 1. 基础准备
    # pred, target 都是解码后的真实坐标 [x1, y1, x2, y2]
    p_x1, p_y1, p_x2, p_y2 = pred[..., 0], pred[..., 1], pred[..., 2], pred[..., 3]
    t_x1, t_y1, t_x2, t_y2 = target[..., 0], target[..., 1], target[..., 2], target[..., 3]

    p_w = torch.clamp(p_x2 - p_x1, min=0)
    p_h = torch.clamp(p_y2 - p_y1, min=0)
    t_w = t_x2 - t_x1
    t_h = t_y2 - t_y1

    # ==========================================
    # Part A: Normalized Smooth L1 Loss (保底)
    # ==========================================
    # 直接算 L1 会因为像素值太大(如 100px) 导致 Loss 很大
    # 我们用目标尺寸 (t_w, t_h) 对 L1 进行归一化，使其尺度不敏感（类似 Delta）
    diff = torch.abs(pred - target)
    # 归一化因子：宽对应 x, 高对应 y
    scale_factor = torch.stack([t_w, t_h, t_w, t_h], dim=-1) + eps

    # 归一化后的 L1 误差 (近似于 Delta 误差)
    l1_loss = diff / scale_factor
    # 求和得到每个样本的 L1 Loss
    loss_main = l1_loss.sum(dim=-1)

    # ==========================================
    # Part B: AND Loss (SimD 辅助，冲上限)
    # ==========================================
    # SimD 论文核心：自适应归一化 [cite: 135, 143]
    # 分母使用 (p_w + t_w)，对小目标极度敏感
    norm_w = p_w + t_w + eps
    norm_h = p_h + t_h + eps

    p_cx, p_cy = (p_x1 + p_x2) / 2, (p_y1 + p_y2) / 2
    t_cx, t_cy = (t_x1 + t_x2) / 2, (t_y1 + t_y2) / 2

    # Location Similarity Loss
    loc_loss = (torch.abs(p_cx - t_cx) / norm_w) + (torch.abs(p_cy - t_cy) / norm_h)
    # Shape Similarity Loss
    shape_loss = (torch.abs(p_w - t_w) / norm_w) + (torch.abs(p_h - t_h) / norm_h)

    loss_aux = loc_loss + shape_loss

    # ==========================================
    # Part C: 融合
    # ==========================================
    # 总损失 = 归一化 L1 + alpha * AND_Loss
    total_loss = loss_main + alpha * loss_aux

    return total_loss


@LOSSES.register_module()
class HybridANDLoss(nn.Module):
    def __init__(self, alpha=0.5, reduction='mean', loss_weight=1.0, eps=1e-6):
        super(HybridANDLoss, self).__init__()
        self.alpha = alpha  # 辅助损失的权重
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.eps = eps

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None):
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (reduction_override if reduction_override else self.reduction)

        # 修复之前的 tensor size mismatch 问题
        # 如果 weight 是 (N, 4)，我们需要把它降维成 (N,)，因为我们的 loss 输出是基于框的 (N,)
        if weight is not None and weight.dim() > 1 and weight.shape[-1] == 4:
            weight = weight.mean(dim=-1)

        loss = self.loss_weight * hybrid_and_loss(
            pred,
            target,
            alpha=self.alpha,
            eps=self.eps,
            weight=weight,
            reduction=reduction,
            avg_factor=avg_factor
        )
        return loss


@weighted_loss
def dynamic_simd_loss(pred, target, mu=0.1, nu=0.1, gamma=1.0, eps=1e-6):
    """
    Dynamic-Embedded SimD Loss (DS-SimD)

    Args:
        pred (Tensor): [N, 4] (x1, y1, x2, y2)
        target (Tensor): [N, 4]
        mu (float): 基础归一化参数 m (SimD论文推荐值或统计值)
        nu (float): 基础归一化参数 n
        gamma (float): 动态调节强度系数 (Gamma越大, 对小目标越偏爱)
    """
    # 1. 基础坐标准备
    p_w = torch.clamp(pred[..., 2] - pred[..., 0], min=0)
    p_h = torch.clamp(pred[..., 3] - pred[..., 1], min=0)
    p_cx = (pred[..., 0] + pred[..., 2]) / 2
    p_cy = (pred[..., 1] + pred[..., 3]) / 2

    t_w = torch.clamp(target[..., 2] - target[..., 0], min=0)
    t_h = torch.clamp(target[..., 3] - target[..., 1], min=0)
    t_cx = (target[..., 0] + target[..., 2]) / 2
    t_cy = (target[..., 1] + target[..., 3]) / 2

    # 2. 计算实例级尺度因子 s_i (借鉴 SAL 论文 Eq.5)
    # 计算真实框面积
    areas = t_w * t_h

    # 归一化面积 s_i (Batch 内归一化)
    # 最小的物体 s_i -> 0, 最大的物体 s_i -> 1
    min_area = areas.min()
    max_area = areas.max()
    denom = max_area - min_area + eps
    s_i = (areas - min_area) / denom

    # 3. 生成动态归一化参数 (Dynamic M & N)
    # 逻辑: 目标越小(s_i越小) -> dynamic_mu 越大 -> Loss 越大
    # 使用 exp(-s_i) 作为衰减函数:
    # 小目标: exp(0)=1 -> factor = 1 + gamma
    # 大目标: exp(-1)=0.36 -> factor = 1 + 0.36*gamma
    scale_factor = 1.0 + gamma * torch.exp(-s_i)

    dyn_mu = mu * scale_factor
    dyn_nu = nu * scale_factor

    # 4. 计算自适应归一化分母
    # SimD公式: (w_g + w_a) / m
    # 这里的 dyn_mu 就是那个 m
    norm_w = (p_w + t_w) / dyn_mu + eps
    norm_h = (p_h + t_h) / dyn_nu + eps

    # 5. 计算 SimD 核心项 (位置 + 形状)
    # SimD论文公式 Eq.2 & Eq.3
    rho_x = (p_cx - t_cx).pow(2)
    rho_y = (p_cy - t_cy).pow(2)
    sim_loc = torch.sqrt(rho_x / norm_w.pow(2) + rho_y / norm_h.pow(2) + eps)

    rho_w = (p_w - t_w).pow(2)
    rho_h = (p_h - t_h).pow(2)
    sim_shape = torch.sqrt(rho_w / norm_w.pow(2) + rho_h / norm_h.pow(2) + eps)

    # 6. 最终 Loss
    # 采用线性求和形式 (对应 -ln(SimD))
    loss = sim_loc + sim_shape

    return loss


@LOSSES.register_module()
class DynamicSimDLoss(nn.Module):
    def __init__(self,
                 mu=0.1,
                 nu=0.1,
                 gamma=1.0,
                 reduction='mean',
                 loss_weight=1.0):
        super(DynamicSimDLoss, self).__init__()
        self.mu = mu
        self.nu = nu
        self.gamma = gamma
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None):
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (reduction_override if reduction_override else self.reduction)

        # 降维处理 weight
        if weight is not None and weight.dim() > 1 and weight.shape[-1] == 4:
            weight = weight.mean(dim=-1)

        loss = self.loss_weight * dynamic_simd_loss(
            pred,
            target,
            mu=self.mu,
            nu=self.nu,
            gamma=self.gamma,
            weight=weight,
            reduction=reduction,
            avg_factor=avg_factor
        )
        return loss


@LOSSES.register_module()
class PairwiseRankingLoss(nn.Module):
    """
    Pairwise Ranking Loss for Object Detection.

    Logic:
    For any pair of positive samples i and j:
    If IoU_i > IoU_j, we enforce Score_i > Score_j + margin.

    Loss = max(0, (Score_j - Score_i) + margin)
    """

    def __init__(self, margin=0.1, loss_weight=1.0):
        super(PairwiseRankingLoss, self).__init__()
        self.margin = margin
        self.loss_weight = loss_weight

    def forward(self, cls_scores, ious):
        """
        Args:
            cls_scores (Tensor): [N], 对应正确类别的分类置信度 (Probability)
            ious (Tensor): [N], 预测框与 GT 的真实 IoU
        """
        if cls_scores.numel() <= 1:
            return cls_scores.sum() * 0

        # 1. 构造成对差异矩阵 (N x N)
        # diff_iou[i, j] = iou[i] - iou[j]
        # 如果 diff_iou > 0，说明 i 比 j 好
        diff_iou = ious.unsqueeze(1) - ious.unsqueeze(0)

        # diff_score[i, j] = score[i] - score[j]
        # 我们希望当 diff_iou > 0 时，diff_score 也大于 margin
        diff_score = cls_scores.unsqueeze(1) - cls_scores.unsqueeze(0)

        # 2. 筛选有效对 (Valid Pairs)
        # 我们只关心 i 比 j 好的情况 (IoU_i > IoU_j)
        # 也可以加一个阈值，比如 IoU 差异大于 0.1 才计算，避免微小差异带来的噪声
        valid_mask = (diff_iou > 0).float()

        # 3. 计算 Hinge Loss
        # 目标: score[i] > score[j] + margin
        # => score[j] - score[i] + margin < 0
        # => -(score[i] - score[j]) + margin < 0
        # => -diff_score + margin < 0
        # Loss = max(0, -diff_score + margin)
        loss_map = torch.relu(self.margin - diff_score)

        # 4. 均值化
        loss = loss_map * valid_mask
        num_valid = valid_mask.sum()

        if num_valid > 0:
            return self.loss_weight * loss.sum() / num_valid
        else:
            return loss.sum() * 0


@LOSSES.register_module()
class IntraGTSimDRankLoss(nn.Module):
    """
    Intra-GT SimD-Guided Ranking Loss.

    Logic:
    Only compare pairs (i, j) that are assigned to the SAME Ground Truth.
    If SimD(pred_i, gt) > SimD(pred_j, gt), then Score_i > Score_j + margin.
    """

    def __init__(self, margin=0.1, loss_weight=0.5, eps=1e-6):
        super(IntraGTSimDRankLoss, self).__init__()
        self.margin = margin
        self.loss_weight = loss_weight
        self.eps = eps

    def calculate_simd(self, pred, target):
        """
        Calculate SimD between pred and target.
        """
        # 1. Geometry
        p_w = torch.clamp(pred[:, 2] - pred[:, 0], min=self.eps)
        p_h = torch.clamp(pred[:, 3] - pred[:, 1], min=self.eps)
        p_cx = (pred[:, 0] + pred[:, 2]) / 2
        p_cy = (pred[:, 1] + pred[:, 3]) / 2

        t_w = torch.clamp(target[:, 2] - target[:, 0], min=self.eps)
        t_h = torch.clamp(target[:, 3] - target[:, 1], min=self.eps)
        t_cx = (target[:, 0] + target[:, 2]) / 2
        t_cy = (target[:, 1] + target[:, 3]) / 2

        # 2. Adaptive Normalization (Approximation)
        norm_w = p_w + t_w + self.eps
        norm_h = p_h + t_h + self.eps

        # 3. Distances
        rho_x = ((p_cx - t_cx) / norm_w).pow(2)
        rho_y = ((p_cy - t_cy) / norm_h).pow(2)
        sim_loc = torch.sqrt(rho_x + rho_y + self.eps)

        rho_w = ((p_w - t_w) / norm_w).pow(2)
        rho_h = ((p_h - t_h) / norm_h).pow(2)
        sim_shape = torch.sqrt(rho_w + rho_h + self.eps)

        # 4. SimD
        simd_val = torch.exp(-(sim_loc + sim_shape))
        return simd_val

    def forward(self, cls_scores, decoded_preds, decoded_targets, **kwargs):
        """
        Args:
            cls_scores (Tensor): [N], 正样本的分类分数
            decoded_preds (Tensor): [N, 4], 解码后的预测框 (绝对坐标)
            decoded_targets (Tensor): [N, 4], 解码后的GT框 (绝对坐标)
        """
        if cls_scores.numel() <= 1:
            return cls_scores.sum() * 0

        # === 1. 计算 SimD 质量 (作为排序依据) ===
        with torch.no_grad():
            quality = self.calculate_simd(decoded_preds, decoded_targets)

        # === 2. 构建“同一GT”掩码 (Identity Mask) ===
        # 如果样本 i 和样本 j 对应同一个 GT，那么 decoded_targets[i] 应该等于 decoded_targets[j]
        # 我们计算 target 之间的 L1 距离矩阵
        # target_diff[i, j] = sum(|target[i] - target[j]|)
        # N x N 矩阵
        target_dist = torch.cdist(decoded_targets, decoded_targets, p=1)

        # 如果距离小于极小值，说明是同一个 GT
        # same_gt_mask[i, j] = 1 表示 i 和 j 属于同一个 GT
        same_gt_mask = (target_dist < 1e-4).float()

        # === 3. 构建成对差异矩阵 ===
        # SimD 差异: q[i] - q[j]
        diff_quality = quality.unsqueeze(1) - quality.unsqueeze(0)

        # Score 差异: s[i] - s[j]
        diff_score = cls_scores.unsqueeze(1) - cls_scores.unsqueeze(0)

        # === 4. 筛选有效 Pair ===
        # 条件 A: 属于同一个 GT (same_gt_mask == 1)
        # 条件 B: 质量有明显差异 (diff_quality > 0.01), 即 i 比 j 好
        valid_mask = (diff_quality > 0.01).float() * same_gt_mask

        # === 5. 计算 Ranking Loss ===
        # 目标: 如果 i 比 j 好，则 Score_i > Score_j + margin
        # Hinge Loss: max(0, margin - (s_i - s_j))
        loss_matrix = torch.relu(self.margin - diff_score)

        # 只计算 valid pair 的 loss
        loss = (loss_matrix * valid_mask).sum()

        # 归一化: 除以有效 Pair 的数量
        num_valid = valid_mask.sum() + self.eps
        return self.loss_weight * (loss / num_valid)


@LOSSES.register_module()
class QualityAwareSmoothL1Loss(nn.Module):
    """
    Quality-Aware Smooth L1 Loss for Tiny Object Detection.

    Core Idea:
    Weight the regression loss based on the magnitude of the regression target.
    - Small Target (High Quality Anchor) -> Higher Weight
    - Large Target (Low Quality Anchor)  -> Lower Weight

    Formula:
    Weight = exp( -alpha * |target| )
    Loss = Weight * SmoothL1(pred, target)
    """

    def __init__(self,
                 beta=1.0,
                 alpha=0.5,  # 控制权重衰减的速率
                 reduction='mean',
                 loss_weight=1.0):
        super(QualityAwareSmoothL1Loss, self).__init__()
        self.beta = beta
        self.alpha = alpha
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None):
        """
        pred: [N, 4] (deltas: dx, dy, dw, dh)
        target: [N, 4] (deltas: dx, dy, dw, dh)
        """
        assert pred.size() == target.size() and target.numel() > 0

        # 1. 计算基础的 Smooth L1 Loss
        diff = torch.abs(pred - target)
        loss = torch.where(diff < self.beta,
                           0.5 * diff * diff / self.beta,
                           diff - 0.5 * self.beta)

        # 2. 计算动态权重 (基于 Target 的绝对值)
        # target 越大 (说明 anchor 越不准)，我们给的权重越小
        # target 越小 (说明 anchor 已经很准)，我们给的权重越大 (趋近于 1)
        # 这里的 target 是已经编码过的 deltas，本身就是归一化的，适合直接度量
        with torch.no_grad():
            # 取绝对值作为"难度/距离"的度量
            target_mag = torch.abs(target)
            # 指数衰减权重
            quality_weight = torch.exp(-self.alpha * target_mag)

        # 3. 加权
        loss = loss * quality_weight

        # 4. 应用外部传入的 weight (比如 bbox_weights)
        if weight is not None:
            if weight.dim() > 1:
                weight = weight.mean(dim=1)  # [N, 4] -> [N]
            # 广播权重
            loss = loss * weight.unsqueeze(-1)

        # 5. Reduction (Mean/Sum)
        if avg_factor is not None:
            loss = loss.sum() / avg_factor
        elif self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()

        return self.loss_weight * loss


@LOSSES.register_module()
class WiseSmoothL1Loss(nn.Module):
    """
    Wise-Weighting Smooth L1 Loss (Inspired by WIoU v3).

    Core Idea:
    Assign dynamic weights to samples based on their 'Outlier Degree'.
    - If a sample's IoU is surprisingly low (Outlier), reduce its weight to prevent harmful gradients.
    - Focus on 'average quality' samples that help the model generalize.
    - Uses Momentum Running Average to handle small batch sizes (e.g., Batch=2).
    """

    def __init__(self,
                 beta=1.0,
                 loss_weight=1.0,
                 momentum=0.01,  # 动量系数，用于更新历史均值
                 alpha=1.9,  # WIoU 的超参，控制对离群点的抑制程度
                 delta=3.0):  # WIoU 的超参，控制聚焦能力
        super(WiseSmoothL1Loss, self).__init__()
        self.beta = beta
        self.loss_weight = loss_weight
        self.momentum = momentum
        self.alpha = alpha
        self.delta = delta

        # 注册一个 buffer 来存储历史 IoU 均值，不作为参数更新
        # 初始化为 1.0 (假设开始时都很好)
        self.register_buffer('running_mean_iou', torch.tensor(1.0))

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None, **kwargs):
        """
        pred: [N, 4] (deltas)
        target: [N, 4] (deltas)
        """
        if pred.numel() == 0:
            return pred.sum() * 0

        # === 1. 计算基础 Smooth L1 Loss ===
        diff = torch.abs(pred - target)
        loss = torch.where(diff < self.beta,
                           0.5 * diff * diff / self.beta,
                           diff - 0.5 * self.beta)
        # 此时 loss 是 [N, 4]
        loss_per_box = loss.sum(dim=1)  # [N]

        # === 2. 计算样本质量 (Outlier Degree) ===
        # 为了评估质量，我们必须简易解码一下计算 IoU
        # 这里为了速度，我们假设 Anchor 是归一化的，直接用 Deltas 估算 IoU 的替代指标
        # 或者，我们直接使用 loss_per_box 本身作为"错误程度"的度量
        # WIoU 原文使用的是 IoU，我们这里用一种更巧妙的无需解码的近似：
        # 使用 L1 Error 的指数衰减作为 IoU 的代理

        # 代理 IoU (Proxy IoU): 误差越大，IoU越小
        # exp(-loss) 是一个很好的 [0, 1] 质量度量
        proxy_iou = torch.exp(-loss_per_box.detach())  # Detach! 不传梯度给权重计算

        # === 3. 动量更新历史均值 (解决 Batch=2 问题) ===
        if self.training:
            current_mean = proxy_iou.mean()
            # running_mean = (1 - m) * running + m * current
            new_mean = (1 - self.momentum) * self.running_mean_iou + self.momentum * current_mean
            self.running_mean_iou.copy_(new_mean)

        # === 4. 计算离群度 (Outlier Degree) ===
        # beta = quality / average_quality
        # 如果 beta << 1，说明该样本质量远低于平均水平 (离群/难样本)
        outlier_degree = proxy_iou / (self.running_mean_iou + 1e-6)

        # === 5. 计算动态权重 (Focusing Factor) ===
        # WIoU v3 公式: r = beta / (delta * alpha^(beta - delta))
        # 简化版逻辑：构造一个非单调的聚焦函数
        # 当 outlier_degree 很小 (极其离群) -> 权重降低 (不学脏数据)
        # 当 outlier_degree 适中 (普通难样本) -> 权重升高 (重点攻克)
        # 当 outlier_degree 很大 (简单样本)   -> 权重降低 (防过拟合)

        # 使用一个类似于 WIoU 的非单调函数:
        # r = outlier_degree / (delta * pow(alpha, outlier_degree - delta))
        # 这里的 alpha 和 delta 是超参，可以简化为：

        r = outlier_degree / (self.delta * torch.pow(self.alpha, outlier_degree - self.delta))

        # 限制权重的范围，防止梯度爆炸
        r = torch.clamp(r, min=0.1, max=3.0)

        # === 6. 加权 ===
        # r 是 [N]，需要unsqueeze 匹配 [N, 4]
        loss = loss * r.unsqueeze(-1)

        # === 7. 标准后续处理 ===
        if weight is not None:
            if weight.dim() > 1:
                weight = weight.mean(dim=1)
            loss = loss * weight.unsqueeze(-1)

        if avg_factor is not None:
            loss = loss.sum() / avg_factor
        else:
            loss = loss.mean()

        return self.loss_weight * loss