import torch.nn as nn
import torch
import torch.nn.functional as F
from mmcv.cnn import ConvModule, xavier_init, constant_init
from mmcv.runner import BaseModule, auto_fp16
from attention.FSSM import SA, DualChannelAttention, SEBlock, SpatialAttention
from attention.custom import FADAM
from ..builder import NECKS



class EFC(BaseModule):
    def __init__(self, c2=256):
        super().__init__()
        self.conv4 = nn.Conv2d(c2, c2, kernel_size=1, stride=1)
        self.bn = nn.BatchNorm2d(c2)
        self.sigomid = nn.Sigmoid()
        self.gate_genator = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(c2, c2, 1, 1),
            nn.ReLU(inplace=False),  # 避免原地操作
            nn.Softmax(dim=1),
        )
        self.dwconv = nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1, groups=c2)
        self.conv3 = nn.Conv2d(c2, c2, kernel_size=1, stride=1)
        self.Apt = nn.AdaptiveAvgPool2d(1)
        self.conv4_gobal = nn.Conv2d(c2, 1, kernel_size=1, stride=1)

    def forward(self, low_feat, high_feat):
        global_conv1 = low_feat
        bn_x = self.bn(global_conv1)
        weight_1 = self.sigomid(bn_x)

        global_conv2 = high_feat
        bn_x2 = self.bn(global_conv2)
        weight_2 = self.sigomid(bn_x2)

        X_GOBAL = global_conv1 + global_conv2
        weight_x3 = self.Apt(X_GOBAL)
        reweights = self.sigomid(weight_x3)

        # 避免原地操作，使用 torch.where 替代布尔掩码
        x_up_1 = (reweights < weight_1).float()
        x_low_1 = (reweights >= weight_1).float()
        x_up_2 = (reweights < weight_2).float()
        x_low_2 = (reweights >= weight_2).float()

        up_weight = x_up_1 * weight_1 + x_up_2 * weight_2
        x_up = up_weight * X_GOBAL
        low_weight = x_low_1 * weight_1 + x_low_2 * weight_2
        x_low = low_weight * X_GOBAL

        x11_up_dwc = self.dwconv(x_low)
        x11_up_dwc = self.conv3(x11_up_dwc)
        x_so = self.gate_genator(x_low)
        x11_up_dwc = x11_up_dwc * x_so  # 乘法操作不会导致原地问题

        x22_low_pw = self.conv4(x_up)
        xL = x11_up_dwc + x22_low_pw
        return xL + low_feat

class LSRM(nn.Module):
    def __init__(self, out_channels=256, kernel_size=3):
        super(LSRM, self).__init__()
        self.out_channels = out_channels

        # 高层特征的通道自注意力机制
        self.high_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.out_channels, self.out_channels // 16, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.out_channels // 16, self.out_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        self.depthwise_conv = nn.Conv2d(self.out_channels * 2, self.out_channels * 2, kernel_size=kernel_size,
                                        padding=(kernel_size - 1) // 2, bias=False, groups=self.out_channels * 2)
        self.pointwise_conv = nn.Conv2d(self.out_channels * 2, 2, kernel_size=1, bias=False)

        self.conv1 = nn.Conv2d(512, 256, 1, 1, 0)

        self.channel_attention = SA()
        self.spatial_attention = DualChannelAttention(512)

        # 改进的全局上下文注意力机制
        self.global_context_attention = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=1, bias=False),
        )

        self._init_weight()

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                xavier_init(m, distribution='uniform')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                constant_init(m.weight, 1.0)
                constant_init(m.bias, 0)

    def forward(self, low_feature, high_feature):
        b, c, h, w = low_feature.size()

        # 对高层特征进行通道自注意力处理
        high_attention = self.high_attention(high_feature)
        high_feature = high_feature * high_attention

        # 高层特征上采样
        high_feature_up = F.interpolate(high_feature, size=(h, w), mode='bilinear', align_corners=True)
        concat_feature = torch.cat([low_feature, high_feature_up], dim=1)

        # 第一分支：
        high_offset = self.pointwise_conv(self.depthwise_conv(concat_feature))
        high_feature_new = self.grid_sample(high_feature, high_offset, (h, w))

        # 第二分支：全局上下文注意力模块
        channel_feat = self.channel_attention(concat_feature)
        spatial_feat = self.spatial_attention(concat_feature)

        # 全局上下文注意力
        global_context = self.global_context_attention(torch.cat((channel_feat, spatial_feat), dim=1))
        concat_feature = concat_feature * global_context
        concat_feature = self.conv1(concat_feature)

        # 输出
        out = low_feature + high_feature_new + concat_feature
        return out

    def grid_sample(self, input, offset, size):
        b, _, h, w = input.size()
        out_h, out_w = size
        norm = torch.tensor([[[[out_w, out_h]]]]).type_as(input).to(input.device)

        w = torch.linspace(-1.0, 1.0, out_h).view(-1, 1).repeat(1, out_w)
        h = torch.linspace(-1.0, 1.0, out_w).repeat(out_h, 1)
        grid = torch.cat((h.unsqueeze(2), w.unsqueeze(2)), 2)
        grid = grid.repeat(b, 1, 1, 1).type_as(input).to(input.device)
        grid = grid + offset.permute(0, 2, 3, 1) / norm
        output = F.grid_sample(input, grid, align_corners=True)
        return output






class SGRRF(nn.Module):
    """
    Semantic-Guided Region-adaptive Reconstruction Fusion Module
    语义引导的区域自适应重构融合模块
    """

    def __init__(self, out_channels, in_channels=256):
        super(SGRRF, self).__init__()

        # 1. 维度对齐
        # self.conv_align = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        # 2. 语义引导 (LSRM 思想)
        # 用高层语义生成权重来激活低层特征
        self.sem_guide = SEBlock(in_channels)

        # 3. 区域解耦 (RAFDE 思想)
        self.spatial_att_low = SpatialAttention()
        self.spatial_att_high = SpatialAttention()

        # 4. 分级重构 (MFR 思想)
        # 强特征路径 (Co-activated): 标准卷积提取丰富语义
        self.strong_branch = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # 弱/细节特征路径 (Uni-activated/Boundary): DWConv 轻量化保留细节
        self.weak_branch = nn.Sequential(
            # Depthwise
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False),
            # Pointwise
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # 最终融合层
        self.final_conv = ConvModule(out_channels, out_channels, kernel_size=1)

    def forward(self, f_low, f_high):
        """
        f_high: 高层特征 (C, H/2, W/2)
        f_low: 低层特征 (C, H, W)
        """
        # --- Step 0: 预处理 ---
        # 上采样高层特征
        f_high_up = F.interpolate(f_high, size=f_low.shape[2:], mode='bilinear', align_corners=True)
        # f_high_up = self.conv_align(f_high_up)
        # f_low = self.conv_align(f_low)

        # --- Step 1: 语义引导 (LSRM 思想) ---
        # 利用高层特征的通道信息，重新加权低层特征
        # 这步是为了防止低层背景噪声在后续步骤中干扰判断
        high_sem_weight = self.sem_guide(f_high_up)
        f_low_reactivated = f_low * high_sem_weight + f_low  # 残差连接，保留原始信息

        # 此时有了两个待融合特征：f_high_up 和 f_low_reactivated
        f_sum = f_high_up + f_low_reactivated

        # --- Step 2: 区域解耦 (RAFDE 思想) ---
        # 计算空间激活图
        sa_high = self.spatial_att_high(f_high_up)  # 高层的关注点 (主体语义)
        sa_low = self.spatial_att_low(f_low_reactivated)  # 低层的关注点 (细节边缘)

        # Co-activated Mask (共振区域): 两者都强，通常是目标主体核心
        mask_shared = sa_high * sa_low

        # Uni-activated Mask (互补区域): 包含高层的遗漏区域或低层的特有边缘
        # 这里使用 Soft 逻辑: 1 - mask_shared
        mask_unique = 1.0 - mask_shared

        # --- Step 3: 分流重构 (MFR 思想) ---

        # 路径 A: 强特征处理 (共振区域)
        # 重点在于语义强化，使用标准卷积
        feat_strong = f_sum * mask_shared
        out_strong = self.strong_branch(feat_strong)

        # 路径 B: 细节/弱特征处理 (互补区域)
        # 重点在于不引入额外噪声，使用轻量级DW卷积进行“修补”
        feat_weak = f_sum * mask_unique
        out_weak = self.weak_branch(feat_weak)

        # --- Step 4: 最终融合 ---
        out = out_strong + out_weak
        return self.final_conv(out) + f_low_reactivated


# ==========================================
# RCDF
# ==========================================

class RCDF(nn.Module):
    """
    Modified RCDF (Attention-Decoupled Version)

    核心逻辑:
    1. 语义引导: 利用高层语义唤醒低层特征 (SGRRF思想)
    2. 纯注意力解耦 (您的改进):
       - 共振区 (AND): sa_high * sa_low
       - 互补区 (XOR): abs(sa_high - sa_low)
    3. 双流增强:
       - 共振流 -> 空洞卷积 (巩固主体)
       - 互补流 -> 二次过滤 (精修细节)
    """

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
        # 用于分别生成高层和低层的空间热图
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
        # 虽然 mask_comp 已经选出了差异区，但为了保险起见，保留二次过滤以去除纯噪声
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

        # 1. 利用高层通道信息，"唤醒"低层特征
        sem_weights = self.sem_guide(f_high_up)
        f_low_reactivated = f_low * sem_weights + f_low
        # 基础融合特征 (Sum)
        f_sum = f_high_up + f_low_reactivated

        # 分别计算高低层的空间热图 (B, 1, H, W)
        sa_high = self.spatial_att_high(f_high_up)
        sa_low = self.spatial_att_low(f_low_reactivated)

        # A. 共振掩码 (Resonance / AND Gate)
        # 两个热图都强的地方 -> 绝对的主体核心
        mask_res = sa_high * sa_low

        # B. 互补掩码 (Complement / XOR Gate)
        # 两个热图差异大的地方 -> 高层遗漏的细节 或 低层没有的语义
        mask_comp = torch.abs(sa_high - sa_low)

        # =======================================================
        # Step 3: 双流增强
        # =======================================================

        # --- Stream A: 共振流 (主体) ---
        # 既然是主体，就要"稳"，用空洞卷积聚合上下文
        feat_res = f_sum * mask_res
        feat_res_enhanced = self.resonance_enhancer(feat_res)

        # --- Stream B: 互补流 (细节) ---
        # 既然是差异，注意力过滤噪声
        feat_comp = f_sum * mask_comp

        # 二次过滤: 确保 XOR 区域里是有效特征
        enhance_feat = self.complement_enhancer(feat_comp)
        s_mask = self.spatial_att(enhance_feat)
        feat_comp_enhanced = enhance_feat + enhance_feat * s_mask

        # =======================================================
        # Step 4: 自适应重构
        # =======================================================
        # 融合：增强的主体 + 增强的差异细节
        f_out = feat_res_enhanced + feat_comp_enhanced

        return self.final_fusion(f_out) + f_low_reactivated


class LocalUncertaintyFilter(nn.Module):
    """
    [新颖点 2] 局部不确定性过滤器

    原理:
    互补区(XOR)包含了"边缘"和"噪声"。
    如何区分？利用局部统计学特性。
    我们计算 3x3 窗口内的"标准差" (Standard Deviation)。
    - 上采样伪影: 通常分布比较均匀或呈规律性棋盘格，局部对比度(Std)相对较低或固定。
    - 真实小目标边缘: 像素值突变，局部标准差极高。
    """

    def __init__(self, in_channels):
        super(LocalUncertaintyFilter, self).__init__()

        # 简单的平均池化用于计算均值
        self.avg_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

        # 将不确定性映射为门控
        self.gate_gen = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 2, in_channels, 1),
            nn.Sigmoid()
        )

        # 特征精修卷积
        self.refine = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels)

    def forward(self, x):
        # x 是互补区的特征

        # 1. 计算局部标准差 (Local Std)
        # Var(X) = E[X^2] - (E[X])^2
        mean = self.avg_pool(x)
        mean_sq = self.avg_pool(x * x)
        var = torch.relu(mean_sq - mean * mean)
        std = torch.sqrt(var + 1e-6)  # 不确定性图

        # 2. 生成过滤门控
        # Std 高 (真实边缘) -> Gate 趋近 1
        # Std 低 (平坦噪声) -> Gate 趋近 0
        gate = self.gate_gen(std)

        # 3. 过滤并精修
        x_refined = self.refine(x)
        return x_refined * gate


# ============================================================================
# 主模块: 不确定性感知 RCDF (UA-RCDF)
# ============================================================================
class RCDF_v2(nn.Module):
    """
    Uncertainty-Aware Region-Decoupled Fusion (UA-RCDF)

    改进点:
    1. 弃用普通卷积，弃用频域。
    2. 共振流 -> 使用 MacroContextAnchor (大核注意力) 稳固主体。
    3. 互补流 -> 使用 LocalUncertaintyFilter (局部标准差) 剔除上采样噪声。
    """

    def __init__(self, in_channels, reduction=16):
        super(RCDF_v2, self).__init__()

        # --- 1. 预处理 ---
        self.conv_align = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            # nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        # --- 2. 语义引导 (保持原 RCDF 优秀设计) ---
        self.sem_guide = SEBlock(in_channels, reduction=reduction)

        # --- 3. 区域解耦 ---
        self.spatial_att_high = SpatialAttention()
        self.spatial_att_low = SpatialAttention()

        # --- 4. 双流增强 (核心替换) ---

        # Stream A: 共振流 (主体)
        self.resonance_anchor = nn.Sequential(
            # nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=2, dilation=2, groups=in_channels),
            # nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=1)
        )

        # Stream B: 互补流 (细节)
        # 用不确定性过滤噪声
        self.uncertainty_filter = LocalUncertaintyFilter(in_channels)

        # --- 5. 最终融合 ---
        self.final_fusion = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, f_low, f_high):
        # 0. 对齐
        f_high_up = F.interpolate(f_high, size=f_low.shape[2:], mode='bilinear', align_corners=True)
        f_high_up = self.conv_align(f_high_up)

        # 1. 语义唤醒
        sem_weights = self.sem_guide(f_high_up)
        f_low_reactivated = f_low * (1 + sem_weights)

        f_sum = f_high_up + f_low_reactivated

        # 2. 计算掩码
        sa_high = self.spatial_att_high(f_high_up)
        sa_low = self.spatial_att_low(f_low_reactivated)

        # AND Gate (共振)
        mask_res = sa_high * sa_low
        # XOR Gate (互补)
        mask_comp = torch.abs(sa_high - sa_low)

        # =======================================================
        # Step 3: 不确定性感知双流增强
        # =======================================================

        # --- Stream A: 共振锚定 ---
        feat_res_in = f_sum * mask_res
        feat_res_out = self.resonance_anchor(feat_res_in)

        # --- Stream B: 不确定性过滤 ---
        feat_comp_in = f_sum * mask_comp
        feat_comp_out = self.uncertainty_filter(feat_comp_in)

        # =======================================================
        # Step 4: 融合
        # =======================================================
        f_enhanced = feat_res_out + feat_comp_out

        return self.final_fusion(f_enhanced) + f_low_reactivated




@NECKS.register_module()
class FrequencyFPN(BaseModule):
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
        super(FrequencyFPN, self).__init__(init_cfg)
        assert isinstance(in_channels, list)
        #self.efc = nn.ModuleList(RCDF(256) for _ in range(len(in_channels) - 1))
        self.efc = nn.ModuleList(RCDF_v2(256) for _ in range(len(in_channels) - 1))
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
