import torch
import torch.nn as nn
from mmdet.models.builder import HEADS
from .convfc_bbox_head import ConvFCBBoxHead


@HEADS.register_module()
class ContextAwareBBoxHead(ConvFCBBoxHead):
    """
    Context-Aware Dynamic Head for Tiny Object Detection.
    利用扩大的 RoI 特征 (Context) 动态增强原始 RoI 特征。
    """

    def __init__(self, context_ratio=2.0, **kwargs):
        super(ContextAwareBBoxHead, self).__init__(**kwargs)
        self.context_ratio = context_ratio

        # === 动态权重生成器 (Dynamic Weight Generator) ===
        # 输入: Context Feature (经过 GAP 后的向量)
        # 输出: Gamma (Scale) 和 Beta (Shift)
        # 这种设计灵感来自 AdaIN (Adaptive Instance Normalization)

        # 假设输入通道是 256
        self.context_fc = nn.Sequential(
            nn.Linear(self.in_channels, self.in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Linear(self.in_channels // 4, self.in_channels * 2),  # 输出 Gamma 和 Beta
            nn.Sigmoid()  # 归一化到 0~1 之间，使其作为门控更稳定
        )

    def forward(self, x, x_context=None):
        """
        Args:
            x (Tensor): 原始 RoI 特征 [N, 256, 7, 7]
            x_context (Tensor): 扩大版 RoI 特征 [N, 256, 7, 7]
        """
        # 1. 如果没有传入 context (比如测试阶段如果为了加速想关掉)，就退化为普通 Head
        if x_context is None:
            # 也可以在这里直接用 x 模拟 context (self-attention)，但为了论文逻辑最好传入真实的 x_context
            return super().forward(x)

        # 2. 提取全局上下文向量 (Global Context Vector)
        # [N, 256, 7, 7] -> [N, 256, 1, 1] -> [N, 256]
        ctx_vec = x_context.mean(dim=[2, 3])

        # 3. 生成动态参数
        # [N, 512]
        params = self.context_fc(ctx_vec)

        # 拆分为 Scale (Gamma) 和 Shift (Beta)
        # Gamma: [N, 256, 1, 1], Beta: [N, 256, 1, 1]
        gamma, beta = torch.split(params, self.in_channels, dim=1)
        gamma = gamma.view(-1, self.in_channels, 1, 1)
        beta = beta.view(-1, self.in_channels, 1, 1)

        # 4. 动态特征调制 (Dynamic Feature Modulation)
        # 核心公式: Y = X * (1 + Gamma) + Beta
        # 这里的 Gamma 代表上下文对某些通道的"注意力增强"，Beta 代表"背景偏置补充"
        x_enhanced = x * (1 + gamma) + beta

        # 5. 送入原本的 FC 层进行分类和回归
        return super().forward(x_enhanced)