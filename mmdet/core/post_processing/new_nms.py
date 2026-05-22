# 文件路径: mmdet/core/post_processing/hsad_nms.py
import torch


def hsad_nms(bboxes,
             scores,
             # 兼容性处理：Config 里可能会传 iou_threshold，也可能传 hsad_thr
             # 我们用 **kwargs 接收，然后手动提取
             **kwargs):
    # 1. 参数提取与兼容
    # 优先取 hsad_thr，取不到就取 iou_threshold (MMDet默认键名)
    hsad_thr = kwargs.get('hsad_thr', kwargs.get('iou_threshold', 0.5))
    score_thr = kwargs.get('score_thr', 0.0)
    max_num = kwargs.get('max_num', -1)
    lambda_val = kwargs.get('lambda_val', 1.0)

    # 2. 分数过滤
    valid_mask = scores > score_thr
    bboxes = bboxes[valid_mask]
    scores = scores[valid_mask]

    if bboxes.numel() == 0:
        return bboxes, torch.zeros(0, dtype=torch.long, device=bboxes.device)

    # 3. 按分数排序
    sorted_scores, sorted_inds = scores.sort(descending=True)
    bboxes = bboxes[sorted_inds]

    keep = []

    # 4. 预计算几何参数
    ws = (bboxes[:, 2] - bboxes[:, 0]).clamp(min=1e-6)
    hs = (bboxes[:, 3] - bboxes[:, 1]).clamp(min=1e-6)
    scales = torch.sqrt(ws * hs)
    cxs = (bboxes[:, 0] + bboxes[:, 2]) / 2
    cys = (bboxes[:, 1] + bboxes[:, 3]) / 2

    suppressed = torch.zeros(bboxes.shape[0], dtype=torch.bool, device=bboxes.device)

    # 5. 循环抑制 (Python 实现，速度稍慢但科研够用)
    for i in range(bboxes.shape[0]):
        if suppressed[i]:
            continue
        keep.append(sorted_inds[i])

        # 计算当前框与剩余框的 HSAD
        # 只比较 i 之后的框
        if i + 1 >= bboxes.shape[0]:
            break

        dist = torch.sqrt((cxs[i] - cxs[i + 1:]) ** 2 + (cys[i] - cys[i + 1:]) ** 2)

        s_current = scales[i]
        s_others = scales[i + 1:]
        h_scales = (2 * s_current * s_others) / (s_current + s_others + 1e-6)

        hsad_vals = torch.exp(-dist / (lambda_val * h_scales + 1e-6))

        # 抑制相似度过高 (HSAD > thr) 的框
        to_suppress_inds = torch.where(hsad_vals > hsad_thr)[0]

        # 映射回索引 (注意 i+1 的偏移)
        suppressed[i + 1:][to_suppress_inds] = True

        if max_num > 0 and len(keep) >= max_num:
            break

    return torch.cat([bboxes[keep], scores[keep][:, None]], dim=1), torch.tensor(keep, device=bboxes.device)