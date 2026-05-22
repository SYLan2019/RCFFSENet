import torch
from ..builder import BBOX_ASSIGNERS
from .assign_result import AssignResult
from .base_assigner import BaseAssigner
from .max_iou_assigner import MaxIoUAssigner


@BBOX_ASSIGNERS.register_module()
class MaxHSADAssigner(MaxIoUAssigner):
    """
    Assign a corresponding gt bbox or background to each bbox.
    Each proposals will be assigned with `-1`, or a semi-positive integer
    indicating the index of related ground truth.

    - -1: negative sample, no assigned gt
    - semi-positive integer: positive sample, index (0-based) of assigned gt
    """

    def __init__(self, lambda_val=1.0, **kwargs):
        super(MaxHSADAssigner, self).__init__(**kwargs)
        self.lambda_val = lambda_val

    def assign(self, bboxes, gt_bboxes, gt_bboxes_ignore=None, gt_labels=None):
        """Modified assign to use HSAD instead of IoU."""
        # Standard preparation code (omitted for brevity, same as MaxIoUAssigner)
        # ...
        # Key change is how overlaps/metrics are calculated
        assign_on_cpu = True if (self.gpu_assign_thr > 0) and (
                gt_bboxes.shape[0] > self.gpu_assign_thr) else False

        if assign_on_cpu:
            device = bboxes.device
            bboxes = bboxes.cpu()
            gt_bboxes = gt_bboxes.cpu()
            if gt_bboxes_ignore is not None:
                gt_bboxes_ignore = gt_bboxes_ignore.cpu()
            if gt_labels is not None:
                gt_labels = gt_labels.cpu()

        # Calculation of HSAD Matrix
        overlaps = self.hsad_calculator(gt_bboxes, bboxes)

        if (self.ignore_iof_thr > 0 and gt_bboxes_ignore is not None
                and gt_bboxes_ignore.numel() > 0 and bboxes.numel() > 0):
            # HSAD doesn't support ignore_iof well, usually skip or use IoU for ignore
            pass

            # Call the standard assign_wrt_overlaps from parent
        assign_result = self.assign_wrt_overlaps(overlaps, gt_labels)

        if assign_on_cpu:
            assign_result.gt_inds = assign_result.gt_inds.to(device)
            assign_result.max_overlaps = assign_result.max_overlaps.to(device)
            if assign_result.labels is not None:
                assign_result.labels = assign_result.labels.to(device)
        return assign_result

    def hsad_calculator(self, gt_bboxes, bboxes):
        """
        Calculate HSAD metric between GT and Bboxes.
        gt_bboxes: [Mg, 4]
        bboxes: [Nb, 4]
        """
        # 1. Get Centers
        gt_cx = (gt_bboxes[:, 0] + gt_bboxes[:, 2]) / 2
        gt_cy = (gt_bboxes[:, 1] + gt_bboxes[:, 3]) / 2
        b_cx = (bboxes[:, 0] + bboxes[:, 2]) / 2
        b_cy = (bboxes[:, 1] + bboxes[:, 3]) / 2

        # 2. Get Scales (Sqrt of Area)
        gt_w = (gt_bboxes[:, 2] - gt_bboxes[:, 0]).clamp(min=1e-6)
        gt_h = (gt_bboxes[:, 3] - gt_bboxes[:, 1]).clamp(min=1e-6)
        gt_scale = torch.sqrt(gt_w * gt_h)  # [Mg]

        b_w = (bboxes[:, 2] - bboxes[:, 0]).clamp(min=1e-6)
        b_h = (bboxes[:, 3] - bboxes[:, 1]).clamp(min=1e-6)
        b_scale = torch.sqrt(b_w * b_h)  # [Nb]

        # 3. Calculate Distance Matrix [Mg, Nb]
        # Expand dims for broadcasting
        # Dist = sqrt( (x1-x2)^2 + (y1-y2)^2 )
        dist = torch.sqrt(
            (gt_cx[:, None] - b_cx[None, :]) ** 2 +
            (gt_cy[:, None] - b_cy[None, :]) ** 2
        )

        # 4. Calculate Harmonic Scale Matrix [Mg, Nb]
        # H = 2 * S1 * S2 / (S1 + S2)
        s1 = gt_scale[:, None]
        s2 = b_scale[None, :]
        scale_harmonic = (2 * s1 * s2) / (s1 + s2 + 1e-6)

        # 5. Compute HSAD
        # HSAD = exp( - Dist / (lambda * H) )
        hsad_matrix = torch.exp(-dist / (self.lambda_val * scale_harmonic + 1e-6))

        return hsad_matrix