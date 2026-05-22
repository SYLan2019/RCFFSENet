from ..builder import DETECTORS
from .dgr_two_stage import DGRTwoStageDetector


@DETECTORS.register_module()
class DGRFasterRCNN(DGRTwoStageDetector):
    """DGR enhanced Faster R-CNN implementation.

    This class extends Faster R-CNN with DGR capabilities for improved detection performance.
    """

    def __init__(self,
                 backbone,
                 rpn_head,
                 roi_head,
                 train_cfg,
                 test_cfg,
                 neck=None,
                 dgr_head=None,  # 新增DGR头部参数
                 pretrained=None,
                 init_cfg=None):
        super(DGRFasterRCNN, self).__init__(
            backbone=backbone,
            neck=neck,
            rpn_head=rpn_head,
            roi_head=roi_head,
            dgr_head=dgr_head,  # 传递DGR头部配置
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            pretrained=pretrained,
            init_cfg=init_cfg)

    def forward_train(self, img, img_metas, gt_bboxes, gt_labels, 
                     gt_bboxes_ignore=None, gt_masks=None, proposals=None, **kwargs):
        """Enhanced training forward with DGR."""
        return super().forward_train(
            img=img,
            img_metas=img_metas,
            gt_bboxes=gt_bboxes,
            gt_labels=gt_labels,
            gt_bboxes_ignore=gt_bboxes_ignore,
            gt_masks=gt_masks,
            proposals=proposals,
            **kwargs)

    def simple_test(self, img, img_metas, proposals=None, rescale=False):
        """Enhanced testing with DGR refinement."""
        return super().simple_test(
            img=img,
            img_metas=img_metas,
            proposals=proposals,
            rescale=rescale)