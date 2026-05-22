from ..builder import DETECTORS
from .gfre_two_stage import GFRETwoStageDetector


@DETECTORS.register_module()
class GFRECascadeRCNN(GFRETwoStageDetector):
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
                 pretrained=None,
                 init_cfg=None):
        super(GFRECascadeRCNN, self).__init__(
            backbone=backbone,
            neck=neck,
            rpn_head=rpn_head,
            roi_head=roi_head,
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

    def show_result(self, data, result, **kwargs):
        """Show prediction results of the detector.

        Args:
            data (str or np.ndarray): Image filename or loaded image.
            result (Tensor or tuple): The results to draw over `img`
                bbox_result or (bbox_result, segm_result).

        Returns:
            np.ndarray: The image with bboxes drawn on it.
        """
        if self.with_mask:
            ms_bbox_result, ms_segm_result = result
            if isinstance(ms_bbox_result, dict):
                result = (ms_bbox_result['ensemble'],
                          ms_segm_result['ensemble'])
        else:
            if isinstance(result, dict):
                result = result['ensemble']
        return super(GFRECascadeRCNN, self).show_result(data, result, **kwargs)
