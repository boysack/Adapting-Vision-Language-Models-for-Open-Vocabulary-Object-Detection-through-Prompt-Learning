import itertools
import numpy as np
from tabulate import tabulate
from pycocotools.cocoeval import COCOeval
import logging

class CustomCOCOeval(COCOeval):
    def __init__(self, cocoGt=None, cocoDt=None, iouType='segm'):
        super().__init__(cocoGt=cocoGt, cocoDt=cocoDt, iouType=iouType)
        self._logger = logging.getLogger(__name__)
        self.iou_type = iouType # just to work properly
    
    def _derive_coco_results(self, class_names=None):
        """
        Derive evaluation metrics from COCOeval results.

        Args:
            coco_eval: COCOeval object containing evaluation results
            class_names: List of category names for per-category metrics

        Returns:
            dict: Results including:
                - Overall metrics (AP, AP50, AP75, APs, APm, APl)
                - Per-category AP if class_names provided
        """
        iou_type = self.iou_type
        metrics = {
            "bbox": ["AP", "AP50", "AP75", "APs", "APm", "APl"],
            "segm": ["AP", "AP50", "AP75", "APs", "APm", "APl"],
        }[iou_type]

        # the standard metrics
        results = {
            metric: float(self.stats[idx] * 100 if self.stats[idx] >= 0 else "nan")
            for idx, metric in enumerate(metrics)
        }
        self._logger.info("Evaluation results for {}: \n".format(iou_type) + create_small_table(results))
        if not np.isfinite(sum(results.values())):
            self._logger.info("Some metrics cannot be computed and is shown as NaN.")

        # put < 1 if you want to retrieve even for datasets that have 1 class (will be the same as the generic AP)
        if class_names is None or len(class_names) <= 1:
        #if class_names is None or len(class_names) < 1:
            return results
        # Compute per-category AP
        # from https://github.com/facebookresearch/Detectron/blob/a6a835f5b8208c45d0dce217ce9bbda915f44df7/detectron/datasets/json_dataset_evaluator.py#L222-L252 # noqa
        
        # TODO: check if its ok to do like this -> precision[:,:,0,:,:] is likely catch_all/background class (all -1) => discard it
        #precisions = self.eval["precision"]                # original one
        precisions = self.eval["precision"][:,:,1:,:,:]     # modified one
        
        # precision has dims (iou, recall, cls, area range, max dets)
        self._logger.info(f"precisions: {precisions.shape} class_names: {class_names}")

        assert len(class_names) == precisions.shape[2], (
            f"Found {len(class_names)} classes, but precision has dimension {precisions.shape[2]}"
        )

        results_per_category = []
        for idx, name in enumerate(class_names):
            # area range index 0: all area ranges
            # max dets index -1: typically 100 per image
            precision = precisions[:, :, idx, 0, -1]
            precision = precision[precision > -1]
            ap = np.mean(precision) if precision.size else float("nan")
            results_per_category.append(("{}".format(name), float(ap * 100)))


        # tabulate it
        N_COLS = min(6, len(results_per_category) * 2)
        results_flatten = list(itertools.chain(*results_per_category))
        results_2d = itertools.zip_longest(*[results_flatten[i::N_COLS] for i in range(N_COLS)])
        table = tabulate(
            results_2d,
            tablefmt="pipe",
            floatfmt=".3f",
            headers=["category", "AP"] * (N_COLS // 2),
            numalign="left",
        )
        self._logger.info("Per-category {} AP: \n".format(iou_type) + table)

        results.update({"AP-" + name: ap for name, ap in results_per_category})
        return results
    
def create_small_table(small_dict):
    """
    Create a small table using the keys of small_dict as headers. This is only
    suitable for small dictionaries.

    Args:
        small_dict (dict): a result dictionary of only a few items.

    Returns:
        str: the table as a string.
    """
    keys, values = tuple(zip(*small_dict.items()))
    table = tabulate(
        [values],
        headers=keys,
        tablefmt="pipe",
        floatfmt=".3f",
        stralign="center",
        numalign="center",
    )
    return table