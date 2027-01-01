"""CoOp and LoCoOp variants of GroundingDINO, plus the zero-shot baseline."""
from groundingdino.models.registry import MODULE_BUILD_FUNCS

# Importing these modules registers "groundingdinocoop" and "groundingdinolocoop".
from .deformable_attention import use_pytorch_if_not_compiled
from .groundingdino_coop import PostProcess, build_groundingdinocoop
from .groundingdino_locoop import build_groundingdinolocoop

use_pytorch_if_not_compiled()


def build_model(args):
    """Build the model named by `args.modelname`.

    Returns (model, criterion, postprocessors). The upstream GroundingDINO builder returns
    only the model, so the baseline gets the post-processor used by CoOp and no criterion.
    """
    assert args.modelname in MODULE_BUILD_FUNCS._module_dict
    built = MODULE_BUILD_FUNCS.get(args.modelname)(args)
    if args.modelname != "groundingdino":
        return built

    postprocessors = {
        "bbox": PostProcess(
            num_select=args.num_select,
            text_encoder_type=args.text_encoder_type,
            nms_iou_threshold=args.nms_iou_threshold,
            anno_path=args.anno_path,
        )
    }
    return built, None, postprocessors
