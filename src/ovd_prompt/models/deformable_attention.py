"""Run GroundingDINO on a GPU even when its compiled operation is not available."""
from groundingdino.models.GroundingDINO import ms_deform_attn


class PyTorchDeformableAttention:
    """Same operation as the compiled MultiScaleDeformableAttnFunction, written in PyTorch.

    GroundingDINO includes this version, but uses it only on the CPU.
    """

    @staticmethod
    def apply(value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step):
        return ms_deform_attn.multi_scale_deformable_attn_pytorch(
            value, spatial_shapes.tolist(), sampling_locations, attention_weights
        )


def use_pytorch_if_not_compiled():
    if not hasattr(ms_deform_attn, "_C"):
        print("The compiled GroundingDINO operation is not available, using the PyTorch version.")
        ms_deform_attn.MultiScaleDeformableAttnFunction = PyTorchDeformableAttention
