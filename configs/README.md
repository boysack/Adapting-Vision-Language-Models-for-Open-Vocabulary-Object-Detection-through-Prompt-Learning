# Configurations

All configs use GroundingDINO with a Swin-B backbone. Unless noted, they use 4 shots and 8 context tokens shared by all classes. The number of shots is set by `shots`, and the length of the learned context by `n_ctx`.

*After text* adds the learned context to the output of the text encoder; *before text* adds it to the encoder's input.

| Config | What it tests |
|---|---|
| `baseline/groundingdino_swinb.py` | Original GroundingDINO, evaluation only |
| `coop/after_text.py` | CoOp after text, separate 4-token context per class |
| `coop/after_text_csc.py` | Same, with 8 tokens per class and 201 epochs |
| `coop/before_text.py` | CoOp before text |
| `coop/{after,before}_text_cls_loss_wo_ctx.py` | Classification loss ignores the context tokens |
| `coop/{after,before}_text_cls_loss_just_ctx.py` | Classification loss uses only the context tokens |
| `coop/after_text_cls_loss_wrong.py` | The first classification loss used, kept for comparison |
| `coop/after_text_wo_bbox_giou.py` | No box losses, still used for matching |
| `coop/wo_bbox_giou.py` | No box losses, and not used for matching either |
| `coop/after_text_enc_output_tuning.py` | Tunes the text encoder output directly instead of learning a prompt |
| `locoop/after_text.py`, `locoop/before_text.py` | CoOp plus the LoCoOp regularisation loss |
| `locoop/after_text_csc_8shots.py` | LoCoOp after text, 8 shots, separate 8-token context per class. Best result; reconstructed, see the comments in the file |
| `locoop/text_enc_tuning.py` | Text encoder output tuning plus the LoCoOp loss |
