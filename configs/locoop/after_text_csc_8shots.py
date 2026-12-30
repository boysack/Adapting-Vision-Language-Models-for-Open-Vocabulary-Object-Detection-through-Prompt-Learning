# Settings of the best result in docs/results.md: LoCoOp, 8 shots, separate 8-token context per class, 38.11 mAP.
# Reconstructed from the results table, because the original config was not kept. Two settings are uncertain:
#   - locoop_weight was not recorded; the value of after_text.py is used
#   - warmup_epochs was recorded as 1, while after_text.py uses 10; the recorded value is used
batch_size = 4 # should be divisible by nshots
modelname = "groundingdinolocoop"
backbone = "swin_B_384_22k"
position_embedding = "sine"
pe_temperatureH = 20
pe_temperatureW = 20
return_interm_indices = [1, 2, 3]
backbone_freeze_keywords = None
enc_layers = 6
dec_layers = 6
pre_norm = False
dim_feedforward = 2048
hidden_dim = 256
#hidden_dim = 512 # <- used for n_crx > 8
dropout = 0.0
nheads = 8
num_queries = 900
query_dim = 4
num_patterns = 0
num_feature_levels = 4
enc_n_points = 4
dec_n_points = 4
two_stage_type = "standard"
two_stage_bbox_embed_share = False
two_stage_class_embed_share = False
transformer_activation = "relu"
dec_pred_bbox_embed_share = True
dn_box_noise_scale = 1.0
dn_label_noise_ratio = 0.5
dn_label_coef = 1.0
dn_bbox_coef = 1.0
embed_init_tgt = True
dn_labelbook_size = 2000
max_text_len = 256
text_encoder_type = "bert-base-uncased"
use_text_enhancer = True
use_fusion_layer = True
use_checkpoint = True
use_transformer_ckpt = True
use_text_cross_attention = True
text_dropout = 0.0
fusion_dropout = 0.0
fusion_droppath = 0.1
sub_sentence_present = True


# COPIED FROM https://github.com/longzw1997/Open-GroundingDino/blob/main/config/cfg_odvg.py

data_aug_scales = [480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800]
data_aug_max_size = 1333
data_aug_scales2_resize = [400, 500, 600]
data_aug_scales2_crop = [384, 600]
data_aug_scale_overlap = None
max_labels = 50                               # pos + neg

#backbone_freeze_keywords = None               # only for gdino backbone
#freezing everything except the prompt learner inside the training script
# TODO: configurate the freezing inside the config file to be cleaner
freeze_keywords = ['bert']                    # for whole model, e.g. ['backbone.0', 'bert'] for freeze visual encoder and text encoder
lr_backbone = 1e-05                           # specific learning rate
lr_backbone_names = ['backbone.0', 'bert']
lr_linear_proj_mult = 1e-05
lr_linear_proj_names = ['ref_point_head', 'sampling_offsets']
weight_decay = 0.0001
param_dict_type = 'ddetr_in_mmdet'
ddetr_lr_param = False
epochs = 100
#epochs = 5 # used for debugging
lr_drop = 4
save_checkpoint_interval = 1
clip_max_norm = 0.1
onecyclelr = False
multi_step_lr = False
cosine_annealing = True
lr_drop_list = [4, 8]
frozen_weights = "weights/groundingdino_swinb_cogcoor.pth"
dilation = False
pdetr3_bbox_embed_diff_each_layer = False
pdetr3_refHW = -1
random_refpoints_xy = False
fix_refpoints_hw = -1
dabdetr_yolo_like_anchor_update = False
dabdetr_deformable_encoder = False
dabdetr_deformable_decoder = False
use_deformable_box_attn = False
box_attn_type = 'roi_align'
dec_layer_number = None
decoder_layer_noise = False
dln_xy_noise = 0.2
dln_hw_noise = 0.2
add_channel_attention = False
add_pos_value = False
two_stage_pat_embed = 0
two_stage_add_query_num = 0
two_stage_learn_wh = False
two_stage_default_hw = 0.05
two_stage_keep_all_tokens = False
num_select = 300
batch_norm_type = 'FrozenBatchNorm2d'
masks = False
aux_loss = True
set_cost_class = 1.0
set_cost_bbox = 5.0
set_cost_giou = 2.0
cls_loss_coef = 2.0
bbox_loss_coef = 5.0
giou_loss_coef = 2.0
enc_loss_coef = 1.0
interm_loss_coef = 1.0
no_interm_box_loss = False
mask_loss_coef = 1.0
dice_loss_coef = 1.0
focal_alpha = 0.25
focal_gamma = 2.0
decoder_sa_type = 'sa'
matcher_type = 'HungarianMatcher'
decoder_module_seq = ['sa', 'ca', 'ffn']
nms_iou_threshold = -1
dec_pred_class_embed_share = True


match_unstable_error = True
use_ema = False
ema_decay = 0.9997
ema_epoch = 0
use_detached_boxes_dec_out = False
use_coco_eval = True
dn_scalar = 100

#lr = 0.02                                  
#lr = 0.01
#lr = 0.005
lr = 0.002     #best
#lr = 0.0001    # base learning rate

shots = 8

#n_ctx = 16
n_ctx = 8
#n_ctx = 4
#n_ctx = 1
ctx_init = ""
csc = True
prompt_learner_level = "after_text"
initialize_from_unused = True

cls_loss_without_ctx = False
cls_loss_just_ctx = False
cls_loss_wrong = False

assert sum([cls_loss_without_ctx, cls_loss_just_ctx, cls_loss_wrong]) <= 1, "Only one or none of cls_loss_without_ctx, cls_loss_just_ctx, cls_loss_wrong can be True"

# LoCoOp Regularization Parameters
# ================================
# Enable LoCoOp regularization for better out-of-distribution detection
locoop_top_k = 1                             # Exclude only the most similar class (an integer is a number of classes, not a percentage)
locoop_weight = 0.25                         # Weight for LoCoOp regularization term (applied inside loss function) - REDUCED
locoop_loss_coef = 1.0                       # Coefficient for LoCoOp loss in total loss computation - DISABLED FOR BASELINE


# Text encoder tuning (alternative to prompt learning)
text_enc_tuning = False                       # If True, tune text encoder features directly instead of prompt learning


model_desc = (
    f"{modelname}-"
    f"{backbone}-"
    f"{text_encoder_type}-"
    f"lr_{str(lr).split('.')[-1]}-"
    f"shots_{shots}-"
    f"{'cs' if csc else 'u'}ctx_{'str_init' if ctx_init else str(n_ctx)}-"
    f"{prompt_learner_level}"
    f"{'-cls_loss_wo_ctx' if cls_loss_without_ctx else ''}"
    f"{'-cls_loss_just_ctx' if cls_loss_just_ctx else ''}"
    f"{'-cls_loss_wrong' if cls_loss_wrong else ''}"
    f"{'-wo_bbox_giou' if bbox_loss_coef == 0 and giou_loss_coef == 0 else '-wo_bbox' if bbox_loss_coef == 0 else '-wo_giou' if giou_loss_coef == 0 else ''}"
    f"{'-locoop_k' + str(locoop_top_k) if locoop_loss_coef > 0 else ''}"
    f"{'-text_enc_tuning' if text_enc_tuning else ''}"
)

unfreeze_keywords = ["prompt_learner", "ctx", "learnable_parameter_wrapper"]
warmup_epochs = 1

eval_log_step = 1

# Configuration validation
# ========================
if text_enc_tuning and (cls_loss_without_ctx or cls_loss_just_ctx):
    print("Warning: text_enc_tuning is enabled, cls_loss configurations may not work as expected")

if locoop_loss_coef <= 0:
    print("Warning: LoCoOp regularization is disabled (locoop_loss_coef <= 0)")

# Recommended LoCoOp parameter combinations:
# - For strong regularization: locoop_top_k=0.5, locoop_weight=0.2, locoop_loss_coef=1.0
# - For moderate regularization: locoop_top_k=0.4, locoop_weight=0.1, locoop_loss_coef=1.0  (default)
# - For weak regularization: locoop_top_k=0.3, locoop_weight=0.05, locoop_loss_coef=0.5
# - For fixed number (legacy): locoop_top_k=3 (integer), will be bounded by num_classes