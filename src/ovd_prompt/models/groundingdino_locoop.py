# ------------------------------------------------------------------------
# Grounding DINO
# url: https://github.com/IDEA-Research/GroundingDINO
# Copyright (c) 2023 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Conditional DETR model and criterion classes.
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------

import copy
import os
from typing import List

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops.boxes import nms
from transformers import AutoTokenizer, BertModel, BertTokenizer, RobertaModel, RobertaTokenizerFast

from ovd_prompt.checkpoints import load_checkpoint
from ovd_prompt.third_party.open_groundingdino.matcher import build_matcher
from groundingdino.util import box_ops, get_tokenlizer
from groundingdino.util.misc import (
    NestedTensor,
    accuracy,
    get_world_size,
    interpolate,
    inverse_sigmoid,
    is_dist_avail_and_initialized,
    nested_tensor_from_tensor_list,
)
from groundingdino.util.utils import clean_state_dict, get_phrases_from_posmap
from groundingdino.util.visualizer import COCOVisualizer
from groundingdino.util.vl_utils import create_positive_map_from_span
from pycocotools.coco import COCO

from groundingdino.models.registry import MODULE_BUILD_FUNCS
from groundingdino.models.GroundingDINO.backbone import build_backbone
from groundingdino.models.GroundingDINO.bertwarper import (
    BertModelWarper,
    generate_masks_with_special_tokens,
    generate_masks_with_special_tokens_and_transfer_map,
)

from groundingdino.models.GroundingDINO.transformer import build_transformer
from groundingdino.models.GroundingDINO.utils import MLP, ContrastiveEmbed, sigmoid_focal_loss

PROMPT_LEARNER_LEVEL_DICT = ["after_text", "before_text"]

class GroundingDINOLoCoOp(nn.Module):
    """This is the Cross-Attention Detector module that performs object detection"""

    def __init__(
        self,
        backbone,
        transformer,
        num_queries,
        aux_loss=False,
        iter_update=False,
        query_dim=2,
        num_feature_levels=1,
        nheads=8,
        # two stage
        two_stage_type="no",  # ['no', 'standard']
        dec_pred_bbox_embed_share=True,
        two_stage_class_embed_share=True,
        two_stage_bbox_embed_share=True,
        num_patterns=0,
        dn_number=100,
        dn_box_noise_scale=0.4,
        dn_label_noise_ratio=0.5,
        dn_labelbook_size=100,
        text_encoder_type="bert-base-uncased",
        sub_sentence_present=True,
        max_text_len=256,

        # CoOp parameters
        n_ctx=4,
        ctx_init="",
        csc=False,   # class-specific context
        n_cls=None,
        prompt_learner_level="before_text",
        initialize_from_unused=True,

        # loss setup
        cls_loss_without_ctx = False,
        cls_loss_just_ctx = False,
        cls_loss_wrong = False,

        # is detection
        is_detection = True,

        # encoder features training
        text_enc_tuning = None
    ):
        """Initializes the model.
        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         Conditional DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        self.hidden_dim = hidden_dim = transformer.d_model
        self.num_feature_levels = num_feature_levels
        self.nheads = nheads
        self.max_text_len = 256
        self.sub_sentence_present = sub_sentence_present

        # setting query dim
        self.query_dim = query_dim
        assert query_dim == 4

        # for dn training
        self.num_patterns = num_patterns
        self.dn_number = dn_number
        self.dn_box_noise_scale = dn_box_noise_scale
        self.dn_label_noise_ratio = dn_label_noise_ratio
        self.dn_labelbook_size = dn_labelbook_size

        # to use just a forward pass for detection task
        self.is_detection = is_detection

        # bert
        self.tokenizer = get_tokenlizer.get_tokenlizer(text_encoder_type)
        self.bert = get_tokenlizer.get_pretrained_language_model(text_encoder_type)
        self.bert.pooler.dense.weight.requires_grad_(False)
        self.bert.pooler.dense.bias.requires_grad_(False)

        # special tokens
        self.specical_tokens = self.tokenizer.convert_tokens_to_ids(["[CLS]", "[SEP]", ".", "?"])
        # add learnable special tokens to correctly tokenize the captions
        special_tokens = {"additional_special_tokens": [f"[unused{i}]" for i in range(999)]}
        self.tokenizer.add_special_tokens(special_tokens)
        
        self.bert = BertModelWarper(bert_model=self.bert)
        
        self.feat_map = nn.Linear(self.bert.config.hidden_size, self.hidden_dim, bias=True)
        nn.init.constant_(self.feat_map.bias.data, 0)
        nn.init.xavier_uniform_(self.feat_map.weight.data)
        # freeze

        # loss setup parameters
        self.cls_loss_without_ctx = cls_loss_without_ctx
        self.cls_loss_just_ctx = cls_loss_just_ctx
        self.cls_loss_wrong = cls_loss_wrong

        # CoOp module
        self.n_ctx = n_ctx
        self.ctx_init = ctx_init
        self.csc = csc
        self.n_cls = n_cls
        self.prompt_learner_level = prompt_learner_level
        self.ctx_dim = ctx_dim = self.bert.config.hidden_size if prompt_learner_level == "before_text" else self.hidden_dim

        # encoder features training
        self.text_enc_tuning = text_enc_tuning
        self.prompt_learner = None
        self.learnable_parameter_wrapper = None
        self.to_load = None

        if self.text_enc_tuning == True:
            self.learnable_parameter_wrapper = LearnableParameterWrapper()
            self.to_load = self.learnable_parameter_wrapper
        else:
            self.prompt_learner = PromptLearner(n_ctx, ctx_dim, prompt_learner_level, ctx_init, self.tokenizer, self.bert.embeddings, csc=csc, n_cls=n_cls, initialize_from_unused=initialize_from_unused)
            self.to_load = self.prompt_learner

        # prepare input projection layers
        if num_feature_levels > 1:
            num_backbone_outs = len(backbone.num_channels)
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = backbone.num_channels[_]
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                )
            for _ in range(num_feature_levels - num_backbone_outs):
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                )
                in_channels = hidden_dim
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            assert two_stage_type == "no", "two_stage_type should be no if num_feature_levels=1 !!!"
            self.input_proj = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(backbone.num_channels[-1], hidden_dim, kernel_size=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                ]
            )

        self.backbone = backbone
        self.aux_loss = aux_loss
        self.box_pred_damping = box_pred_damping = None

        self.iter_update = iter_update
        assert iter_update, "Why not iter_update?"

        # prepare pred layers
        self.dec_pred_bbox_embed_share = dec_pred_bbox_embed_share
        # prepare class & box embed
        _class_embed = ContrastiveEmbed()

        _bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        nn.init.constant_(_bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(_bbox_embed.layers[-1].bias.data, 0)

        if dec_pred_bbox_embed_share:
            box_embed_layerlist = [_bbox_embed for i in range(transformer.num_decoder_layers)]
        else:
            box_embed_layerlist = [
                copy.deepcopy(_bbox_embed) for i in range(transformer.num_decoder_layers)
            ]
        class_embed_layerlist = [_class_embed for i in range(transformer.num_decoder_layers)]
        self.bbox_embed = nn.ModuleList(box_embed_layerlist)
        self.class_embed = nn.ModuleList(class_embed_layerlist)
        self.transformer.decoder.bbox_embed = self.bbox_embed
        self.transformer.decoder.class_embed = self.class_embed

        # two stage
        self.two_stage_type = two_stage_type
        assert two_stage_type in ["no", "standard"], "unknown param {} of two_stage_type".format(
            two_stage_type
        )
        if two_stage_type != "no":
            if two_stage_bbox_embed_share:
                assert dec_pred_bbox_embed_share
                self.transformer.enc_out_bbox_embed = _bbox_embed
            else:
                self.transformer.enc_out_bbox_embed = copy.deepcopy(_bbox_embed)

            if two_stage_class_embed_share:
                assert dec_pred_bbox_embed_share
                self.transformer.enc_out_class_embed = _class_embed
            else:
                self.transformer.enc_out_class_embed = copy.deepcopy(_class_embed)

            self.refpoint_embed = None

        self._reset_parameters()

    def _reset_parameters(self):
        # init input_proj
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

    def set_image_tensor(self, samples: NestedTensor):
        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)
        self.features, self.poss = self.backbone(samples)

    def unset_image_tensor(self):
        if hasattr(self, 'features'):
            del self.features
        if hasattr(self,'poss'):
            del self.poss 

    def set_image_features(self, features , poss):
        self.features = features
        self.poss = poss

    def init_ref_points(self, use_num_queries):
        self.refpoint_embed = nn.Embedding(use_num_queries, self.query_dim)

    def init_modules(self, captions=None):
        if self.prompt_learner:
            pass
        elif self.learnable_parameter_wrapper and captions:
            # to test
            """ 
            init_normal = nn.init.normal_(torch.zeros((16,256)), std=0.02)
            if torch.cuda.is_available():
                self.to("cuda")
                init_normal.to("cuda")
            self.learnable_parameter_wrapper.init_parameters(init_normal)
            """
            if self.prompt_learner_level == "after_text":
                # initialize parameters
                self.text_forward_after(captions, captions) # device="cuda", take care
            elif self.prompt_learner_level == "before_text":
                self.text_forward_before(captions)
            else:
                raise ValueError(f"Unknown prompt_learner_level. Choose among {PROMPT_LEARNER_LEVEL_DICT}")
            
            self.n_ctx = 0
        else:
            raise ValueError("Unknown modules initialization.")

    def forward(self, samples: NestedTensor, targets: List = None, **kw):
        """The forward expects a NestedTensor, which consists of:
           - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
           - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels

        It returns a dict with the following elements:
           - "pred_logits": the classification logits (including no-object) for all queries.
                            Shape= [batch_size x num_queries x num_classes]
           - "pred_boxes": The normalized boxes coordinates for all queries, represented as
                           (center_x, center_y, width, height). These values are normalized in [0, 1],
                           relative to the size of each individual image (disregarding possible padding).
                           See PostProcess for information on how to retrieve the unnormalized bounding box.
           - "aux_outputs": Optional, only returned when auxilary losses are activated. It is a list of
                            dictionnaries containing the two above keys for each decoder layer.
        """
        if targets is None:
            captions = kw["captions"]
        else:
            captions = [t["caption"] for t in targets]

        _, text_dict = self.text_forward(captions, device=samples.device)

        # import ipdb; ipdb.set_trace()
        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)
        if not hasattr(self, 'features') or not hasattr(self, 'poss'):
            self.set_image_tensor(samples)

        srcs = []
        masks = []
        for l, feat in enumerate(self.features):
            src, mask = feat.decompose()
            srcs.append(self.input_proj[l](src))
            masks.append(mask)
            assert mask is not None
        if self.num_feature_levels > len(srcs):
            _len_srcs = len(srcs)
            for l in range(_len_srcs, self.num_feature_levels):
                if l == _len_srcs:
                    src = self.input_proj[l](self.features[-1].tensors)
                else:
                    src = self.input_proj[l](srcs[-1])
                m = samples.mask
                mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                srcs.append(src)
                masks.append(mask)
                self.poss.append(pos_l)

        input_query_bbox = input_query_label = attn_mask = dn_meta = None
        hs, reference, hs_enc, ref_enc, init_box_proposal = self.transformer(
            srcs, masks, input_query_bbox, self.poss, input_query_label, attn_mask, text_dict
        )

        # deformable-detr-like anchor update
        outputs_coord_list = []
        for dec_lid, (layer_ref_sig, layer_bbox_embed, layer_hs) in enumerate(
            zip(reference[:-1], self.bbox_embed, hs)
        ):
            layer_delta_unsig = layer_bbox_embed(layer_hs)
            layer_outputs_unsig = layer_delta_unsig + inverse_sigmoid(layer_ref_sig)
            layer_outputs_unsig = layer_outputs_unsig.sigmoid()
            outputs_coord_list.append(layer_outputs_unsig)
        outputs_coord_list = torch.stack(outputs_coord_list)

        # output
        outputs_class = torch.stack(
            [
                layer_cls_embed(layer_hs, text_dict)
                for layer_cls_embed, layer_hs in zip(self.class_embed, hs)
            ]
        )
        out = {"pred_logits": outputs_class[-1], "pred_boxes": outputs_coord_list[-1]}

        # TODO: locoop -> OOD-regularization has to be applied to calculate the loss

        # from Open-GroundinDINO

        # Used to calculate losses
        bs, len_td = text_dict['text_token_mask'].shape
        out['text_mask']=torch.zeros(bs, self.max_text_len, dtype=torch.bool).to(
            samples.device
        )
        for b in range(bs):
            for j in range(len_td):
                if text_dict['text_token_mask'][b][j] == True:
                    out['text_mask'][b][j] = True

        # Pass similarity information for LoCoOp regularization
        if 'mem_text_sim_levels' in text_dict:
            out['mem_text_sim_levels'] = text_dict['mem_text_sim_levels']
        if 'mem_spatial_shapes' in text_dict:
            out['mem_spatial_shapes'] = text_dict['mem_spatial_shapes']
        if 'mem_mask_levels' in text_dict:
            out['mem_mask_levels'] = text_dict['mem_mask_levels']
        if 'mem_original_text_len' in text_dict:
            out['mem_original_text_len'] = text_dict['mem_original_text_len']

        # for intermediate outputs
        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(outputs_class, outputs_coord_list)
        # # for encoder output
        if hs_enc is not None:
            # prepare intermediate outputs
            interm_coord = ref_enc[-1]
            interm_class = self.transformer.enc_out_class_embed(hs_enc[-1], text_dict)
            out['interm_outputs'] = {'pred_logits': interm_class, 'pred_boxes': interm_coord}
            out['interm_outputs_for_matching_pre'] = {'pred_logits': interm_class, 'pred_boxes': init_box_proposal}

        ######
        #out['token'] = tokenized # useless, since outside is reassigned to deal with the loss configurations

        unset_image_tensor = kw.get('unset_image_tensor', True)
        if unset_image_tensor:
            self.unset_image_tensor() ## If necessary
        
        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [
            {"pred_logits": a, "pred_boxes": b}
            for a, b in zip(outputs_class[:-1], outputs_coord[:-1])
        ]
    
    def add_ctx_tokens_to_captions(self, captions):
        new_captions = []
        for cap in captions:
            words = [w.strip() for w in cap.split(" .") if w.strip()]
            new_words = [
                (" ".join([f"[unused{i}]" for i in range(self.n_ctx*i, self.n_ctx*(i+1))]) if self.csc else " ".join([f"[unused{i}]" for i in range(self.n_ctx)])) + " " + w + " ."
                for i, w in enumerate(words)
            ]
            new_caption = (" ".join(new_words))
            new_captions.append(new_caption)
        return new_captions

    def add_ctx_tokens_to_cat_list(self, category_list):
        """
        category_list: list of list of category names, shape [batch_size, num_categories]
        Returns: list of lists, each inner list contains category names with context tokens added before each category
        """
        new_category_lists = []
        for categories in category_list:
            new_words = [
                (" ".join([f"[unused{i}]" for i in range(self.n_ctx*i, self.n_ctx*(i+1))]) if self.csc else " ".join([f"[unused{i}]" for i in range(self.n_ctx)])) + " " + cat
                for i, cat in enumerate(categories)
            ]
            new_category_lists.append(new_words)
        return new_category_lists

    def add_ctx_tokens_to_both(self, captions, category_list):
        """
        captions: list of captions, each caption is a string with context tokens added before each category
        category_list: list of list of category names, shape [batch_size, num_categories]
        Returns: list of lists, each inner list contains category names with context tokens added before each category
        """
        new_captions = self.add_ctx_tokens_to_captions(captions)
        new_category_list = self.add_ctx_tokens_to_cat_list(category_list)
        return new_captions, new_category_list

    def prepare_for_encoder(self, captions, device="cuda"):
        """ 
        Prepares tokenized inputs and attention masks for the encoder from the given captions.
        Handles special tokens, context tokens, and truncates to max text length if necessary. 
        """
        tokenized = self.tokenizer(captions, padding="longest", return_tensors="pt").to(device)
        
        (
            text_self_attention_masks,
            position_ids,
            cate_to_token_mask_list,
        ) = generate_masks_with_special_tokens_and_transfer_map( # tokenizer not used
            tokenized, self.specical_tokens, self.tokenizer
        )

        if text_self_attention_masks.shape[1] > self.max_text_len:
            text_self_attention_masks = text_self_attention_masks[
                :, : self.max_text_len, : self.max_text_len
            ]
            position_ids = position_ids[:, : self.max_text_len]
            tokenized["input_ids"] = tokenized["input_ids"][:, : self.max_text_len]
            tokenized["attention_mask"] = tokenized["attention_mask"][:, : self.max_text_len]
            tokenized["token_type_ids"] = tokenized["token_type_ids"][:, : self.max_text_len]

        # extract text embeddings
        if self.sub_sentence_present:
            tokenized_for_encoder = {k: v for k, v in tokenized.items() if k != "attention_mask"}
            tokenized_for_encoder["attention_mask"] = text_self_attention_masks
            tokenized_for_encoder["position_ids"] = position_ids
        else:
            # import ipdb; ipdb.set_trace()
            tokenized_for_encoder = tokenized

        return tokenized, tokenized_for_encoder

    def prepare_text_dict(self, tokenized, tokenized_for_encoder, encoded_text):
        text_token_mask = tokenized.attention_mask.bool()  # bs, 195
        text_self_attention_masks = tokenized_for_encoder["attention_mask"]
        position_ids = tokenized_for_encoder["position_ids"]
        # text_token_mask: True for nomask, False for mask
        # text_self_attention_masks: True for nomask, False for mask

        if encoded_text.shape[1] > self.max_text_len:
            encoded_text = encoded_text[:, : self.max_text_len, :]
            text_token_mask = text_token_mask[:, : self.max_text_len]
            position_ids = position_ids[:, : self.max_text_len]
            text_self_attention_masks = text_self_attention_masks[
                :, : self.max_text_len, : self.max_text_len
            ]

        text_dict = {
            "encoded_text": encoded_text,  # bs, 195, d_model
            "text_token_mask": text_token_mask,  # bs, 195
            "position_ids": position_ids,  # bs, 195
            "text_self_attention_masks": text_self_attention_masks,  # bs, 195,195
        }

        return text_dict

    def text_forward_after(self, captions, orig_captions, device="cuda"):
        """
        Processes text inputs after the BERT encoder, optionally applying prompt enhancement.
        This function prepares tokenized inputs, runs them through BERT (optionally with context tokens removed),
        applies prompt enhancement, and returns both the tokenized inputs and a dictionary of processed text features.
        Used when prompt learning is applied after the text encoder.
        """
        tokenized, tokenized_for_encoder = self.prepare_for_encoder(captions, device=device)

        # if text features previously set
        if self.text_enc_tuning and self.learnable_parameter_wrapper and self.learnable_parameter_wrapper.is_initialized:
            text_dict = self.prepare_text_dict(tokenized, tokenized_for_encoder, self.learnable_parameter_wrapper(len(captions)))
            return tokenized, text_dict
        
        # use the original caption for the bert layer to not influence forward pass with the context
        _, orig_tokenized_for_encoder = self.prepare_for_encoder(orig_captions, device)
        # collapse batch_size
        if self.is_detection:
            batch_size = orig_tokenized_for_encoder["input_ids"].shape[0]
            orig_tokenized_for_encoder = self.collapse_dict_batch_size(orig_tokenized_for_encoder, batch_size)

        bert_output = self.bert(**orig_tokenized_for_encoder)
        encoded_text = self.feat_map(bert_output["last_hidden_state"])  # bs, 195, d_model
        encoded_text = self.prompt_enhancing(encoded_text, orig_tokenized_for_encoder["position_ids"], add_ctx = True)
    
        # recreate the batch_size if necessary
        if self.is_detection:
            encoded_text = encoded_text.expand(batch_size, -1, -1).contiguous() # bs, 195, d_model

        text_dict = self.prepare_text_dict(tokenized, tokenized_for_encoder, encoded_text)
        
        # tokenized/one_hot_token, text_dict
        return tokenized, text_dict

    def text_forward_before(self, captions, device="cuda"):
        """
        Processes text inputs before the BERT encoder, applying prompt enhancement at the embedding level.
        This function prepares tokenized inputs, obtains word embeddings, applies prompt enhancement (e.g., context tokens),
        and then passes the enhanced embeddings through BERT and a feature mapping layer. Returns both the tokenized inputs
        and a dictionary of processed text features. Used when prompt learning is applied before the text encoder.
        """
        tokenized, tokenized_for_encoder = self.prepare_for_encoder(captions, device=device)
        
        if self.text_enc_tuning and self.learnable_parameter_wrapper and self.learnable_parameter_wrapper.is_initialized:
            raw_embeddings = self.learnable_parameter_wrapper.get_parameters(batch_size=len(captions))
        else:
            raw_embeddings = self.bert.embeddings.word_embeddings(tokenized_for_encoder["input_ids"])
        
        if self.is_detection:
            batch_size = tokenized_for_encoder["input_ids"].shape[0]
            tokenized_for_encoder = self.collapse_dict_batch_size(tokenized_for_encoder, batch_size)
        
        raw_embeddings = self.prompt_enhancing(raw_embeddings, tokenized_for_encoder["position_ids"])
        bert_input = {k: v for k, v in tokenized_for_encoder.items() if k != "input_ids"}
        bert_input["inputs_embeds"] = raw_embeddings
        bert_output = self.bert(**bert_input)
        encoded_text = self.feat_map(bert_output["last_hidden_state"])  # bs, 195, d_model
        
        # recreate the batch_size if necessary
        if self.is_detection:
            encoded_text = encoded_text.expand(batch_size, -1, -1).contiguous() # bs, 195, d_model
            tokenized_for_encoder = self.expand_dict_batch_size(tokenized_for_encoder, batch_size)

        text_dict = self.prepare_text_dict(tokenized, tokenized_for_encoder, encoded_text)

        return tokenized, text_dict

    def prompt_enhancing(self, prompts, position_ids, add_ctx = False):
        # if we're not training embeddings directly, perform context learning as usual
        if not self.text_enc_tuning and self.prompt_learner:
            enhanced_prompts = self.prompt_learner(prompts, position_ids, add_ctx = add_ctx)

        # else, save the enhanced_prompts as a parameter to learn
        elif self.text_enc_tuning:
            if not self.learnable_parameter_wrapper.is_initialized:
                self.learnable_parameter_wrapper.init_parameters(prompts)
            enhanced_prompts = self.learnable_parameter_wrapper()
        else:
            raise RuntimeError("Invalid configuration: neither text_enc_tuning nor prompt_learner is set.")
        return enhanced_prompts

    def text_forward(self, captions, device="cuda"):
        if self.text_enc_tuning:
            self.bert.eval() # set to eval to ignore regularization techniques etc.
        if self.prompt_learner is None: # and other..
            # TODO: implement normal forward
            pass
        
        orig_captions = captions
        # TODO: maybe inside each 
        captions = self.add_ctx_tokens_to_captions(orig_captions)

        if self.prompt_learner_level == "after_text":
            return self.text_forward_after(captions, orig_captions, device=device)
        elif self.prompt_learner_level == "before_text":
            # TODO: to fix: inside the captions, if text_enc_tuning, must be passed without any context => if text_enc_tuning, put the n_ctx = 0 (check if works)
            return self.text_forward_before(captions, device=device)
        else:
            raise ValueError(f"Unknown prompt_learner_level. Choose among {PROMPT_LEARNER_LEVEL_DICT}")

    def collapse_dict_batch_size(self, dict, batch_size):
        single_batch_dict = {}
        for k, v in dict.items():
            if isinstance(v, torch.Tensor) and v.dim() > 1:
                single_batch_dict[k] = v[:1]
            else:
                single_batch_dict[k] = v
        return single_batch_dict

    def expand_dict_batch_size(self, dict, batch_size):
        expanded_dict = {}
        for k, v in dict.items():
            if isinstance(v, torch.Tensor) and v.dim() > 1 and v.shape[0] == 1:
                expanded_dict[k] = v.expand(batch_size, *v.shape[1:]).contiguous()
            else:
                expanded_dict[k] = v
        return expanded_dict
    
    def get_caption_mode(self, cap_list, captions):
        label_list = [torch.arange(len(cl)) for cl in cap_list]
        
        # just considering the original class textual description
        if self.prompt_learner and self.cls_loss_without_ctx:
            captions = self.add_ctx_tokens_to_captions(captions)
        # cls loss just considering the context tokens
        elif self.prompt_learner and self.cls_loss_just_ctx:
            captions, new_cap_list = self.add_ctx_tokens_to_both(captions, cap_list)
            # TODO: make this a function
            just_ctx_cap_list = []
            for orig_b, new_b in zip(cap_list, new_cap_list):
                just_ctx_cap_list_b = []
                for orig, new in zip (orig_b, new_b):
                    # remove the first occurrence of orig in new
                    if orig and orig in new:
                        just_ctx = new.replace(orig, '', 1).strip()
                    else:
                        just_ctx = new
                    just_ctx_cap_list_b.append(just_ctx)
                just_ctx_cap_list.append(just_ctx_cap_list_b)
            cap_list = new_cap_list

        # wrong cls loss
        elif (self.prompt_learner and self.cls_loss_wrong) or self.text_enc_tuning:
            pass
        # cls loss considering both context and original class textual description (default)
        elif self.prompt_learner:
            captions, cap_list = self.add_ctx_tokens_to_both(captions, cap_list)
        else:
            raise Exception("Unrecognized configuration for the loss.")

        tokenized = self.tokenizer(captions, padding="longest", return_tensors="pt")
        return tokenized, label_list, cap_list, captions
    
    def save_module(self, checkpoint_path, epoch, optimizer, lr_scheduler, args, module_name, key_name=None, suffix=None):
        if key_name is None:
            key_name = module_name
        prompt_chk = {
            key_name: getattr(self, module_name).state_dict(),
            'epoch': epoch,
            'optimizer': optimizer.state_dict() if optimizer else None,
            'lr_scheduler': lr_scheduler.state_dict() if optimizer else None,
            'args': args,
        }
        torch.save(prompt_chk, checkpoint_path)

    def save(self, output_dir, epoch, optimizer, lr_scheduler, args, name="model", suffix=None):
        if suffix:
            checkpoint_path = os.path.join(output_dir, f'{name.split("_")[0]}_checkpoint_{suffix}.pth')
        else:
            checkpoint_path = os.path.join(output_dir, f'{name.split("_")[0]}_checkpoint{epoch:04}.pth')
        if name == "model":
            self.save_module(checkpoint_path, epoch, optimizer, lr_scheduler, args, module_name='self', key_name=name, suffix=suffix)
        else:
            self.save_module(checkpoint_path, epoch, optimizer, lr_scheduler, args, module_name=name, key_name=name, suffix=suffix)

    def load(self, checkpoint_path, name="model"):
        checkpoint = load_checkpoint(checkpoint_path)
        
        # load a pretrained model
        if name == "model":
            self.load_state_dict(clean_state_dict(checkpoint[name]), strict=False)
        # load a submodule of the model
        else:
            module = getattr(self, name) # raise Exception if not present
            module.load_state_dict(clean_state_dict(checkpoint[name.split("_")[0]]), strict=False)

    def load_resume(self, checkpoint_path, model_name="model", to_resume=["optimizer", "lr_scheduler", "epoch"], load_module=False):
        if load_module:
            if self.text_enc_tuning:
                self.learnable_parameter_wrapper.load_state_dict(clean_state_dict(checkpoint[model_name]), strict=False)
            elif self.prompt_learner:
                self.prompt_learner.load_state_dict(clean_state_dict(checkpoint[model_name]), strict=False)
            else:
                raise Exception("No module to load.")
        # load a pretrained model
        else:
            checkpoint = load_checkpoint(checkpoint_path)
            self.load_state_dict(clean_state_dict(checkpoint[model_name]), strict=False)

@MODULE_BUILD_FUNCS.registe_with_name(module_name="groundingdinolocoop")
def build_groundingdinolocoop(args):
    backbone = build_backbone(args)
    transformer = build_transformer(args)

    dn_labelbook_size = args.dn_labelbook_size
    dec_pred_bbox_embed_share = args.dec_pred_bbox_embed_share
    sub_sentence_present = args.sub_sentence_present

    model = GroundingDINOLoCoOp(
        backbone,
        transformer,
        num_queries=args.num_queries,
        aux_loss=True,
        iter_update=True,
        query_dim=4,
        num_feature_levels=args.num_feature_levels,
        nheads=args.nheads,
        dec_pred_bbox_embed_share=dec_pred_bbox_embed_share,
        two_stage_type=args.two_stage_type,
        two_stage_bbox_embed_share=args.two_stage_bbox_embed_share,
        two_stage_class_embed_share=args.two_stage_class_embed_share,
        num_patterns=args.num_patterns,
        dn_number=0,
        dn_box_noise_scale=args.dn_box_noise_scale,
        dn_label_noise_ratio=args.dn_label_noise_ratio,
        dn_labelbook_size=dn_labelbook_size,
        text_encoder_type=args.text_encoder_type,
        sub_sentence_present=sub_sentence_present,
        max_text_len=args.max_text_len,
        
        # CoOp parameters
        n_ctx=args.n_ctx,
        ctx_init=args.ctx_init,
        csc=args.csc,
        n_cls=args.n_cls,
        prompt_learner_level=args.prompt_learner_level,
        initialize_from_unused=args.initialize_from_unused,

        cls_loss_without_ctx = args.cls_loss_without_ctx,
        cls_loss_just_ctx = args.cls_loss_just_ctx,
        cls_loss_wrong = args.cls_loss_wrong,

        # tune bert output to have a baseline
        text_enc_tuning = args.text_enc_tuning if hasattr(args, "text_enc_tuning") else None
    )

    matcher = build_matcher(args)

    # prepare weight dict
    weight_dict = {'loss_ce': args.cls_loss_coef, 'loss_bbox': args.bbox_loss_coef}
    weight_dict['loss_giou'] = args.giou_loss_coef
    weight_dict['loss_locoop'] = getattr(args, 'locoop_loss_coef', .25)
    clean_weight_dict_wo_dn = copy.deepcopy(weight_dict)

    

    clean_weight_dict = copy.deepcopy(weight_dict)

    # TODO this is a hack
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({k + f'_{i}': v for k, v in clean_weight_dict.items()})
        weight_dict.update(aux_weight_dict)

    if args.two_stage_type != 'no':
        interm_weight_dict = {}
        try:
            no_interm_box_loss = args.no_interm_box_loss
        except:
            no_interm_box_loss = False
        _coeff_weight_dict = {
            'loss_ce': 1.0,
            'loss_bbox': 1.0 if not no_interm_box_loss else 0.0,
            'loss_giou': 1.0 if not no_interm_box_loss else 0.0,
            'loss_locoop': 1.0,
        }
        try:
            interm_loss_coef = args.interm_loss_coef
        except:
            interm_loss_coef = 1.0
        interm_weight_dict.update({k + f'_interm': v * interm_loss_coef * _coeff_weight_dict[k] for k, v in clean_weight_dict_wo_dn.items()})
        weight_dict.update(interm_weight_dict)

    # losses = ['labels', 'boxes', 'cardinality']
    losses = ['labels', 'boxes']
    if getattr(args, 'locoop_loss_coef', 0.0) > 0:
        losses.append('locoop')

    # LoCoOp parameters
    # baseline present in locoop experiments
    locoop_top_k = getattr(args, 'locoop_top_k', .2)
    locoop_weight = getattr(args, 'locoop_weight', .25)

    criterion = SetCriterion(
        matcher=matcher, 
        weight_dict=weight_dict, 
        focal_alpha=args.focal_alpha, 
        focal_gamma=args.focal_gamma, 
        losses=losses, 
        locoop_top_k=locoop_top_k,
        locoop_weight=locoop_weight
    )
    criterion.to(args.device)

    postprocessors = {'bbox': PostProcess(num_select=args.num_select, text_encoder_type=args.text_encoder_type, nms_iou_threshold=args.nms_iou_threshold, anno_path=args.anno_path)}

    # the positive map assignment is deferred here to use get_positive_map_mode
    # TODO: change it to happen inside the PostProcess class, take care that not all models have it
    if args.anno_path is None:
        raise ValueError("anno_path must be provided for PostProcess initialization")
    coco = COCO(args.anno_path)
    coco.dataset["categories"].pop(0) # remove first category (not meaningful)
    category_dict = coco.loadCats(coco.getCatIds())
    cap_list = [[item['name'] for item in category_dict]]
    captions = [" . ".join(cl) + ' .' for cl in cap_list]

    # TODO: check if removable match postprocessor config with model config
    postprocessors["bbox"].positive_map = get_positive_map_mode(model,cap_list, captions)

    return model, criterion, postprocessors

from ovd_prompt.models.locoop_transformer import CustomLoCoOpTransformer

def build_transformer(args):
    return CustomLoCoOpTransformer(
        d_model=args.hidden_dim,
        dropout=args.dropout,
        nhead=args.nheads,
        num_queries=args.num_queries,
        dim_feedforward=args.dim_feedforward,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        normalize_before=args.pre_norm,
        return_intermediate_dec=True,
        query_dim=args.query_dim,
        activation=args.transformer_activation,
        num_patterns=args.num_patterns,
        num_feature_levels=args.num_feature_levels,
        enc_n_points=args.enc_n_points,
        dec_n_points=args.dec_n_points,
        learnable_tgt_init=True,
        # two stage
        two_stage_type=args.two_stage_type,  # ['no', 'standard', 'early']
        embed_init_tgt=args.embed_init_tgt,
        use_text_enhancer=args.use_text_enhancer,
        use_fusion_layer=args.use_fusion_layer,
        use_checkpoint=args.use_checkpoint,
        use_transformer_ckpt=args.use_transformer_ckpt,
        use_text_cross_attention=args.use_text_cross_attention,
        text_dropout=args.text_dropout,
        fusion_dropout=args.fusion_dropout,
        fusion_droppath=args.fusion_droppath,
    )


# TODO: add precision
# TODO: add token position setup
class PromptLearner(nn.Module):
    """
    PromptLearner is a module for learning soft prompt embeddings that can be prepended or appended to textual input
    for prompt-based learning in vision-language models. It supports both class-agnostic and class-specific context tokens,
    and allows for various initialization strategies, including from a string, random normal distribution, or unused tokens.
    """
    # TODO: add configuration managing
    def __init__(
        self,
        n_ctx,
        ctx_dim,
        prompt_learner_level="before_text",

        # initialization from a string
        ctx_init="",
        tokenizer=None,
        embedding_layer=None,

        # class-specific context
        csc=False,
        n_cls=None,

        #dtype=None,
        class_token_position="end",

        # initialization from a random normal distribution
        std = 0.02,
        des_norm = None,

        # initialization from unused tokens
        initialize_from_unused=True
    ):
        super().__init__()
        # number of context words to use
        self.n_ctx = n_ctx
        # initialization 
        self.ctx_init = ctx_init
        # dimension of context vectors
        self.ctx_dim = ctx_dim
        # class-specific context
        self.csc = csc
        self.n_cls = n_cls

        if prompt_learner_level not in ["before_text", "after_text"]:
            raise ValueError(f"Unknown prompt_learner_level: {prompt_learner_level}")
        
        # use given words to initialize context vectors
        if ctx_init and tokenizer and embedding_layer and prompt_learner_level == "before_text":
            print(f"Initializing context from \'{ctx_init}\'")
            tokenized = tokenizer(ctx_init, padding="longest", return_tensors="pt")
            ctx_vectors = embedding_layer(
                                    tokenized["input_ids"][:, 1:-1], # remove [CLS] and [SEP] tokens
                                    torch.zeros(tokenized["input_ids"][:, 1:-1].shape, dtype=torch.int),
                                    tokenized["token_type_ids"][:, 1:-1]
                                ).squeeze(0)
            # TODO: is shape[1] the n_ctx or is the d_model? if last case, shape[0]
            n_ctx = ctx_vectors.shape[1] # used to adjust the number of context vectors for sub-words tokenizers
            if csc and n_cls:
                ctx_vector = ctx_vector.repeat(1, n_cls)
        
        else:
            if n_ctx <= 0:
                raise ValueError("n_ctx must be greater than 0.")
            # random initialization
            if csc and n_cls:
                print("Initializing class-specific contexts")
                #ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim)
                ctx_vectors = torch.empty(n_ctx * n_cls, ctx_dim) #??
            else:
                print("Initializing a universal context")
                ctx_vectors = torch.empty(n_ctx, ctx_dim)
            
            if initialize_from_unused and tokenizer and embedding_layer and prompt_learner_level == "before_text":
                # TODO: initialize_from_unused for after_text mod not implemented yet
                unused_string = " ".join([f"[unused{i}]" for i in range(n_ctx * n_cls)]) if csc else " ".join([f"[unused{i}]" for i in range(n_ctx)])
                tokenized = tokenizer(unused_string, padding="longest", return_tensors="pt")
                ctx_vectors = embedding_layer(
                    tokenized["input_ids"][:, 1:-1], # remove [CLS] and [SEP] tokens
                    torch.zeros(tokenized["input_ids"][:, 1:-1].shape, dtype=torch.int),
                    tokenized["token_type_ids"][:, 1:-1]
                ).squeeze(0)
            else:
                nn.init.normal_(ctx_vectors, std=std)
                if des_norm is not None:
                    ctx_vectors = ctx_vectors * des_norm / ctx_vectors.norm(dim=-1, keepdim=True)
        print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)
        self.n_ctx = n_ctx

    def forward(self, embeddings, position_ids, add_ctx=False):
        """
        Replace, for each position where position_ids == 0 (except the first and last, i.e. [CLS] and [SEP]), 
        the next n_ctx vectors in the embeddings matrix with self.ctx.
        """
        ctx = self.ctx
        n_ctx = self.n_ctx
        if add_ctx:
            embeddings = self.expand_embs_with_ctx(embeddings, position_ids)
            position_ids = self.expand_pids_with_ctx(position_ids)

        batch_size = embeddings.shape[0]
        seq_len = embeddings.shape[1]

        # avoid in-place modification
        new_embeddings = embeddings.clone()

        # TODO: double check this
        # assume all batches are the same for prompt learning
        emb = new_embeddings[0]
        pos_ids = position_ids[0]

        # find all indices where position_ids == 0, excluding the first and last ([CLS] and [SEP])
        zero_indices = (pos_ids == 0).nonzero(as_tuple=True)[0]
        if len(zero_indices) > 2:
            # skip first and last
            zero_indices = zero_indices[1:-1]
        else:
            raise ValueError(f"No valid positions found for context insertion: {len(zero_indices)} tokens found.")

        # replace the next n_ctx vectors starting at z_idx with ctx
        cls_start = 0
        for z_idx in zero_indices:
            end_idx = z_idx + n_ctx
            # if end_idx exceeds sequence length, stop at seq_len-1 (before [SEP])
            if end_idx > seq_len - 1:
                end_idx = seq_len - 1
            ctx_len = end_idx - z_idx
            if ctx_len > 0:
                emb[z_idx:end_idx, :] = ctx[cls_start:cls_start+ctx_len, :]
                if self.csc:
                    cls_start += ctx_len

        # restore batch dimension
        for i in range(batch_size):
            new_embeddings[i] = emb

        return new_embeddings

    def expand_embs_with_ctx(self, embeddings, position_ids):
        batch_size, _ = position_ids.shape
        dim = embeddings.shape[2]
        n_ctx = self.n_ctx
        
        ctx_embeddings = []
        for b in range(batch_size):
            ctx_embs = []
            pids = position_ids[b]
            embs = embeddings[b]
            zero_indices = (pids == 0).nonzero(as_tuple=True)[0]
            next_i = -1
            for ii, i in enumerate(zero_indices):
                if i == 0 or i == len(pids)-1:
                    ctx_embs.append(embs[i].unsqueeze(0))
                else:
                    next_i = zero_indices[ii+1]
                    ctx_embs.append(torch.zeros(n_ctx, dim, device=embs.device, dtype=embs.dtype))
                    ctx_embs.append(embs[i:next_i])
            ctx_embeddings.append(torch.cat(ctx_embs, dim=0))
        
        ctx_embeddings = torch.stack(ctx_embeddings, dim=0)

        return ctx_embeddings
            

    def expand_pids_with_ctx(self, position_ids):
        batch_size, _ = position_ids.shape
        n_ctx = self.n_ctx

        #ctx_embeddings, ctx_position_ids
        ctx_position_ids = []
        for b in range(batch_size):
            ctx_pids = []
            pids = position_ids[b]
            zero_indices = (pids == 0).nonzero(as_tuple=True)[0]
            next_i = -1
            for ii, i in enumerate(zero_indices):
                if i == 0 or i == len(pids)-1: # this include the case in which len(pids)==2s
                    ctx_pids.append(pids[i])
                else:
                    next_i = zero_indices[ii+1]
                    ctx_pids.extend(pids[i:next_i])
                    ctx_pids.extend([pids[next_i-1]+j+1 for j in range(n_ctx)])
            ctx_position_ids.append(torch.tensor(ctx_pids))
        
        ctx_position_ids = torch.stack(ctx_position_ids, dim=0)
        return ctx_position_ids # return as a tensor??

class LearnableParameterWrapper(nn.Module):
    def __init__(self, vectors = None):
        super().__init__()
        if vectors is not None:
            self.init_parameters(vectors)
        else:
            self.is_initialized = False

    def forward(self, batch_size=1):
        if self.is_initialized:
            batch_size = batch_size if batch_size > 0 else 1
            return self.get_parameters(batch_size)
        else:
            raise RuntimeError("LearnableVectorWrapper has not been initialized with a vector.")

    def init_parameters(self, vectors: torch.Tensor, train=True):
        if self.is_initialized:
            raise Exception("Parameters already initialized.")
        if vectors.dim() > 3:
            raise Exception("This implementation works with tensor having max 3 dimensions.")
        if vectors.dim() == 3:
            vectors = vectors[0]
        self.vectors = nn.Parameter(vectors)
        if train:
            self.vectors.requires_grad_(True)
        self.is_initialized = True
    
    def get_parameters(self, batch_size):
        return self.vectors.expand(batch_size, -1, -1).contiguous()

def entropy_select_topk(p, top_k, label, num_of_local_feature):
    """Extract non-Top-K regions and calculate entropy.
    
    Args:
        p: [num_local_features, num_classes] - class-level similarities 
        top_k: number of top classes to exclude from regularization
        label: [num_matched_boxes] - target class indices
        num_of_local_feature: number of local features per box
    """
    label_repeat = label.repeat_interleave(num_of_local_feature)
    p = F.softmax(p, dim=-1)
    
    # Determine actual top_k value based on input type and constraints
    num_classes = p.shape[1]
    if top_k >= 1:
        # Fixed number: ensure we don't exceed num_classes-1 (leave at least 1 class for negative sampling)
        actual_top_k = min(int(top_k), num_classes - 1)
    elif top_k > 0:
        # Percentage-based: convert fraction to absolute number, ensure at least 1 class selected
        # Note: no need for additional min() since percentage will naturally be < num_classes
        actual_top_k = max(1, int(num_classes * top_k))
    else:
        # Invalid top_k value (≤ 0): return zero loss to avoid errors
        return torch.tensor(0.0, device=p.device)

    pred_topk = torch.topk(p, k=actual_top_k, dim=1)[1]
    contains_label = pred_topk.eq(label_repeat.unsqueeze(1)).any(dim=1)
    selected_p = p[~contains_label]
    if selected_p.shape[0] == 0:
        return torch.tensor(0.0, device=p.device)
    return -torch.mean(torch.sum(selected_p * torch.log(selected_p + 1e-5), 1))

class SetCriterion(nn.Module):
    def __init__(self, matcher, weight_dict, focal_alpha, focal_gamma, losses, locoop_top_k=5, locoop_weight=0.1):
        """ Create the criterion.
        Parameters:
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            focal_alpha: alpha in Focal Loss
            locoop_top_k: top-k parameter for LoCoOp regularization
            locoop_weight: weight for LoCoOp regularization term
        """
        super().__init__()
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.locoop_top_k = locoop_top_k
        self.locoop_weight = locoop_weight

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        """ Compute the cardinality error, ie the absolute error in the number of predicted non-empty boxes
        This is not really a loss, it is intended for logging purposes only. It doesn't propagate gradients
        """

        pred_logits = outputs['pred_logits']
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)
        # Count the number of predictions that are NOT "no-object" (which is the last class)
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {'cardinality_error': card_err}
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')

        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(src_boxes),
            box_ops.box_cxcywh_to_xyxy(target_boxes)))
        losses['loss_giou'] = loss_giou.sum() / num_boxes

        # calculate the x,y and h,w loss
        with torch.no_grad():
            losses['loss_xy'] = loss_bbox[..., :2].sum() / num_boxes
            losses['loss_hw'] = loss_bbox[..., 2:].sum() / num_boxes


        return losses


    def token_sigmoid_binary_focal_loss(self, outputs, targets, indices, num_boxes):
        pred_logits=outputs['pred_logits']
        new_targets=outputs['one_hot'].to(pred_logits.device) # bs, 900, 256 containing a mask with the matched class pattern
        text_mask=outputs['text_mask'] # 1 till the sentence ends TODO: check if this is correct

        assert (new_targets.dim() == 3)
        assert (pred_logits.dim() == 3)  # batch x from x to
        
        bs, n, _ = pred_logits.shape
        alpha=self.focal_alpha
        gamma=self.focal_gamma
        if text_mask is not None:
            # ODVG: each sample has different mask 
            text_mask = text_mask.repeat(1, pred_logits.size(1)).view(outputs['text_mask'].shape[0],-1,outputs['text_mask'].shape[1])
            pred_logits = torch.masked_select(pred_logits, text_mask)
            new_targets = torch.masked_select(new_targets, text_mask)

        new_targets=new_targets.float()
        p = torch.sigmoid(pred_logits)
        ce_loss = F.binary_cross_entropy_with_logits(pred_logits, new_targets, reduction="none")
        p_t = p * new_targets + (1 - p) * (1 - new_targets)
        loss = ce_loss * ((1 - p_t) ** gamma)

        if alpha >= 0:
            alpha_t = alpha * new_targets + (1 - alpha) * (1 - new_targets)
            loss = alpha_t * loss

        total_num_pos=0
        for batch_indices in indices:
            total_num_pos += len(batch_indices[0])
        num_pos_avg_per_gpu = max(total_num_pos , 1.0)
        loss=loss.sum()/num_pos_avg_per_gpu
        
        losses = {'loss_ce': loss}
        return losses

    def loss_locoop(self, outputs, targets, indices, num_boxes):
        """Compute LoCoOp regularization loss based on local features within bounding boxes."""
        if 'mem_text_sim_levels' not in outputs or not outputs['mem_text_sim_levels']:
            return {'loss_locoop': torch.tensor(0.0, device=next(iter(outputs.values())).device)}
        
        # Check if we have label_map_list (positive maps)
        if 'label_map_list' not in outputs:
            return {'loss_locoop': torch.tensor(0.0, device=next(iter(outputs.values())).device)}
        
        device = next(iter(outputs.values())).device
        total_locoop_loss = torch.tensor(0.0, device=device)
        
        # Get matched boxes and their labels
        idx = self._get_src_permutation_idx(indices)
        if len(idx[0]) == 0:  # No matched boxes
            return {'loss_locoop': total_locoop_loss}
            
        src_boxes = outputs['pred_boxes'][idx]  # matched boxes in cxcywh format
        
        # Get target labels for matched boxes
        tgt_labels = []
        for t, (_, i) in zip(targets, indices):
            tgt_labels.extend(t['labels'][i].cpu().tolist())
        tgt_labels = torch.tensor(tgt_labels, device=device) - 1  # adjust for 0-indexing
        
        # Get positive maps for converting token similarities to class similarities
        label_map_list = outputs['label_map_list']
        
        # Process each feature level
        sim_levels = outputs['mem_text_sim_levels']
        mask_levels = outputs.get('mem_mask_levels', None)  # Get padding masks
        spatial_shapes = outputs.get('mem_spatial_shapes', None)
        
        if spatial_shapes is None:
            return {'loss_locoop': total_locoop_loss}
        
        # Group boxes by batch
        batch_indices = idx[0]
        locoop_losses = []
        
        # Get unique batch indices
        unique_batches = torch.unique(batch_indices)
        
        for batch_idx in unique_batches:
            batch_mask = batch_indices == batch_idx
            batch_boxes = src_boxes[batch_mask]
            batch_labels = tgt_labels[batch_mask]
            
            # Get positive maps for this batch
            if batch_idx >= len(label_map_list):
                continue
            pos_maps = label_map_list[batch_idx].to(device)  # [num_classes, num_tokens]
            
            # Normalize positive maps (same as in PostProcess)
            for label_ind in range(len(pos_maps)):
                if pos_maps[label_ind].sum() != 0:
                    pos_maps[label_ind] = pos_maps[label_ind] / pos_maps[label_ind].sum()
            
            # Use the first feature level for LoCoOp (can be extended to use multiple levels)
            if len(sim_levels) > 0 and batch_idx < len(sim_levels[0]):
                sim_level = sim_levels[0]  # Use first level
                H, W = spatial_shapes[0].tolist()
                sim_map = sim_level[batch_idx]  # [H, W, T]
                
                # Get padding mask for this level and batch
                padding_mask = None
                if mask_levels is not None and len(mask_levels) > 0 and batch_idx < len(mask_levels[0]):
                    padding_mask = mask_levels[0][batch_idx]  # [H, W] - True for padded regions
                
                for box, label in zip(batch_boxes, batch_labels):
                    # Convert box from cxcywh to pixel coordinates
                    cx, cy, w, h = box
                    x1 = max(0, int((cx - w/2) * W))
                    y1 = max(0, int((cy - h/2) * H))
                    x2 = min(W, int((cx + w/2) * W))
                    y2 = min(H, int((cy + h/2) * H))
                    
                    if x2 <= x1 or y2 <= y1:
                        continue
                    
                    # Extract local features within bounding box
                    local_sim = sim_map[y1:y2, x1:x2, :]  # [box_h, box_w, T]
                    
                    # Apply padding mask to filter out padded regions
                    if padding_mask is not None:
                        local_mask = padding_mask[y1:y2, x1:x2]  # [box_h, box_w]
                        # Only keep similarities from valid (non-padded) regions
                        valid_positions = ~local_mask  # True for valid regions
                        if not valid_positions.any():
                            continue  # Skip if entire box region is padded
                        
                        # Flatten and filter valid positions
                        local_sim_flat = local_sim.reshape(-1, local_sim.shape[-1])  # [num_local_features, T]
                        valid_flat = valid_positions.reshape(-1)  # [num_local_features]
                        local_sim_flat = local_sim_flat[valid_flat]  # Keep only valid features
                    else:
                        local_sim_flat = local_sim.reshape(-1, local_sim.shape[-1])  # [num_local_features, T]
                    
                    if local_sim_flat.shape[0] == 0:
                        continue
                    
                    # Convert token-level similarities to class-level similarities
                    # local_sim_flat: [num_local_features, max_text_len] (padded)
                    # pos_maps: [num_classes, max_text_len] (padded)
                    # Result: [num_local_features, num_classes]
                    
                    # Only use valid text tokens for similarity computation
                    original_text_len = outputs.get('mem_original_text_len', local_sim_flat.shape[-1])
                    if isinstance(original_text_len, torch.Tensor):
                        original_text_len = original_text_len.item()
                    
                    # Slice to use only valid tokens (not padded ones)
                    # slice not needed, since the pos_map is set to 1/cls_token_num just for the interested token, and 0 in the rest
                    # it's probably the same result in both way, don't know which is more efficient
                    local_sim_valid = local_sim_flat[:, :original_text_len]  # [num_local_features, original_text_len]
                    pos_maps_valid = pos_maps[:, :original_text_len]  # [num_classes, original_text_len]
                    
                    local_class_sim = torch.mm(local_sim_valid, pos_maps_valid.T)
                    
                    # Apply LoCoOp regularization on class-level similarities
                    num_local_features = local_class_sim.shape[0]
                    label_tensor = label.unsqueeze(0)
                    
                    #locoop_loss = entropy_select_topk(
                    locoop_loss = - entropy_select_topk(
                        local_class_sim, 
                        self.locoop_top_k, 
                        label_tensor, 
                        num_local_features
                    )
                    locoop_losses.append(locoop_loss)
        
        if locoop_losses:
            #total_locoop_loss = torch.stack(locoop_losses).sum() / num_boxes * self.locoop_weight # skipped boxes contribute to the mean ??
            total_locoop_loss = torch.stack(locoop_losses).mean() * self.locoop_weight
        
        return {'loss_locoop': total_locoop_loss}

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.token_sigmoid_binary_focal_loss,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
            'locoop': self.loss_locoop,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets, cat_list, caption, return_indices=False):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
            
             return_indices: used for vis. if True, the layer0-5 indices will be returned as well.
        """
        # TODO: locoop -> apply here OOD-regularization

        device=next(iter(outputs.values())).device
        one_hot = torch.zeros(outputs['pred_logits'].size(),dtype=torch.int64) # torch.Size([bs, 900, 256])
        token = outputs['token'] 
        
        label_map_list = []
        indices = []
        for j in range(len(cat_list)): # bs
            label_map=[]
            for i in range(len(cat_list[j])):
                label_id=torch.tensor([i])
                per_label=create_positive_map(token[j], label_id, cat_list[j], caption[j])
                label_map.append(per_label)
            label_map=torch.stack(label_map,dim=0).squeeze(1)
            label_map_list.append(label_map)
        for j in range(len(cat_list)): # bs
            for_match = {
                "pred_logits" : outputs['pred_logits'][j].unsqueeze(0),
                "pred_boxes" : outputs['pred_boxes'][j].unsqueeze(0)
            }
            inds = self.matcher(for_match, [targets[j]], label_map_list[j])
            indices.extend(inds)
        # indices : A list of size batch_size, containing tuples of (index_i, index_j) where:
        # - index_i is the indices of the selected predictions (in order)
        # - index_j is the indices of the corresponding selected targets (in order)

        # import pdb; pdb.set_trace()
        tgt_ids = [v["labels"].cpu() for v in targets]

        # TODO: fix it to be safer
        tgt_ids = [t-1 for t in tgt_ids]

        # len(tgt_ids) == bs
        for i in range(len(indices)):
            tgt_ids[i]=tgt_ids[i][indices[i][1]] # now tgt_ids contains the labels of the targets that were matched to predictions
            one_hot[i,indices[i][0]] = label_map_list[i][tgt_ids[i]].to(torch.long) # matched preditions (indices[i][0]) are set to the labels of the targets (tgt_ids[i]) positive map
        outputs['one_hot'] = one_hot
        # Pass label_map_list for LoCoOp regularization
        outputs['label_map_list'] = label_map_list
        if return_indices:
            indices0_copy = indices
            indices_list = []

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes_list = [len(t["labels"]) for t in targets]
        num_boxes = sum(num_boxes_list)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for idx, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = []
                for j in range(len(cat_list)): # bs
                    aux_output_single = {
                        'pred_logits' : aux_outputs['pred_logits'][j].unsqueeze(0),
                        'pred_boxes': aux_outputs['pred_boxes'][j].unsqueeze(0)
                    }
                    inds = self.matcher(aux_output_single, [targets[j]], label_map_list[j])
                    indices.extend(inds)
                one_hot_aux = torch.zeros(outputs['pred_logits'].size(),dtype=torch.int64)
                tgt_ids = [v["labels"].cpu() for v in targets]
                
                # TODO: fix it to be safer
                tgt_ids = [t-1 for t in tgt_ids]

                for i in range(len(indices)):
                    tgt_ids[i]=tgt_ids[i][indices[i][1]]
                    one_hot_aux[i,indices[i][0]] = label_map_list[i][tgt_ids[i]].to(torch.long)
                aux_outputs['one_hot'] = one_hot_aux
                aux_outputs['text_mask'] = outputs['text_mask']
                # Pass similarity data for LoCoOp
                if 'mem_text_sim_levels' in outputs:
                    aux_outputs['mem_text_sim_levels'] = outputs['mem_text_sim_levels']
                if 'mem_spatial_shapes' in outputs:
                    aux_outputs['mem_spatial_shapes'] = outputs['mem_spatial_shapes']
                if 'mem_mask_levels' in outputs:
                    aux_outputs['mem_mask_levels'] = outputs['mem_mask_levels']
                if 'mem_original_text_len' in outputs:
                    aux_outputs['mem_original_text_len'] = outputs['mem_original_text_len']
                # Pass label_map_list for LoCoOp
                aux_outputs['label_map_list'] = label_map_list
                if return_indices:
                    indices_list.append(indices)
                for loss in self.losses:
                    kwargs = {}
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)                
                    l_dict = {k + f'_{idx}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        # interm_outputs loss
        if 'interm_outputs' in outputs:
            interm_outputs = outputs['interm_outputs']
            indices = []
            for j in range(len(cat_list)): # bs
                interm_output_single = {
                    'pred_logits' : interm_outputs['pred_logits'][j].unsqueeze(0),
                    'pred_boxes': interm_outputs['pred_boxes'][j].unsqueeze(0)
                }
                inds = self.matcher(interm_output_single, [targets[j]], label_map_list[j])
                indices.extend(inds)
            one_hot_aux = torch.zeros(outputs['pred_logits'].size(),dtype=torch.int64)
            tgt_ids = [v["labels"].cpu() for v in targets]

            # TODO: fix it to be safer
            tgt_ids = [t-1 for t in tgt_ids]

            for i in range(len(indices)):
                tgt_ids[i]=tgt_ids[i][indices[i][1]]
                one_hot_aux[i,indices[i][0]] = label_map_list[i][tgt_ids[i]].to(torch.long)
            interm_outputs['one_hot'] = one_hot_aux
            interm_outputs['text_mask'] = outputs['text_mask']
            # Pass similarity data for LoCoOp
            if 'mem_text_sim_levels' in outputs:
                interm_outputs['mem_text_sim_levels'] = outputs['mem_text_sim_levels']
            if 'mem_spatial_shapes' in outputs:
                interm_outputs['mem_spatial_shapes'] = outputs['mem_spatial_shapes']
            if 'mem_mask_levels' in outputs:
                interm_outputs['mem_mask_levels'] = outputs['mem_mask_levels']
            if 'mem_original_text_len' in outputs:
                interm_outputs['mem_original_text_len'] = outputs['mem_original_text_len']
            # Pass label_map_list for LoCoOp
            interm_outputs['label_map_list'] = label_map_list
            if return_indices:
                indices_list.append(indices)
            for loss in self.losses:
                kwargs = {}
                l_dict = self.get_loss(loss, interm_outputs, targets, indices, num_boxes, **kwargs)
                l_dict = {k + f'_interm': v for k, v in l_dict.items()}
                losses.update(l_dict)

        if return_indices:
            indices_list.append(indices0_copy)
            return losses, indices_list

        return losses


class PostProcess(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    #def __init__(self, num_select=100, coco_api=None, text_encoder_type='text_encoder_type', nms_iou_threshold=-1,args=None) -> None:
    def __init__(self, num_select=100, text_encoder_type='text_encoder_type', nms_iou_threshold=-1, anno_path=None) -> None:
        super().__init__()
        self.num_select = num_select
        self.tokenizer = get_tokenlizer.get_tokenlizer(text_encoder_type)
        if anno_path is None:
            raise ValueError("anno_path must be provided for PostProcess initialization")
        coco = COCO(anno_path)
        coco.dataset["categories"].pop(0) # remove first category (not meaningful)
        category_dict = coco.loadCats(coco.getCatIds())
        cat_list = [item['name'] for item in category_dict]
        
        caption = " . ".join(cat_list) + ' .'
        tokenized = self.tokenizer(caption, padding="longest", return_tensors="pt")
        label_list = torch.arange(len(cat_list))
        pos_map=create_positive_map(tokenized, label_list, cat_list, caption)
        # build a mapping from label_id to pos_map
        """ 
        if args.use_coco_eval:
            id_map = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9, 9: 10, 10: 11, 11: 13, 12: 14, 13: 15, 14: 16, 15: 17, 16: 18, 17: 19, 18: 20, 19: 21, 20: 22, 21: 23, 22: 24, 23: 25, 24: 27, 25: 28, 26: 31, 27: 32, 28: 33, 29: 34, 30: 35, 31: 36, 32: 37, 33: 38, 34: 39, 35: 40, 36: 41, 37: 42, 38: 43, 39: 44, 40: 46,
                    41: 47, 42: 48, 43: 49, 44: 50, 45: 51, 46: 52, 47: 53, 48: 54, 49: 55, 50: 56, 51: 57, 52: 58, 53: 59, 54: 60, 55: 61, 56: 62, 57: 63, 58: 64, 59: 65, 60: 67, 61: 70, 62: 72, 63: 73, 64: 74, 65: 75, 66: 76, 67: 77, 68: 78, 69: 79, 70: 80, 71: 81, 72: 82, 73: 84, 74: 85, 75: 86, 76: 87, 77: 88, 78: 89, 79: 90}
            new_pos_map = torch.zeros((91, 256))
            for k, v in id_map.items():
                new_pos_map[v] = pos_map[k]
            pos_map=new_pos_map


        self.positive_map = pos_map 
        """

        """ # used for roboflow class mapping (ignore 0)
        new_pos_map = torch.zeros((pos_map.shape[0]+1, 256))
        for i in range(pos_map.shape[0]):
            new_pos_map[i+1] = pos_map[i] # XXX: leave 0 to 0 class, ignoring it (?)
        self.positive_map = new_pos_map
         """
        self.positive_map = pos_map
        self.nms_iou_threshold = nms_iou_threshold

    @torch.no_grad()
    def forward(self, outputs, target_sizes, not_to_xyxy=False, test=False):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        num_select = self.num_select
        out_logits, out_bbox = outputs['pred_logits'], outputs['pred_boxes']


        prob_to_token = out_logits.sigmoid()
        pos_maps = self.positive_map.to(prob_to_token.device)
        for label_ind in range(len(pos_maps)):
            if pos_maps[label_ind].sum() != 0:
                pos_maps[label_ind]=pos_maps[label_ind]/pos_maps[label_ind].sum()

        prob_to_label = prob_to_token @ pos_maps.T # bs, 900, n_lab ??

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = prob_to_label
        topk_values, topk_indexes = torch.topk(prob.view(prob.shape[0], -1), min(num_select, prob.shape[1]), dim=1) #min(num_select, prob.shape[1]*prob.shape[2])
        scores = topk_values
        topk_boxes = torch.div(topk_indexes, prob.shape[2], rounding_mode='trunc')
        labels = topk_indexes % prob.shape[2]
        if not_to_xyxy:
            boxes = out_bbox
        else:
            boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)

        # if test:
        #     assert not not_to_xyxy
        #     boxes[:,:,2:] = boxes[:,:,2:] - boxes[:,:,:2]
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))
        
        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        if self.nms_iou_threshold > 0:
            item_indices = [nms(b, s, iou_threshold=self.nms_iou_threshold) for b,s in zip(boxes, scores)]

            results = [{'scores': s[i], 'labels': l[i], 'boxes': b[i]} for s, l, b, i in zip(scores, labels, boxes, item_indices)]
        else:
            results = [{'scores': s, 'labels': l, 'boxes': b} for s, l, b in zip(scores, labels, boxes)]

        # TODO: isn't this making useless the nms?
        results = [{'scores': s, 'labels': l+1, 'boxes': b} for s, l, b in zip(scores, labels, boxes)]
        return results

# tokenized, label_list, cap_list, caption
def create_positive_map(tokenized, tokens_positive, cat_list, caption):
    """construct a map such that positive_map[i,j] = True iff box i is associated to token j"""
    positive_map = torch.zeros((len(tokens_positive), 256), dtype=torch.float)

    # added
    end_ind = 0 # used to implement only context loss
    for j,label in enumerate(tokens_positive):

        #start_ind = caption.find(cat_list[label])
        start_ind = caption.find(cat_list[label], end_ind) # find starting from the last end_ind (used in cls_loss_just_token config, since all ctx the same)
        end_ind = start_ind + len(cat_list[label]) - 1
        beg_pos = tokenized.char_to_token(start_ind)
        try:
            end_pos = tokenized.char_to_token(end_ind)
        except:
            end_pos = None
        if end_pos is None:
            try:
                end_pos = tokenized.char_to_token(end_ind - 1)
                if end_pos is None:
                    end_pos = tokenized.char_to_token(end_ind - 2)
            except:
                end_pos = None
        # except Exception as e:
        #     print("beg:", beg, "end:", end)
        #     print("token_positive:", tokens_positive)
        #     # print("beg_pos:", beg_pos, "end_pos:", end_pos)
        #     raise e
        # if beg_pos is None:
        #     try:
        #         beg_pos = tokenized.char_to_token(beg + 1)
        #         if beg_pos is None:
        #             beg_pos = tokenized.char_to_token(beg + 2)
        #     except:
        #         beg_pos = None
        # if end_pos is None:
        #     try:
        #         end_pos = tokenized.char_to_token(end - 2)
        #         if end_pos is None:
        #             end_pos = tokenized.char_to_token(end - 3)
        #     except:
        #         end_pos = None
        if beg_pos is None or end_pos is None:
            continue
        if beg_pos < 0 or end_pos < 0:
            continue
        if beg_pos > end_pos:
            continue
        # assert beg_pos is not None and end_pos is not None
        positive_map[j,beg_pos: end_pos + 1].fill_(1)
    return positive_map 

def get_positive_map_mode(model, cap_list, captions):
    tokenized, label_list, cap_list, captions = model.get_caption_mode(cap_list, captions)
    # take just the first batch
    return create_positive_map(tokenized[0], label_list[0], cap_list[0], captions[0])