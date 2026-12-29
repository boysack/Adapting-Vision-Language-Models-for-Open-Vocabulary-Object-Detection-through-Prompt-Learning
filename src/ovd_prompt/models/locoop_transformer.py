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
"""GroundingDINO transformer that also exposes image-text similarities for the LoCoOp loss.

The forward pass is adapted from `Transformer.forward` in GroundingDINO (Apache-2.0).
"""
import torch
import torch.nn.functional as F

from groundingdino.models.GroundingDINO.transformer import Transformer
from groundingdino.models.GroundingDINO.utils import gen_encoder_output_proposals


class CustomLoCoOpTransformer(Transformer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    def forward(self, srcs, masks, refpoint_embed, pos_embeds, tgt, attn_mask=None, text_dict=None):
        """
        Input:
            - srcs: List of multi features [bs, ci, hi, wi]
            - masks: List of multi masks [bs, hi, wi]
            - refpoint_embed: [bs, num_dn, 4]. None in infer
            - pos_embeds: List of multi pos embeds [bs, ci, hi, wi]
            - tgt: [bs, num_dn, d_model]. None in infer

        """
        # prepare input for encoder
        src_flatten = []
        mask_flatten = []
        lvl_pos_embed_flatten = []
        spatial_shapes = []
        for lvl, (src, mask, pos_embed) in enumerate(zip(srcs, masks, pos_embeds)):
            bs, c, h, w = src.shape
            spatial_shape = (h, w)
            spatial_shapes.append(spatial_shape)

            src = src.flatten(2).transpose(1, 2)  # bs, hw, c
            mask = mask.flatten(1)  # bs, hw
            pos_embed = pos_embed.flatten(2).transpose(1, 2)  # bs, hw, c
            if self.num_feature_levels > 1 and self.level_embed is not None:
                lvl_pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)
            else:
                lvl_pos_embed = pos_embed
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            src_flatten.append(src)
            mask_flatten.append(mask)
        src_flatten = torch.cat(src_flatten, 1)  # bs, \sum{hxw}, c
        mask_flatten = torch.cat(mask_flatten, 1)  # bs, \sum{hxw}
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)  # bs, \sum{hxw}, c
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=src_flatten.device
        )
        level_start_index = torch.cat(
            (spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1])
        )
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], 1)

        # two stage
        enc_topk_proposals = enc_refpoint_embed = None

        #########################################################
        # Begin Encoder
        #########################################################
        memory, memory_text = self.encoder(
            src_flatten,
            pos=lvl_pos_embed_flatten,
            level_start_index=level_start_index,
            spatial_shapes=spatial_shapes,
            valid_ratios=valid_ratios,
            key_padding_mask=mask_flatten,
            memory_text=text_dict["encoded_text"],
            text_attention_mask=~text_dict["text_token_mask"],
            # we ~ the mask . False means use the token; True means pad the token
            position_ids=text_dict["position_ids"],
            text_self_attention_masks=text_dict["text_self_attention_masks"],
        )
        #########################################################
        # End Encoder
        # - memory: bs, \sum{hw}, c
        # - mask_flatten: bs, \sum{hw}
        # - lvl_pos_embed_flatten: bs, \sum{hw}, c
        # - enc_intermediate_output: None or (nenc+1, bs, nq, c) or (nenc, bs, nq, c)
        # - enc_intermediate_refpoints: None or (nenc+1, bs, nq, c) or (nenc, bs, nq, c)
        #########################################################
        text_dict["encoded_text"] = memory_text
        # if os.environ.get("SHILONG_AMP_INFNAN_DEBUG") == '1':
        #     if memory.isnan().any() | memory.isinf().any():
        #         import ipdb; ipdb.set_trace()

        if self.two_stage_type == "standard":
            output_memory, output_proposals = gen_encoder_output_proposals( # output_memory is just padded memory
                memory, mask_flatten, spatial_shapes
            )
            output_memory = self.enc_output_norm(self.enc_output(output_memory))

            if text_dict is not None:
                # TODO: here mm is applied between modalities, so enc_outputs_class_unselected are unnormalized similarities
                enc_outputs_class_unselected = self.enc_out_class_embed(output_memory, text_dict)
            else:
                enc_outputs_class_unselected = self.enc_out_class_embed(output_memory)
            topk_logits = enc_outputs_class_unselected.max(-1)[0] #take the max similarity value across text token (max pooling?)
            enc_outputs_coord_unselected = (
                self.enc_out_bbox_embed(output_memory) + output_proposals
            )  # (bs, \sum{hw}, 4) unsigmoid
            topk = self.num_queries

            topk_proposals = torch.topk(topk_logits, topk, dim=1)[1]  # bs, nq # these are num_queries areas in which we have max_similarity with one of the token of interest

            # gather boxes
            refpoint_embed_undetach = torch.gather(
                enc_outputs_coord_unselected, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, 4)
            )  # unsigmoid
            refpoint_embed_ = refpoint_embed_undetach.detach()
            init_box_proposal = torch.gather(
                output_proposals, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, 4)
            ).sigmoid()  # sigmoid

            # gather tgt
            tgt_undetach = torch.gather(
                output_memory, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, self.d_model)
            )
            if self.embed_init_tgt:
                tgt_ = (
                    self.tgt_embed.weight[:, None, :].repeat(1, bs, 1).transpose(0, 1)
                )  # nq, bs, d_model
            else:
                tgt_ = tgt_undetach.detach()

            if refpoint_embed is not None:
                refpoint_embed = torch.cat([refpoint_embed, refpoint_embed_], dim=1)
                tgt = torch.cat([tgt, tgt_], dim=1)
            else:
                refpoint_embed, tgt = refpoint_embed_, tgt_

        elif self.two_stage_type == "no":
            tgt_ = (
                self.tgt_embed.weight[:, None, :].repeat(1, bs, 1).transpose(0, 1)
            )  # nq, bs, d_model
            refpoint_embed_ = (
                self.refpoint_embed.weight[:, None, :].repeat(1, bs, 1).transpose(0, 1)
            )  # nq, bs, 4

            if refpoint_embed is not None:
                refpoint_embed = torch.cat([refpoint_embed, refpoint_embed_], dim=1)
                tgt = torch.cat([tgt, tgt_], dim=1)
            else:
                refpoint_embed, tgt = refpoint_embed_, tgt_

            if self.num_patterns > 0:
                tgt_embed = tgt.repeat(1, self.num_patterns, 1)
                refpoint_embed = refpoint_embed.repeat(1, self.num_patterns, 1)
                tgt_pat = self.patterns.weight[None, :, :].repeat_interleave(
                    self.num_queries, 1
                )  # 1, n_q*n_pat, d_model
                tgt = tgt_embed + tgt_pat

            init_box_proposal = refpoint_embed_.sigmoid()

        else:
            raise NotImplementedError("unknown two_stage_type {}".format(self.two_stage_type))
        #########################################################
        # End preparing tgt
        # - tgt: bs, NQ, d_model
        # - refpoint_embed(unsigmoid): bs, NQ, d_model
        #########################################################

        #########################################################
        # Begin Decoder
        #########################################################
        hs, references = self.decoder(
            tgt=tgt.transpose(0, 1),
            memory=memory.transpose(0, 1),
            memory_key_padding_mask=mask_flatten,
            pos=lvl_pos_embed_flatten.transpose(0, 1),
            refpoints_unsigmoid=refpoint_embed.transpose(0, 1),
            level_start_index=level_start_index,
            spatial_shapes=spatial_shapes,
            valid_ratios=valid_ratios,
            tgt_mask=attn_mask,
            memory_text=text_dict["encoded_text"],
            text_attention_mask=~text_dict["text_token_mask"],
            # we ~ the mask . False means use the token; True means pad the token
        )
        #########################################################
        # End Decoder
        # hs: n_dec, bs, nq, d_model
        # references: n_dec+1, bs, nq, query_dim
        #########################################################

        #########################################################
        # Begin postprocess
        #########################################################
        if self.two_stage_type == "standard":
            hs_enc = tgt_undetach.unsqueeze(0)
            ref_enc = refpoint_embed_undetach.sigmoid().unsqueeze(0)
        else:
            hs_enc = ref_enc = None
        #########################################################
        # End postprocess
        # hs_enc: (n_enc+1, bs, nq, d_model) or (1, bs, nq, d_model) or (n_enc, bs, nq, d_model) or None
        # ref_enc: (n_enc+1, bs, nq, query_dim) or (1, bs, nq, query_dim) or (n_enc, bs, nq, d_model) or None
        #########################################################

        # Compute cosine similarity between visual memory and text features for LoCoOp regularization
        # memory: [B, L, C] - visual features, memory_text: [B, T, C] - text features
        eps = 1e-8
        memory_norm = F.normalize(memory, p=2, dim=-1, eps=eps) # using memory since gradient is accumulated even for decoder
        #memory_norm = memory_norm.masked_fill(mask_flatten.unsqueeze(-1), float(0)) # pad memory where not valid ??
        text_norm = F.normalize(memory_text, p=2, dim=-1, eps=eps)
        # Compute similarity matrix: [B, L, T]
        sim_flat = torch.bmm(memory_norm, text_norm.transpose(1, 2))

        # Apply text token masking - set invalid text tokens to 0
        # text_token_mask: [B, T] where True = valid token, False = padding
        if text_dict is not None and "text_token_mask" in text_dict:
            text_token_mask = text_dict["text_token_mask"]
            sim_flat = sim_flat.masked_fill(~text_token_mask.unsqueeze(1), 0.0)

        # Pad similarities to max_text_len to match ContrastiveEmbed expectations
        #max_text_len = 256  # Should match ContrastiveEmbed.max_text_len
        max_text_len = self.d_model
        original_text_len = sim_flat.shape[-1]
        if original_text_len < max_text_len:
            padding_size = max_text_len - original_text_len
            sim_flat = F.pad(sim_flat, (0, padding_size), value=0.0)

        # Apply spatial padding mask to similarities - set padded regions to 0
        # mask_flatten: [B, L] where True = padded, False = valid
        sim_flat_masked = sim_flat.masked_fill(mask_flatten.unsqueeze(-1), 0.0) #double

        # store similarity and meta information in text_dict for downstream use
        # keep keys explicit so postprocessor can reshape using spatial_shapes and level_start_index
        if text_dict is not None:
            # store flat similarity (not reshaped) and spatial meta for reconstructing per-level maps
            try:
                #mem_sim = sim_flat_masked.detach()
                mem_sim = sim_flat_masked
                text_dict["mem_text_sim_flat"] = mem_sim
                text_dict["mem_spatial_shapes"] = spatial_shapes
                text_dict["mem_level_start_index"] = level_start_index
                text_dict["mem_padding_mask"] = mask_flatten  # Store padding mask for external use
                text_dict["mem_original_text_len"] = original_text_len  # Store original text length before padding

                # reshape into per-level maps: for each level, slice the flat L range and reshape to (B, H, W, T)
                sim_levels = []
                sim_levels_avg = []
                mask_levels = []  # Store per-level masks as well
                bs = mem_sim.shape[0]
                T = mem_sim.shape[2]  # This is now max_text_len (256)
                
                # Store original text length for proper averaging (before padding)
                # original_text_len is available from the padding logic above
                
                for lvl_idx, (H, W) in enumerate(spatial_shapes.tolist()):
                    start = int(level_start_index[lvl_idx].item())
                    L = H * W
                    end = start + L
                    # slice: (B, L, T)
                    sim_lvl = mem_sim[:, start:end, :]
                    # reshape to (B, H, W, T)
                    sim_lvl_resh = sim_lvl.view(bs, H, W, T)
                    sim_levels.append(sim_lvl_resh)
                    
                    # Extract and reshape mask for this level
                    mask_lvl = mask_flatten[:, start:end]  # [B, L]
                    mask_lvl_resh = mask_lvl.view(bs, H, W)  # [B, H, W]
                    mask_levels.append(mask_lvl_resh)
                    
                    # average over valid text tokens only to get (B, H, W)
                    # Only average over original text tokens, not padded ones
                    if original_text_len < T:
                        sim_avg = sim_lvl_resh[:, :, :, :original_text_len].mean(dim=-1)  # [B, H, W]
                    else:
                        sim_avg = sim_lvl_resh.mean(dim=-1)  # [B, H, W]
                    
                    # Zero out padded spatial regions in the averaged similarities
                    sim_avg = sim_avg.masked_fill(mask_lvl_resh, 0.0)
                    sim_levels_avg.append(sim_avg)

                text_dict["mem_text_sim_levels"] = sim_levels
                text_dict["mem_text_sim_levels_avg"] = sim_levels_avg
                text_dict["mem_mask_levels"] = mask_levels  # Store per-level masks
            except Exception:
                # if text_dict is some other mapping, avoid crashing the forward pass
                pass

        # Return original items; do not change return arity to avoid touching callers.
        return hs, references, hs_enc, ref_enc, init_box_proposal
