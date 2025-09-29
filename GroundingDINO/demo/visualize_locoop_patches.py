import argparse
import os
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
import cv2

# Add the parent directory to the path to import groundingdino modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import groundingdino.datasets.transforms as T
from groundingdino.models import build_model
from groundingdino.util import box_ops
from groundingdino.util.slconfig import SLConfig
from groundingdino.util.utils import clean_state_dict, get_phrases_from_posmap
from groundingdino.util.vl_utils import create_positive_map_from_span


def entropy_select_topk_visualization(p, top_k, label, num_of_local_feature):
    """Extract non-Top-K regions and calculate entropy for visualization.
    
    Returns:
        selected_mask: Boolean mask indicating which local features are selected for regularization
        entropy_loss: The computed entropy loss
        pred_topk: Top-k predictions for analysis
    """
    label_repeat = label.repeat_interleave(num_of_local_feature)
    p = F.softmax(p, dim=-1)
    
    # Adaptive top_k selection based on number of classes
    num_classes = p.shape[1]
    if isinstance(top_k, float) and 0 < top_k < 1:
        # Percentage-based: top_k is a fraction (e.g., 0.4 for 40%)
        actual_top_k = max(1, int(num_classes * top_k))
    else:
        # Fixed number with bounds checking
        actual_top_k = min(top_k, num_classes)
    
    # Ensure we don't exclude all classes (leave at least 1 for regularization)
    actual_top_k = min(actual_top_k, num_classes - 1)
    
    if actual_top_k <= 0:
        # If no classes to exclude, return zero loss
        return torch.zeros(p.shape[0], dtype=torch.bool), torch.tensor(0.0, device=p.device), None
    
    pred_topk = torch.topk(p, k=actual_top_k, dim=1)[1]
    contains_label = pred_topk.eq(label_repeat.unsqueeze(1)).any(dim=1)
    selected_mask = ~contains_label  # True for patches used in regularization
    
    selected_p = p[selected_mask]
    if selected_p.shape[0] == 0:
        entropy_loss = torch.tensor(0.0, device=p.device)
    else:
        entropy_loss = -torch.mean(torch.sum(selected_p * torch.log(selected_p + 1e-5), 1))
    
    return selected_mask, entropy_loss, pred_topk


def load_image(image_path):
    """Load and preprocess image"""
    image_pil = Image.open(image_path).convert("RGB")
    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    image, _ = transform(image_pil, None)
    return image_pil, image


def load_model(model_config_path, model_checkpoint_path, cpu_only=False):
    """Load the GroundingDINO model with LoCoOp"""
    args = SLConfig.fromfile(model_config_path)
    args.device = "cuda" if not cpu_only else "cpu"
    model = build_model(args)
    checkpoint = torch.load(model_checkpoint_path, map_location="cpu")
    load_res = model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
    print(f"Model loading result: {load_res}")
    model.eval()
    return model


def get_model_outputs_with_locoop(model, image, caption, box_threshold=0.3, text_threshold=0.25, cpu_only=False):
    """Get model outputs including LoCoOp intermediate features"""
    caption = caption.lower().strip()
    if not caption.endswith("."):
        caption = caption + "."
    
    device = "cuda" if not cpu_only else "cpu"
    model = model.to(device)
    image = image.to(device)
    
    with torch.no_grad():
        outputs = model(image[None], captions=[caption])
    
    logits = outputs["pred_logits"].sigmoid()[0]  # (nq, 256)
    boxes = outputs["pred_boxes"][0]  # (nq, 4)
    
    # Filter predictions
    filt_mask = logits.max(dim=1)[0] > box_threshold
    logits_filt = logits[filt_mask]
    boxes_filt = boxes[filt_mask]
    
    # Get phrases
    tokenlizer = model.tokenizer
    tokenized = tokenlizer(caption)
    pred_phrases = []
    for logit in logits_filt:
        pred_phrase = get_phrases_from_posmap(logit > text_threshold, tokenized, tokenlizer)
        pred_phrases.append(pred_phrase + f"({str(logit.max().item())[:4]})")
    
    return {
        'boxes': boxes_filt.cpu(),
        'phrases': pred_phrases,
        'logits': logits_filt.cpu(),
        'outputs': outputs
    }


def visualize_locoop_patches(image_pil, model_outputs, locoop_top_k=0.4, output_dir="visualization"):
    """Visualize the non-topk patches used for LoCoOp regularization"""
    outputs = model_outputs['outputs']
    boxes = model_outputs['boxes']
    phrases = model_outputs['phrases']
    
    # Check if we have the required outputs for LoCoOp visualization
    if 'mem_text_sim_levels' not in outputs or not outputs['mem_text_sim_levels']:
        print("No mem_text_sim_levels found in outputs. LoCoOp visualization not possible.")
        return
    
    if 'label_map_list' not in outputs:
        print("No label_map_list found in outputs. LoCoOp visualization not possible.")
        return
    
    device = next(iter(outputs.values())).device
    sim_levels = outputs['mem_text_sim_levels']
    mask_levels = outputs.get('mem_mask_levels', None)
    spatial_shapes = outputs.get('mem_spatial_shapes', None)
    label_map_list = outputs['label_map_list']
    
    if spatial_shapes is None:
        print("No spatial_shapes found. Cannot proceed with visualization.")
        return
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save original image
    image_pil.save(os.path.join(output_dir, "original_image.jpg"))
    
    # Process each detected box
    for box_idx, (box, phrase) in enumerate(zip(boxes, phrases)):
        print(f"Processing box {box_idx}: {phrase}")
        
        # Convert box from cxcywh to pixel coordinates
        W, H = image_pil.size
        cx, cy, w, h = box
        x1 = max(0, int((cx - w/2) * W))
        y1 = max(0, int((cy - h/2) * H))
        x2 = min(W, int((cx + w/2) * W))
        y2 = min(H, int((cy + h/2) * H))
        
        if x2 <= x1 or y2 <= y1:
            continue
        
        # Use the first feature level for visualization
        if len(sim_levels) > 0 and 0 < len(sim_levels[0]):
            feat_H, feat_W = spatial_shapes[0].tolist()
            sim_map = sim_levels[0][0]  # [H, W, T] - first batch, first level
            
            # Get positive maps for class similarity conversion
            pos_maps = label_map_list[0].to(device)  # [num_classes, num_tokens]
            
            # Normalize positive maps
            for label_ind in range(len(pos_maps)):
                if pos_maps[label_ind].sum() != 0:
                    pos_maps[label_ind] = pos_maps[label_ind] / pos_maps[label_ind].sum()
            
            # Map box coordinates to feature map coordinates
            feat_x1 = max(0, int((cx - w/2) * feat_W))
            feat_y1 = max(0, int((cy - h/2) * feat_H))
            feat_x2 = min(feat_W, int((cx + w/2) * feat_W))
            feat_y2 = min(feat_H, int((cy + h/2) * feat_H))
            
            if feat_x2 <= feat_x1 or feat_y2 <= feat_y1:
                continue
            
            # Extract local features within bounding box
            local_sim = sim_map[feat_y1:feat_y2, feat_x1:feat_x2, :]  # [box_h, box_w, T]
            
            # Apply padding mask if available
            if mask_levels is not None and len(mask_levels) > 0 and 0 < len(mask_levels[0]):
                padding_mask = mask_levels[0][0]  # [H, W]
                local_mask = padding_mask[feat_y1:feat_y2, feat_x1:feat_x2]
                valid_positions = ~local_mask
                
                if not valid_positions.any():
                    continue
                
                local_sim_flat = local_sim.reshape(-1, local_sim.shape[-1])
                valid_flat = valid_positions.reshape(-1)
                local_sim_flat = local_sim_flat[valid_flat]
            else:
                local_sim_flat = local_sim.reshape(-1, local_sim.shape[-1])
            
            if local_sim_flat.shape[0] == 0:
                continue
            
            # Convert token-level similarities to class-level similarities
            original_text_len = outputs.get('mem_original_text_len', local_sim_flat.shape[-1])
            if isinstance(original_text_len, torch.Tensor):
                original_text_len = original_text_len.item()
            
            local_sim_valid = local_sim_flat[:, :original_text_len]
            pos_maps_valid = pos_maps[:, :original_text_len]
            local_class_sim = torch.mm(local_sim_valid, pos_maps_valid.T)
            
            # Apply LoCoOp selection to identify non-topk patches
            num_local_features = local_class_sim.shape[0]
            label_tensor = torch.tensor([box_idx])  # Use box index as pseudo-label
            
            selected_mask, entropy_loss, pred_topk = entropy_select_topk_visualization(
                local_class_sim, locoop_top_k, label_tensor, num_local_features
            )
            
            print(f"  - Box {box_idx}: {selected_mask.sum().item()}/{num_local_features} patches selected for regularization")
            print(f"  - Entropy loss: {entropy_loss.item():.4f}")
            
            # Create visualization
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle(f'LoCoOp Visualization - Box {box_idx}: {phrase}', fontsize=16)
            
            # 1. Original image with bounding box
            axes[0, 0].imshow(image_pil)
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, linewidth=3, edgecolor='red', facecolor='none')
            axes[0, 0].add_patch(rect)
            axes[0, 0].set_title('Original Image with Detection')
            axes[0, 0].axis('off')
            
            # 2. Feature map region
            if mask_levels is not None and len(mask_levels) > 0:
                feature_region = local_sim.mean(dim=-1).cpu().numpy()  # Average over token dimension
                im2 = axes[0, 1].imshow(feature_region, cmap='viridis')
                axes[0, 1].set_title('Feature Map Region (avg similarity)')
                plt.colorbar(im2, ax=axes[0, 1])
            else:
                axes[0, 1].text(0.5, 0.5, 'No feature map available', ha='center', va='center')
                axes[0, 1].set_title('Feature Map Region')
            
            # 3. Selected patches mask
            if mask_levels is not None and len(mask_levels) > 0:
                # Reshape selected_mask back to spatial dimensions
                if valid_positions.any():
                    selected_spatial = torch.zeros_like(valid_positions, dtype=torch.float)
                    selected_spatial[valid_positions] = selected_mask.float()
                else:
                    selected_spatial = torch.zeros((feat_y2-feat_y1, feat_x2-feat_x1))
                
                im3 = axes[1, 0].imshow(selected_spatial.cpu().numpy(), cmap='RdYlBu_r')
                axes[1, 0].set_title(f'Non-TopK Patches (k={locoop_top_k})')
                plt.colorbar(im3, ax=axes[1, 0])
            else:
                axes[1, 0].text(0.5, 0.5, 'No mask available', ha='center', va='center')
                axes[1, 0].set_title('Non-TopK Patches')
            
            # 4. Class similarity distribution
            class_sim_mean = local_class_sim.mean(dim=0).cpu().numpy()
            axes[1, 1].bar(range(len(class_sim_mean)), class_sim_mean)
            axes[1, 1].set_title('Average Class Similarities')
            axes[1, 1].set_xlabel('Class Index')
            axes[1, 1].set_ylabel('Similarity')
            
            # Save visualization
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'locoop_box_{box_idx}.png'), dpi=150, bbox_inches='tight')
            plt.close()
            
            # Create overlay visualization on original image
            create_patch_overlay(image_pil, (x1, y1, x2, y2), (feat_x1, feat_y1, feat_x2, feat_y2), 
                               selected_mask if mask_levels is not None else None, 
                               valid_positions if mask_levels is not None else None,
                               output_dir, box_idx, phrase)


def create_patch_overlay(image_pil, box_coords, feat_coords, selected_mask, valid_positions, output_dir, box_idx, phrase):
    """Create an overlay showing selected patches on the original image"""
    x1, y1, x2, y2 = box_coords
    feat_x1, feat_y1, feat_x2, feat_y2 = feat_coords
    
    # Create a copy of the image
    overlay_img = image_pil.copy()
    draw = ImageDraw.Draw(overlay_img, 'RGBA')
    
    # Draw the bounding box
    draw.rectangle([x1, y1, x2, y2], outline='red', width=3)
    
    if selected_mask is not None and valid_positions is not None:
        # Calculate patch size in original image coordinates
        patch_w = (x2 - x1) / (feat_x2 - feat_x1)
        patch_h = (y2 - y1) / (feat_y2 - feat_y1)
        
        # Reshape selected_mask back to spatial dimensions
        selected_spatial = torch.zeros_like(valid_positions, dtype=torch.bool)
        if selected_mask.sum() > 0:
            selected_spatial[valid_positions] = selected_mask
        
        # Draw selected patches
        for i in range(selected_spatial.shape[0]):
            for j in range(selected_spatial.shape[1]):
                if selected_spatial[i, j]:
                    # Calculate patch coordinates in original image
                    patch_x1 = int(x1 + j * patch_w)
                    patch_y1 = int(y1 + i * patch_h)
                    patch_x2 = int(patch_x1 + patch_w)
                    patch_y2 = int(patch_y1 + patch_h)
                    
                    # Draw semi-transparent overlay
                    draw.rectangle([patch_x1, patch_y1, patch_x2, patch_y2], 
                                 fill=(255, 0, 0, 100), outline='yellow', width=1)
    
    # Add text label
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except:
        font = ImageFont.load_default()
    
    draw.text((x1, y1-25), f"Box {box_idx}: {phrase}", fill='red', font=font)
    
    # Save overlay
    overlay_img.save(os.path.join(output_dir, f'locoop_overlay_box_{box_idx}.png'))


def main():
    parser = argparse.ArgumentParser("LoCoOp Patch Visualization", add_help=True)
    parser.add_argument("--config_file", "-c", type=str, required=True, help="path to config file")
    parser.add_argument("--checkpoint_path", "-p", type=str, required=True, help="path to checkpoint file")
    parser.add_argument("--image_path", "-i", type=str, required=True, help="path to image file")
    parser.add_argument("--text_prompt", "-t", type=str, required=True, help="text prompt")
    parser.add_argument("--output_dir", "-o", type=str, default="locoop_visualization", help="output directory")
    parser.add_argument("--box_threshold", type=float, default=0.3, help="box threshold")
    parser.add_argument("--text_threshold", type=float, default=0.25, help="text threshold")
    parser.add_argument("--locoop_top_k", type=float, default=0.4, help="LoCoOp top-k parameter")
    parser.add_argument("--cpu-only", action="store_true", help="running on cpu only!")
    
    args = parser.parse_args()
    
    print(f"Loading image from: {args.image_path}")
    print(f"Using text prompt: {args.text_prompt}")
    print(f"LoCoOp top-k: {args.locoop_top_k}")
    
    # Load image and model
    image_pil, image = load_image(args.image_path)
    model = load_model(args.config_file, args.checkpoint_path, args.cpu_only)
    
    # Get model outputs
    model_outputs = get_model_outputs_with_locoop(
        model, image, args.text_prompt, 
        args.box_threshold, args.text_threshold, args.cpu_only
    )
    
    print(f"Detected {len(model_outputs['boxes'])} objects:")
    for i, phrase in enumerate(model_outputs['phrases']):
        print(f"  {i}: {phrase}")
    
    # Visualize LoCoOp patches
    visualize_locoop_patches(image_pil, model_outputs, args.locoop_top_k, args.output_dir)
    
    print(f"Visualization saved to: {args.output_dir}")


if __name__ == "__main__":
    main()