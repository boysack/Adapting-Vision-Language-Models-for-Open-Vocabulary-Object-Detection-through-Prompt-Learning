#!/bin/bash

# LoCoOp Patch Visualization Script
# This script visualizes the non-topk patches used for LoCoOp regularization

# Configuration
CONFIG_FILE="groundingdino/config/GroundingDINO_SwinB_cfg_coop_locoop.py"
CHECKPOINT_PATH="prompt_checkpoint_best.pth"  # Update this path
OUTPUT_DIR="locoop_visualization"

# Default parameters (can be overridden by command line arguments)
BOX_THRESHOLD=0.3
TEXT_THRESHOLD=0.25
LOCOOP_TOP_K=0.4  # Should match your config file

# Check if required arguments are provided
if [ $# -lt 2 ]; then
    echo "Usage: $0 <image_path> <text_prompt> [box_threshold] [text_threshold] [locoop_top_k]"
    echo "Example: $0 /path/to/image.jpg 'person . car . bicycle .' 0.3 0.25 0.4"
    exit 1
fi

IMAGE_PATH=$1
TEXT_PROMPT=$2

# Override defaults if provided
if [ $# -ge 3 ]; then
    BOX_THRESHOLD=$3
fi
if [ $# -ge 4 ]; then
    TEXT_THRESHOLD=$4
fi
if [ $# -ge 5 ]; then
    LOCOOP_TOP_K=$5
fi

echo "=== LoCoOp Patch Visualization ==="
echo "Config: $CONFIG_FILE"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Image: $IMAGE_PATH"
echo "Text Prompt: $TEXT_PROMPT"
echo "Box Threshold: $BOX_THRESHOLD"
echo "Text Threshold: $TEXT_THRESHOLD"
echo "LoCoOp Top-K: $LOCOOP_TOP_K"
echo "Output Directory: $OUTPUT_DIR"
echo "=================================="

# Run the visualization
python demo/visualize_locoop_patches.py \
    --config_file $CONFIG_FILE \
    --checkpoint_path $CHECKPOINT_PATH \
    --image_path "$IMAGE_PATH" \
    --text_prompt "$TEXT_PROMPT" \
    --output_dir $OUTPUT_DIR \
    --box_threshold $BOX_THRESHOLD \
    --text_threshold $TEXT_THRESHOLD \
    --locoop_top_k $LOCOOP_TOP_K

echo "Visualization completed! Check the '$OUTPUT_DIR' directory for results."