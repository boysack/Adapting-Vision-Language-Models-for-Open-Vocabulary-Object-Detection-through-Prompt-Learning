#!/usr/bin/env python3
"""
Script to run LoCoOp visualization on Roboflow dataset images
"""

import os
import json
import argparse
import subprocess
import glob
from pathlib import Path


def load_roboflow_dataset_info(json_path):
    """Load Roboflow dataset information"""
    with open(json_path, 'r') as f:
        return json.load(f)


def find_dataset_images(dataset_info, data_root="data"):
    """Find images in the Roboflow dataset"""
    dataset = dataset_info['datasets'][0]
    workspace = dataset['workspace']
    project = dataset['project']
    version = dataset['version']
    
    # Construct dataset path
    dataset_path = os.path.join(data_root, f"{workspace}-{project}-{version}")
    
    # Look for images in common locations
    image_dirs = [
        os.path.join(dataset_path, "train"),
        os.path.join(dataset_path, "valid"),
        os.path.join(dataset_path, "test"),
        dataset_path
    ]
    
    images = []
    for img_dir in image_dirs:
        if os.path.exists(img_dir):
            # Find all image files
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
                images.extend(glob.glob(os.path.join(img_dir, ext)))
                images.extend(glob.glob(os.path.join(img_dir, '**', ext), recursive=True))
    
    return list(set(images))  # Remove duplicates


def get_class_names_from_dataset(dataset_path):
    """Extract class names from dataset annotations"""
    # Look for classes.txt or similar files
    class_files = [
        os.path.join(dataset_path, "classes.txt"),
        os.path.join(dataset_path, "obj.names"),
        os.path.join(dataset_path, "_classes.txt")
    ]
    
    for class_file in class_files:
        if os.path.exists(class_file):
            with open(class_file, 'r') as f:
                classes = [line.strip() for line in f.readlines() if line.strip()]
                return classes
    
    # Look for annotations.json (COCO format)
    annotations_files = [
        os.path.join(dataset_path, "annotations.json"),
        os.path.join(dataset_path, "train", "_annotations.coco.json"),
        os.path.join(dataset_path, "valid", "_annotations.coco.json")
    ]
    
    for ann_file in annotations_files:
        if os.path.exists(ann_file):
            try:
                with open(ann_file, 'r') as f:
                    coco_data = json.load(f)
                    if 'categories' in coco_data:
                        classes = [cat['name'] for cat in coco_data['categories']]
                        return classes
            except:
                continue
    
    return []


def run_visualization(config_file, checkpoint_path, image_path, text_prompt, output_dir, 
                     box_threshold=0.3, text_threshold=0.25, locoop_top_k=0.4, cpu_only=False):
    """Run the LoCoOp visualization script"""
    cmd = [
        "python", "demo/visualize_locoop_patches.py",
        "--config_file", config_file,
        "--checkpoint_path", checkpoint_path,
        "--image_path", image_path,
        "--text_prompt", text_prompt,
        "--output_dir", output_dir,
        "--box_threshold", str(box_threshold),
        "--text_threshold", str(text_threshold),
        "--locoop_top_k", str(locoop_top_k)
    ]
    
    if cpu_only:
        cmd.append("--cpu-only")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, cwd="GroundingDINO")
        if result.returncode == 0:
            print(f"✓ Visualization completed for {os.path.basename(image_path)}")
            return True
        else:
            print(f"✗ Error processing {os.path.basename(image_path)}: {result.stderr}")
            return False
    except Exception as e:
        print(f"✗ Exception processing {os.path.basename(image_path)}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser("Run LoCoOp visualization on Roboflow dataset")
    parser.add_argument("--dataset_info", type=str, default="roboflow_datasets_info_first_only.json",
                       help="Path to Roboflow dataset info JSON")
    parser.add_argument("--config_file", type=str, 
                       default="GroundingDINO/groundingdino/config/GroundingDINO_SwinB_cfg_coop_locoop.py",
                       help="Path to config file")
    parser.add_argument("--checkpoint_path", type=str, required=True,
                       help="Path to checkpoint file")
    parser.add_argument("--data_root", type=str, default="data",
                       help="Root directory for datasets")
    parser.add_argument("--output_dir", type=str, default="locoop_visualization_roboflow",
                       help="Output directory for visualizations")
    parser.add_argument("--max_images", type=int, default=10,
                       help="Maximum number of images to process")
    parser.add_argument("--box_threshold", type=float, default=0.3,
                       help="Box threshold")
    parser.add_argument("--text_threshold", type=float, default=0.25,
                       help="Text threshold")
    parser.add_argument("--locoop_top_k", type=float, default=0.4,
                       help="LoCoOp top-k parameter")
    parser.add_argument("--cpu-only", action="store_true",
                       help="Run on CPU only")
    
    args = parser.parse_args()
    
    print("=== LoCoOp Roboflow Dataset Visualization ===")
    
    # Load dataset info
    if not os.path.exists(args.dataset_info):
        print(f"Error: Dataset info file not found: {args.dataset_info}")
        return
    
    dataset_info = load_roboflow_dataset_info(args.dataset_info)
    print(f"Dataset: {dataset_info['datasets'][0]['workspace']}-{dataset_info['datasets'][0]['project']}")
    
    # Find images
    images = find_dataset_images(dataset_info, args.data_root)
    if not images:
        print("No images found in dataset!")
        return
    
    print(f"Found {len(images)} images")
    
    # Get class names for text prompt
    dataset = dataset_info['datasets'][0]
    dataset_path = os.path.join(args.data_root, f"{dataset['workspace']}-{dataset['project']}-{dataset['version']}")
    class_names = get_class_names_from_dataset(dataset_path)
    
    if class_names:
        text_prompt = " . ".join(class_names) + " ."
        print(f"Using class names: {class_names}")
    else:
        # Fallback for X-ray dataset based on your JSON
        text_prompt = "object . item . anomaly ."
        print(f"No class names found, using fallback: {text_prompt}")
    
    print(f"Text prompt: {text_prompt}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Process images
    processed = 0
    successful = 0
    
    for i, image_path in enumerate(images[:args.max_images]):
        print(f"\nProcessing image {i+1}/{min(len(images), args.max_images)}: {os.path.basename(image_path)}")
        
        # Create subdirectory for this image
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        image_output_dir = os.path.join(args.output_dir, image_name)
        
        success = run_visualization(
            args.config_file, args.checkpoint_path, image_path, text_prompt,
            image_output_dir, args.box_threshold, args.text_threshold,
            args.locoop_top_k, args.cpu_only
        )
        
        processed += 1
        if success:
            successful += 1
    
    print(f"\n=== Summary ===")
    print(f"Processed: {processed}/{min(len(images), args.max_images)} images")
    print(f"Successful: {successful}/{processed} images")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()