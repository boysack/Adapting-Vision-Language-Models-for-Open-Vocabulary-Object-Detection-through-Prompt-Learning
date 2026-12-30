"""Load the checkpoints saved during training."""
import argparse

import torch


def load_checkpoint(path, map_location="cpu"):
    # Checkpoints also store the training arguments as an argparse.Namespace, which
    # PyTorch >= 2.6 refuses to load unless it is explicitly allowed.
    with torch.serialization.safe_globals([argparse.Namespace]):
        return torch.load(path, map_location=map_location, weights_only=True)
