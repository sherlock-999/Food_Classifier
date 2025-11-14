import torch
from dataclasses import dataclass
from pathlib import Path
import random, numpy as np
import logging
import os

# -------------------------
# SPEED SETTINGS
# -------------------------
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = Path("/home/users/ntu/d230009/scratch/Food_Classifier/output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

# -------------------------
# LOGGING SETUP
# -------------------------
def setup_logging(log_dir, experiment_name):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(experiment_name)
    logger.setLevel(logging.INFO)
    
    # Remove existing handlers to avoid duplicates
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # File handler - Save as .txt
    file_handler = logging.FileHandler(log_dir / f"{experiment_name}.txt")
    file_handler.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Format
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

import datetime

# Add to the end of the config.py file
def get_unique_experiment_name(cfg):
    """Generate a unique experiment name with timestamp"""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{cfg.experiment_name}_{cfg.freeze_strategy}"
    if cfg.use_mixup:
        exp_name += f"_mixup_{cfg.mixup_alpha}"
    if cfg.use_triplet_loss:
        exp_name += f"_triplet_m{cfg.triplet_margin}_w{cfg.triplet_weight}"
    exp_name += f"_{timestamp}"
    return exp_name

# -------------------------
# CONFIG CLASS
# -------------------------
@dataclass
class CFG:

    img_size: int = 224
    batch_size: int = 64
    epochs: int = 15
    lr: float = 1e-3
    weight_decay: float = 0.01
    early_stopping_patience: int = 3
    num_classes: int = 101
    save_best_only: bool = True
    model_name: str = "convnext_tiny_fast"

    log_dir: str = "/home/users/ntu/d230009/scratch/Food_Classifier/logs"
    
    experiment_name: str = "convnext_food_classifier"
    # Base name for this experiment (will be combined with other settings for unique names)
    


    freeze_strategy: str = "last_stage"
    # - "feature_extractor": Freeze entire feature extractor, train only classifier head
    # - "last_stage": Freeze all stages except the last one, train last stage + classifier
    
    
    use_mixup: bool = True
    # Whether to use MixUp data augmentation

    use_triplet_loss: bool = False
    # Whether to use Triplet Loss in addition to CrossEntropy

    
    mixup_alpha: float = 0.8
    # Strength of MixUp augmentation (0.0 = no MixUp, higher = stronger mixing)

    triplet_margin: float = 0.2
    # Margin for Triplet Loss (controls how far apart positive/negative samples should be)
    # Recommended values: 0.1 to 0.5
    
    triplet_weight: float = 0.1
    # Weight of Triplet Loss relative to CrossEntropy Loss
    # Higher values = more emphasis on Triplet Loss
    # Recommended values: 0.05 to 0.2