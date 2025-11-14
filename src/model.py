import torch
import torch.nn as nn
from torchvision import models
from dataset import NUM_CLASSES

class ConvNeXtTinyBaseline(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.net = models.convnext_tiny(
            weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        )
        in_feats = self.net.classifier[2].in_features
        self.net.classifier[2] = nn.Identity()
        self.head = nn.Sequential(
            nn.Linear(in_feats, 1024),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(1024, num_classes)
        )
        # Add embedding layer for triplet loss
        self.embedding = nn.Linear(in_feats, 128)  # 128-dim embedding

    def forward(self, x, return_embeddings=False):
        x = self.net.features(x)
        x = self.net.avgpool(x)
        feats = torch.flatten(x, 1)
        
        if return_embeddings:
            # Return embeddings for triplet loss
            return self.embedding(feats)
        else:
            return self.head(feats)

def freeze_convnext_stages(model, freeze_strategy="last_stage"):
    """
    Flexible freezing strategy for ConvNeXt
    
    Args:
        model: ConvNeXt model
        freeze_strategy: "feature_extractor" or "last_stage"
    """
    if freeze_strategy == "feature_extractor":
        # Case 1: Freeze Feature Extractor and only train the classifier head
        for p in model.net.features.parameters():
            p.requires_grad = False
        for p in model.head.parameters():
            p.requires_grad = True
    elif freeze_strategy == "last_stage":
        # Case 2: Freeze all stages except the last stage, train last stage + classifier head
        for i, stage in enumerate(model.net.features):
            trainable = (i == len(model.net.features) - 1)  # Only last stage is trainable
            for p in stage.parameters():
                p.requires_grad = trainable
        for p in model.head.parameters():
            p.requires_grad = True
    else:
        raise ValueError(f"Unknown freeze strategy: {freeze_strategy}")