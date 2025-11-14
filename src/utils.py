import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from config import DEVICE

def mixup_data(x, y, alpha=0.2):
    """Compute the mixup data. Return mixed inputs, pairs of targets, and lambda"""
    if alpha > 0.:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(DEVICE)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Compute the mixup criterion"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

class TripletLoss(nn.Module):
    """
    Triplet loss with hard negative mining
    """
    def __init__(self, margin=0.2):
        super(TripletLoss, self).__init__()
        self.margin = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, inputs, targets):
        """
        Args:
            inputs: feature matrix with shape (batch_size, feat_dim)
            targets: ground truth labels with shape (batch_size)
        """
        # Convert to float32 to avoid dtype issues with mixed precision
        inputs = inputs.float()
        targets = targets.long()
        
        n = inputs.size(0)
        
        # Compute pairwise distance
        dist = torch.pow(inputs, 2).sum(dim=1, keepdim=True).expand(n, n)
        dist = dist + dist.t()
        dist.addmm_(inputs, inputs.t(), beta=1, alpha=-2)
        dist = dist.clamp(min=1e-12).sqrt()  # for numerical stability

        # For each anchor, find the hardest positive and negative
        mask = targets.expand(n, n).eq(targets.expand(n, n).t())
        dist_ap, dist_an = [], []
        
        for i in range(n):
            # Get all positive samples (same class) for anchor i
            pos_dists = dist[i][mask[i]]
            # Get hardest positive (furthest positive)
            dist_ap.append(pos_dists.max().unsqueeze(0))
            
            # Get all negative samples (different class) for anchor i
            neg_dists = dist[i][mask[i] == 0]
            # Get hardest negative (closest negative)
            dist_an.append(neg_dists.min().unsqueeze(0))
        
        dist_ap = torch.cat(dist_ap)
        dist_an = torch.cat(dist_an)
        
        # Compute ranking loss
        y = torch.ones_like(dist_an)
        loss = self.ranking_loss(dist_an, dist_ap, y)
        return loss

def evaluate(model, dl):
    model.eval()
    preds_all, t_all = [], []
    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(DEVICE)
            xb = xb.to(memory_format=torch.channels_last)
            logits = model(xb)
            preds_all.append(logits.argmax(1).cpu().numpy())
            t_all.append(yb.numpy())
    
    acc = accuracy_score(np.concatenate(t_all), np.concatenate(preds_all))
    f1 = f1_score(np.concatenate(t_all), np.concatenate(preds_all), average="macro")
    return acc, f1