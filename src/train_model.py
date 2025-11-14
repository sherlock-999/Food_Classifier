import torch
import numpy as np
from tqdm import tqdm
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
import datetime
import json

from config import DEVICE, OUT_DIR, setup_logging, get_unique_experiment_name
from dataset import make_loaders
from model import freeze_convnext_stages
from utils import evaluate, mixup_data, mixup_criterion, TripletLoss

def train_once_regular(cfg, model_name, model):
    """Regular training with CrossEntropy and optional MixUp"""
    # Generate unique experiment name
    unique_exp_name = get_unique_experiment_name(cfg)
    
    # Setup logging
    logger = setup_logging(cfg.log_dir, unique_exp_name)
    logger.info("="*60)
    logger.info(f"STARTING REGULAR TRAINING EXPERIMENT")
    logger.info(f"Model: {model_name}")
    logger.info(f"Freeze strategy: {cfg.freeze_strategy}")
    logger.info(f"Use MixUp: {cfg.use_mixup}")
    if cfg.use_mixup:
        logger.info(f"MixUp alpha: {cfg.mixup_alpha}")
    logger.info(f"Configuration: {cfg}")
    logger.info("="*60)
    
    train_dl, val_dl, test_dl = make_loaders(cfg)

    model = model.to(DEVICE)
    model = model.to(memory_format=torch.channels_last)

    # Apply freezing strategy based on config
    freeze_convnext_stages(model, cfg.freeze_strategy)
    logger.info(f"Applied freeze strategy '{cfg.freeze_strategy}' for {model_name}")

    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable parameters: {trainable_params:,} / Total parameters: {total_params:,}")

    # Log which parameters are trainable
    for name, param in model.named_parameters():
        if param.requires_grad:
            logger.info(f"Trainable: {name}")

    opt = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                lr=cfg.lr, weight_decay=cfg.weight_decay)

    sch = OneCycleLR(opt, max_lr=cfg.lr, epochs=cfg.epochs,
                     steps_per_epoch=len(train_dl), pct_start=0.05)

    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    best_acc = -1
    best_epoch = 0
    patience_counter = 0
    
    training_logs = []

    logger.info("Starting training loop...")
    logger.info("Epoch | LR          | TrainAcc | CE      | ValAcc  | ValF1   | Status")
    logger.info("-" * 75)

    for ep in range(1, cfg.epochs + 1):
        model.train()
        ce_losses = []
        correct, total = 0, 0

        for xb, yb in tqdm(train_dl, desc=f"Epoch {ep}/{cfg.epochs}", mininterval=0.2):
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            xb = xb.to(memory_format=torch.channels_last)

            opt.zero_grad()
            
            if cfg.use_mixup:
                # Apply MixUp
                xb_mix, yb_a, yb_b, lam = mixup_data(xb, yb, cfg.mixup_alpha)
                
                with torch.amp.autocast("cuda"):
                    logits = model(xb_mix)
                    loss = mixup_criterion(criterion, logits, yb_a, yb_b, lam)
                
                # Calculate accuracy with mixed data (for logging purposes)
                with torch.no_grad():
                    preds = logits.argmax(1)
                    correct += (lam * (preds == yb_a).sum().item() + 
                               (1 - lam) * (preds == yb_b).sum().item())
            else:
                with torch.amp.autocast("cuda"):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                
                # Calculate accuracy normally
                preds = logits.argmax(1)
                correct += (preds == yb).sum().item()
            
            total += xb.size(0)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()

            ce_losses.append(loss.item())

        train_acc = correct / total
        ce_avg = float(np.mean(ce_losses))

        val_acc, val_f1 = evaluate(model, val_dl)
        lr_now = opt.param_groups[0]["lr"]

        log_entry = {
            'epoch': ep,
            'train_acc': train_acc,
            'train_loss': ce_avg,
            'val_acc': val_acc,
            'val_f1': val_f1,
            'lr': lr_now
        }
        
        training_logs.append(log_entry)

        # Log epoch summary
        status = "BEST" if val_acc > best_acc else ""
        logger.info(f"{ep:5d} | {lr_now:.2e} | {train_acc:.4f} | {ce_avg:.4f} | {val_acc:.4f} | {val_f1:.4f} | {status}")

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = ep
            if cfg.save_best_only:
                torch.save(model.state_dict(), OUT_DIR / f"{unique_exp_name}_best.pth")
            else:
                torch.save(model.state_dict(), OUT_DIR / f"{unique_exp_name}_ep_{ep}.pth")
            logger.info(f"New best model saved at epoch {ep} with val_acc={val_acc:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= cfg.early_stopping_patience:
            logger.info(f"Early stopping triggered at epoch {ep}")
            break

    # Load best model for final evaluation
    if cfg.save_best_only:
        model.load_state_dict(torch.load(OUT_DIR / f"{unique_exp_name}_best.pth"))
    
    test_acc, test_f1 = evaluate(model, test_dl)
    
    # Final summary
    logger.info("="*60)
    logger.info("TRAINING COMPLETED")
    logger.info(f"Best validation accuracy: {best_acc:.4f} at epoch {best_epoch}")
    logger.info(f"Final test accuracy: {test_acc:.4f}")
    logger.info(f"Final test F1-score: {test_f1:.4f}")
    logger.info("="*60)
    
    # Save detailed training logs as JSON
    with open(OUT_DIR / f"{unique_exp_name}_detailed_logs.json", 'w') as f:
        json.dump(training_logs, f, indent=2)
    
    # Also save as CSV-like format in the main log
    logger.info("\nDETAILED EPOCH-BY-EPOCH RESULTS:")
    logger.info("Epoch,TrainAcc,TrainLoss,ValAcc,ValF1,LR")
    for log in training_logs:
        logger.info(f"{log['epoch']},{log['train_acc']:.4f},{log['train_loss']:.4f},{log['val_acc']:.4f},{log['val_f1']:.4f},{log['lr']:.2e}")
    
    return model, test_dl

def train_once_triplet(cfg, model_name, model):
    """Training with Triplet Loss"""
    # Generate unique experiment name
    unique_exp_name = get_unique_experiment_name(cfg)
    
    # Setup logging
    logger = setup_logging(cfg.log_dir, unique_exp_name)
    logger.info("="*75)
    logger.info(f"STARTING TRIPLET TRAINING EXPERIMENT")
    logger.info(f"Model: {model_name}")
    logger.info(f"Freeze strategy: {cfg.freeze_strategy}")
    logger.info(f"Triplet margin: {cfg.triplet_margin}, Weight: {cfg.triplet_weight}")
    logger.info(f"Configuration: {cfg}")
    logger.info("="*75)
    
    train_dl, val_dl, test_dl = make_loaders(cfg)

    model = model.to(DEVICE)
    model = model.to(memory_format=torch.channels_last)

    # Apply freezing strategy based on config
    freeze_convnext_stages(model, cfg.freeze_strategy)
    logger.info(f"Applied freeze strategy '{cfg.freeze_strategy}' for {model_name}")

    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable parameters: {trainable_params:,} / Total parameters: {total_params:,}")

    # Log which parameters are trainable
    for name, param in model.named_parameters():
        if param.requires_grad:
            logger.info(f"Trainable: {name}")

    opt = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                lr=cfg.lr, weight_decay=cfg.weight_decay)

    sch = OneCycleLR(opt, max_lr=cfg.lr, epochs=cfg.epochs,
                     steps_per_epoch=len(train_dl), pct_start=0.05)

    ce_criterion = nn.CrossEntropyLoss()
    triplet_criterion = TripletLoss(margin=cfg.triplet_margin)
    scaler = torch.amp.GradScaler("cuda")

    best_acc = -1
    best_epoch = 0
    patience_counter = 0
    
    training_logs = []

    logger.info("Starting training loop...")
    logger.info("Epoch | LR          | TrainAcc | CE      | Triplet | Total   | ValAcc  | ValF1   | Status")
    logger.info("-" * 90)

    for ep in range(1, cfg.epochs + 1):
        model.train()
        ce_losses = []
        triplet_losses = []
        total_losses = []
        correct, total = 0, 0

        for xb, yb in tqdm(train_dl, desc=f"Epoch {ep}/{cfg.epochs}", mininterval=0.2):
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            xb = xb.to(memory_format=torch.channels_last)

            opt.zero_grad()
            
            with torch.amp.autocast("cuda"):
                # Get predictions and embeddings
                logits = model(xb)
                embeddings = model(xb, return_embeddings=True)
                
                # Calculate losses
                ce_loss = ce_criterion(logits, yb)
                triplet_loss = triplet_criterion(embeddings, yb)
                
                # Combine losses
                total_loss = ce_loss + cfg.triplet_weight * triplet_loss
            
            # Calculate accuracy
            preds = logits.argmax(1)
            correct += (preds == yb).sum().item()
            total += xb.size(0)

            scaler.scale(total_loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()

            ce_losses.append(ce_loss.item())
            triplet_losses.append(triplet_loss.item())
            total_losses.append(total_loss.item())

        train_acc = correct / total
        ce_avg = float(np.mean(ce_losses))
        triplet_avg = float(np.mean(triplet_losses))
        total_avg = float(np.mean(total_losses))

        val_acc, val_f1 = evaluate(model, val_dl)
        lr_now = opt.param_groups[0]["lr"]

        log_entry = {
            'epoch': ep,
            'train_acc': train_acc,
            'train_ce_loss': ce_avg,
            'train_triplet_loss': triplet_avg,
            'train_total_loss': total_avg,
            'val_acc': val_acc,
            'val_f1': val_f1,
            'lr': lr_now
        }
        
        training_logs.append(log_entry)

        # Log epoch summary
        status = "BEST" if val_acc > best_acc else ""
        logger.info(f"{ep:5d} | {lr_now:.2e} | {train_acc:.4f} | {ce_avg:.4f} | {triplet_avg:.4f} | {total_avg:.4f} | {val_acc:.4f} | {val_f1:.4f} | {status}")

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = ep
            if cfg.save_best_only:
                torch.save(model.state_dict(), OUT_DIR / f"{unique_exp_name}_best.pth")
            else:
                torch.save(model.state_dict(), OUT_DIR / f"{unique_exp_name}_ep_{ep}.pth")
            logger.info(f"New best model saved at epoch {ep} with val_acc={val_acc:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= cfg.early_stopping_patience:
            logger.info(f"Early stopping triggered at epoch {ep}")
            break

    # Load best model for final evaluation
    if cfg.save_best_only:
        model.load_state_dict(torch.load(OUT_DIR / f"{unique_exp_name}_best.pth"))
    
    test_acc, test_f1 = evaluate(model, test_dl)
    
    # Final summary
    logger.info("="*75)
    logger.info("TRAINING COMPLETED")
    logger.info(f"Best validation accuracy: {best_acc:.4f} at epoch {best_epoch}")
    logger.info(f"Final test accuracy: {test_acc:.4f}")
    logger.info(f"Final test F1-score: {test_f1:.4f}")
    logger.info("="*75)
    
    # Save detailed training logs as JSON
    with open(OUT_DIR / f"{unique_exp_name}_detailed_logs.json", 'w') as f:
        json.dump(training_logs, f, indent=2)
    
    # Also save as CSV-like format in the main log
    logger.info("\nDETAILED EPOCH-BY-EPOCH RESULTS:")
    if cfg.use_triplet_loss:
        logger.info("Epoch,TrainAcc,TrainCE,TrainTriplet,TrainTotal,ValAcc,ValF1,LR")
        for log in training_logs:
            logger.info(f"{log['epoch']},{log['train_acc']:.4f},{log['train_ce_loss']:.4f},{log['train_triplet_loss']:.4f},{log['train_total_loss']:.4f},{log['val_acc']:.4f},{log['val_f1']:.4f},{log['lr']:.2e}")
    else:
        logger.info("Epoch,TrainAcc,TrainLoss,ValAcc,ValF1,LR")
        for log in training_logs:
            logger.info(f"{log['epoch']},{log['train_acc']:.4f},{log['train_loss']:.4f},{log['val_acc']:.4f},{log['val_f1']:.4f},{log['lr']:.2e}")
    
    return model, test_dl

def train_once(cfg, model_name, model):
    """Main training function that calls appropriate training function based on config"""
    if cfg.use_triplet_loss:
        return train_once_triplet(cfg, model_name, model)
    else:
        return train_once_regular(cfg, model_name, model)