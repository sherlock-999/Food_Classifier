from config import CFG
from train_model import train_once
from model import ConvNeXtTinyBaseline

if __name__ == "__main__":
    print("\n========== Flexible ConvNeXt Training ==========")
    cfg = CFG()
    
    # Choose model and training strategy
    model_name = "convnext_tiny_fast"
    
    model = ConvNeXtTinyBaseline(num_classes=cfg.num_classes)
    
    base_model, test_dl = train_once(cfg, model_name, model)