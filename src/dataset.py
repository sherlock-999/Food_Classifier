import os
import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import Food101
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = "/home/users/ntu/d230009/scratch/Food_Classifier/data/"

train_tfms = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(0.5),
    transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406), (0.229,0.224,0.225)),
])

valid_tfms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406), (0.229,0.224,0.225)),
])

# ---------- Dataset Loading ----------
train_base = Food101(ROOT, split="train", transform=train_tfms, download=True)
val_base   = Food101(ROOT, split="train", transform=valid_tfms, download=True)
test_ds    = Food101(ROOT, split="test",  transform=valid_tfms, download=True)
NUM_CLASSES = len(train_base.classes)

def get_labels_fast(ds):
    if hasattr(ds, "labels"): return list(map(int, ds.labels))
    if hasattr(ds, "targets"): return list(map(int, ds.targets))
    if hasattr(ds, "_labels"): return list(map(int, ds._labels))
    if hasattr(ds, "imgs"): return [lbl for (_, lbl) in ds.imgs]
    return [ds[i][1] for i in range(len(ds))]

labels_all = get_labels_fast(train_base)
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=42)
train_idx, val_idx = next(sss.split(np.zeros(len(labels_all)), labels_all))
train_ds = Subset(train_base, train_idx)
val_ds   = Subset(val_base,   val_idx)

def make_loaders(cfg):
    NUM_CPU = os.cpu_count()
    NW = min(8, max(4, NUM_CPU // 2))

    dl_kwargs = dict(
        num_workers=NW,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )

    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size,
                          shuffle=True, drop_last=True, **dl_kwargs)

    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size * 2,
                        shuffle=False, drop_last=False, **dl_kwargs)

    test_dl = DataLoader(test_ds, batch_size=cfg.batch_size * 2,
                         shuffle=False, drop_last=False, **dl_kwargs)
    return train_dl, val_dl, test_dl