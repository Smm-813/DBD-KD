import numpy as np
import os
import random
from typing import Tuple, Dict, Optional

import torch
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Subset
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def set_seed(seed: int = 42, rank: int = 0):

    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)



def build_transforms(img_size: int):

    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    eval_tfms = transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    return train_tfms, eval_tfms


def check_class_consistency(datasets_list):

    if not datasets_list:
        return

    base_classes = datasets_list[0].class_to_idx

    for i, ds in enumerate(datasets_list[1:], 1):
        if ds.class_to_idx != base_classes:
            raise RuntimeError(
                f"Class mapping mismatch: ={base_classes}，"
                f"dataset_{i}={ds.class_to_idx}"
            )


def load_datasets(data_root: str, img_size: int = 224):

    train_dir = os.path.join(data_root, "train")
    val_dir = os.path.join(data_root, "val")
    test_dir = os.path.join(data_root, "test")

    train_tfms, eval_tfms = build_transforms(img_size)

    train_ds = datasets.ImageFolder(train_dir, transform=train_tfms)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tfms)

    test_ds = None
    if os.path.isdir(test_dir):
        test_ds = datasets.ImageFolder(test_dir, transform=eval_tfms)

    datasets_list = [train_ds, val_ds]
    if test_ds is not None:
        datasets_list.append(test_ds)
    check_class_consistency(datasets_list)

    return train_ds, val_ds, test_ds, train_ds.class_to_idx


def make_dataloaders(
    data_root: str,
    img_size: int,
    batch_size: int,
    num_workers: int = 4,
    limit_samples: Optional[Dict[str, int]] = None,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader], Dict[str, int]]:

    train_ds, val_ds, test_ds, class_to_idx = load_datasets(data_root, img_size)

    if limit_samples:
        if "train" in limit_samples and limit_samples["train"] > 0:
            train_ds = Subset(train_ds, list(range(min(limit_samples["train"], len(train_ds)))))
        if "val" in limit_samples and limit_samples["val"] > 0:
            val_ds = Subset(val_ds, list(range(min(limit_samples["val"], len(val_ds)))))
        if test_ds is not None and "test" in limit_samples and limit_samples["test"] > 0:
            test_ds = Subset(test_ds, list(range(min(limit_samples["test"], len(test_ds)))))

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )

    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    test_loader = None
    if test_ds is not None:
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True
        )

    return train_loader, val_loader, test_loader, class_to_idx


@torch.no_grad()
def evaluate(model, loader, criterion, device):

    if loader is None:
        return None, None

    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        running_loss += loss.item() * inputs.size(0)
        pred = outputs.argmax(dim=1)
        correct += pred.eq(targets).sum().item()
        total += targets.size(0)

    if total == 0:
        return 0.0, 0.0

    return running_loss / total, correct / total
