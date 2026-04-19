"""
CIFAR-10 data loading with standard augmentation.
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


def get_cifar10_loaders(data_dir='./data', batch_size=128, num_workers=4, val_split=0.1):
    """
    Returns (train_loader, val_loader, test_loader).
    
    Training augmentation: random crop + horizontal flip (standard CIFAR protocol).
    Normalisation: CIFAR-10 channel means and stds.
    """

    MEAN = (0.4914, 0.4822, 0.4465)
    STD  = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    # Full training set
    full_train = datasets.CIFAR10(root=data_dir, train=True,
                                  download=True, transform=train_transform)

    # Split off a validation set
    n_val   = int(len(full_train) * val_split)
    n_train = len(full_train) - n_val
    train_set, val_set = random_split(
        full_train, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    # Val set should not be augmented — re-create with test_transform
    val_base = datasets.CIFAR10(root=data_dir, train=True,
                                download=True, transform=test_transform)
    # Wrap with the same indices
    val_set = torch.utils.data.Subset(val_base, val_set.indices)

    test_set = datasets.CIFAR10(root=data_dir, train=False,
                                download=True, transform=test_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader
