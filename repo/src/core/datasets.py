
import os, warnings, numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

try:
    import openml  # noqa: F401
    HAS_OPENML = True
except Exception:
    HAS_OPENML = False

# Vision
try:
    import torch  # noqa: F401
    from torch.utils.data import DataLoader, random_split
    import torchvision
    from torchvision import transforms
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

def load_tabular(name: str = "adult", test_size: float = 0.2, random_state: int = 42,
                 fetch_from_openml: bool = True, use_local_csv: bool = False,
                 local_csv_path: str = "", local_target_column: str = ""):
    # Returns X_train, X_val, y_train, y_val (numpy arrays).
    X, y = None, None
    if use_local_csv and local_csv_path:
        if os.path.isfile(local_csv_path):
            df = pd.read_csv(local_csv_path)
            target_col = local_target_column or df.columns[-1]
            if target_col not in df.columns:
                raise ValueError(f"Target column '{target_col}' not found in {local_csv_path}")
            y_series = df[target_col]
            try:
                y = y_series.astype("category").cat.codes.values
            except Exception:
                y = y_series.values
            features = df.drop(columns=[target_col])
            X = pd.get_dummies(features, drop_first=False).values
        else:
            warnings.warn(f"Local CSV not found at {local_csv_path}; falling back to other sources.")
    if fetch_from_openml and HAS_OPENML and X is None:
        try:
            from sklearn.datasets import fetch_openml
            ds = fetch_openml(name=name, version="active", as_frame=True)
            X = ds.data.values
            try:
                y = ds.target.astype("category").cat.codes.values
            except Exception:
                y = ds.target.values
        except Exception as e:
            warnings.warn(f"OpenML fetch failed ({e}); falling back to synthetic.")
    if X is None:
        X, y = make_classification(n_samples=20000, n_features=30, n_informative=10, n_redundant=5,
                                   n_classes=2, random_state=random_state)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    return X_train, X_val, y_train, y_val

def load_vision_data(data_root: str, img_size: int = 224, batch_size: int = 32, num_workers: int = 2):
    # Returns (train_loader, val_loader, num_classes). Falls back to CIFAR10 if ImageFolder not present.
    if not HAS_TORCH:
        raise RuntimeError("PyTorch/torchvision not available for vision task.")
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    if os.path.isdir(data_root):
        dataset = torchvision.datasets.ImageFolder(root=data_root, transform=transform)
        n_total = len(dataset)
        n_val = max(1, int(0.2 * n_total))
        n_train = n_total - n_val
        train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42))
        num_classes = len(dataset.classes)
    else:
        # CIFAR10 fallback
        train_ds = torchvision.datasets.CIFAR10(root=".data", train=True, download=True, transform=transform)
        val_ds   = torchvision.datasets.CIFAR10(root=".data", train=False, download=True, transform=transform)
        num_classes = 10
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, num_classes
