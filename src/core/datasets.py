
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
    NoisyLabelDataset = None  # type: ignore

def _flip_labels(y: np.ndarray, num_classes: int, flip_mask: np.ndarray, rng: np.random.Generator):
    if num_classes <= 1 or flip_mask.sum() == 0:
        return y
    y = y.copy()
    cur = y[flip_mask]
    rand = rng.integers(0, num_classes - 1, size=cur.shape[0])
    new = rand + (rand >= cur).astype(int)
    y[flip_mask] = new
    return y

def apply_tabular_noise(X: np.ndarray, y: np.ndarray, noise_cfg: dict, rng: np.random.Generator, num_classes: int):
    Xn, yn = X, y
    stats = {}
    if not noise_cfg:
        return Xn, yn, stats
    p_missing = float(noise_cfg.get("missing_value_prob", 0.0))
    if p_missing > 0.0:
        Xn = Xn.astype(float, copy=False)
        mask = rng.random(Xn.shape) < p_missing
        Xn[mask] = np.nan
        stats["missing_value_prob"] = p_missing
        stats["missing_value_frac"] = float(mask.mean())
    feature_noise_std = float(noise_cfg.get("feature_noise_std", 0.0))
    if feature_noise_std > 0.0:
        Xn = Xn.astype(float, copy=False)
        Xn = Xn + rng.normal(0.0, feature_noise_std, size=Xn.shape)
        stats["feature_noise_std"] = feature_noise_std
    label_flip_prob = float(noise_cfg.get("label_flip_prob", 0.0))
    if label_flip_prob > 0.0:
        yn = yn.astype(int, copy=False)
        flip_mask = rng.random(yn.shape[0]) < label_flip_prob
        yn = _flip_labels(yn, num_classes, flip_mask, rng)
        stats["label_flip_prob"] = label_flip_prob
        stats["label_flip_frac"] = float(flip_mask.mean())
    return Xn, yn, stats

if HAS_TORCH:
    class NoisyLabelDataset(torch.utils.data.Dataset):
        def __init__(self, base, num_classes: int, label_flip_prob: float = 0.0,
                     image_noise_std: float = 0.0, rng: np.random.Generator = None):
            self.base = base
            self.num_classes = int(num_classes)
            self.label_flip_prob = float(label_flip_prob)
            self.image_noise_std = float(image_noise_std)
            self.rng = rng or np.random.default_rng()
            self._noisy_labels = None
            self.label_flip_frac = 0.0
            if self.label_flip_prob > 0.0:
                labels = []
                flip_count = 0
                for i in range(len(base)):
                    _, y = base[i]
                    if self.rng.random() < self.label_flip_prob:
                        y = int(_flip_labels(np.array([int(y)]), self.num_classes,
                                             np.array([True]), self.rng)[0])
                        flip_count += 1
                    labels.append(int(y))
                self._noisy_labels = labels
                self.label_flip_frac = float(flip_count / len(base)) if len(base) else 0.0

        def __len__(self):
            return len(self.base)

        def __getitem__(self, idx):
            x, y = self.base[idx]
            if self._noisy_labels is not None:
                y = self._noisy_labels[idx]
            if self.image_noise_std > 0.0:
                x = x + torch.randn_like(x) * self.image_noise_std
                x = torch.clamp(x, 0.0, 1.0)
            return x, y

def load_tabular(name: str = "adult", test_size: float = 0.2, random_state: int = 42,
                 fetch_from_openml: bool = True, use_local_csv: bool = False,
                 local_csv_path: str = "", local_target_column: str = ""):
    # Returns X_train, X_val, y_train, y_val (numpy arrays).
    X, y = None, None
    local_csv_available = bool(local_csv_path and os.path.isfile(local_csv_path))

    # Prefer a local snapshot whenever it exists, even if fetch_from_openml is true.
    if (use_local_csv or local_csv_available) and local_csv_path:
        if local_csv_available:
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

def load_vision_data(data_root: str, img_size: int = 224, batch_size: int = 32,
                     num_workers: int = 2, return_datasets: bool = False):
    # Returns (train_loader, val_loader, num_classes). Falls back to CIFAR10 if ImageFolder not present.
    # When return_datasets=True, returns (train_dataset, val_dataset, num_classes) so callers can build custom loaders.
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
    if return_datasets:
        return train_ds, val_ds, num_classes
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, num_classes
