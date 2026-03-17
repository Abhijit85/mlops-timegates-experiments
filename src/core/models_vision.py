
import time
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
import torchvision.models as models

def _resolve_weights(model_name: str, pretrained: bool):
    if not pretrained:
        return None
    if model_name == "resnet18":
        return models.ResNet18_Weights.DEFAULT
    if model_name == "resnet34":
        return models.ResNet34_Weights.DEFAULT
    if model_name == "resnet50":
        return models.ResNet50_Weights.IMAGENET1K_V2
    raise ValueError(f"Unsupported model for pretrained weights: {model_name}")

def build_resnet(num_classes: int = 10, model_name: str = "resnet18", pretrained: bool = False):
    weights = _resolve_weights(model_name, pretrained)
    if model_name == "resnet18":
        m = models.resnet18(weights=weights)
    elif model_name == "resnet34":
        m = models.resnet34(weights=weights)
    elif model_name == "resnet50":
        m = models.resnet50(weights=weights)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m

def train_with_time_budget(model: nn.Module, train_loader: DataLoader, lr: float, weight_decay: float,
                           max_epochs: int, max_seconds: float, device: str = "cpu"):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    start = time.time()
    epochs_done = 0
    for epoch in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            if (time.time() - start) >= max_seconds:
                return model, epochs_done + (epoch > 0)
        epochs_done += 1
    return model, epochs_done

def predict_logits(model: nn.Module, loader: DataLoader, device: str = "cpu"):
    model.eval()
    outs, ys = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            outs.append(logits.cpu())
            ys.append(yb)
    import torch as _torch
    logits_all = _torch.cat(outs, dim=0).numpy()
    y_all = _torch.cat(ys, dim=0).numpy()
    y_pred = logits_all.argmax(axis=1)
    return y_all, y_pred
