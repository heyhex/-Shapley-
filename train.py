import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
from typing import Dict, Callable, Optional
from models import MLPNet

def _train_model_with_history(
    device: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    epochs: int,
    model_name: str,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict:
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "epochs": []}
    best_val_acc = 0.0
    patience = 10
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            pred = torch.argmax(out, dim=1)
            train_total += by.size(0)
            train_correct += (pred == by).sum().item()

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                loss = criterion(out, by)
                val_loss += loss.item()
                pred = torch.argmax(out, dim=1)
                val_total += by.size(0)
                val_correct += (pred == by).sum().item()

        tr_loss = train_loss / max(1, len(train_loader))
        va_loss = val_loss / max(1, len(val_loader))
        tr_acc = 100.0 * train_correct / max(1, train_total)
        va_acc = 100.0 * val_correct / max(1, val_total)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["epochs"].append(epoch + 1)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            patience_counter = 0
        else:
            patience_counter += 1

        if log_fn and ((epoch + 1) % 10 == 0 or epoch == 0):
            log_fn(
                f"{model_name} Epoch {epoch+1}/{epochs}: "
                f"Train Loss={tr_loss:.4f}, Train Acc={tr_acc:.2f}%, "
                f"Val Loss={va_loss:.4f}, Val Acc={va_acc:.2f}%"
            )

        if patience_counter >= patience:
            if log_fn:
                log_fn(f"{model_name} early stop at epoch {epoch+1}")
            break

    return history


def _train_single_mlp_model(
    device: str,
    x_data: torch.Tensor,
    y_data: torch.Tensor,
    input_dim: int,
    model_name: str,
    epochs: int,
    batch_size: int,
    validation_split: float,
    learning_rate: float,
    log_fn: Optional[Callable[[str], None]] = None,
):
    n = len(x_data)
    if n < 2:
        raise ValueError(f"{model_name}: 样本太少(n={n})，无法进行含BatchNorm训练")

    val_size = int(n * validation_split)
    val_size = max(1, min(val_size, n - 1))  # 保证 train/val 都非空

    indices = torch.randperm(n)
    train_idx, val_idx = indices[val_size:], indices[:val_size]

    train_ds = TensorDataset(x_data[train_idx], y_data[train_idx])
    val_ds = TensorDataset(x_data[val_idx], y_data[val_idx])

    # 训练阶段避免最后一个 batch 只有 1 个样本
    train_bs = max(2, min(batch_size, len(train_ds))) if len(train_ds) > 1 else 1
    val_bs = max(1, min(batch_size, len(val_ds)))

    train_loader = DataLoader(
        train_ds,
        batch_size=train_bs,
        shuffle=True,
        drop_last=(len(train_ds) > 1),  # 防止 BN 收到 size=1 的 batch
    )
    val_loader = DataLoader(val_ds, batch_size=val_bs, shuffle=False, drop_last=False)

    if len(train_loader) == 0:
        raise ValueError(f"{model_name}: train_loader 为空，请检查样本量/划分比例")

    model = MLPNet(forward_passes=50, mode="point", input_dim=input_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 类别缺失时避免除零
    class_counts = torch.bincount(y_data, minlength=2).float()
    class_counts = torch.clamp(class_counts, min=1.0)
    class_weights = (len(y_data) / (2.0 * class_counts)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    history = _train_model_with_history(
        device, model, train_loader, val_loader, optimizer, criterion, epochs, model_name, log_fn
    )
    return model, history


def train_dual_models_mlp(
    state: Dict,
    x_train,
    y_train,
    input_dim: int,
    epochs: int = 40,
    batch_size: int = 128,
    validation_split: float = 0.2,
    learning_rate: float = 0.0005,
):
    device = state["device"]
    def log_fn(msg: str):
        if state.get("logger"):
            state["logger"].info(msg)
        print(msg, flush=True)

    x_tensor = torch.FloatTensor(x_train)
    y_tensor = torch.LongTensor(y_train)

    x_a, y_a = x_tensor, y_tensor
    x_b, y_b = x_tensor, y_tensor

    model_a, hist_a = _train_single_mlp_model(
        device, x_a, y_a, input_dim, "Model_A", epochs, batch_size, validation_split, learning_rate, log_fn
    )
    model_b, hist_b = _train_single_mlp_model(
        device, x_b, y_b, input_dim, "Model_B", epochs, batch_size, validation_split, learning_rate, log_fn
    )

    model_dir = os.path.join(state["output_dir"], "models")
    os.makedirs(model_dir, exist_ok=True)

    # 固定文件名：每次重训覆盖
    state["model_a_path"] = os.path.join(model_dir, "model_a_mlp_latest.pth")
    state["model_b_path"] = os.path.join(model_dir, "model_b_mlp_latest.pth")
    torch.save(model_a.state_dict(), state["model_a_path"])
    torch.save(model_b.state_dict(), state["model_b_path"])

    return state["model_a_path"], state["model_b_path"]