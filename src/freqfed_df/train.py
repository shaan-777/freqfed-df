"""Training and evaluation loops."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader


def device_from_arg(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def route_for_family(family: str) -> str:
    if family == "gan":
        return "gan"
    if family == "diffusion":
        return "diffusion"
    return "auto"


def set_expert_training(model: nn.Module, family: str) -> None:
    """Freeze the opposite frequency expert on family-specific clients."""
    for name, param in model.named_parameters():
        if family == "gan" and name.startswith("diffusion_expert"):
            param.requires_grad = False
        elif family == "diffusion" and name.startswith("gan_expert"):
            param.requires_grad = False
        else:
            param.requires_grad = True


def train_one_client(
    model: nn.Module,
    loader: DataLoader,
    family: str,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int]:
    model.to(device)
    model.train()
    set_expert_training(model, family)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    loss_fn = nn.CrossEntropyLoss()
    route = route_for_family(family)
    samples = 0

    for _ in range(epochs):
        for batch in loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images, route=route), labels)
            loss.backward()
            optimizer.step()
            samples += labels.numel()

    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    return state, samples


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.to(device)
    model.eval()
    y_true: list[int] = []
    y_prob: list[float] = []
    families: list[str] = []

    for batch in loader:
        images = batch["image"].to(device)
        logits = model(images, route="auto")
        probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        y_prob.extend(probs.tolist())
        y_true.extend(batch["label"].numpy().tolist())
        families.extend(batch["family"])

    return compute_metrics(y_true, y_prob, families)


def compute_metrics(y_true: list[int], y_prob: list[float], families: list[str]) -> dict[str, float]:
    y_pred = [1 if p >= 0.5 else 0 for p in y_prob]
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": safe_auc(y_true, y_prob),
    }

    by_family: dict[str, list[int]] = defaultdict(list)
    for i, family in enumerate(families):
        by_family[family].append(i)

    for family in ("gan", "diffusion"):
        indices = by_family.get(family, [])
        if not indices:
            continue
        fam_true = [y_true[i] for i in indices]
        fam_prob = [y_prob[i] for i in indices]
        fam_pred = [y_pred[i] for i in indices]
        metrics[f"{family}_f1"] = float(f1_score(fam_true, fam_pred, zero_division=0))
        metrics[f"{family}_auc"] = safe_auc(fam_true, fam_prob)

    return metrics


def safe_auc(y_true: list[int], y_prob: list[float]) -> float:
    if len(set(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(np.asarray(y_true), np.asarray(y_prob)))

