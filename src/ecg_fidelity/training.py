"""Training and inference for the neural classifier."""

import copy
import logging
import random
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .metrics import macro_auroc
from .model import ResNet1d
from .perturbations import PRINTOUT_COLUMNS
from .ptbxl import LEADS

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 30
    batch_size: int = 128
    max_lr: float = 3e-3
    weight_decay: float = 1e-2
    # Train on random 2.5 s windows, the length most leads get on a standard printout.
    # At inference, predictions are averaged over overlapping windows of the same length.
    crop: int = 250


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def random_crops(x: torch.Tensor, length: int, generator: torch.Generator) -> torch.Tensor:
    """Cut one random window per ECG, using the same window for all of its leads."""
    starts = torch.randint(x.shape[2] - length + 1, (len(x), 1), generator=generator)
    index = starts + torch.arange(length)
    return x.gather(2, index.to(x.device)[:, None, :].expand(-1, x.shape[1], -1))


def random_printed_views(
    x: torch.Tensor, length: int, jitter: int, generator: torch.Generator
) -> torch.Tensor:
    """Cut each lead to one window in the style of a 3x4 printout, for training.

    Leads of one printout column share a window, as on paper. Each column's window starts
    near its printed position, moved by up to ``jitter`` samples, so the model sees varied
    windows instead of the same four every epoch. With no jitter this is ``printed_view``.
    """
    batch, _, samples = x.shape
    columns = torch.tensor([PRINTOUT_COLUMNS[lead] for lead in LEADS])
    n_columns = int(columns.max()) + 1
    shift = torch.randint(-jitter, jitter + 1, (batch, n_columns), generator=generator)
    starts = (torch.arange(n_columns) * length + shift).clamp(0, samples - length)
    index = starts[:, columns, None] + torch.arange(length)
    return x.gather(2, index.to(x.device))


Augment = Callable[[torch.Tensor, torch.Generator], torch.Tensor]


@torch.no_grad()
def predict(model: nn.Module, signals: np.ndarray, crop: int, batch_size: int = 512) -> np.ndarray:
    """Return class probabilities averaged over half-overlapping windows."""
    device = next(model.parameters()).device
    model.eval()
    last_start = signals.shape[2] - crop
    starts = sorted({*range(0, last_start + 1, max(crop // 2, 1)), last_start})
    batches = []
    for i in range(0, len(signals), batch_size):
        x = torch.from_numpy(signals[i : i + batch_size]).to(device)
        windows = [torch.sigmoid(model(x[:, :, s : s + crop])) for s in starts]
        batches.append(torch.stack(windows).mean(dim=0).cpu().numpy())
    return np.concatenate(batches)


def fit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    config: TrainConfig,
    seed: int,
    device: str,
    augment: Augment | None = None,
) -> tuple[ResNet1d, list[dict]]:
    """Train one model and return it as it was at its best validation epoch.

    ``augment`` turns a batch of training ECGs into model inputs; by default each ECG is cut
    to a random window of ``config.crop`` samples. ``x_val`` is given in the form the model
    will see at test time.
    """
    if augment is None:

        def augment(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
            return random_crops(batch, config.crop, generator)

    seed_everything(seed)
    generator = torch.Generator().manual_seed(seed)
    model = ResNet1d(
        n_leads=x_train.shape[1],
        n_classes=y_train.shape[1],
        mean=x_train.mean(dtype=np.float64),
        std=x_train.std(dtype=np.float64),
    ).to(device)
    x = torch.from_numpy(x_train).to(device)
    y = torch.from_numpy(y_train).to(device)

    # Drop the last partial batch: batch norm is unreliable on a handful of ECGs.
    steps = len(x) // config.batch_size
    if steps == 0:
        raise ValueError(f"need at least {config.batch_size} training ECGs, got {len(x)}")
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.max_lr, total_steps=steps * config.epochs
    )
    loss_fn = nn.BCEWithLogitsLoss()

    history, best_score, best_state = [], -np.inf, None
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = torch.randperm(len(x), generator=generator).to(device)
        total_loss = 0.0
        for step in range(steps):
            rows = order[step * config.batch_size : (step + 1) * config.batch_size]
            loss = loss_fn(model(augment(x[rows], generator)), y[rows])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            total_loss += loss.item()

        score = macro_auroc(y_val, predict(model, x_val, config.crop))
        history.append(
            {
                "seed": seed,
                "epoch": epoch,
                "train_loss": total_loss / steps,
                "val_macro_auroc": score,
            }
        )
        log.info("seed %d epoch %2d  loss %.4f  val AUROC %.4f", *history[-1].values())
        if score > best_score:
            best_score, best_state = score, copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("validation AUROC was never defined; training diverged")
    model.load_state_dict(best_state)
    return model, history
