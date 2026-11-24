"""
PyTorch Training Loop with Validation, Early Stopping, and Checkpointing.
"""

import os
import copy
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from .models import masked_mse_loss


def set_seed(seed: int = 42):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Trainer:
    """
    Standard Trainer for Module 2 baseline deep learning models.
    """
    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        checkpoint_dir: str,
        device: Optional[str] = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        patience: int = 5,
        max_epochs: int = 25
    ):
        self.model_name = model_name
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode="min", factor=0.5, patience=2)
        self.patience = patience
        self.max_epochs = max_epochs

    def train_epoch(self, dataloader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in dataloader:
            x = batch["X"].to(self.device)
            mask = batch["mask"].to(self.device)

            self.optimizer.zero_grad()
            loss, _ = self.model.compute_loss(x, mask)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        for batch in dataloader:
            x = batch["X"].to(self.device)
            mask = batch["mask"].to(self.device)
            loss, _ = self.model.compute_loss(x, mask)
            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        history = {"train_loss": [], "val_loss": []}
        best_val_loss = float("inf")
        best_weights = None
        patience_counter = 0

        if verbose:
            print(f"[*] Training {self.model_name} on {self.device} (Max epochs: {self.max_epochs}, Patience: {self.patience})...")

        for epoch in range(1, self.max_epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.evaluate(val_loader)
            self.scheduler.step(val_loss)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if verbose:
                print(f"  Epoch {epoch:02d}/{self.max_epochs:02d} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
                ckpt_path = os.path.join(self.checkpoint_dir, f"{self.model_name}_best.pt")
                torch.save({
                    "model_name": self.model_name,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "state_dict": self.model.state_dict()
                }, ckpt_path)
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    if verbose:
                        print(f"  [!] Early stopping triggered at epoch {epoch}. Best Val Loss: {best_val_loss:.5f}")
                    break

        if best_weights is not None:
            self.model.load_state_dict(best_weights)

        return history
