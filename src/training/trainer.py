import logging
from pathlib import Path
from typing import Dict, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from src.training.metrics import GeospatialMetrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Trainer")


class GeospatialTrainer:
    """
    Production-grade training loop optimized for NVIDIA RTX 4050 6GB VRAM.
    Leverages Automatic Mixed Precision (AMP), gradient accumulation, and LR scheduling.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        class_names: Optional[Dict[int, str]] = None,
        device: str = "cuda",
        use_amp: bool = True,
        grad_accum_steps: int = 4,
        checkpoint_dir: Path = Path("outputs/checkpoints"),
        patience: int = 5
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.use_amp = use_amp and (device == "cuda")
        self.grad_accum_steps = grad_accum_steps
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.patience = patience

        self.scaler = GradScaler(enabled=self.use_amp)
        self.best_miou = 0.0
        self.epochs_without_improvement = 0

        num_classes = getattr(model, "num_classes", 5)
        self.class_names = class_names or {i: f"Class_{i}" for i in range(num_classes)}
        self.metrics_tracker = GeospatialMetrics(num_classes=num_classes, class_names=self.class_names)

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        self.optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} [Train]")
        for step, batch in enumerate(pbar):
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)

            with autocast(enabled=self.use_amp):
                logits = self.model(images)
                loss = self.criterion(logits, masks)
                loss = loss / self.grad_accum_steps

            self.scaler.scale(loss).backward()

            if (step + 1) % self.grad_accum_steps == 0 or (step + 1) == len(self.train_loader):
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            batch_loss = loss.item() * self.grad_accum_steps
            total_loss += batch_loss
            pbar.set_postfix({"loss": f"{batch_loss:.4f}"})

        avg_loss = total_loss / len(self.train_loader)
        return avg_loss

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        self.metrics_tracker.reset()
        total_val_loss = 0.0

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1} [Val]")
        for batch in pbar:
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)

            with autocast(enabled=self.use_amp):
                logits = self.model(images)
                val_loss = self.criterion(logits, masks)

            total_val_loss += val_loss.item()
            self.metrics_tracker.update(logits, masks)

        avg_val_loss = total_val_loss / len(self.val_loader)
        results = self.metrics_tracker.compute()
        results["Val_Loss"] = avg_val_loss

        return results

    def fit(self, num_epochs: int):
        logger.info(f"Starting training on {self.device} (AMP: {self.use_amp}, Accumulation: {self.grad_accum_steps})")

        for epoch in range(num_epochs):
            train_loss = self.train_epoch(epoch)
            val_results = self.validate(epoch)

            current_miou = val_results["mIoU"]
            logger.info(
                f"Epoch {epoch+1:02d}/{num_epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_results['Val_Loss']:.4f} | "
                f"mIoU: {current_miou:.4f} | "
                f"OA: {val_results['Overall_Accuracy']:.4f}"
            )

            # Checkpoint best model
            if current_miou > self.best_miou:
                self.best_miou = current_miou
                self.epochs_without_improvement = 0
                best_model_path = self.checkpoint_dir / "best_model.pth"
                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "best_miou": self.best_miou,
                    "val_results": val_results
                }, best_model_path)
                logger.info(f"⭐️ Saved new best model checkpoint: {best_model_path} (mIoU: {current_miou:.4f})")
            else:
                self.epochs_without_improvement += 1
                if self.epochs_without_improvement >= self.patience:
                    logger.info(f"Early stopping triggered after {self.patience} epochs without improvement.")
                    break

            if self.scheduler:
                self.scheduler.step()

        logger.info(f"Training completed. Best mIoU: {self.best_miou:.4f}")
