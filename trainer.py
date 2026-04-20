"""
Trainer
=======
Handles two training modes:

1. Baseline training  — trains the original (dense) ResNet-50 from scratch
                        on CIFAR-10 using SGD with multi-step LR decay.

2. KD fine-tuning     — fine-tunes the pruned student using knowledge
                        distillation from the frozen teacher (original model).

   Loss = α · KL(student_soft || teacher_soft) · T²
        + (1-α) · CrossEntropy(student, hard_labels)

Both modes return a training history dict for dashboard visualization.
"""

import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm

from utils import get_logger


class Trainer:

    def __init__(self, model: nn.Module, device: torch.device, cfg):
        self.model  = model
        self.device = device
        self.cfg    = cfg
        self.log    = get_logger()

    # ── Baseline training ─────────────────────────────────────────────────────

    def train_baseline(self, train_loader, val_loader) -> dict:
        """
        Train from scratch.

        Returns
        -------
        dict with keys:
            'best_acc' : float
            'history'  : dict with 'train_loss', 'train_acc', 'val_loss', 'val_acc'
        """
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(
            self.model.parameters(),
            lr           = self.cfg.LR,
            momentum     = self.cfg.MOMENTUM,
            weight_decay = self.cfg.WEIGHT_DECAY,
        )
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones = self.cfg.LR_MILESTONES,
            gamma      = self.cfg.LR_GAMMA,
        )

        best_acc   = 0.0
        # Keep a valid fallback even if validation accuracy never exceeds 0.0
        best_state = copy.deepcopy(self.model.state_dict())
        history    = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

        for epoch in range(1, self.cfg.EPOCHS + 1):
            tr_loss, tr_acc = self._train_epoch(train_loader, optimizer, criterion,
                                                desc=f'Epoch {epoch}/{self.cfg.EPOCHS}')
            vl_loss, vl_acc = self._eval(val_loader, criterion)
            scheduler.step()

            history['train_loss'].append(tr_loss)
            history['train_acc'].append(tr_acc)
            history['val_loss'].append(vl_loss)
            history['val_acc'].append(vl_acc)

            if vl_acc >= best_acc:
                best_acc   = vl_acc
                best_state = copy.deepcopy(self.model.state_dict())
                torch.save(best_state,
                           os.path.join(self.cfg.CHECKPOINT_DIR, 'baseline_best.pth'))

            if epoch % 10 == 0:
                self.log.info(f'Epoch {epoch:3d}/{self.cfg.EPOCHS}  '
                              f'Train {tr_acc:.2f}%  Val {vl_acc:.2f}%  '
                              f'(best {best_acc:.2f}%)')

        # Restore best weights
        self.model.load_state_dict(best_state)
        self.log.info(f'Baseline training complete. Best val acc: {best_acc:.2f}%')

        return {'best_acc': best_acc, 'history': history}

    # ── KD fine-tuning ────────────────────────────────────────────────────────

    def finetune_with_kd(
        self,
        teacher_model: nn.Module,
        train_loader,
        val_loader,
    ) -> dict:
        """
        Fine-tune self.model (student) using the frozen teacher.

        Returns
        -------
        dict with keys:
            'best_acc' : float
            'history'  : dict with 'train_loss', 'train_acc', 'val_loss', 'val_acc'
        """
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad = False

        criterion_ce = nn.CrossEntropyLoss()
        optimizer    = optim.SGD(
            self.model.parameters(),
            lr           = self.cfg.FINETUNE_LR,
            momentum     = self.cfg.MOMENTUM,
            weight_decay = self.cfg.WEIGHT_DECAY,
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.cfg.FINETUNE_EPOCHS
        )

        T          = self.cfg.KD_TEMPERATURE
        alpha      = self.cfg.KD_ALPHA
        best_acc   = 0.0
        # Keep a valid fallback even if validation accuracy never exceeds 0.0
        best_state = copy.deepcopy(self.model.state_dict())
        history    = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

        for epoch in range(1, self.cfg.FINETUNE_EPOCHS + 1):
            self.model.train()
            total_loss = correct = total = 0

            pbar = tqdm(train_loader,
                        desc=f'Finetune {epoch}/{self.cfg.FINETUNE_EPOCHS}',
                        leave=False)

            for inputs, targets in pbar:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                optimizer.zero_grad()

                s_out = self.model(inputs)
                with torch.no_grad():
                    t_out = teacher_model(inputs)

                # Knowledge distillation loss
                kd_loss = F.kl_div(
                    F.log_softmax(s_out / T, dim=1),
                    F.softmax(t_out  / T, dim=1),
                    reduction='batchmean',
                ) * (T * T)

                ce_loss = criterion_ce(s_out, targets)
                loss    = alpha * kd_loss + (1 - alpha) * ce_loss

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * inputs.size(0)
                _, pred     = s_out.max(1)
                correct    += pred.eq(targets).sum().item()
                total      += inputs.size(0)

                pbar.set_postfix(loss=f'{loss.item():.4f}',
                                 acc=f'{100*correct/total:.1f}%')

            scheduler.step()
            vl_loss, vl_acc = self._eval(val_loader, criterion_ce)
            tr_acc  = 100.0 * correct / total
            tr_loss = total_loss / total

            history['train_loss'].append(tr_loss)
            history['train_acc'].append(tr_acc)
            history['val_loss'].append(vl_loss)
            history['val_acc'].append(vl_acc)

            if vl_acc >= best_acc:
                best_acc   = vl_acc
                best_state = copy.deepcopy(self.model.state_dict())
                torch.save(best_state,
                           os.path.join(self.cfg.CHECKPOINT_DIR, 'pruned_best.pth'))

            if epoch % 5 == 0:
                self.log.info(f'Finetune {epoch:3d}/{self.cfg.FINETUNE_EPOCHS}  '
                              f'Train {tr_acc:.2f}%  Val {vl_acc:.2f}%  '
                              f'(best {best_acc:.2f}%)')

        self.model.load_state_dict(best_state)
        self.log.info(f'Fine-tuning complete. Best val acc: {best_acc:.2f}%')

        return {'best_acc': best_acc, 'history': history}

    # ── Shared helpers ────────────────────────────────────────────────────────

    def _train_epoch(self, loader, optimizer, criterion, desc='Training'):
        self.model.train()
        total_loss = correct = total = 0

        pbar = tqdm(loader, desc=desc, leave=False)
        for inputs, targets in pbar:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            optimizer.zero_grad()
            outputs = self.model(inputs)
            loss    = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            _, pred     = outputs.max(1)
            correct    += pred.eq(targets).sum().item()
            total      += inputs.size(0)

            pbar.set_postfix(loss=f'{loss.item():.4f}',
                             acc=f'{100*correct/total:.1f}%')

        return total_loss / total, 100.0 * correct / total

    def _eval(self, loader, criterion):
        self.model.eval()
        total_loss = correct = total = 0

        with torch.no_grad():
            for inputs, targets in loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs         = self.model(inputs)
                loss            = criterion(outputs, targets)

                total_loss += loss.item() * inputs.size(0)
                _, pred     = outputs.max(1)
                correct    += pred.eq(targets).sum().item()
                total      += inputs.size(0)

        return total_loss / total, 100.0 * correct / total

    def evaluate(self, loader):
        """Quick accuracy evaluation (no loss)."""
        _, acc = self._eval(loader, nn.CrossEntropyLoss())
        return acc
