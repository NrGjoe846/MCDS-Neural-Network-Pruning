"""
main.py — MCDS Pruning Pipeline
================================

Full workflow:

  Step 1  Train baseline ResNet-50 on CIFAR-10
  Step 2  Collect filter gradients via backward pass
  Step 3  Build per-layer cosine-similarity graphs
  Step 4  Run MCDS approximation → select filters to keep
  Step 5  Apply structural pruning (surgery on conv/BN weights)
  Step 6  Fine-tune pruned model with Knowledge Distillation
  Step 7  Evaluate: accuracy, compression, FLOPs, connectivity

Usage
-----
  python main.py                  # full pipeline from scratch
  python main.py --skip-train     # skip Step 1 (loads saved checkpoint)

Flags
-----
  --skip-train      Load baseline checkpoint instead of re-training
  --threshold FLOAT Cosine similarity threshold θ (default 0.6)
  --epochs INT      Override training epochs
"""

import os
import copy
import argparse
import torch

from config        import Config
from model         import get_model
from data_loader   import get_cifar10_loaders
from graph_builder import NetworkGraphBuilder, collect_gradients
from mcds_solver   import solve_all_layers
from pruner        import MCDSPruner
from trainer       import Trainer
from evaluator     import Evaluator


# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='MCDS Neural Network Pruning')
    p.add_argument('--skip-train', action='store_true',
                   help='Skip baseline training, load saved checkpoint')
    p.add_argument('--threshold',  type=float, default=None,
                   help='Cosine similarity threshold θ')
    p.add_argument('--epochs',     type=int,   default=None,
                   help='Override training epochs')
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = Config()

    if args.threshold is not None:
        cfg.SIMILARITY_THRESHOLD = args.threshold
    if args.epochs is not None:
        cfg.EPOCHS = args.epochs

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n  Device : {device}')
    print(f'  Config : threshold={cfg.SIMILARITY_THRESHOLD}  '
          f'α={cfg.ALPHA}  β={cfg.BETA}  γ={cfg.GAMMA}\n')

    # ── Data ─────────────────────────────────────────────────────────────────
    print('─'*60)
    print('  Loading CIFAR-10 …')
    train_loader, val_loader, test_loader = get_cifar10_loaders(
        data_dir    = cfg.DATA_DIR,
        batch_size  = cfg.BATCH_SIZE,
        num_workers = cfg.NUM_WORKERS,
    )

    # ── Step 1: Baseline model ────────────────────────────────────────────────
    print('\n─'*60)
    baseline_model = get_model(num_classes=cfg.NUM_CLASSES).to(device)
    ckpt_path      = os.path.join(cfg.CHECKPOINT_DIR, 'baseline_best.pth')

    if args.skip_train and os.path.exists(ckpt_path):
        print('  Loading saved baseline checkpoint …')
        baseline_model.load_state_dict(torch.load(ckpt_path, map_location=device))
        # Quick accuracy estimate
        from evaluator import _top1_accuracy
        baseline_acc = _top1_accuracy(baseline_model, val_loader, device)
        print(f'  Baseline val accuracy: {baseline_acc:.2f}%')
    else:
        print('  Step 1 — Training baseline ResNet-50 on CIFAR-10 …')
        trainer      = Trainer(baseline_model, device, cfg)
        baseline_acc = trainer.train_baseline(train_loader, val_loader)

    # Keep a frozen teacher copy for KD
    teacher_model = copy.deepcopy(baseline_model).to(device)
    teacher_model.eval()

    # ── Step 2: Collect gradients ─────────────────────────────────────────────
    print('\n─'*60)
    print('  Step 2 — Collecting filter gradients …')
    grad_model  = copy.deepcopy(baseline_model).to(device)
    gradients   = collect_gradients(grad_model, train_loader, device,
                                    num_batches=cfg.GRAD_BATCHES)
    print(f'  Collected gradients for {len(gradients)} layers.')

    # ── Step 3: Build per-layer similarity graphs ─────────────────────────────
    print('\n─'*60)
    print('  Step 3 — Building cosine-similarity graphs …')
    builder      = NetworkGraphBuilder(
        model      = baseline_model,
        threshold  = cfg.SIMILARITY_THRESHOLD,
        gradients  = gradients,
    )
    layer_graphs = builder.build_all_graphs(
        alpha = cfg.ALPHA,
        beta  = cfg.BETA,
        gamma = cfg.GAMMA,
    )
    print(f'  Built graphs for {len(layer_graphs)} prunable layers.')

    # ── Step 4: MCDS → filter selection ──────────────────────────────────────
    print('\n─'*60)
    print('  Step 4 — Running MCDS approximation …')
    layer_masks = solve_all_layers(layer_graphs, min_keep_ratio=0.2)
    total_kept  = sum(len(v) for v in layer_masks.values())
    print(f'  Total filters kept across all pruned layers: {total_kept}')

    # ── Step 5: Structural pruning ────────────────────────────────────────────
    print('\n─'*60)
    print('  Step 5 — Applying structural pruning …')
    pruner        = MCDSPruner(baseline_model)
    pruned_model  = pruner.prune(layer_masks).to(device)
    comp_ratio    = MCDSPruner.compression_ratio(baseline_model, pruned_model)
    print(f'\n  Compression ratio: {comp_ratio*100:.1f}%')

    # Sanity-check forward pass
    with torch.no_grad():
        dummy = torch.randn(2, 3, 32, 32).to(device)
        out   = pruned_model(dummy)
    print(f'  Forward pass OK — output shape: {out.shape}')

    # ── Step 6: Fine-tune with KD ─────────────────────────────────────────────
    print('\n─'*60)
    print('  Step 6 — Fine-tuning pruned model with Knowledge Distillation …')
    student_trainer = Trainer(pruned_model, device, cfg)
    best_pruned_acc = student_trainer.finetune_with_kd(
        teacher_model, train_loader, val_loader
    )

    # ── Step 7: Evaluation ────────────────────────────────────────────────────
    print('\n─'*60)
    print('  Step 7 — Final evaluation …')
    evaluator = Evaluator(
        original_model = baseline_model,
        pruned_model   = pruned_model,
        device         = device,
        results_dir    = cfg.RESULTS_DIR,
    )
    results = evaluator.full_report(
        test_loader   = test_loader,
        baseline_acc  = baseline_acc,
        layer_masks   = layer_masks,
        layer_graphs  = layer_graphs,
    )

    print('\n  Pipeline complete.')
    print(f'  Accuracy: {results["baseline_accuracy"]:.2f}% → '
          f'{results["pruned_accuracy"]:.2f}%  '
          f'(drop: {results["accuracy_drop"]:.2f}%)')
    print(f'  Compression: {results["compression_ratio"]:.1f}%  '
          f'| FLOPs reduction: {results["flops_reduction"]}%')

    return results


if __name__ == '__main__':
    main()
