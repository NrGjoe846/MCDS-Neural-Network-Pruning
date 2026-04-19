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
  Step 8  (Optional) Run baseline comparisons
  Step 9  (Optional) Run sensitivity analysis

Usage
-----
  python main.py                  # full pipeline from scratch
  python main.py --skip-train     # skip Step 1 (loads saved checkpoint)
  python main.py --dashboard      # launch dashboard after pipeline

Flags
-----
  --skip-train         Load baseline checkpoint instead of re-training
  --threshold FLOAT    Cosine similarity threshold θ (default 0.6)
  --epochs INT         Override training epochs
  --no-baselines       Skip baseline comparison
  --sensitivity        Run sensitivity analysis
  --dashboard          Launch Streamlit dashboard after pipeline
"""

import os
import copy
import argparse
import torch

from config        import Config
from model         import get_model
from data_loader   import get_cifar10_loaders
from graph_builder import NetworkGraphBuilder, collect_gradients, collect_activations
from mcds_solver   import solve_all_layers
from pruner        import MCDSPruner
from trainer       import Trainer
from evaluator     import Evaluator
from utils         import setup_logging, set_seed, Timer, get_logger


# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='MCDS Neural Network Pruning')
    p.add_argument('--skip-train',    action='store_true',
                   help='Skip baseline training, load saved checkpoint')
    p.add_argument('--threshold',     type=float, default=None,
                   help='Cosine similarity threshold θ')
    p.add_argument('--epochs',        type=int,   default=None,
                   help='Override training epochs')
    p.add_argument('--no-baselines',  action='store_true',
                   help='Skip baseline pruning comparisons')
    p.add_argument('--sensitivity',   action='store_true',
                   help='Run sensitivity analysis')
    p.add_argument('--dashboard',     action='store_true',
                   help='Launch Streamlit dashboard after pipeline')
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = Config()

    if args.threshold is not None:
        cfg.SIMILARITY_THRESHOLD = args.threshold
    if args.epochs is not None:
        cfg.EPOCHS = args.epochs
    if args.no_baselines:
        cfg.RUN_BASELINES = False
    if args.sensitivity:
        cfg.RUN_SENSITIVITY = True

    # ── Setup ─────────────────────────────────────────────────────────────────
    log = setup_logging(log_level=cfg.LOG_LEVEL, log_dir=cfg.RESULTS_DIR)
    set_seed(cfg.SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info(f'Device : {device}')
    log.info(f'Config : threshold={cfg.SIMILARITY_THRESHOLD}  '
             f'α={cfg.ALPHA}  β={cfg.BETA}  γ={cfg.GAMMA}  '
             f'mode={cfg.SIMILARITY_MODE}')

    timing = {}

    # ── Data ─────────────────────────────────────────────────────────────────
    log.info('─' * 60)
    log.info('Loading CIFAR-10 …')
    train_loader, val_loader, test_loader = get_cifar10_loaders(
        data_dir    = cfg.DATA_DIR,
        batch_size  = cfg.BATCH_SIZE,
        num_workers = cfg.NUM_WORKERS,
    )

    # ── Step 1: Baseline model ────────────────────────────────────────────────
    log.info('─' * 60)
    baseline_model = get_model(num_classes=cfg.NUM_CLASSES).to(device)
    ckpt_path      = os.path.join(cfg.CHECKPOINT_DIR, 'baseline_best.pth')
    baseline_history = None

    if args.skip_train and os.path.exists(ckpt_path):
        log.info('Loading saved baseline checkpoint …')
        baseline_model.load_state_dict(torch.load(ckpt_path, map_location=device))
        from evaluator import _top1_accuracy
        baseline_acc = _top1_accuracy(baseline_model, val_loader, device)
        log.info(f'Baseline val accuracy: {baseline_acc:.2f}%')
    else:
        log.info('Step 1 — Training baseline ResNet-50 on CIFAR-10 …')
        with Timer('Baseline training') as t:
            trainer  = Trainer(baseline_model, device, cfg)
            result   = trainer.train_baseline(train_loader, val_loader)
            baseline_acc     = result['best_acc']
            baseline_history = result['history']
        timing['baseline_training'] = t.elapsed

    # Keep a frozen teacher copy for KD
    teacher_model = copy.deepcopy(baseline_model).to(device)
    teacher_model.eval()

    # ── Step 2: Collect gradients ─────────────────────────────────────────────
    log.info('─' * 60)
    log.info('Step 2 — Collecting filter gradients …')
    with Timer('Gradient collection') as t:
        grad_model = copy.deepcopy(baseline_model).to(device)
        gradients  = collect_gradients(grad_model, train_loader, device,
                                       num_batches=cfg.GRAD_BATCHES)
    timing['gradient_collection'] = t.elapsed

    # Free memory — no longer need grad_model
    del grad_model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ── Collect activations if needed ─────────────────────────────────────────
    activations = None
    builder_kwargs = {'gradients': gradients}

    if cfg.SIMILARITY_MODE in ('activation', 'hybrid'):
        log.info('Collecting filter activations …')
        # Get prunable layer names first
        temp_builder = NetworkGraphBuilder(model=baseline_model, threshold=0.5)
        prunable_names = temp_builder.get_prunable_layer_names()

        # Replace conv2 with the parent BN output for activation capture
        # We actually need the conv2 output, so we use the layer names directly
        with Timer('Activation collection') as t:
            activations = collect_activations(
                baseline_model, train_loader, device,
                target_layers=prunable_names,
                num_batches=cfg.ACTIVATION_BATCHES,
            )
        timing['activation_collection'] = t.elapsed
        builder_kwargs['activations'] = activations
        builder_kwargs['similarity_mode'] = cfg.SIMILARITY_MODE
        builder_kwargs['hybrid_weight_ratio'] = cfg.HYBRID_WEIGHT_RATIO

    # ── Step 3: Build per-layer similarity graphs ─────────────────────────────
    log.info('─' * 60)
    log.info('Step 3 — Building similarity graphs …')
    with Timer('Graph construction') as t:
        builder = NetworkGraphBuilder(
            model      = baseline_model,
            threshold  = cfg.SIMILARITY_THRESHOLD,
            gradients  = gradients,
            activations = activations,
            similarity_mode = cfg.SIMILARITY_MODE,
            hybrid_weight_ratio = cfg.HYBRID_WEIGHT_RATIO,
        )
        layer_graphs = builder.build_all_graphs(
            alpha = cfg.ALPHA,
            beta  = cfg.BETA,
            gamma = cfg.GAMMA,
        )
    timing['graph_construction'] = t.elapsed
    log.info(f'Built graphs for {len(layer_graphs)} prunable layers.')

    # ── Step 4: MCDS → filter selection ──────────────────────────────────────
    log.info('─' * 60)
    log.info('Step 4 — Running MCDS approximation …')
    with Timer('MCDS solving') as t:
        layer_results = solve_all_layers(
            layer_graphs,
            min_keep_ratio  = cfg.MIN_KEEP_RATIO,
            coverage_weight = cfg.SELECTION_COVERAGE_WEIGHT,
            score_weight    = cfg.SELECTION_SCORE_WEIGHT,
        )
    timing['mcds_solving'] = t.elapsed

    # Extract layer_masks (just the keep sets) for the pruner
    layer_masks = {name: res['keep_set'] for name, res in layer_results.items()}
    total_kept  = sum(len(v) for v in layer_masks.values())
    log.info(f'Total filters kept across all pruned layers: {total_kept}')

    # ── Step 5: Structural pruning ────────────────────────────────────────────
    log.info('─' * 60)
    log.info('Step 5 — Applying structural pruning …')
    with Timer('Structural pruning') as t:
        pruner        = MCDSPruner(baseline_model)
        pruned_model  = pruner.prune(layer_masks).to(device)
    timing['structural_pruning'] = t.elapsed

    comp_ratio = MCDSPruner.compression_ratio(baseline_model, pruned_model)
    log.info(f'Compression ratio: {comp_ratio*100:.1f}%')

    # Sanity-check forward pass
    with torch.no_grad():
        dummy = torch.randn(2, 3, 32, 32).to(device)
        out   = pruned_model(dummy)
    log.info(f'Forward pass OK — output shape: {out.shape}')

    # ── Step 6: Fine-tune with KD ─────────────────────────────────────────────
    log.info('─' * 60)
    log.info('Step 6 — Fine-tuning pruned model with Knowledge Distillation …')
    with Timer('KD fine-tuning') as t:
        student_trainer = Trainer(pruned_model, device, cfg)
        ft_result       = student_trainer.finetune_with_kd(
            teacher_model, train_loader, val_loader
        )
        best_pruned_acc  = ft_result['best_acc']
        finetune_history = ft_result['history']
    timing['kd_finetuning'] = t.elapsed

    # ── Step 7: Run baseline comparisons ──────────────────────────────────────
    baseline_comparison = {}
    if cfg.RUN_BASELINES:
        log.info('─' * 60)
        log.info('Step 7 — Running baseline pruning comparisons …')
        with Timer('Baseline comparisons') as t:
            from baselines import run_all_baselines
            prunable_layers = list(layer_masks.keys())

            # Calculate average prune ratio from MCDS
            mcds_prune_ratio = 1.0 - total_kept / sum(
                res['total'] for res in layer_results.values()
            )

            baseline_comparison = run_all_baselines(
                model=baseline_model,
                prunable_layers=prunable_layers,
                mcds_prune_ratio=mcds_prune_ratio,
                device=device,
                test_loader=test_loader,
            )
        timing['baseline_comparisons'] = t.elapsed

    # ── Step 8: Sensitivity analysis ──────────────────────────────────────────
    sensitivity_results = {}
    if cfg.RUN_SENSITIVITY:
        log.info('─' * 60)
        log.info('Step 8 — Running sensitivity analysis …')
        with Timer('Sensitivity analysis') as t:
            from sensitivity import threshold_sweep, scoring_weight_sweep

            sens_builder_kwargs = {
                'gradients': gradients,
            }
            if activations:
                sens_builder_kwargs['activations'] = activations
                sens_builder_kwargs['similarity_mode'] = cfg.SIMILARITY_MODE

            sensitivity_results['threshold_sweep'] = threshold_sweep(
                model=baseline_model,
                builder_kwargs=sens_builder_kwargs,
                thresholds=cfg.SENSITIVITY_THRESHOLDS,
                alpha=cfg.ALPHA, beta=cfg.BETA, gamma=cfg.GAMMA,
                min_keep_ratio=cfg.MIN_KEEP_RATIO,
                coverage_weight=cfg.SELECTION_COVERAGE_WEIGHT,
                score_weight=cfg.SELECTION_SCORE_WEIGHT,
            )

            sensitivity_results['scoring_sweep'] = scoring_weight_sweep(
                model=baseline_model,
                builder_kwargs=sens_builder_kwargs,
                threshold=cfg.SIMILARITY_THRESHOLD,
                min_keep_ratio=cfg.MIN_KEEP_RATIO,
                coverage_weight=cfg.SELECTION_COVERAGE_WEIGHT,
                score_weight=cfg.SELECTION_SCORE_WEIGHT,
            )
        timing['sensitivity_analysis'] = t.elapsed

    # ── Step 9: Final Evaluation ──────────────────────────────────────────────
    log.info('─' * 60)
    log.info('Step 9 — Final evaluation …')
    evaluator = Evaluator(
        original_model = baseline_model,
        pruned_model   = pruned_model,
        device         = device,
        results_dir    = cfg.RESULTS_DIR,
    )
    results = evaluator.full_report(
        test_loader        = test_loader,
        baseline_acc       = baseline_acc,
        layer_results      = layer_results,
        layer_graphs       = layer_graphs,
        baseline_history   = baseline_history,
        finetune_history   = finetune_history,
        baseline_results   = baseline_comparison,
        sensitivity_results = sensitivity_results,
        config_dict        = cfg.to_dict(),
        timing             = timing,
    )

    log.info('')
    log.info('Pipeline complete.')
    log.info(f'Accuracy: {results["baseline"]["accuracy"]:.2f}% → '
             f'{results["pruned"]["accuracy"]:.2f}%  '
             f'(drop: {results["pruned"]["accuracy_drop"]:.2f}%)')
    log.info(f'Compression: {results["pruned"]["compression_ratio"]:.1f}%  '
             f'| FLOPs reduction: {results["pruned"]["flops_reduction"]}%')

    # ── Launch dashboard if requested ─────────────────────────────────────────
    if args.dashboard:
        log.info('Launching dashboard …')
        import subprocess
        subprocess.Popen(['streamlit', 'run', 'dashboard.py',
                          '--server.port', str(cfg.DASHBOARD_PORT)])

    return results


if __name__ == '__main__':
    main()
