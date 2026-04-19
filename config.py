"""
Configuration
=============
Centralised hyperparameters for all pipeline stages.
"""

import os


class Config:
    # ── Reproducibility ───────────────────────────────────────────
    SEED            = 42
    LOG_LEVEL       = 'INFO'           # DEBUG, INFO, WARNING, ERROR

    # ── Model ─────────────────────────────────────────────────────
    NUM_CLASSES     = 10

    # ── Dataset ───────────────────────────────────────────────────
    DATA_DIR        = './data'
    BATCH_SIZE      = 128
    NUM_WORKERS     = 4

    # ── Baseline Training ─────────────────────────────────────────
    EPOCHS          = 100
    LR              = 0.1
    MOMENTUM        = 0.9
    WEIGHT_DECAY    = 5e-4
    LR_MILESTONES   = [50, 75]
    LR_GAMMA        = 0.1

    # ── MCDS Graph Construction ───────────────────────────────────
    SIMILARITY_THRESHOLD = 0.6     # θ: edge created if similarity > θ
    SIMILARITY_MODE      = 'weight'  # 'weight', 'activation', or 'hybrid'
    ACTIVATION_BATCHES   = 5       # batches for activation-based similarity
    HYBRID_WEIGHT_RATIO  = 0.5     # ratio of weight-sim in hybrid mode

    ALPHA           = 0.4          # weight for gradient magnitude G(vi)
    BETA            = 0.3          # weight for centrality C(vi)
    GAMMA           = 0.3          # weight for energy E(vi)
    GRAD_BATCHES    = 10           # batches used to collect gradients

    # ── MCDS Solver ───────────────────────────────────────────────
    SELECTION_COVERAGE_WEIGHT = 0.6  # weight for new-coverage in greedy selection
    SELECTION_SCORE_WEIGHT    = 0.4  # weight for node score in greedy selection
    MIN_KEEP_RATIO            = 0.2  # floor: keep at least 20% of filters

    # ── Fine-tuning with Knowledge Distillation ───────────────────
    FINETUNE_EPOCHS = 40
    FINETUNE_LR     = 0.01
    KD_TEMPERATURE  = 4.0          # softmax temperature T
    KD_ALPHA        = 0.7          # weight for KD loss vs CE loss

    # ── Baselines & Sensitivity ───────────────────────────────────
    RUN_BASELINES   = True
    RUN_SENSITIVITY = False
    SENSITIVITY_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    # ── Dashboard ─────────────────────────────────────────────────
    DASHBOARD_PORT  = 8501

    # ── Paths ─────────────────────────────────────────────────────
    CHECKPOINT_DIR  = './checkpoints'
    RESULTS_DIR     = './results'

    def __init__(self):
        os.makedirs(self.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(self.RESULTS_DIR,    exist_ok=True)
        os.makedirs(self.DATA_DIR,       exist_ok=True)

    def to_dict(self) -> dict:
        """Serialise all config values to a dictionary."""
        return {
            k: v for k, v in vars(type(self)).items()
            if not k.startswith('_') and k.isupper()
        }
