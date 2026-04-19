import os

class Config:
    # ── Model ──────────────────────────────────────────────
    NUM_CLASSES     = 10

    # ── Dataset ────────────────────────────────────────────
    DATA_DIR        = './data'
    BATCH_SIZE      = 128
    NUM_WORKERS     = 4

    # ── Baseline Training ──────────────────────────────────
    EPOCHS          = 100
    LR              = 0.1
    MOMENTUM        = 0.9
    WEIGHT_DECAY    = 5e-4
    LR_MILESTONES   = [50, 75]
    LR_GAMMA        = 0.1

    # ── MCDS Graph Construction ────────────────────────────
    SIMILARITY_THRESHOLD = 0.6   # θ: edge created if cosine_sim > θ
    ALPHA           = 0.4        # weight for gradient magnitude G(vi)
    BETA            = 0.3        # weight for centrality C(vi)
    GAMMA           = 0.3        # weight for energy E(vi)
    GRAD_BATCHES    = 10         # batches used to collect gradients

    # ── Fine-tuning with Knowledge Distillation ────────────
    FINETUNE_EPOCHS = 40
    FINETUNE_LR     = 0.01
    KD_TEMPERATURE  = 4.0        # softmax temperature T
    KD_ALPHA        = 0.7        # weight for KD loss vs CE loss

    # ── Paths ──────────────────────────────────────────────
    CHECKPOINT_DIR  = './checkpoints'
    RESULTS_DIR     = './results'

    def __init__(self):
        os.makedirs(self.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(self.RESULTS_DIR,    exist_ok=True)
        os.makedirs(self.DATA_DIR,       exist_ok=True)
