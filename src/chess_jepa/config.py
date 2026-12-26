"""Configuration dataclasses for Chess JEPA models, training, fine-tuning, and search."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Literal


ModelMode = Literal["dual", "shared_adapter", "single"]
ModelPreset = Literal["micro", "tiny", "small", "medium", "large", "xlarge", "custom"]
RegType = Literal["vicreg", "sigreg", "both"]
AmpDtype = Literal["auto", "bf16", "fp16", "fp32"]

PRESET_SPECS: dict[str, dict[str, int]] = {
    "micro": {"d_model": 64, "n_layers": 2, "n_heads": 4, "predictor_dim": 64, "predictor_layers": 2},
    "tiny": {"d_model": 128, "n_layers": 4, "n_heads": 4, "predictor_dim": 128, "predictor_layers": 2},
    "small": {"d_model": 192, "n_layers": 6, "n_heads": 6, "predictor_dim": 192, "predictor_layers": 2},
    "medium": {"d_model": 256, "n_layers": 8, "n_heads": 8, "predictor_dim": 256, "predictor_layers": 2},
    "large": {"d_model": 384, "n_layers": 12, "n_heads": 6, "predictor_dim": 256, "predictor_layers": 3},
    "xlarge": {"d_model": 512, "n_layers": 16, "n_heads": 8, "predictor_dim": 320, "predictor_layers": 3},
}


@dataclass
class ModelConfig:
    """Architecture configuration for Chess JEPA encoders and predictors."""

    mode: ModelMode = "dual"
    preset: ModelPreset = "tiny"
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    predictor_layers: int = 2
    predictor_dim: int = 128
    adapter_rank: int = 8
    use_2d_rel_bias: bool = True
    use_ema_target: bool = False
    ema_decay: float = 0.996
    canonical_flip_for_single: bool = True

    def __post_init__(self) -> None:
        if self.preset in PRESET_SPECS:
            spec = PRESET_SPECS[self.preset]
            self.d_model = spec["d_model"]
            self.n_layers = spec["n_layers"]
            self.n_heads = spec["n_heads"]
            self.predictor_dim = spec["predictor_dim"]
            self.predictor_layers = spec["predictor_layers"]
        elif self.preset != "custom":
            raise ValueError(f"Unknown model preset: {self.preset!r}. Expected one of {list(PRESET_SPECS)} + ['custom']")

        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        # Preserve explicit dims when loading from checkpoint by using preset='custom'
        valid = {f.name for f in fields(cls)}
        d = {k: v for k, v in data.items() if k in valid}
        d["preset"] = "custom"
        return cls(**d)


@dataclass
class PretrainConfig:
    """Hyperparameters for Phase 2 Dual-Side Convergent JEPA pretraining."""

    batch_size: int = 128
    epochs: int = 10
    lr: float = 3e-4
    weight_decay: float = 1e-2
    warmup_steps: int = 100
    min_lr_ratio: float = 0.05
    grad_clip: float = 1.0
    grad_accum_steps: int = 1

    # JEPA objective weights
    loss_dyn_weight: float = 1.0
    loss_align_weight: float = 1.5
    loss_mask_weight: float = 0.5
    mask_ratio: float = 0.20
    align_use_stop_grad: bool = False
    token_loss_weight: float = 0.5  # Weight on 64-square token alignment/dynamics vs CLS token

    # Anti-collapse regularization
    reg_type: RegType = "vicreg"
    vicreg_var_weight: float = 5.0
    vicreg_cov_weight: float = 1.0
    vicreg_gamma: float = 1.0
    sigreg_weight: float = 0.1
    sigreg_num_slices: int = 64

    # Data augmentation
    color_flip_augment: bool = True

    # GPU / Colab runtime controls
    amp_dtype: AmpDtype = "auto"
    compile_model: bool = False
    resume: bool = True
    eval_every: int = 1
    val_max_samples: int = 2048
    pin_memory: bool = True

    seed: int = 42
    device: str = "auto"
    log_every: int = 50
    save_dir: str = "runs/jepa"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PretrainConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass
class FinetuneConfig:
    """Hyperparameters for Phase 3 policy + WDL value fine-tuning."""

    batch_size: int = 128
    epochs: int = 10
    lr: float = 3e-4
    backbone_lr_scale: float = 0.5
    freeze_backbone: bool = False
    weight_decay: float = 1e-2
    warmup_steps: int = 100
    min_lr_ratio: float = 0.05
    grad_clip: float = 1.0
    grad_accum_steps: int = 1

    policy_weight: float = 1.0
    value_weight: float = 1.0
    retain_align_weight: float = 0.05  # Keep E_W & E_B converged during end-to-end fine-tuning
    color_flip_augment: bool = True
    distill_single: bool = False

    # GPU / Colab runtime controls
    amp_dtype: AmpDtype = "auto"
    compile_model: bool = False
    resume: bool = True
    eval_every: int = 1
    val_max_samples: int = 2048
    pin_memory: bool = True

    seed: int = 42
    device: str = "auto"
    save_dir: str = "runs/player"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FinetuneConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass
class EngineConfig:
    """Configuration for Phase 4 MCTS + optional JEPA latent lookahead."""

    num_simulations: int = 100
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.0  # >0 for exploration during self-play
    temperature: float = 0.0  # 0.0 = greedy best visit count
    use_latent_lookahead: bool = False
    latent_lookahead_depth: int = 1
    latent_lookahead_top_k: int = 4
    latent_value_blend: float = 0.3
    device: str = "auto"
    extra: dict = field(default_factory=dict)
