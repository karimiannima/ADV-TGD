import json
import os
import torch
from dataclasses import dataclass, field
from typing import Tuple, Dict

# --- Global Thresholds ---
THRESHOLDS = {
    'IR152': (0.094632, 0.166788, 0.227922),
    'IRSE50': (0.144840, 0.241045, 0.312703),
    'FaceNet': (0.256587, 0.409131, 0.591191),
    'MobileFace': (0.183635, 0.301611, 0.380878),
    # Surrogate-only models (no published values): calibrated on CelebA-HQ impostor pairs, as in configs/*.json.
    'ArcFace': (0.1896, 0.2878, 0.3776),
    'AdaFace': (0.1472, 0.2606, 0.3457),
}

# The values above are the FAR 0.1 / 0.01 / 0.001 thresholds of the paper's protocol (it takes FAR 0.01 from prior work).
# Optional override for a sensitivity check: thresholds calibrated on impostor pairs of this pipeline
# (scripts/calibrate_thresholds.py); ready-made files are in configs/.
if os.environ.get("ADV_THRESH_JSON"):
    with open(os.environ["ADV_THRESH_JSON"]) as f:
        THRESHOLDS = {k: tuple(v) for k, v in json.load(f).items()}

# Input resolution each FR model expects (square, pixels).
FR_INPUT_SIZE = {'IR152': 112, 'IRSE50': 112, 'MobileFace': 112, 'ArcFace': 112, 'AdaFace': 112, 'FaceNet': 160}

FACENET_TAU_1E3 = THRESHOLDS['IR152'][2]
SUCCESS_FAR = 0.01
_FAR_TO_INDEX = {0.1: 0, 0.01: 1, 0.001: 2}
SUCCESS_FAR_INDEX = _FAR_TO_INDEX.get(SUCCESS_FAR, 1)


@dataclass
class AdvTGDConfig:
    # --- Model & Env ---
    model_id: str = "sd2-community/stable-diffusion-2-1"  # the stabilityai repo now answers HTTP 401
    resolution: int = 768
    # Using field(default_factory=...) to prevent issues with torch init at import time
    device: torch.device = field(default_factory=lambda: torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))

    # --- FR Models ---
    train_ensemble_frs: Tuple[str, ...] = ('FaceNet', "IRSE50")
    eval_frs: Tuple[str, ...] = ("IR152",)
    ensemble_sample_k: int = 2
    hinge_far_level: float = 0.01

    # --- Masking & Alignment (SGSM Default) ---
    align_faces: bool = True
    use_masking: bool = True
    use_hybrid_mask: bool = True  # SGSM Enabled by default (Method G)
    use_smart_masks: bool = False  # Pure Saliency
    use_parsing_mask: bool = False  # Pure Parsing
    use_heatmap_mask: bool = False
    heatmap_threshold: float = 0.30

    keep_percent_early: float = 0.12
    keep_percent_late: float = 0.35
    mask_expand_start_frac: float = 0.60
    feather_k: int = 7
    prior_strength: float = 0.5
    ellipse_rx_frac: float = 0.32
    ellipse_ry_frac: float = 0.40

    # --- Training Schedules (per pair) ---
    num_steps: int = 70
    lr: float = 5e-5
    decay_start_step: int = 30
    final_lr: float = 1e-5
    strength_train: float = 0.40
    use_fixed_t: bool = True
    t_fixed_frac: float = 0.6
    v_prediction: bool = False         # treat the UNet output as v (SD2.1 scheduler: prediction_type=v_prediction); False = epsilon (original)

    log_every: int = 5
    save_every: int = 1
    save_lora: bool = False

    # --- GPU memory options (all False = original behaviour; set with main.py --set KEY=VALUE) ---
    reuse_rec_for_vis: bool = False    # step images from rec_for_fr.detach() instead of a 2nd grad-enabled VAE decode
    check_vis_identical: bool = False  # with reuse_rec_for_vis: compare to a no-grad decode on the first and last saved step
    unet_base_on_cpu: bool = False     # keep the shared base UNet on the CPU; only the per-pair LoRA copy goes to the GPU
    unet_grad_ckpt: bool = False       # gradient checkpointing in the per-pair UNet
    vae_grad_ckpt: bool = False        # gradient checkpointing in the VAE decoder (puts only the decoder in train mode)

    # --- LoRA ---
    lora_r: int = 16
    lora_alpha: int = 128
    lora_targets: Tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out.0")
    lora_dropout: float = 0.08

    # --- Loss Weights (Main Phase Targets) ---
    lambda_eps: float = 1.5
    lambda_id_hinge: float = 2.5
    lambda_dir_warm: float = 0.6
    lambda_dir_main: float = 0.15
    lambda_src: float = 0.10
    src_margin: float = 0.10
    lambda_neg: float = 0.0
    neg_margin: float = 0.15
    lambda_cons: float = 0.10
    lambda_lpips: float = 0.02
    lambda_tv: float = 0.0
    lambda_bg_mse: float = 0.05

    w_text_early: float = 0.00
    w_text_late: float = 0.10
    text_late_start_frac: float = 0.60
    use_text_every_early: bool = False

    # --- Margins & Hinge Schedules ---
    base_margin_warm: float = 0.09
    base_margin_main: float = 0.20
    alpha_margin: float = 0.65
    blend_comp: float = 0.10
    margin_cap_warm: float = 0.28
    margin_cap_main: float = 0.65

    # --- Stall Controller ---
    warmup_frac: float = 0.10
    progress_threshold: float = 0.03
    stall_up_factor: float = 2.0
    stall_down_src: float = 1.8
    stall_max_triggers: int = 1

    # --- LPIPS Settings ---
    lpips_every: int = 4
    lpips_side: int = 768

    # --- EOT / Input Diversity Settings ---
    eot_scale_min: float = 1.0
    eot_scale_max: float = 1.0
    eot_blur_sigma: float = 0.0
    eot_noise_std: float = 0.0
    eot_color_delta: float = 0.0

    # --- Re-evaluation ---
    min_eval_step: int = 10
    max_eval_step: int = -1            # last step eligible for selection; -1 = no upper limit
    eval_far_level: float = 0.001      # FAR a step must pass to be eligible (0.1 / 0.01 / 0.001)
    eval_stride: int = 1
    blending_mode: str = 'alpha'
    composite_outside_mask: bool = False  # keep the source pixels outside the face mask (the VAE decode alters the whole crop)
