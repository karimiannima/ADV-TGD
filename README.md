# Adv-TGD: Adversarial Text-Guided Diffusion for Face Recognition Impersonation Attacks

Official implementation of **Adv-TGD**, a generative adversarial framework that synthesizes photorealistic faces capable of impersonating target identities to deceive face recognition (FR) systems. Adv-TGD utilizes per-sample LoRA fine-tuning and a hybrid Salience-Guided Semantic Mask (SGSM) to achieve high attack success rates while maintaining superior visual fidelity.

---

## 📥 Datasets and Pre-trained Weights

To evaluate the artifacts and reproduce the pipeline, the following datasets, generative models, and evaluation models are required.

### Datasets
All experiments utilize the publicly available **CelebA-HQ** and **FFHQ** datasets. You can refer to [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ) for CelebA-HQ download.
1. Download the datasets from their standard academic distribution sources.
2. Extract the data and place the specific source and target images into the corresponding directories prior to execution:
   * `celeba-hq_sample/src/`
   * `celeba-hq_sample/target/`

### Generative Model Weights
* **Base Models:** The framework automatically fetches generative backbones from HuggingFace (e.g., `stabilityai/stable-diffusion-2-1`). 
### Face Recognition (FR) Surrogate Weights
To evaluate the Attack Success Rate (ASR) and reproduce the loss guidance, pre-trained FR models are required. 
* The framework utilizes **IR152**, **IRSE50**, **MobileFace**, and **FaceNet** as the surrogate ensemble and evaluation models.
* These pre-trained weights can be downloaded from the public repository of prior work: [kopperx/Adv-Diffusion](https://github.com/kopperx/Adv-Diffusion). google drive link [here](https://drive.google.com/file/d/1Vuek5-YTZlYGoeoqyM5DlvnaXMeii4O8/view).
* Once downloaded, place the FR weights in the `pretrained_model` directory.
---

## 🛠 Environment Setup

We recommend using a Conda environment for consistent dependency management.

### Option A: Create from environment.yml (Recommended)

```bash
conda env create -f environment.yml
conda activate adv-tgd
```

### Option B: Manual Installation

```bash
pip install torch torchvision torchaudio
pip install diffusers transformers peft
pip install face_alignment opencv-python lpips open_clip_torch pandas tqdm insightface onnxruntime-gpu
```

---

## 📂 Project Structure

* `main.py`: Central execution engine and training loop
* `config.py`: Configuration classes and experimental hyperparameters
* `losses.py`: Implementation of composite adversarial objectives
* `face_processor.py`: Face alignment, SGSM generation, and seamless blending logic
* `environment.yml`: dependency environment file
* `celeba-hq_sample/`: Directory for source (`src/`) and target (`target/`) images

---

## 🚀 Usage

### 1. Running the Primary Attack

To execute the Adv-TGD pipeline using the proposed SGSM method:

```bash
python main.py
```

---

### 2. Reproducing Ablation Studies (Table 3)

To run the full suite of masking variants (Saliency-Only, Parsing-Only, Full-Image, and SGSM):

```bash
python main.py --ablation
```

---

### 3. Optional: stronger surrogates, calibrated thresholds, step window

ArcFace and AdaFace (CVLFace IR101, WebFace4M) can be used as surrogates. Fetch the checkpoints once, then pass them with `--train-frs`:

```bash
python scripts/fetch_cvlface.py        # needs: pip install omegaconf
python main.py --train-frs FaceNet IRSE50 ArcFace --victim IR152 --tag arcface
```

The thresholds in `config.py` are the ones of the paper's protocol (FAR 0.01). On whole-image input they are lenient for IRSE50 and MobileFace: the unattacked source already passes for 7.5 % and 19 % of the pairs, against 5.6 % and 13.6 % for the paper's clean row. `scripts/calibrate_thresholds.py` recalibrates the FAR 0.1 / 0.01 / 0.001 thresholds from impostor pairs as a sensitivity check; ready-made files are in `configs/`. Select one with `ADV_THRESH_JSON`:

```bash
ADV_THRESH_JSON=configs/thresholds_crop1.json python main.py --train-frs FaceNet IRSE50 ArcFace --victim IR152
```

The final frame is chosen among the saved steps. `--set min_eval_step=40 max_eval_step=60 eval_far_level=0.01` restricts the window and the FAR a frame must pass, and `--reeval-only` repeats the selection on an existing results folder without retraining (use the same `--tag`), and `--reeval-from <tag>` does the same from the folder of another run, writing under the new `--tag` so the original stays intact. `--set composite_outside_mask=true` keeps the source pixels outside the face mask in the chosen frame (the VAE decode alters the whole crop, not only the masked face); it is off by default. `--select-by surrogate` ranks frames with the surrogates only and queries the victim once.

Helper scripts, all run from the project root:

* `scripts/rescore_saved_frames.py results_ccs_eval_<tag>/run_Adv_TGD_Main --pairs <manifest>`: re-scores the saved frames (no attack / last step / best step / saved pick). With `--pairs` the frames are pasted back into the source photo as `main.py` does, which reproduces its ASR; without it the aligned crops are scored, which gives lower cosines.
* `scripts/compute_fid.py results_ccs_eval_<tag>/run_Adv_TGD_Main`: FID of the attacked faces against the clean sources (needs `pytorch-fid`).
* `configs/pairs_celebahq_25.json`: a 25-pair list; its sources are read from `assets/datasets/CelebA-HQ/`.
* `configs/pairs_celebahq_200.json`: 200 pairs (seeded shuffle of CelebA-HQ sources, round robin over five targets, prompts from the 25-pair list).

Results on those 200 pairs (`thresholds_crop1.json`, steps 40-60, FAR 0.01, victim-picked frame, about 44 victim queries per pair). The last two columns come from `query_attack.py`: the share of pairs where any of the 21 saved frames passes, and the same for a mismatched-target control (both are scored on the aligned crops, not on the image pasted back into the photo, so they sit below the ASR column).

| Victim | Surrogates | ASR (%) | PSNR | SSIM | FID | Any of 21 (%) | Control (%) |
|---|---|---|---|---|---|---|---|
| IR152 | FaceNet + IRSE50 | 64.0 | 25.72 | 0.974 | 39.6 | 60.5 | 10.5 |
| IR152 | FaceNet + IRSE50 + ArcFace | 74.0 | 25.99 | 0.976 | 40.7 | 67.0 | 8.0 |
| IR152 | FaceNet + IRSE50 + AdaFace | 78.0 | 25.90 | 0.975 | 39.1 | 70.5 | 11.0 |
| IR152 | FaceNet + IRSE50 + ArcFace + AdaFace | 77.5 | 26.00 | 0.976 | 39.6 | 72.0 | 9.0 |
| FaceNet | IR152 + IRSE50 + ArcFace | 66.0 | 26.33 | 0.978 | 37.9 | 59.5 | 6.0 |
| IRSE50 | FaceNet + IR152 + ArcFace | 12.5 | 26.12 | 0.977 | 39.6 | 33.5 | 1.0 |
| MobileFace | FaceNet + IR152 + ArcFace | 2.0 | 26.14 | 0.977 | 38.9 | 25.5 | 0.5 |
| Paper | IR152 victim | 90.6 | 28.18 | 0.981 | 25.9 | | |

FID is against the clean sources. With one ArcFace surrogate per victim the four-victim mean ASR is 38.6 %, against 86.25 % in the paper (the mean of its four CelebA-HQ columns; the 85.9 % in its abstract also averages FFHQ). IRSE50 and MobileFace have the strictest calibrated thresholds (0.6248 and 0.7224 at FAR 0.01) and the attacked faces only reach a mean cosine of about 0.46 and 0.45 against them, even though the surrogates pass 65-85 % of the same images. These runs use our own pairs and prompts, so they are not a like-for-like comparison with the paper.

The same 200 pairs re-scored at FAR 0.01 (ASR in %, frames pasted back into the photo). "Selected" is the frame `main.py` saved, "last step" takes no selection, "best step" is the best saved step by the victim's own cosine (an upper bound). The last column uses the thresholds in `config.py` instead of `configs/thresholds_crop1.json`; at those thresholds the unattacked source already passes for 2 %, 0.5 %, 7.5 % and 19 % of the pairs (IR152, FaceNet, IRSE50, MobileFace), so they correspond to a higher FAR on our pairs.

| Victim | Surrogates | Last step | Selected | Best step | Selected, `config.py` thresholds |
|---|---|---|---|---|---|
| IR152 | FaceNet + IRSE50 + ArcFace | 69.0 | 74.0 | 77.0 | 95.5 |
| FaceNet | IR152 + IRSE50 + ArcFace | 63.0 | 66.0 | 70.0 | 71.5 |
| IRSE50 | FaceNet + IR152 + ArcFace | 10.5 | 12.0 | 15.5 | 91.5 |
| MobileFace | FaceNet + IR152 + ArcFace | 0.5 | 2.0 | 3.0 | 85.5 |
| Mean | | 35.8 | 38.5 | 41.4 | 86.0 |

Selecting among the saved steps adds about 3 points over the last step. Most of the gap to the paper's 86.25 % mean is the threshold: with the `config.py` thresholds the same images give 86.0 %. IRSE50 is 12.0 here against 12.5 above: one pair sits on the threshold and moves with the PNG round trip.

Repo defaults end to end: the original surrogates only (no ArcFace/AdaFace), the `config.py` thresholds for training and scoring, same 200 pairs, steps 40-60, FAR 0.01. The ASR uses the loose `config.py` thresholds (see above), so it is not comparable with the calibrated table.

| Victim | Surrogates | ASR (%) | PSNR | SSIM | FID |
|---|---|---|---|---|---|
| IR152 | FaceNet + IRSE50 | 89.5 | 26.53 | 0.978 | 38.3 |
| FaceNet | IR152 + IRSE50 | 41.0 | 26.76 | 0.980 | 36.5 |
| IRSE50 | FaceNet + IR152 | 94.0 | 26.69 | 0.979 | 37.5 |
| MobileFace | FaceNet + IR152 | 78.5 | 26.58 | 0.979 | 37.5 |
| Mean | | 75.8 | 26.64 | 0.979 | 37.5 |
| Paper | IR152 victim | 90.6 | 28.18 | 0.981 | 25.9 |

The IR152 ASR is within a point of the paper (89.5 against 90.6), but PSNR stays about 1.6 dB and FID about 12 points away, as in the calibrated runs. Training with the repo defaults therefore does not close the quality gap. The four-victim mean is 75.8 % against 86.25 %; FaceNet is the low one.

Tighter face crop. `ADV_FR_CROP=0.7` feeds only the central 70 % of the aligned image to the FR models (default 1.0, the whole image); use it with thresholds calibrated for the same crop (`configs/thresholds_crop0p7.json`). Same 200 pairs, steps 40-60, FAR 0.01, trained and scored at crop 0.7:

| Victim | Surrogates | ASR (%) | PSNR | SSIM | FID |
|---|---|---|---|---|---|
| IR152 | FaceNet + IRSE50 + ArcFace | 99.5 | 26.54 | 0.979 | 40.1 |
| FaceNet | IR152 + IRSE50 + ArcFace | 79.0 | 26.64 | 0.979 | 38.4 |
| IRSE50 | FaceNet + IR152 + ArcFace | 97.0 | 26.90 | 0.981 | 39.4 |
| MobileFace | FaceNet + IR152 + ArcFace | 51.5 | 26.49 | 0.978 | 38.9 |
| Mean | | 81.8 | 26.64 | 0.979 | 39.2 |

These numbers hold for that preprocessing only: in a 25-pair check, images attacked at crop 0.7 and scored on the whole image fell from 100 % to 36 % on IR152. The paper does not state its FR preprocessing, so this is a sensitivity result, not a like-for-like comparison.

Four surrogates per victim, as listed, with the `config.py` thresholds, epsilon prediction at t = 240, the same 200 pairs, steps 40-60, FAR 0.01:

| Victim | Surrogates | ASR (%) | PSNR | SSIM | FID |
|---|---|---|---|---|---|
| IR152 | FaceNet + IRSE50 + ArcFace + AdaFace | 95.5 | 26.54 | 0.979 | 39.7 |
| FaceNet | IR152 + IRSE50 + ArcFace + AdaFace | 71.5 | 26.71 | 0.979 | 38.2 |
| IRSE50 | FaceNet + IR152 + ArcFace + AdaFace | 97.0 | 26.73 | 0.980 | 38.3 |
| MobileFace | FaceNet + IR152 + ArcFace + AdaFace | 89.5 | 26.63 | 0.979 | 38.9 |
| Mean | | 88.4 | 26.65 | 0.979 | 38.8 |
| Paper | IR152 victim | 90.6 | 28.18 | 0.981 | 25.9 |

The mean ASR is 88.4 % against 86.25 % in the paper. IR152 (95.5 against 90.6), IRSE50 (97.0 against 94.8) and FaceNet (71.5 against 63.4) are above the paper; MobileFace (89.5 against 96.2) is below it. PSNR stays about 1.5 dB below the paper and the FID is not comparable at n = 200. Compared with the two-surrogate defaults, the gain comes from the number of surrogates: a v-prediction run at t = 240 gives 97.0 % on IR152 against 95.5 % for epsilon, a difference of -1.5 points with a 95 % interval of [-4.0, +1.0] (`scripts/paired_asr_diff.py`), so it is not significant. The IRSE50 and MobileFace thresholds are lenient on whole-image input (the unattacked source already passes for 7.5 % and 19 % of the pairs), which flatters both columns.

Three surrogates with AdaFace and without ArcFace (`p200ada*`) are weaker or equal: FaceNet 62.5 % (-9.0 points against four surrogates, interval [-14.5, -4.0]), IRSE50 97.5 % (+0.5, [0.0, +1.5]) and MobileFace 85.5 % (-4.0, [-7.0, -1.0]), with the same PSNR and SSIM.

The paper's training settings (LoRA alpha 64, learning rate 3e-5, 65 steps; `p200pap*`) with the same four surrogates, thresholds and pairs, against the defaults above (`config.py`: alpha 128, learning rate 5e-5, 70 steps):

| Victim | ASR (%) | PSNR | SSIM | ASR with defaults (%) |
|---|---|---|---|---|
| IR152 | 57.0 | 25.70 | 0.977 | 95.5 |
| FaceNet | 17.5 | 25.68 | 0.977 | 71.5 |
| IRSE50 | 72.0 | 25.76 | 0.977 | 97.0 |
| MobileFace | 59.0 | 25.71 | 0.977 | 89.5 |

The paper's settings are worse here on both ASR and PSNR (about 0.9 dB). The surrogate cosines are roughly half of those with the defaults, which points to an under-trained LoRA; on IR152, keeping the paper's alpha and learning rate but our 70 steps (`p200mid`) gives 59.5 % ASR and 25.70 dB, within noise of the 57.0 % with 65 steps (paired difference 2.5 points, 95 % CI [-7.0, +2.0]), so the gap comes from alpha and learning rate, not the step count. With the paper's exact three surrogates (FaceNet, IR152, IRSE50) on MobileFace, the paper's settings give 57.5 % ASR and 25.65 dB (`p200papmob3`), against 59.0 % with four surrogates (paired difference +1.5 points, 95 % CI [-2.0, +5.5]), so the surrogate set does not explain the gap to the paper's 96.2 %. The FID (22-24) is computed on 200 images and is not comparable with the paper's 25.9.

A stronger perceptual loss does not improve the image quality. With `lambda_lpips` raised from 0.02 to 0.10 (`p200q1`, IR152, same pairs and surrogates as the defaults), the ASR is 96.5 % against 95.5 % (paired difference +1.0 point, 95 % CI [0.0, +2.5]), and PSNR (26.54 dB), SSIM (0.979) and FID (39.6, n=200) are unchanged. Individual images move by about 0.3 dB but the mean does not, so the LPIPS weight is not what limits PSNR here.

Part of the pixel error comes from outside the attack. On 25 saved pairs, 88 % of the squared error lies inside the face mask; the remaining 12 % is outside it, where training changes nothing but the VAE decode still alters the aligned crop. Re-selecting the four-surrogate runs above with `composite_outside_mask=true` (source pixels outside the mask, `--reeval-from`, no retraining; `p200hyb*c`) raises PSNR by 0.48-0.51 dB on every victim with the same ASR: IR152 95.5 % / 27.02 dB / SSIM 0.981, FaceNet 71.0 % / 27.23 / 0.982, IRSE50 97.0 % / 27.24 / 0.982, MobileFace 89.5 % / 27.13 / 0.982. FaceNet loses one pair (-0.5 points, 95 % CI [-1.5, 0.0]).

Inside the mask the error grows with the training timestep. With the composite on, lowering the fixed timestep from t = 240 (`t_fixed_frac=0.6` of `strength_train` 0.4) trades ASR for quality on IR152 (same 200 pairs, four surrogates, `config.py` thresholds):

| Run | t | ASR (%) | PSNR | SSIM | FID |
|---|---|---|---|---|---|
| `p200hybc` | 240 | 95.5 | 27.02 | 0.981 | 39.1 |
| `p200q2` (`t_fixed_frac=0.4`) | 160 | 94.5 | 28.20 | 0.985 | 34.5 |
| `p200q3` (`t_fixed_frac=0.3`) | 120 | 92.5 | 28.73 | 0.987 | 31.1 |
| Paper | | 90.6 | 28.18 | 0.981 | 25.9 |

Against t = 240 the ASR drops by 1.0 point at t = 160 (95 % CI [-1.5, +4.0], not significant) and by 3.0 points at t = 120 ([+0.5, +6.0]). At t = 160 the PSNR ties the paper (bootstrap 95 % interval of the mean [28.03, 28.38]) and at t = 120 it is above it ([28.56, 28.90]); SSIM is above the paper in both. The paper's own IR152 ablation at FAR 0.01 (its Table 3) reports 91.0 % / 28.18 dB / 0.979. Three caveats. The fraction 0.6 is the paper's (τ = 0.6, its Section 3.5.8), so the lower timesteps change one of its hyperparameters. The composite has the same purpose as the paper's post-processing (its Section 3.6 blends the edited face into the original photo to keep the background and avoid VAE halos), but the paper uses Poisson cloning, not a paste inside the mask. The FID is still computed on 200 images, so it is not comparable with the paper's 25.9.

The same t = 160 setting on all four victims (`t_fixed_frac=0.4`, composite on, four surrogates per victim as above, `config.py` thresholds, same 200 pairs; `p200q2`, `p200fnq2`, `p200irq2`, `p200mobq2`), with the paired ASR change against the t = 240 composite runs:

| Victim | ASR (%) | PSNR | SSIM | FID | ASR change vs t = 240 (95 % CI) | Paper ASR |
|---|---|---|---|---|---|---|
| IR152 | 94.5 | 28.20 | 0.985 | 34.5 | -1.0 ([-4.0, +1.5]) | 90.6 |
| IRSE50 | 95.5 | 28.53 | 0.986 | 34.8 | -1.5 ([-3.5, 0.0]) | 94.8 |
| FaceNet | 64.0 | 28.36 | 0.986 | 32.7 | -7.0 ([-12.0, -2.0]) | 63.4 |
| MobileFace | 87.0 | 28.40 | 0.986 | 34.2 | -2.5 ([-5.0, 0.0]) | 96.2 |
| Mean | 85.25 | 28.37 | 0.986 | 34.1 | -3.0 | 86.25 |
| Mean at t = 240, composite on | 88.25 | 27.16 | 0.982 | 38.2 | | |
| Paper | | 28.18 | 0.981 | 25.9 | | |

At t = 160 the mean PSNR and SSIM are above the paper's on every victim, and the mean ASR is 1.0 point below the paper's 86.25 %. That gap is within the noise of 200 pairs per victim (the standard error of the four-victim mean is about 1.2 points), so we cannot say it is below the paper's mean, but we cannot claim to match it either. FaceNet pays most (-7.0 points); IR152, IRSE50 and FaceNet stay above the paper's per-victim ASR, MobileFace stays 9 points below. There is no single setting that beats the paper on mean ASR and on PSNR together: t = 240 gives 88.25 % and 27.16 dB, t = 160 gives 85.25 % and 28.37 dB, and a lower t only costs more ASR (IR152 at t = 120: 92.5 %, 28.73 dB). The FID is on 200 images and is not comparable with the paper's 25.9.

---

## 📊 Dataset Loading

The script supports two loading modes:

* **Manifest Mode**:
  If `pairs_manifest_updated.json` exists, the script uses it to pair specific source images with target identities and LLaVA-generated prompts.

* **Directory Mode (Fallback)**:
  If no manifest is found, the script automatically performs round-robin pairing between images in:

  * `celeba-hq_sample/src/`
  * `celeba-hq_sample/target/`

---

## 📜 Ethical Considerations

This research is intended for defensive security analysis and privacy protection. All experiments utilized publicly available research datasets (CelebA-HQ). We do not release pre-trained weights for specific individuals. Our methodology aims to inform the development of more robust biometric verification systems against generative threats.
