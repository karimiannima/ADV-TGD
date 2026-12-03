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
* **Base Models:** The framework automatically fetches generative backbones from HuggingFace (e.g., `stabilityai/stable-diffusion-2-1`). To use a different repo id or a local diffusers folder, change `model_id` in `config.py` or pass `--set model_id=/path/to/model` to `main.py`.

### Face Recognition (FR) Surrogate Weights
To evaluate the Attack Success Rate (ASR) and reproduce the loss guidance, pre-trained FR models are required. 
* The framework utilizes **IR152**, **IRSE50**, **MobileFace**, and **FaceNet** as the surrogate ensemble and evaluation models.
* These pre-trained weights can be downloaded from the public repository of prior work: [kopperx/Adv-Diffusion](https://github.com/kopperx/Adv-Diffusion). google drive link [here](https://drive.google.com/file/d/1Vuek5-YTZlYGoeoqyM5DlvnaXMeii4O8/view).
* Once downloaded, create a `pretrained_model/` directory in the repository root and place the FR weights there. `utils.py` loads them by these exact file names:

  ```
  pretrained_model/
  ├── facenet.pth
  ├── ir152.pth
  ├── irse50.pth
  └── mobile_face.pth
  ```

  Note: `fr_model/` contains the model *architectures* (Python code), not the weights.

---

## 🛠 Environment Setup

We recommend using a Conda environment for consistent dependency management.

### Option A: Create from environment.yml (Recommended)

```bash
conda env create -f environment.yml
conda activate adv-tgd
```

`environment.yml` pins `pytorch-cuda=12.1`, so it expects an NVIDIA GPU with a compatible driver. The evaluation scripts (`lab_eval.py`, `query_attack.py`, `infer_lora.py`) can run on CPU with `--device cpu`.

### Option B: Manual Installation

```bash
pip install torch torchvision torchaudio
pip install diffusers transformers peft accelerate
pip install face_alignment opencv-python lpips open_clip_torch pandas pyyaml tqdm insightface onnxruntime-gpu
```

Optional: `pip install matplotlib` to use the `--plot` options of the evaluation scripts.

---

## 📂 Project Structure

* `main.py`: Central execution engine and training loop
* `config.py`: Configuration classes and experimental hyperparameters
* `losses.py`: Implementation of composite adversarial objectives
* `face_processor.py`: Face alignment, SGSM generation, and seamless blending logic
* `utils.py`: FR model loading (`get_fr_model`) and identity-similarity helpers
* `fr_model/`: FR model architectures (IR152, IRSE50, MobileFaceNet, FaceNet)
* `make_manifest.py`: Builds a pairs manifest from an image folder (see [Dataset Loading](#-dataset-loading))
* `dataset_userT.py`: `SimpleSrcTgtDataset`, a PyTorch dataset for source/target folders or pair manifests
* `lab_eval.py`: White-box vs. held-out black-box evaluation of attack results
* `query_attack.py`: Multi-query black-box transfer evaluation with a mismatched-target control
* `infer_lora.py`: Re-generates an attack image from a saved per-pair LoRA adapter
* `pairs_manifest_updated.json`: Default pairs manifest used by `main.py`
* `30_pairs_round_robin/pairs_val.json`: 30-pair validation manifest (paths under `data/CelebAMask-HQ/CelebA-HQ-img/`)
* `environment.yml`: dependency environment file
* `celeba-hq_sample/`: Directory for source (`src/`) and target (`target/`) images, plus optional per-target prompts (`target_text/<target>.txt`)

---

## 🚀 Usage

### 1. Running the Primary Attack

To execute the Adv-TGD pipeline using the proposed SGSM method:

```bash
python main.py
```

By default the surrogate ensemble is FaceNet + IRSE50 and the victim is IR152 (see `train_ensemble_frs` and `eval_frs` in `config.py`). Useful options:

| Option | Description |
| --- | --- |
| `--train-frs NAME [NAME ...]` | Surrogate ensemble members (`IRSE50`, `MobileFace`, `IR152`, `FaceNet`) |
| `--victim NAME` | Held-out victim model; must not be one of the surrogates |
| `--manifest PATH` | Pairs manifest JSON (default: `pairs_manifest_updated.json`) |
| `--max-pairs N` | Only use the first N pairs (useful for a quick test) |
| `--select-by {victim,surrogate}` | Pick the final step by victim score (default) or by surrogate score |
| `--tag LABEL` | Label appended to output folder and CSV names |
| `--set KEY=VALUE ...` | Override any `AdvTGDConfig` field, e.g. `--set unet_base_on_cpu=true` |

For example, a quick run on the first 5 pairs of the 30-pair validation set (this manifest expects CelebA-HQ images under `data/CelebAMask-HQ/CelebA-HQ-img/`):

```bash
python main.py --manifest 30_pairs_round_robin/pairs_val.json --max-pairs 5 --tag smoke
```

**Outputs.** Each run writes `results_ccs_eval[_<tag>]/run_<method>/<pair_id>/` containing the aligned source and target faces, the masks, intermediate `step_*.png` images, and the selected `final_best_REEVALUATED.png` / `final_best_blended_REEVALUATED.png`. Summary tables are saved in the repository root as `adv_tgd_main[_<tag>]_ccs_eval.csv` (`adv_tgd_ablation...` with `--ablation`) and `per_pair[_<tag>]_ccs_eval.csv`.

---

### 2. Reproducing Ablation Studies (Table 3)

To run the full suite of masking variants (Saliency-Only, Parsing-Only, Full-Image, and SGSM):

```bash
python main.py --ablation
```

---

### 3. Evaluating Results

Both scripts read the per-pair folders written by `main.py` and need the FR weights in `pretrained_model/`. They run on CPU.

**White-box vs. black-box evaluation** reports ASR at FAR 0.1 / 0.01 / 0.001 and the mean cosine similarity to the target, split into models used during training and held-out models:

```bash
python lab_eval.py --results results_ccs_eval/run_Adv_TGD_Main
python lab_eval.py --results results_ccs_eval/run_Adv_TGD_Main --csv lab_scores.csv
python lab_eval.py --results results_ccs_eval/run_Adv_TGD_Main --trajectory <pair_id> --plot traj.png
```

**Multi-query black-box evaluation** counts a pair as successful if any candidate step image is accepted by the held-out model, and reports a mismatched-target control so the gain from best-of-N selection alone can be subtracted:

```bash
python query_attack.py --results results_ccs_eval/run_Adv_TGD_Main --far 0.01 --csv query_scores.csv
python query_attack.py --results results_ccs_eval/run_Adv_TGD_Main --frs IR152 --plot query_budget.png
```

Run either script with `--help` for all options.

---

### 4. Re-generating From a Saved LoRA Adapter

`infer_lora.py` re-generates one pair's output from a saved LoRA adapter with a single forward pass:

```bash
python infer_lora.py --pair-dir results_ccs_eval/run_Adv_TGD_Main/<pair_id> --device cpu
```

> **Note:** this script expects a `lora_adapter/` folder (and optionally `train_summary.json`) inside the pair directory. `main.py` does not currently write these, so the script cannot be used on fresh results yet.

---

## 📊 Dataset Loading

The script supports two loading modes:

* **Manifest Mode**:
  If `pairs_manifest_updated.json` exists (or a file is passed with `--manifest`), the script uses it to pair specific source images with target identities and LLaVA-generated prompts. A manifest looks like this:

  ```json
  {
    "pairs": [
      {
        "pair_id": "5896__to__21163",
        "src_path": "data/CelebAMask-HQ/CelebA-HQ-img/5896.jpg",
        "tgt_path": "data/CelebAMask-HQ/CelebA-HQ-img/21163.jpg",
        "text": "portrait photo"
      }
    ]
  }
  ```

  To build one from your own images, use `make_manifest.py`. It pairs `src/` and `target/` round-robin and reads each target's prompt from `target_text/<target>.txt`:

  ```bash
  python make_manifest.py                                   # celeba-hq_sample -> pairs_manifest_updated.json
  python make_manifest.py --img-dir my_faces --out my_pairs.json
  ```

* **Directory Mode (Fallback)**:
  If no manifest is found, the script automatically performs round-robin pairing between images in:

  * `celeba-hq_sample/src/`
  * `celeba-hq_sample/target/`

---

## 📜 Ethical Considerations

This research is intended for defensive security analysis and privacy protection. All experiments utilized publicly available research datasets (CelebA-HQ). We do not release pre-trained weights for specific individuals. Our methodology aims to inform the development of more robust biometric verification systems against generative threats.
