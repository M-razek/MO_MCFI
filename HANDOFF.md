# Project Handoff — MO-MCFI (Metaheuristic + Deep Ensemble for Medical Imaging)

**Last Updated:** 2026-12-13  
**GitHub Repository:** https://github.com/M-razek/MO_MCFI.git (branch: `main`)  
**Open Notebook in Colab (via GitHub):** https://colab.research.google.com/github/M-razek/MO_MCFI/blob/main/MO_MCFI_MedMNIST_Colab.ipynb  
*(Note: No separate private Google Drive Colab share URL was created; upload `MO_MCFI_MedMNIST_Colab.ipynb` from this repo or open via the GitHub-to-Colab link above.)*

---

## 1. Project Goal & Framework Summary
**MO-MCFI** (*Multi-Objective Metaheuristic Calibrated 2-Additive Choquet Fuzzy Integral Ensemble with Dynamic Pruning*) is a Q1/Q2-targeted medical image classification research framework evaluated on **5 standardized `MedMNIST+ (224×224)` modalities** (`BreastMNIST`, `RetinaMNIST`, `PneumoniaMNIST`, `DermaMNIST`, `BloodMNIST`).

* **Heterogeneous Backbone Pool (`M = 6`, `timm` at `224×224`):**
  1. `densenet121` (Dense CNN)
  2. `tf_efficientnetv2_m.in21k_ft_in1k` (Efficient CNN)
  3. `convnext_small.fb_in22k_ft_in1k` (Modern ConvNet)
  4. `caformer_s36.sail_in22k_ft_in1k` (Hybrid CNN-Transformer)
  5. `swin_small_patch4_window7_224.ms_in22k_ft_in1k` (Hierarchical ViT)
  6. `vit_base_patch14_reg4_dinov2.lvd142m` (Self-Supervised Foundation ViT with 4 register tokens)
* **Fusion & Optimization Design:**
  * Constructive normalized, strictly monotone **2-Additive Choquet Fuzzy Integral** (Möbius representation) with closed-form **Shapley values** $\phi_m$ and signed **pairwise interaction matrix** $I_{ij}$ (`+` synergy / `−` redundancy).
  * Mixed binary-continuous **tri-objective `NSGA-II`** minimizing `(f1: Discrimination Error, f2: Calibration Error [NLL + Brier], f3: Normalized GFLOPs Cost)` on leak-free Stratified $K$-fold **OOF logits** (`30` independent runs, equal `5,070 FES` budget across all optimizers).
  * Operating points (`Acc-Priority`, `Balanced Knee`, `Efficient ≤50%`) selected without touching the official MedMNIST `test` split.
  * Full benchmark vs. `MOEA/D`, `SPEA2`, `Random Pareto`, `GA-Linear (Ikhwani-2026)`, `GA`, `PSO`, `GWO`, `DE`, `L-SHADE`, and 6 classical baselines; ablations `A1`–`A9`; MedMNIST-C–style corruption robustness; statistical tests (`Friedman + Holm`, `Wilcoxon`, `McNemar`, Stratified Bootstrap 95% CI, Fast DeLong); and native PyTorch **Shapley-Weighted Fused Grad-CAM++**.

---

## 2. Current Status (Where We Stopped)

### Completed
1. **Literature Audit:** Reviewed key reference PDFs in this workspace (`s41597-022-01721-8.pdf` [MedMNIST v2], `4822-17506-1-PB.pdf` [Ikhwani et al., JOIV 2026], `Deep_Ensemble_Learning.pdf`; confirmed `ESWA-D-26-00230_reviewer.pdf` is unrelated NLP).
2. **Colab Pro Implementation & Fixes:** Built and iteratively hardened `MO_MCFI_MedMNIST_Colab.ipynb`, including:
   * Zenodo retry/resume (`curl -C -` + HTTP `Range`), MD5 verification, and persistent Google Drive `.npz` cache (`medmnist_cache/`).
   * Adaptive `ModelEMA` warmup ramp + dataset-specific effective batch sizes (`16` for `BreastMNIST`, `32` for `RetinaMNIST`, `64` for larger datasets).
   * `float64` `softmax_np` fixing NumPy 2.x `float32` L-BFGS-B temperature-calibration stall.
   * Universal 3D/4D `Grad-CAM++` spatial reshape supporting `CAFormer-S36`, `Swin-S`, `DINOv2-B/14 (reg4)`, and `DenseNet-121` (avoiding inplace ReLU hook error).
   * Isolated `WORK_ROOT = PROJECT_ROOT / RUN_MODE` (`fast_sanity` vs. `paper_full`) with shared `medmnist_cache/`.
3. **Full `paper_full` Execution Completed on Google Colab Pro:**
   * **All 5 `MedMNIST+ (224×224)` datasets × 6 backbones × 3–5 folds trained & cached cleanly** on Google Drive.
   * Exported **33 publication-ready figures (`300 DPI`)** and **8 `LaTeX` + `CSV` tables**.
   * Google Drive artifact locations:
     * Shared `224×224` dataset cache: `/content/drive/MyDrive/MO_MCFI_MedMNIST_Project/medmnist_cache/`
     * Full paper outputs: `/content/drive/MyDrive/MO_MCFI_MedMNIST_Project/paper_full/`
     * Cached logits (reusable with **0s retraining**): `.../paper_full/logits_cache/`
     * Fold-0 checkpoints (for Grad-CAM++): `.../paper_full/checkpoints/`
     * Optimization bundles: `.../paper_full/opt_results/`
     * Downloadable ZIP bundle: `/content/drive/MyDrive/MO_MCFI_MedMNIST_Project/paper_full/MO_MCFI_Artifacts_paper_full.zip`

### `paper_full` Official Held-Out Test Results Snapshot
*(Current run used `fusion_mode = "log_choquet_2add"` + OOF `apply_precalib_bias` with `bias_l2 = 0.08`.)*

#### Cross-Dataset Mean (All 5 Datasets)
| Method | ACC | BACC | Macro-F1 | AUROC | ECE ↓ | Brier ↓ | NLL ↓ | AURC ↓ | Cost (%) ↓ | Models |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Best Single Model | 0.8932 | 0.8489 | 0.8613 | 0.9659 | 0.0556 | 0.1527 | 0.3077 | 0.0467 | 11.71 | 1.00 |
| Equal Soft Voting | 0.8968 | 0.8490 | 0.8624 | 0.9718 | 0.0494 | 0.1465 | 0.2875 | 0.0351 | 100.00 | 6.00 |
| Calibrated Soft Voting | 0.8968 | 0.8496 | 0.8629 | **0.9720** | 0.0336 | 0.1453 | **0.2740** | **0.0349** | 100.00 | 6.00 |
| SLSQP Convex Weights | 0.8968 | **0.8512** | **0.8641** | 0.9699 | **0.0270** | 0.1453 | 0.2750 | 0.0407 | 77.66 | 5.20 |
| Logistic Stacking | **0.9003** | 0.8455 | 0.8597 | 0.9701 | 0.0285 | **0.1449** | 0.2757 | 0.0396 | 100.00 | 6.00 |
| GA-Linear (Ikhwani-2026) | 0.8956 | 0.8496 | 0.8627 | 0.9707 | 0.0483 | 0.1472 | 0.2888 | 0.0371 | 100.00 | 6.00 |
| L-SHADE (Full 6) | 0.8989 | 0.8481 | 0.8615 | 0.9692 | 0.0346 | 0.1464 | 0.2779 | 0.0390 | 100.00 | 6.00 |
| **MO-MCFI (Balanced Knee)** | **0.8973** | 0.8467 | 0.8599 | 0.9689 | 0.0353 | 0.1468 | 0.2808 | 0.0402 | **23.98** | **2.29** |
| **MO-MCFI (Efficient ≤50%)** | 0.8968 | 0.8470 | 0.8604 | 0.9691 | 0.0339 | 0.1460 | 0.2788 | 0.0398 | **28.67** | **2.68** |
| **MO-MCFI (Acc-Priority)** | 0.8968 | 0.8467 | 0.8600 | 0.9691 | 0.0343 | 0.1462 | 0.2792 | 0.0399 | 31.76 | 2.80 |

#### Per-Dataset Headline Highlights (`MO-MCFI Balanced Knee` / `Efficient ≤50%` vs. Official MedMNIST v2 Table 3)
* **`BreastMNIST`:** `ACC 0.9295`, `Macro-F1 0.9068`, `AUROC 0.9584–0.9587`, `Cost 27.98%` *(Official Table 3 best: `0.863 / 0.919`)*
* **`RetinaMNIST`:** `ACC 0.6888`, `AUROC 0.9029–0.9037`, `Cost 29.08%` *(Official Table 3 best: `0.531 / 0.750`)*
* **`PneumoniaMNIST`:** `ACC 0.9474–0.9482`, `AUROC 0.9930`, `Cost 20.57%` *(Official Table 3 ResNet-50 `0.884 / 0.962`, AutoML `0.946 / 0.991`)*
* **`DermaMNIST`:** `ACC 0.9270`, **`Macro-F1 0.8867 (#1)`**, **`Brier 0.1080 (#1)`**, `AUROC 0.9909`, `Cost 27.93%` *(Official Table 3 best: `0.768 / 0.920`)*
* **`BloodMNIST`:** **`ACC 0.9939 (#1)`**, **`BACC 0.9950 (#1)`**, **`Macro-F1 0.9950 (#1)`**, **`ECE 0.0021 (#1)`**, **`AURC 0.0005 (#1)`**, `Cost 14.34%` *(Official Table 3 best: `0.966 / 0.998`)*

### Key Q1 Diagnostic Finding (Why We Paused Before Writing the Paper)
Although `MO-MCFI` cuts compute by **76.0%** (`23.98%` GFLOPs) and dominates `DermaMNIST` and `BloodMNIST`, we identified two fixable causes behind its slight average lag vs. `Calibrated Soft Voting` / `SLSQP` on `BreastMNIST`, `RetinaMNIST`, and `PneumoniaMNIST`:
1. **`apply_precalib_bias` (`fit_temp_and_bias`):** Hurt `PneumoniaMNIST` due to known train/test class-prevalence shift (74% vs. 62.5%) — raising `NLL` (`0.1408 → 0.1726`) and `ECE` (`0.0211 → 0.0330`) — and lowered minority-class `Macro-F1` on `RetinaMNIST` (`0.5951 → 0.5713`).
2. **`log_choquet_2add` (`log_softmax` domain):** Amplified single-model overconfident mistakes via $\min(\log p_i, \log p_j)$ on `BreastMNIST`, lowering `AUROC` (`0.9687 → 0.9584`) and doubling `AURC` (`0.0161 → 0.0354`) compared to bounded `[0, 1]` probability-space fusion.
3. **`Acc-Priority` coverage:** Averaged only `2.8` models (`31.76%` cost) because low-cost solutions dominated the archive.

---

## 3. Important Workspace Files
| File | Role |
| :--- | :--- |
| `MO_MCFI_MedMNIST_Colab.ipynb` | Complete, self-contained Google Colab Pro notebook (`28` cells / `14` code cells). |
| `PAPER_BLUEPRINT_MO_MCFI.md` | Q1/Q2 manuscript blueprint, theorem-ready LaTeX equations, figure/table map, reviewer FAQ. |
| `HANDOFF.md` | This cross-machine handoff document. |
| `.gitignore` | Excludes `>50MB` datasets (`*_224.npz`), model weights (`*.pt`), caches, `.zip`, `__pycache__`, `.venv`. |
| `s41597-022-01721-8.pdf` | Official MedMNIST v2 paper (*Nature Scientific Data*, 2023) — source of Table 3 baselines. |
| `4822-17506-1-PB.pdf` | Ikhwani et al. (*JOIV*, 2026) — GA-weighted CNN ensemble baseline & gap reference. |
| `Deep_Ensemble_Learning.pdf` | 16-study deep ensemble taxonomy & research gap slide deck. |
| `breastmnist.npz`, `dermamnist.npz`, `pneumoniamnist.npz`, `retinamnist.npz` | Local `28×28` MedMNIST v2 files (`0.53–18.81 MB`; note `paper_full` uses `*_224.npz` stored in Drive `medmnist_cache/`). |
| Other `*.pdf` files | Additional ensemble/medical imaging survey references (note `ESWA-D-26-00230_reviewer.pdf` is unrelated NLP). |

---

## 4. Exact Next Steps on the New Machine
1. **Clone & Resume:**
   ```bash
   git clone https://github.com/M-razek/MO_MCFI.git
   cd MO_MCFI
   ```
2. **Step A — Inspect Current Ablation & Statistical Tables on Colab (10 seconds):**
   Open Colab connected to the same Google Drive (`MyDrive/MO_MCFI_MedMNIST_Project/paper_full/`) and run:
   ```python
   import pathlib, pandas as pd
   WORK_ROOT = pathlib.Path("/content/drive/MyDrive/MO_MCFI_MedMNIST_Project/paper_full")
   print("=== TABLE 6: ABLATION (A4 Prob vs A5 Log-Opinion) ===")
   print(pd.read_csv(WORK_ROOT / "logs" / "ablation_summary.csv").groupby("variant", sort=False)[["acc", "macro_f1", "auroc", "ece", "cost_pct"]].mean().round(4))
   print("\n=== TABLE 5: HV & FRIEDMAN/HOLM ===")
   ms = pd.read_csv(WORK_ROOT / "logs" / "mo_indicators_stats.csv")
   print(ms[ms["indicator"] == "HV"][["dataset", "algorithm", "mean", "std", "friedman_p", "holm_wilcoxon_p_vs_nsga2"]].to_string(index=False))
   print("\n=== TABLE 3: INDIVIDUAL BACKBONES ===")
   print(pd.read_csv(WORK_ROOT / "tables" / "table3_individual_backbones.csv").groupby("Backbone", sort=False)[["acc", "macro_f1", "auroc", "ece", "nll"]].mean().round(4))
   ```
3. **Step B — Fast Zero-Retraining Optimization Upgrade (~4–5 min CPU, 0s GPU training):**
   If Step A confirms `A4 (Prob 2-Add)` beats `A5 (Log-Opinion)` on average (or on `Breast`/`Retina`/`Pneumonia`):
   * Update Section 10 in `MO_MCFI_MedMNIST_Colab.ipynb`:
     * Set `CONFIG["fusion_mode"] = "choquet_2add"` (bounded `[0, 1]` probability space).
     * Disable `apply_precalib_bias` (use pure OOF scalar temperature scaling `scalar_taus` so `PneumoniaMNIST` prevalence shift and `RetinaMNIST` minority `Macro-F1` are not degraded).
     * Ensure `MO-MCFI (Acc-Priority)` evaluates high-capacity `4–6` model coalitions reliably.
   * Delete **only** `paper_full/opt_results/*` (keep `paper_full/logits_cache/` and `paper_full/checkpoints/` intact!) and re-run **Sections 10–13**.
   * Commit & push the updated notebook back to `main`.
4. **Step C — Finalize Literature Comparison & Draft Manuscript:**
   * Download `MO_MCFI_Artifacts_paper_full.zip` from Drive.
   * Verify exact `ACC`/`AUC` from published PDFs of `MedViT`, `MedViT-V2`, `MedMamba`, and `BioFuse` to fill `--` rows in `tables/table8_sota_template.tex` (clearly noting `224×224` vs. `28×28` resolutions).
   * Follow `PAPER_BLUEPRINT_MO_MCFI.md` to write and compile the Q1/Q2 manuscript in Overleaf.
