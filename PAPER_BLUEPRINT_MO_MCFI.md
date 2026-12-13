# Q1/Q2 Manuscript Blueprint: MO-MCFI

## 1. Suggested Paper Titles
1. **MO-MCFI: Calibration- and Cost-Aware Multi-Objective 2-Additive Choquet Fuzzy Integral Ensemble with Dynamic Pruning for Multi-Modality Medical Image Classification** *(Strongest fit for Information Fusion / Knowledge-Based Systems)*
2. **Synergy-Aware Heterogeneous Deep Ensembles via Monotone 2-Additive Choquet Integrals and Multi-Objective Evolutionary Pruning for Trustworthy Medical Diagnosis** *(Strongest fit for Computers in Biology and Medicine / Expert Systems With Applications)*
3. **Beyond Linear Weighted Averaging: Shapley-Interpretable Calibrated Choquet Fusion of CNN, Transformer, and Foundation Models under Multi-Objective Optimization** *(Strongest fit for Artificial Intelligence Review / Applied Soft Computing)*

## 2. Target Q1 / Q2 Journals
| Journal | Publisher | Quartile Focus | Why MO-MCFI Fits |
| :--- | :--- | :--- | :--- |
| *Information Fusion* | Elsevier | Q1 (flagship) | Non-linear 2-additive Choquet operator, Shapley interpretability, cross-family synergy analysis, multi-objective calibration-cost Pareto fusion. |
| *Expert Systems With Applications* | Elsevier | Q1 | Rigorous equal-FES metaheuristic benchmarking (`NSGA-II` vs. `MOEA/D`, `SPEA2`, `GA`, `PSO`, `GWO`, `DE`, `L-SHADE`) with strict statistical testing. |
| *Knowledge-Based Systems* | Elsevier | Q1 | Fuzzy measure theory (constructive monotonicity theorem), calibration, uncertainty-aware abstention. |
| *Computers in Biology and Medicine* | Elsevier | Q1 | Five standardized clinical modalities, corruption robustness, clinician-referral abstention (`Acc@80%`), fused Grad-CAM++. |
| *Artificial Intelligence Review* | Springer | Q1 | Directly extends recent fuzzy-integral medical ensemble line (e.g., Asif et al., 2025 `SFI-ensemble`). |
| *Biomedical Signal Processing and Control* | Elsevier | Q1/Q2 | Clean CAD engineering contribution with Colab-reproducible efficiency/accuracy trade-offs. |
| *Applied Soft Computing* | Elsevier | Q1 | Mixed binary-continuous evolutionary multi-objective optimization + fuzzy integral aggregation. |

---

## 3. Positioning Against Existing Literature (Research Gaps)
Anchor Section 1–2 directly around 4 verifiable gaps:
1. **Single-Paradigm Homogeneous Pools:** Prior metaheuristic ensembles (e.g., Ikhwani et al., *JOIV* 2026) fuse only CNNs, missing complementary inductive biases from hierarchical Vision Transformers, CNN–Transformer hybrids, and self-supervised vision foundation models (`DINOv2`).
2. **Restrictive Fusion Operators:** Scalar weighted averaging ignores inter-classifier dependencies; Sugeno-$\lambda$ fuzzy integrals (e.g., Asif et al., *AIR* 2025) constrain all classifier pairs to share a single global interaction sign (all synergistic if $\lambda > 0$, or all redundant if $\lambda < 0$). Heterogeneous ensembles exhibit *mixed* interactions — redundancy among CNNs ($I_{ij} < 0$) and synergy between CNNs and Transformers/foundation models ($I_{ij} > 0$).
3. **Un-Calibrated, Single-Objective Optimization & Cost Blindness:** Optimizing raw accuracy or F1 alone neglects probabilistic reliability (`ECE`, `Brier`, `NLL`), uncertainty-guided clinical abstention (`AURC`), and inference budgets (GFLOPs / latency).
4. **Methodological Hygiene & Leakage Risks:** Small single-source benchmarks, fitting ensemble weights on the reported validation split, unequal function-evaluation budgets (FES), and single-run optimization scores undermine reproducibility.

---

## 4. Core Mathematical Formulation (Theorem-Ready for Section 3)

Let $\mathcal{M} = \{1, \dots, M\}$ ($M = 6$) denote heterogeneous classifiers yielding class logits $z^{(m)}(x) \in \mathbb{R}^C$ for input $x$, with measured compute costs $c_m > 0$.

### 4.1 Mixed Decision Vector
Each candidate solution is parameterized as:
$$\theta = (b, u, r, \tau, T_0) \in \{0, 1\}^M \times [0, 1]^M \times [-1, 1]^{\binom{M}{2}} \times [\tau_{\min}, \tau_{\max}]^M \times [T_{0,\min}, T_{0,\max}]$$
defining the active pruned coalition $S = \{m \in \mathcal{M} : b_m = 1\}$ with $|S| = k \ge 1$. Before evolutionary fusion, each backbone receives an OOF-fitted L2-regularized zero-sum class-intercept calibration vector $\delta^{(m)} \in \mathbb{R}^C$ ($\sum_c \delta_c^{(m)} = 0$) to correct class-prior shift induced by imbalance-weighted training, yielding per-model calibrated probabilities $p^{(m)}(x) = \mathrm{softmax}\!\big((z^{(m)}(x) + \tau_m^{(0)}\delta^{(m)}) / \tau_m\big)$, while all metaheuristics are fairly warm-started from the same OOF temperature/intercept calibration and SLSQP convex-weight anchor.

### 4.2 Proposition — Constructive Normalized Monotone 2-Additive Capacity
For $k \ge 2$ and bounded interaction cap $\kappa \in (0, 1]$, set:
$$\tilde{a}_{ij} = \frac{\kappa \, r_{ij}}{k - 1} \quad (\{i, j\} \subset S), \qquad \tilde{a}_i = u_i + \sum_{j \in S \setminus \{i\}} \max(-\tilde{a}_{ij}, 0)$$
Assuming $Z = \sum_{i \in S} u_i + \sum_{\{i, j\} \subset S} |\tilde{a}_{ij}| > 0$, define Möbius masses $a_i = \tilde{a}_i / Z$ and $a_{ij} = \tilde{a}_{ij} / Z$. Then the induced 2-additive set function $\mu(T) = \sum_{i \in T} a_i + \sum_{\{i, j\} \subseteq T} a_{ij}$ satisfies:
1. **Boundary & Normalization:** $\mu(\emptyset) = 0$ and $\mu(S) = \frac{1}{Z}\!\left(\sum_i u_i + 2\sum_{\tilde{a}_{ij}<0}(-\tilde{a}_{ij}) + \sum_{\tilde{a}_{ij}<0}\tilde{a}_{ij} + \sum_{\tilde{a}_{ij}>0}\tilde{a}_{ij}\right) = 1$.
2. **Exact Monotonicity:** For every $i \in S$ and every $A \subseteq S \setminus \{i\}$,
   $$\mu(A \cup \{i\}) - \mu(A) = a_i + \sum_{j \in A} a_{ij} \ge a_i + \sum_{j \in S \setminus \{i\}} \min(a_{ij}, 0) = \frac{u_i}{Z} \ge 0.$$
3. **Closed-Form Log-Opinion 2-Additive Choquet Aggregation (Grabisch, 1997):**
   Exploiting translation equivariance and positive homogeneity of the Choquet integral on $\mathbb{R}^k$, let $v_c^{(m)}(x) = \log p_c^{(m)}(x)$ (clipped at $-18$ for numerical safety). Then:
   $$\ell_c(x) = C_\mu\!\left(\{v_c^{(m)}(x)\}_{m \in S}\right) = \sum_{i \in S} a_i \, v_c^{(i)}(x) + \sum_{\{i, j\} \subset S} a_{ij} \min\!\left(v_c^{(i)}(x), v_c^{(j)}(x)\right), \qquad \hat{p}_c(x) = \mathrm{softmax}\!\left(\frac{\ell_c(x)}{T_0}\right)$$
   which recovers the exact Bayesian log-opinion pool (Product-of-Experts) when $a_{ij} = 0$, enforces conjunctive consensus via $\min(v_i, v_j)$ for synergistic pairs ($a_{ij} > 0$), and suppresses double-counting via the implied $\max(v_i, v_j)$ shift for redundant pairs ($a_{ij} < 0$). *(Probability-space 2-additive Choquet is directly compared in Ablation `A4` vs. `A5`.)*
4. **Non-Negative Normalized Shapley Values & Pairwise Interaction Indices:**
   $$\phi_i(\mu) = a_i + \frac{1}{2}\sum_{j \in S \setminus \{i\}} a_{ij} \ge 0, \qquad \sum_{i \in S} \phi_i(\mu) = 1, \qquad I_{ij}(\mu) = a_{ij}.$$

*Advantage:* Eliminates all $k \cdot 2^{k-1}$ inequality constraints and rejection/penalty steps inside evolutionary search; every offspring is feasible by construction.

### 4.3 Tri-Objective Optimization Problem (Minimized on Leak-Free OOF Logits)
$$\min_{\theta} \; \mathbf{F}(\theta) = \big(f_1(\theta) + \lambda_{\text{reg}}\Omega(r_S),\;\; f_2(\theta) + \lambda_{\text{reg}}\Omega(r_S),\;\; f_3(\theta)\big)$$
where:
- $f_1(\theta) = 1 - \frac{1}{3}\big(\text{ACC} + \text{Macro-F1} + \text{Macro-AUROC}\big)$ (imbalance-aware discrimination error)
- $f_2(\theta) = 0.5\,\frac{\text{NLL}}{\ln C} + 0.5\,\text{Brier}$ (strictly proper calibration error)
- $f_3(\theta) = \frac{\sum_{m=1}^{M} b_m c_m}{\sum_{m=1}^{M} c_m} \in (0, 1]$ (normalized inference cost in GFLOPs)
- $\Omega(r_S) = \frac{1}{\binom{k}{2}}\sum_{\{i,j\}\subset S} r_{ij}^2$ (shrinkage penalty applied *only* during search to prevent overfitting spurious pairwise noise on small datasets; removed when reporting HV, IGD+, val, and test metrics).

### 4.4 Shapley-Weighted Fused Grad-CAM++
Using the exact cooperative importance $\phi_m(\mu)$ of each retained backbone $m \in S$, define the unified ensemble saliency map for predicted class $\hat{y}$:
$$M_{\text{MO-MCFI}}(x, \hat{y}) = \mathrm{Norm}\!\left(\sum_{m \in S} \phi_m(\mu) \, M_{\text{Grad-CAM++}}^{(m)}(x, \hat{y})\right)$$
directly coupling post-hoc visual explainability with the game-theoretic contribution of each model inside the Choquet decision operator.

---

## 5. Paper Section Outline & Notebook Artifact Map
All files below are automatically generated by [MO_MCFI_MedMNIST_Colab.ipynb](file:///g:/Ensemble/MO_MCFI_MedMNIST_Colab.ipynb) under `MyDrive/MO_MCFI_MedMNIST_Project/paper_full/` (isolated from `fast_sanity/`, sharing `medmnist_cache/`) and zipped into `MO_MCFI_Artifacts_paper_full.zip`:

| Manuscript Section | Key Auto-Generated Table / Figure |
| :--- | :--- |
| **Sec. 4.1 Datasets & Leak-Free Protocol** | `tables/table1_dataset_summary.tex` |
| **Sec. 4.2 Heterogeneous Pool & Compute Profile** | `tables/table2_backbone_pool.tex` |
| **Sec. 4.3 Implementation & Optimizer Setup** | Equal-FES budget (`pop=78`, `gen=65`, `5,070 FES`, `30 runs`), Das-Dennis `H=11`, differential LR, modality-aware TTA. |
| **Sec. 5.1 Individual Backbone Results** | `tables/table3_individual_backbones.tex` |
| **Sec. 5.2 Main Comparison (15+ Methods)** | `tables/table4_main_comparison.tex`, `logs/bootstrap_95ci.csv`, `logs/paired_tests_stats.csv` |
| **Sec. 5.3 Multi-Objective Pareto & Convergence Analysis** | `tables/table5_mo_indicators.tex`, `figures/fig1_pareto_3d_2d_*.png`, `figures/fig2_hv_convergence_*.png`, `figures/fig9_rank_diagram_hv.png` |
| **Sec. 5.4 Interpretability of 2-Additive Choquet Interactions** | `figures/fig3_choquet_shapley_interactions_*.png` *(signature figure: Shapley bars + signed $I_{ij}$ heatmap)* |
| **Sec. 5.5 Calibration & Selective Abstention** | `figures/fig4_reliability_abstention_*.png`, `figures/fig5_roc_cm_*.png` |
| **Sec. 5.6 Ablation Study (`A1`–`A9`)** | `tables/table6_ablation_study.tex`, `figures/fig7_ablation_summary.png` |
| **Sec. 5.7 Corruption Robustness** | `tables/table7_corruption_robustness.tex`, `figures/fig6_corruption_robustness.png` |
| **Sec. 5.8 Visual Explainability (Grad-CAM++)** | `figures/fig8_shapley_gradcam_*.png` *(corrected, confident, and high-entropy deferred examples)* |
| **Sec. 5.9 Comparison with Published Literature** | `tables/table8_sota_template.tex` *(official MedMNIST v2 Table 3 pre-filled; verify & insert exact published PDF rows for MedViT, MedViT-V2, MedMamba, BioFuse before submission)* |

---

## 6. Anticipated Reviewer Questions & Built-In Defenses
1. **"Why not optimize raw ECE in $f_2$?"** — Binned ECE is piecewise-discontinuous and vulnerable to over-binning artifacts; `NLL + Brier` are strictly proper scoring rules that optimize true posterior calibration, while we report `ECE`, `aECE`, `Brier`, `NLL`, and `AURC` out-of-sample.
2. **"Don't `BreastMNIST` (val=78) and `RetinaMNIST` (val=120) cause overfitting during metaheuristic search?"** — No: optimization runs on full stratified $K$-fold **OOF logits** derived from official `train` (`N=546` and `N=1,080`) with interaction shrinkage $\lambda_{\text{reg}}$ (`0.008` / `0.006`), official `val` only picks 3 operating points along the evolved Pareto front, and official `test` is never touched until final scoring.
3. **"Why `NSGA-II` instead of a newer nature-inspired metaphor?"** — Following modern evolutionary-computation editorial standards against metaphor redundancy, we use principled, established multi-objective optimizers (`NSGA-II`, `MOEA/D`, `SPEA2`) paired with a strong adaptive single-objective baseline (`L-SHADE`, CEC 2014) under strictly matched FES budgets and 30 independent runs.
4. **"Are 30 runs on the same dataset independent in the rank diagram?"** — Table 5 reports exact *per-dataset* Friedman + Holm-adjusted paired Wilcoxon tests across the 30 seeded runs; `fig9_rank_diagram_hv.png` visually summarizes aggregate run-level rank stability across all `5 × 30 = 150` optimization trials.
5. **"Why include `Acc-Priority`, `Balanced Knee`, and `Efficient ≤50%`?"** — Different clinical deployments carry different compute/risk budgets (e.g., screening edge hardware vs. tertiary referral center); presenting three pre-defined, `val`-selected operating points removes subjective test-set cherry-picking.

---

## 7. Pre-Submission Checklist (After Colab Pro Finishes)
- [ ] Run `RUN_MODE = "fast_sanity"` once to verify Drive saving and inspect sample figures.
- [ ] Switch to `RUN_MODE = "paper_full"` on `A100` (recommended) or `L4` and let all 5 datasets complete (re-run safely to resume if Colab disconnects).
- [ ] Download `MO_MCFI_Artifacts_paper_full.zip` from Google Drive.
- [ ] Verify exact `ACC` and `AUC` figures directly from the published PDFs of `MedViT`, `MedViT-V2`, `MedMamba`, and `BioFuse` (matching `224×224` vs. `28×28` protocol tags) to populate the `--` placeholder rows in `table8_sota_template.tex`.
- [ ] *(Optional strengthening for Information Fusion if reviewers ask)*: Append `organsmnist`, `octmnist`, and `pathmnist` in `ACTIVE_DATASETS` — the entire notebook supports them with zero code changes.
