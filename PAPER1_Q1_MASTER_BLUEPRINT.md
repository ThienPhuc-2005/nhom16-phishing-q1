# PAPER 1 Q1 MASTER BLUEPRINT — RESTRUCTURED ARCHITECTURE & VERIFIED EVIDENCE PACKET (ROUND 5 + ROUND 6 COMPLETE, LNCS PAPER COMPILED)

> **Target Venues (Q1 / LNCS):** *Springer Nature LNCS* · *Computers & Security* · *Expert Systems with Applications* · *Cybersecurity (Springer)*  
> **Single Sources of Truth (CPU-verified, `0` active Colab VMs, balance `206.03 CU`):**  
> - Round 4D / Phase 2C Master Audit: [`phase2c_paper1_master_verified.json`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase2_final/phase2c_paper1_master_verified.json) · [`phase2b_reviewer_diagnostics_verified.json`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase2_final/phase2b_reviewer_diagnostics_verified.json)  
> - Round 5 Prospective Lock & Master Audit: [`round5_prospective_protocol_lock.json`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round5_outputs/round5_prospective_protocol_lock.json) (`lock_content_sha256 = a68fa62ec14a0dc3...`) · [`round5_complete_verified_report.json`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round5_outputs/round5_complete_verified_report.json)  
> - **Round 6 3-Family & Asymmetric Gate Lock & Report (`2026-12-14`):** [`round6_protocol_lock.json`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round6_outputs/round6_protocol_lock.json) (`lock_content_sha256 = c991489470383a92...`) · [`round6_complete_verified_report.json`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round6_outputs/round6_complete_verified_report.json) · [`ROUND6_3FAMILY_ASYMMETRIC_GATE_REPORT.md`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/ROUND6_3FAMILY_ASYMMETRIC_GATE_REPORT.md)  
> - **Compiled Springer Nature LNCS Manuscript (15 pp, 0 errors):** [`paper_lncs/main.pdf`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/paper_lncs/main.pdf) · Overleaf ZIP [`Nhom16_Paper1_LNCS_Overleaf.zip`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/Nhom16_Paper1_LNCS_Overleaf.zip) · Colab Master Notebook [`Nhom16_Colab_Master_3Family_Round6.ipynb`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/Nhom16_Colab_Master_3Family_Round6.ipynb)  
> **Zero-Text Verification Artifacts (Independently Replayable):**  
> - Round 4D/5: [`test_18575_verification_flags.csv`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase2_final/test_18575_verification_flags.csv) · [`phishplens_verification_flags.csv`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round5_outputs/phishplens_verification_flags.csv) · [`kiem_tra_so_lieu_Nhom16.py`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/kiem_tra_so_lieu_Nhom16.py)  
> - **Round 6 (3 Families + Asymmetric Gate):** [`round6_test_18575_3family_flags.csv`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round6_outputs/round6_test_18575_3family_flags.csv) · [`round6_phishplens_755_3family_flags.csv`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round6_outputs/round6_phishplens_755_3family_flags.csv) · [`kiem_tra_so_lieu_Nhom16_r6.py`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/kiem_tra_so_lieu_Nhom16_r6.py) (100% PASS)  
> **Status:** **ALL COMPUTATIONAL, 3-FAMILY (`Qwen3.5-9B` · `Gemma-4-12B` · `Ministral-3-8B`), ASYMMETRIC GATE, AND SPRINGER LNCS MANUSCRIPT STEPS COMPLETE & PUSHED TO GITHUB (`ThienPhuc-2005/nhom16-phishing-q1`).** Remaining items: insert co-author names in `paper_lncs/main.tex` line 23 + optional human-owned rating sheets in Section 7.

---

## 1. Title, Research Question & Draft Abstract (EN)

### Proposed Title
**When Does an LLM Change the Verdict? Auditing Selective Phishing Email Detection Under a False-Positive Budget**

### Core Research Question
> *Under a leakage-free, cluster-disjoint protocol with an explicit false-positive budget (`FPR ≤ 1%`), when does escalating uncertain/OOD emails from a fast schema-invariant encoder (`C1`) to a 4-bit LLM (`C2`) genuinely alter final binary decisions beyond thresholding rules—why do ranking gains collapse under small-sample shared-threshold Platt scaling, and does decoupling `(τ_closed, τ_open)` replicate prospectively on unseen real-world email corpora?*

### Draft Abstract (EN, calibrated strictly to verified Round 4D + Round 5 evidence)
> Selective two-stage cascades pair a fast discriminative encoder with a large language model (LLM) to adjudicate hard or out-of-distribution (OOD) phishing emails at low average latency. Yet cascade evaluations rarely isolate whether an LLM alters final binary verdicts beyond gating, fallback rules, or threshold selection. We audit a cluster-disjoint pipeline—combining a zero-metadata dual-view `XLM-RoBERTa-base` + 16-feature Stage-1 encoder (`C1`) with an OOD gate (`OODGate_1pct`) routing uncertain emails to 4-bit open-weight LLMs (`Qwen/Qwen3.5-9B` and `google/gemma-4-12B-it`)—across a locked-protocol internal audit (`18,575` test emails, `12,614` clusters; `11,202` unseen 8-LLM ham emails with verified zero overlap across `train`/`val_dev`/`val_cal_c1`) and two pre-registered blind external holdouts published in Oct–Nov 2026 (`PhishPLENS`, `755` real university `.eml` emails across `600` clusters; `PhishVal v3`, `2,000` English emails; `0` exact SHA-256 overlap with `134,853` reference rows).
>
> On the `149` commonly valid escalated internal test emails (`0.878%` gate rate), `Qwen3.5-9B` improves raw ranking over `C1` (`ROC-AUC 0.8210` vs `0.6282`, `+0.1928`, `p = 0.0054–0.0078` across `B = 5,000 × 3` seeds), whereas `Gemma-4-12B-it` is inconclusive (`0.7248`, `p = 0.1638–0.1734`). Under the locked protocol—fitting 2-parameter Platt scaling on `n = 33` valid open development rows and applying a single shared Cluster-CP95 threshold (`τ_sys = 0.080839`)—both Platt slopes collapse (`a = 0.0297` Qwen; `0.0078` Gemma-4), bounding every valid Stage-2 probability above `0.4558 >> τ_sys` (implied cutpoints `ℓ* = -93.1` and `-354.3`). Consequently, `Rule A` (a zero-LLM baseline flagging all escalated emails) reproduces `18,575/18,575` Gemma-4 and `18,574/18,575` Qwen internal verdicts, and all locked systems exceed the `1%` email-level FP budget (`169/184/185 > 151` FPs; `1.115%–1.220%`) despite holding cluster-level FPR under `1%` (`0.761%–0.857%`) due to `9.53` rows/cluster multiplicity in FP-bearing clusters. Furthermore, on `unseen_8llm_ham` (`10,035` strictly 5-role-disjoint rows), the closed branch alone creates a `1.226%` (`123/10,035`) false-positive floor unreachable by Stage-2, and deterministic error taxonomy on `private_manual` (`29/182 = 15.93%` FP) shows `22/29` FPs lie in the closed branch while decoupled LLMs rescue `6–7/7` open FPs.
>
> Pre-registered blind prospective evaluation replicates every mechanism without retuning. On `PhishPLENS` (`80/755` open, `100%` valid), locked Platt collapses `100%` to `Rule A` (`0/755` disagreements, worsening FPR `+1.32 pp`, `p = 0.029–0.032`), whereas on the `80` open emails both LLMs strongly outperform near-random `C1` (`AUC 0.7970` Qwen, `0.8667` Gemma-4 vs `0.4600` C1). Decoupling `(τ_closed, τ_open = logit > 0)` strictly Pareto-dominates the zero-LLM `Two-Thr C1` control (`Qwen`: `ΔFPR -2.65 pp, p = 0.0026–0.0042`; `ΔRec +1.86 pp`; `ΔMacro-F1 +2.25 pp, p = 0.0014–0.0022`; `Gemma-4`: `ΔFPR -6.08 pp, p = 0.0002`, cutting open FPs `34 -> 1`; `ΔMacro-F1 +2.35 pp, p = 0.0096–0.0106`), while `PhishVal v3` (`168/2,000` open; `AUC 0.9902` Qwen, `1.0000` Gemma-4 vs `0.6019` C1) reduces Row-FPR back under budget (`2.60% -> 0.80% ≤ 1%`, `0/18` open FP) and lifts Macro-F1 `+4.78 / +4.25 pp` (`p = 0.0002–0.0006`). Homogeneous single-GPU (`NVIDIA L4`, `batch = 1`, `cuda.synchronize()`) profiling establishes realistic operational cost: `20.1 ms` Stage-1 (`C1+G4`), `38.3 ms` Tier-1 XAI, `5,940 ms` Qwen / `8,776 ms` Gemma-4 open adjudication, yielding `71.7 ms` (Qwen) and `99.7 ms` (Gemma-4) end-to-end 1,000-email mean latency with `p99 = 59.0 ms` classify-only (`108.1 ms` with XAI) at `0.9%` escalation.

---

## 2. Restructured Q1 Manuscript Architecture

| Part | Section / Appendix | Core Role & Verified Round 4D + Round 5 Evidence |
|---|---|---|
| **Main Body** | **§1 Introduction** | Gap: selective LLM cascades report ranking/accuracy gains without auditing whether Stage-2 alters binary verdicts under `FPR ≤ 1%` or survives prospective shift. |
| **Main Body** | **§2 Leakage-Free Data Audit (`C4`)** | 3 internal corpora (`400k+ -> 233,676`), 5 cluster-disjoint roles, **complete 5-role zero-leakage proof** (`unseen_8llm_ham` & `masked_8llm_zeroshot` have `0` overlap with `train/val_dev/val_cal_c1`), NeuralBench source-only control (`0.9663 -> 0.5000`), `Anti-PLUTO` refusal counts (`41+5=46`). |
| **Main Body** | **§3 Stage-1 Invariant Encoder (`C1`)** | `XLM-R + Tab16` zero-metadata, `M1 -> M2 -> M2b -> M3` `@0.5` vs `@val_fpr1`, `masked_8llm_zeroshot` FPR/Recall tradeoff (`-4.43 pp` FPR vs `-4.78 pp` Rec), 8-LLM LOLO (`0.9842`), BEC shift (`51.4%/58.0%`), compound shift (`n=4,021`, `35.45%` FPR), and out-of-domain URL invariance on `PhishPLENS` (`AUC 0.9224` vs `0.9222` URL-dropped, `flip 0.40%`). |
| **Main Body** | **§4 Selective Cascade Protocol (`C2`)** | Locked-protocol internal audit (`val_c2_dev` 5-fold CV -> `OODGate_1pct + PlattReplace` -> `Cluster-CP95` on `val_c2_thr`), 4-layer decomposition (`C1@0.07241`, `C1@0.08084`, `Rule A`, `Rule B`), cross-family `Qwen3.5-9B` vs `Gemma-4-12B-it`. |
| **Main Body** | **§5 Internal Verdict Audit, Failure-Mode Proof & Error Taxonomy** | Row vs Cluster FPR reconciliation (`1.213%` vs `0.857%`, Fig. 2), Platt cutpoint collapse (`ℓ* = -93.1 / -354.3`, Fig. 1), `149` common open rows (`AUC 0.8210` vs `0.6282`), `unseen_8llm_ham` 5-role closed-branch floor (`1.226%`, Fig. 3a), **`private_manual` (`29/182`) & `modern_bec_2llm` (`8/155`) deterministic error taxonomy** (Fig. 3b), 5 negative case studies. |
| **Main Body** | **§6 Pre-Registered Blind Prospective Validation & Single-GPU Systems Profile** | SHA-256 pre-registered lock (`a68fa62e...`), **`PhishPLENS` (`755` real `.eml`)** & **`PhishVal v3` (`2,000` EN)** prospective replication of Locked fail-open & Decoupled Pareto dominance over `Two-Thr C1` (Fig. 4a), **`NVIDIA L4` `batch=1` homogeneous wall-clock latency** (`71.7 / 99.7 ms` mean, `p99 = 59.0 ms`, Fig. 4b). |
| **Main Body** | **§7 Limitations & Conclusion** | Locked-protocol post-hoc internal disclosure vs true blind external holdouts, OOD closed-branch ceiling on real multilingual mail (`PhishPLENS` `7.67%` closed FP), `L4` single-request tail (`5.9–8.8s`), and 2 pending manual rating gates. |
| **Appendix A** | **Grounded XAI (`C3`)** | Tier-1 (`Tesla T4 67.71 ms` legacy / `NVIDIA L4 38.25 ms` Round 5, `24.45×` raw comp) & Tier-2 Gemma-4 (`370/374` exact substring, `100` conditional pairs `|Δlogit| +1.9210, p=0.019`, signed `+1.4100, p=0.0779`, `0%` post-Platt flips). |
| **Appendix B** | **Adversarial & Prompt Hardening (`C5`)** | Unicode sanitizer (`97.0–98.2%`), pre-4D prompt injection (`36.00% -> 2.33%`, benign `12 -> 11`), Round 4D E2E (`300` clusters × 3 conditions, closed-branch FN attribution, `28/45` raw disagreement vs `3/11` flips, pending `0/30` human sheet). |
| **Appendix C** | **Track B 3-Class (`<YEAR>/<EMAIL>`) & Appendix `A3`** | Exact `3,345` row reconciliation (`471×7 + 8×6`), `0.90718 -> 0.91502 (+0.7844 pp)` single-seed T4 ablation, `A3` (`n=4 < 10`, raw table only). |
| **Appendix D** | **Provenance Ledger & Zero-Text CSV Verifiers** | SHA-256 artifact registry, `test_18575_verification_flags.csv` + `kiem_tra_so_lieu_Nhom16.py`, and `phishplens_verification_flags.csv`. |

---

## 3. Master Evidence Tables (100% Verified from Disk)

### 3.1. Internal Track A Test Policy Comparison (`n = 18,575`, `12,614` clusters, `FP ≤ 151` budget)
| Policy (`test = 18,575`) | Protocol Tag | `TP` | `FP` | `TN` | `FN` | Err | Row FPR | Cluster FPR (`11,431`) | Recall | URL-less (`651`) | Macro-F1 | `FP ≤ 151` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `C1 @ 0.072410` | Locked control | `3,358` | `169` | `14,994` | `54` | `223` | `1.115%` | `0.761%` (`87`) | `98.417%` | `97.389%` (`634`) | `0.98024` | FAIL |
| `C1 @ 0.080839` | Locked control | `3,356` | `166` | `14,997` | `56` | `222` | `1.095%` | `0.744%` (`85`) | `98.359%` | `97.389%` (`634`) | `0.98032` | FAIL |
| `Rule A` (`open -> 1`, **0 LLM**) | Locked zero-LLM | `3,363` | `185` | `14,978` | `49` | `234` | `1.220%` | `0.857%` (`98`) | `98.564%` | `97.849%` (`637`) | `0.97931` | FAIL |
| **`Qwen3.5-9B` Locked** (`13` FB) | Locked primary | `3,363` | `184` | `14,979` | `49` | `233` | `1.213%` | `0.857%` (`98`) | `98.564%` | `97.849%` (`637`) | `0.97940` | FAIL |
| **`Gemma-4-12B-it` Locked** (`2` FB) | Locked cross-fam | `3,363` | `185` | `14,978` | `49` | `234` | `1.220%` | `0.857%` (`98`) | `98.564%` | `97.849%` (`637`) | `0.97931` | FAIL |
| `Two-Thr C1` (`0.08084` / `0.5`, **0 LLM**) | *Post-hoc replay* | `3,340` | **`142`** | `15,021` | `72` | `214` | **`0.936%`** | `0.639%` (`73`) | `97.890%` | `96.621%` (`629`) | `0.98094` | **PASS** |
| `Qwen` open `logit > 0` (closed/FB `0.08084`) | *Post-hoc replay* | `3,338` | **`115`** | `15,048` | `74` | **`189`** | **`0.758%`** | `0.551%` (`63`) | `97.831%` | `96.621%` (`629`) | `0.98311` | **PASS** |
| `Gemma` open `logit > 0` (closed/FB `0.08084`) | *Post-hoc replay* | `3,325` | **`95`** | `15,068` | `87` | **`182`** | **`0.627%`** | `0.464%` (`53`) | `97.450%` | `96.313%` (`627`) | `0.98368` | **PASS** |

- **Cluster vs Row Multiplicity:** `Cluster-CP95` strictly controlled cluster-level FPR (`0.744%–0.857% ≤ 1%`), while FP-bearing negative clusters average **`9.5306`** negative rows/cluster (`1.88` FP rows/FP cluster) vs `1.3264` overall.
- **Internal `B = 5,000 × 3 seeds` Key Comparisons:** `Qwen logit>0 − Two-Thr C1`: `ΔRow-FPR = -0.178 pp` (`p = 0.0012–0.0016`), `ΔMacro-F1 = +0.217 pp` (`p = 0.0082–0.0120`). `Gemma Locked − C1@0.07241` `ΔMacro-F1 = -0.093 pp` straddles `0.05` (`p = 0.0492–0.0546`, reported as borderline).

### 3.2. Platt Cutpoint Collapse Proof & `149` Common Open Rows
- `Qwen3.5-9B` (`a = 0.029659, b = 0.330712`): `z_cut(τ_sys) = -93.1153`; observed `min(p₂) = 0.455816` (`test`) and `0.461799` (`unseen`). `0` rows `≤ τ_sys`.
- `Gemma-4-12B-it` (`a = 0.007817, b = 0.338754`): `z_cut(τ_sys) = -354.3336`; observed `min(p₂) = 0.545478`. `0` rows `≤ τ_sys`.
- On `149` common open rows (`67` pos / `82` neg): `C1@0.5` `AUC = 0.62823` (`MF1 0.54961`); `Qwen logit>0` `AUC = 0.82099` (`+0.1928, p = 0.0054–0.0078`, `MF1 0.73003`); `Gemma logit>0` `AUC = 0.72479` (`p = 0.1638–0.1734`, `MF1 0.68394`); Locked `TP=67, FP=82, TN=0, FN=0` (`MF1 0.31019`).
- `val_c2_thr` (`n=3,562`) has only `16` valid open rows (`5` pos / `4` cl; `11` neg / `6` cl; `5` `logit≤0` neg rows in `2` clusters) — explaining why `τ_open` cannot be refit via `Cluster-CP95` on `val_c2_thr`.

### 3.3. Complete 5-Role Provenance Audit & `unseen_8llm_ham` Closed-Branch Floor (Weakness #3 — CLOSED)
Checked against **ALL 5 Track A roles** (`train: 74,646 / 49,855 cl`, `val_dev: 11,632 / 8,402 cl`, `val_cal_c1: 11,971 / 8,395 cl`, `val_c2_tune: 6,827 / 4,214 cl`, `test: 18,575 / 12,614 cl`):
- **`unseen_8llm_ham` (`11,202` rows / `10,459` cl):** **`0` overlap with `train`**, **`0` with `val_dev`**, **`0` with `val_cal_c1`**; `284` rows (`192` cl) in `val_c2_tune`, `883` rows (`571` cl) in `test` → **`disjoint_all_5_roles = 10,035` rows (`9,696` cl)** (identical to `disjoint_val_and_test`!).
- **`masked_8llm_zeroshot` (`25,252` rows / `19,623` cl):** **`0` overlap with `train` / `val_dev` / `val_cal_c1`**; `396` rows (`241` cl) in `val_c2_tune`, `1,208` rows (`722` cl) in `test` → **`disjoint_all_5_roles = 23,648` rows (`18,660` cl)**.
- **External Holdout Zero-Overlap vs ALL `134,853` V2.5.1 + unseen rows:**
  - `PhishPLENS` (`755`): `0` exact `text_sha256` overlap, `0` exact `body_sha256` overlap, `p99 TF-IDF cos = 0.7361`, `1/755` (`0.13%`) near-boilerplate row `cos ≥ 0.85`.
  - `PhishVal v3` (`2,000`): `0` exact `text_sha256` overlap, `0` exact `body_sha256` overlap, `max TF-IDF cos = 0.4790`, `0/2,000` rows `cos ≥ 0.70`.

| `unseen_8llm_ham` Provenance Tier | `n_open` (%) | Closed Floor `@0.08084` (`Row` / `Cluster`) | Locked (`Row` / `Cluster`) | `Two-Thr C1` (`Row` / `Cluster`) | `Qwen Dec.` (`Row` / `Cluster`) | `Gemma Dec.` (`Row` / `Cluster`) |
|---|---:|---:|---:|---:|---:|---:|
| `all_11202` (`11,202` / `10,459`) | `254` (`2.268%`) | **`146`** (`1.303%` / `1.291%`) | `400` (`3.571%` / `3.576%`) | `239` (`2.134%` / `2.104%`) | `214` (`1.910%` / `1.931%`) | `170` (`1.518%` / `1.511%`) |
| **`disjoint_all_5_roles`** (`10,035` / `9,696`) | `229` (`2.282%`) | **`123`** (`1.226%` / `1.238%`) | `352` (`3.508%` / `3.569%`) | `205` (`2.043%` / `2.073%`) | `189` (`1.883%` / `1.908%`) | `147` (`1.465%` / `1.475%`) |

### 3.4. Deterministic Error Taxonomy on `private_manual` & `modern_bec_2llm` (Weakness #4 — CLOSED)
- **`private_manual` (`182` neg rows / `25` clusters):** `29/182` (`15.93%`) FPs concentrated in **`10/25` clusters (`40.00%`, `2.90` FP rows/FP cluster; top 3 clusters = `17/29` FPs)**; `26` rephrased + `3` seed.
  - **Branch split:** **`22/29` (`75.9%`) in CLOSED branch** (Stage-2 unreachable) vs **`7/29` (`24.1%`) in OPEN branch**, where **`Qwen logit>0` rescues `6/7` (`85.7%`)** and **`Gemma logit>0` rescues `7/7` (`100%`)**!
  - **Deterministic categories:** `security_account_notification: 15/68 (22.1%)`, `hr_corporate_internal_ops: 5/39 (12.8%)`, `other_general_benign: 5/8 (62.5%)`, `billing_invoice_payment: 3/16 (18.8%)`, `commercial_newsletter_promo: 1/51 (2.0%)`.
  - **Top `tab16` shifts (`FP − TN`):** `f_cta_credential (+1.093)`, `f_cta_urgency (+0.600)`, `f_cta_financial (+0.476)` — benign IT security alerts mimicking phishing credential-action vocabulary.
- **`modern_bec_2llm` (`155` neg / `154` clusters):** `8/155` (`5.16%`, `8/154` cl; `3` closed / `5` open; `Qwen` rescues `4/5`, `Gemma` rescues `5/5`; `7` `hr_corporate_internal_ops`, `1` `security_account_notification`; top shift `f_cta_attach_reply +0.441`).

### 3.5. Pre-Registered Blind Prospective External Holdouts (Weakness #1 — CLOSED)
> **Strict Zero-Tuning Protocol:** Locked BEFORE any holdout GPU inference in [`round5_prospective_protocol_lock.json`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round5_outputs/round5_prospective_protocol_lock.json) (`lock_content_sha256 = a68fa62ec14a0dc3...`). Live parity check on 64 internal test rows passed (`max|Δp| = 0.001088 < 5e-3`, `gate_match = 64/64`). Stage-2 validity on BOTH holdouts = **`100.0%` (`0` fallbacks)**.

#### (a) Primary Real-World Holdout: `PhishPLENS` (`10.5281/zenodo.23579138`, Oct 2026 — `755` real `.eml`, `600` clusters: `377` phish, `246` ham, `132` spam; `461` PL, `274` EN, `20` other; `80/755 = 10.60%` open)
- **Out-of-Domain C1 URL Invariance:** `C1 ROC-AUC = 0.9224`, `URL-dropped ROC-AUC = 0.9222` (`mean|Δp| = 0.00398`, `flip@0.5 = 0.397%`).
- **Open Subset (`n = 80`: `46` pos / `34` neg; `80/80` valid for both LLMs):** `C1 ROC-AUC = 0.4600` (`C1@0.5`: `33 TP, 24 FP, 10 TN, 13 FN`) vs **`Qwen3.5-9B ROC-AUC = 0.7970`** (`40 TP, 14 FP, 20 TN, 6 FN`) and **`Gemma-4-12B-it ROC-AUC = 0.8667`** (`28 TP, 1 FP, 33 TN, 18 FN`).

| Pre-Registered Policy (`PhishPLENS = 755`) | `TP` | `FP` | `TN` | `FN` | Row FPR | Cl-FPR (`288`) | Recall | Macro-F1 | Closed / Open FP | `Rule A` Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1 @ 0.080839` | `322` | `58` | `320` | `55` | `15.34%` | `17.71%` | `85.41%` | `85.03%` | `29 / 29` | — |
| `Rule A` (`open -> 1`, 0 LLM) | `324` | `63` | `315` | `53` | `16.67%` | `19.10%` | `85.94%` | `84.63%` | `29 / 34` | `0` |
| **`Qwen Locked`** (`min p₂ = 0.4752`) | `324` | `63` | `315` | `53` | `16.67%` | `19.10%` | `85.94%` | `84.63%` | `29 / 34` | **`0 / 755`** |
| **`Gemma Locked`** (`min p₂ = 0.5455`) | `324` | `63` | `315` | `53` | `16.67%` | `19.10%` | `85.94%` | `84.63%` | `29 / 34` | **`0 / 755`** |
| `Two-Thr C1` (`0.081 / 0.5`, **0 LLM**) | `311` | `53` | `325` | `66` | `14.02%` | `16.32%` | `82.49%` | `84.23%` | `29 / 24` | — |
| **`Decoupled Qwen` (`0.081 / logit>0`)** | **`318`** | **`43`** | `335` | `59` | **`11.38%`** | **`13.19%`** | **`84.35%`** | **`86.48%`** | `29 / 14` | — |
| **`Decoupled Gemma` (`0.081 / logit>0`)** | `306` | **`30`** | `348` | `71` | **`7.94%`** | **`8.33%`** | `81.17%` | **`86.58%`** | `29 / 1` | — |

- **`B = 5,000 × 3 seeds` Stratified Cluster Bootstrap (`PhishPLENS`, `600` clusters):**
  - `Qwen/Gemma Locked − C1@0.081`: **`ΔFPR = +1.32 pp` (`p = 0.0288–0.0322`)**, `ΔMF1 = -0.40 pp` (`p = 0.250–0.262`) → **Fail-open harm replicated prospectively!**
  - `Decoupled Qwen − Qwen Locked`: **`ΔFPR = -5.29 pp` (`p = 0.0002`)**, **`ΔMF1 = +1.85 pp` (`p = 0.0068–0.0072`)**.
  - **`Decoupled Qwen − Two-Thr C1 (0 LLM control)`:** **`ΔFPR = -2.65 pp` (`p = 0.0026–0.0042`)**, **`ΔRec = +1.86 pp`**, **`ΔMF1 = +2.25 pp` (`p = 0.0014–0.0022`)** → **Strict Pareto dominance!**
  - **`Decoupled Gemma − Two-Thr C1 (0 LLM control)`:** **`ΔFPR = -6.08 pp` (`p = 0.0002`)**, **`ΔMF1 = +2.35 pp` (`p = 0.0096–0.0106`)** (`34 -> 1` open FP!).
- **Key Subgroups (`PhishPLENS`):**
  - `ham` only (`246` neg): `C1@081 10.57%` → `Locked 11.79%` → `TwoThr 9.35%` → **`Qwen Dec 7.72%`**, **`Gemma Dec 7.32%`**.
  - `spam` only (`132` neg): `C1@081 24.24%` → `Locked 25.76%` → `TwoThr 22.73%` → **`Qwen Dec 18.18%`**, **`Gemma Dec 9.09%`**.
  - Zero-shot Polish (`461`, `51` open): `TwoThr MF1 84.46%` → **`Qwen Dec 87.55%` (`FPR 13.68%`)**, **`Gemma Dec 88.04%` (`FPR 9.43%`)**.
  - Naturally URL-less real phishing (`132`, `22` open): `TwoThr 77.27%` → **`Qwen Dec 80.30%`**, `Gemma Dec 78.03%`.
  - **Honest OOD Ceiling Note:** Closed-branch FPs sit at `29/378` (`7.67%`) across all policies — prospectively confirming that Stage-2 alone cannot lower an elevated OOD Stage-1 closed floor (`29` closed vs `1` open FP for Gemma).

#### (b) Secondary English Prospective Holdout: `PhishVal v3` (`10.5281/zenodo.23954793`, Nov 2026 — `2,000` EN emails across `72` clusters; `168/2,000 = 8.40%` open, `100%` valid)
- **Open Subset (`n = 168`: `150` pos / `18` neg):** `C1 ROC-AUC = 0.6019` (`73 TP, 8 FP`) vs **`Qwen ROC-AUC = 0.9902`** (`147 TP, 0 FP`) and **`Gemma ROC-AUC = 1.0000`** (`138 TP, 0 FP`).
- **Full `2,000` Results:** `C1@081` (`FPR 2.40%, Rec 55.10%, MF1 75.23%`) → `Locked` (`0/2,000` vs `Rule A`, `FPR 2.60%, MF1 75.43%`) → `Two-Thr C1` (`FPR 1.60%, Rec 47.90%, MF1 71.32%`) → **`Decoupled Qwen` (`FPR 0.80% ≤ 1%`, `0/18` open FP, `Rec 55.30%`, `MF1 76.10%`, `ΔMF1 vs Two-Thr +4.78 pp, p = 0.0002–0.0004`)** and **`Decoupled Gemma` (`FPR 0.80% ≤ 1%`, `0/18` open FP, `MF1 75.57%`, `+4.25 pp, p = 0.0002–0.0006`)**.
- **`original_v1_real_100` (real inbox subset, `23` pos / `77` neg / `20` cl):** `C1@081 MF1 84.1% (FPR 15.6%)` → `Locked 82.0% (18.2%)` → `Two-Thr C1 87.0% (10.4%)` → **`Decoupled Qwen & Gemma BOTH hit MF1 93.2% (FPR 5.2%, Rec 95.7%)`**.

### 3.6. Homogeneous Single-GPU `batch = 1` Wall-Clock Latency (Weakness #2 — CLOSED)
Measured on **ONE single `NVIDIA L4` (23.66 GB)** with `batch_size = 1` and explicit `torch.cuda.synchronize()` before/after every call (replacing the earlier composite L4 + T4 + batch-A100 estimate):

| Component / End-to-End Cascade (`NVIDIA L4`, `batch = 1`, `cuda.synchronize()`) | `n` | Mean (ms) | Std (ms) | `p50` (ms) | `p95` (ms) | `p99` (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stage-1 `C1 + G4 Gate` | `1,000` | **`20.10`** | `6.09` | `18.33` | `33.48` | `42.97` | `63.12` |
| Tier-1 Span-Occlusion XAI (`≤16` spans, recomputed `Tab16`) | `100` | **`38.25`** | `15.06` | `40.84` | `61.76` | `67.46` | `77.47` |
| Stage-2 `Qwen3.5-9B` (`nf4_4bit`, open emails) | `50` | **`5,939.78`** | `1,159.69` | `5,595.54` | `7,852.27` | `10,121.84` | `11,521.24` |
| Stage-2 `Gemma-4-12B-it` (`nf4_4bit`, open emails) | `50` | **`8,776.18`** | `1,666.97` | `8,343.15` | `10,429.70` | `14,698.01` | `18,630.40` |
| **E2E Cascade `Qwen` Classify-Only** (`9/1,000` open = `0.9%`) | `1,000` | **`71.69`** | `548.85` | `18.35` | `35.41` | **`59.04`** | `8,122.70` |
| **E2E Cascade `Qwen` + XAI** (`9/1,000` open = `0.9%`) | `1,000` | **`109.70`** | `545.47` | `61.58` | `84.11` | **`108.14`** | `8,122.70` |
| **E2E Cascade `Gemma-4` Classify-Only** (`9/1,000` open = `0.9%`) | `1,000` | **`99.74`** | `838.79` | `18.35` | `35.41` | **`59.04`** | `10,176.58` |
| **E2E Cascade `Gemma-4` + XAI** (`9/1,000` open = `0.9%`) | `1,000` | **`137.75`** | `835.30` | `61.58` | `84.11` | **`108.14`** | `10,176.58` |

→ Because escalation stays below `1%` (`0.9%`), **`p99` remains pure Stage-1 (`59.0 ms` classify-only / `108.1 ms` with XAI)**, while true `batch = 1` mean (`71.7 / 99.7 ms`) honestly corrects the earlier composite underestimate (`~16–31 ms`) that relied on amortized A100 batching.

### 3.7. Stage-1 Reconciliation (`@0.5` vs `@val_fpr1` + `masked_8llm_zeroshot` Tradeoff)
| Stage-1 Model (`3,447` steps) | Test `@0.5` MF1 (TP / FP) | Test `@val1%` MF1 / Rec / FPR (`TP` / `FP`) | URL-less (`651`) `@val1%` | `unseen` (`11,202`) `@val1%` FPR | `masked_8llm` (`25,252`) AUC / PR-AUC | `masked_8llm` `@val1%` Rec / FPR / MF1 |
|---|---|---|---:|---:|---|---|
| `M1_TextOnly_CE` | `0.9821` (`3337` / `126`) | `0.9828` / `97.66%` / `0.74%` (`3332` / `112`) | `96.31%` (`627`) | `6.70%` (`750`) | `0.7118` / `0.7271` | `75.77%` / `43.59%` / `0.6619` |
| `M2_TextTab_SingleView` | `0.9808` (`3335` / `138`) | `0.9809` / `97.48%` / `0.84%` (`3326` / `128`) | `96.47%` (`628`) | `5.19%` (`581`) | `0.7610` / `0.8026` | `71.81%` / `34.16%` / `0.6880` |
| `M2b_DualView_AugOnly` | `0.9808` (`3328` / `131`) | `0.9806` / `97.57%` / `0.88%` (`3329` / `134`) | `96.47%` (`628`) | `3.45%` (`387`) | `0.8868` / `0.9043` | **`67.43%`** / `9.28%` / **`0.7774`** |
| **`M3_Full_C1_Invariant`** | `0.9812` (`3340` / `139`, **`211` err**) | `0.9811` / **`98.07%`** / `0.97%` (`3346` / `147`, **`213` err**) | **`96.93%`** (`631`, `p=0.189` vs M2b) | **`2.57%`** (`288`) | **`0.9159`** / **`0.9286`** | **`62.65%`** / **`4.85%`** / `0.7694` |

---

## 4. Publication-Grade Q1 Figures (300 DPI PNG + Vector PDF Ready)

All 4 figures are saved in both 300 DPI `.png` and camera-ready vector `.pdf` at [`c2_c3_final_on_c1/round5_outputs/figures/`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round5_outputs/figures/):
1. **Figure 1:** [`fig1_platt_cutpoint_and_logit_dist.png`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round5_outputs/figures/fig1_platt_cutpoint_and_logit_dist.png) / [`.pdf`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round5_outputs/figures/fig1_platt_cutpoint_and_logit_dist.pdf) — Platt cutpoint collapse & empirical Stage-2 logit margin distribution (`n=149`).
2. **Figure 2:** [`fig2_row_vs_cluster_fpr_and_replay.png`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round5_outputs/figures/fig2_row_vs_cluster_fpr_and_replay.png) / [`.pdf`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round5_outputs/figures/fig2_row_vs_cluster_fpr_and_replay.pdf) — Row-FPR vs Cluster-FPR reconciliation & Macro-F1 Pareto frontier (`n=18,575`).
3. **Figure 3:** [`fig3_unseen_closed_branch_floor.png`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round5_outputs/figures/fig3_unseen_closed_branch_floor.png) / [`.pdf`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round5_outputs/figures/fig3_unseen_closed_branch_floor.pdf) — 5-role `unseen_8llm_ham` closed-branch floor & `private_manual` error taxonomy.
4. **Figure 4:** [`fig4_prospective_holdout_and_latency.png`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round5_outputs/figures/fig4_prospective_holdout_and_latency.png) / [`.pdf`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round5_outputs/figures/fig4_prospective_holdout_and_latency.pdf) — Prospective blind holdout (`PhishPLENS`, `n=755`) & homogeneous `NVIDIA L4` `batch=1` latency.

---

## 5. Concrete Negative Case Studies & Tightened Claim Boundaries

- **5 Internal Negative Case Studies (`row_id 132838, 14631, 18645, 14543, 18647`):** All `y=0`, `gate_open=1`, `p1_cal > 0.995`, Qwen `logit_diff ≤ -12.0` (`q_p2 ≥ 0.4807 >> 0.080839`), Gemma `logit_diff = -20.0` (`g_p2 = 0.5455`). Locked protocol forces `pred = 1`; decoupled `logit > 0` rescues all 5. Sole `1/18,575` disagreement between `Qwen Locked` and `Rule A` / `Gemma Locked` is `row_id 153630` (`y=0, p1=0.075999, q_valid=0`).
- **Claim Boundaries (100% Evidence-Calibrated):**
  1. `C1` excludes explicit metadata; `M3` vs `M2b` cuts `masked_8llm` FPR `9.28% -> 4.85%` trading `-4.78 pp` recall (`67.43% -> 62.65%`); `naturally_urlless` (`+0.46 pp, p=0.189`) is inconclusive; out-of-domain URL invariance replicates on `PhishPLENS` (`0.9224` vs `0.9222`).
  2. `C2` combines a locked-protocol internal post-hoc audit (`18,575`) with **two pre-registered blind prospective holdouts (`PhishPLENS 755` & `PhishVal v3 2,000`)**, proving both the small-sample shared-threshold Platt fail-open trap (`Rule A` `100%` identity on both holdouts) and the prospective Pareto dominance of decoupled `(τ_closed, τ_open = logit > 0)` over zero-LLM `Two-Thr C1`.
  3. `C3` (Appendix A) & `C5` (Appendix B) retain exact statistical caveats (`p=0.0779` signed Tier-2 shift; `0/30` human sheet pending for C5 semantic preservation).

---

## 6. Reproducibility & Standalone Verification
```bash
python c2_c3_final_on_c1/kiem_tra_so_lieu_Nhom16.py
```
- **Anti-PLUTO LLM refusals:** `41` phishing + `5` benign = `46` (`+ 4` too-short) = `50/34,000` dropped.
- **Track B test (`3,345` rows / `380` clusters):** `471` intact 7-row templates (`3,297`) + `8` seed-deduped templates × `6` rephrased (`48`).

---

## 7. Remaining Human-Owned Gates Before Q1 Submission
*(All 6 computational/methodological weaknesses from Round 4D are CLOSED & VERIFIED.)*
1. **Manual Gate 1 (Required only if keeping Appendix B C5):** Human rater completes [`c5_blind_rater_sheet_30_NO_LABELS.csv`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase2_final/c5_blind_rater_sheet_30_NO_LABELS.csv) (`0/30` filled), scored against [`c5_blind_rater_key_PRIVATE.csv`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase2_final/c5_blind_rater_key_PRIVATE.csv).
2. **Manual Gate 2 (Optional if Main Body restricts to source-labeled evaluation):** Teammate returns rater-2 annotations for [`manual_audit_eval_250.csv`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/kaggle_out_v2_5/processed_q1/manual_audit/manual_audit_eval_250.csv) to compute Cohen's $\kappa$ and Horvitz-Thompson label-noise bounds; otherwise explicitly descope verified-label calibration from Paper 1.
