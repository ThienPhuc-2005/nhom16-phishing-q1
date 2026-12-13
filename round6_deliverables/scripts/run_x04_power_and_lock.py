"""
Round 6 P2 Task X04 — Step 1 (STRICTLY BEFORE DOWNLOADING EXTERNAL DATASET):
  1. Cluster-aware sample-size & 95% one-sided upper-bound coverage simulation
     (explicitly testing rare-event FP concentration & 0-FP bootstrap coverage failure).
  2. Full confirmatory protocol lock JSON (hashing model checkpoints, gate, sanitizer,
     FULL prompt = system + few-shot + user wrapper, dataset URL, preprocessing,
     clustering, deterministic hash-ordered N_target=2,000 whole-cluster selection,
     and single confirmatory hypothesis Qwen_Decoupled vs TwoThr_C1).
  3. Independent third-party RFC 3161 TSA cryptographic timestamp (.tsr + .tsq + verification).
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
ART = BASE / "round6_deliverables" / "artifacts"
X04_DIR = BASE / "round6_deliverables" / "x04_confirmatory"
X04_DIR.mkdir(parents=True, exist_ok=True)
ART.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def clopper_pearson_upper_95(k: int, n: int) -> float:
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(0.95, k + 1, n - k))


def run_cluster_power_and_coverage_simulation() -> dict:
    """
    Simulates cluster-dependent binary FP outcomes across M negative clusters:
      - Cluster sizes drawn from realistic mixture (75% size 1, 20% size 2-5, 5% size 6-15 -> mean ~1.8)
      - Cluster-level FP indicator Z_c ~ Bernoulli(p_cluster)
      - Given Z_c = 1, FP rows inside cluster = 1 + Binomial(size_c - 1, conc) (models FP multiplicity!)
    Checks:
      (a) Exact Clopper-Pearson 95% one-sided UB on pure-negative cluster FPR -> actual coverage >= 95% even at 0 FP!
      (b) Pure cluster bootstrap 95% one-sided UB on email FPR -> fails catastrophically when observed FP == 0 (UB = 0)!
      (c) Power to certify cluster-FPR <= 1.0% (CP95 UB <= 0.01) as a function of M_neg_clusters and true p_cluster.
    """
    rng = np.random.default_rng(20261213)
    n_mc = 1500
    n_boot = 400

    # 1. Exact analytical Clopper-Pearson 95% UB table at alpha=0.05 (one-sided)
    cp_table = []
    for M in [36, 100, 300, 600, 1000, 1500, 2000]:
        row = {"M_neg_clusters": M, "ub_at_0_fp": clopper_pearson_upper_95(0, M)}
        # Max k such that CP95 UB <= 0.01
        max_k = -1
        for k in range(M + 1):
            if clopper_pearson_upper_95(k, M) <= 0.01:
                max_k = k
            else:
                break
        row["max_fp_clusters_certifying_1pct"] = max_k
        row["power_if_true_cl_fpr_0.003"] = float(sum(
            math.comb(M, k) * (0.003 ** k) * ((1 - 0.003) ** (M - k))
            for k in range(max_k + 1)
        )) if max_k >= 0 else 0.0
        row["power_if_true_cl_fpr_0.005"] = float(sum(
            math.comb(M, k) * (0.005 ** k) * ((1 - 0.005) ** (M - k))
            for k in range(max_k + 1)
        )) if max_k >= 0 else 0.0
        cp_table.append(row)

    # 2. Monte Carlo coverage check under cluster heterogeneity & rare events (including 0-FP failure!)
    mc_scenarios = []
    for M, p_cl, conc in [
        (36, 0.008, 0.5),     # PhishVal-like small M
        (300, 0.005, 0.5),    # Medium M, rare FP (frequent 0-FP!)
        (1000, 0.005, 0.5),   # Target X04 M ~ 1,000 neg clusters
        (1000, 0.010, 0.7),   # Boundary true FPR = 1%, high concentration
        (1000, 0.002, 0.5),   # Very rare FP (testing 0-FP bootstrap trap!)
    ]:
        # True email-level FPR for this DGP
        # E[size] = 0.75*1 + 0.20*3.5 + 0.05*10.5 = 1.975
        # E[FP_c | Z_c=1] = 1 + conc*(E[size]-1)
        e_size = 0.75 * 1.0 + 0.20 * 3.5 + 0.05 * 10.5
        true_row_fpr = p_cl * (1.0 + conc * (e_size - 1.0)) / e_size

        cp_cl_covers = 0
        boot_row_covers = 0
        zero_fp_trials = 0
        zero_fp_boot_fail = 0
        cert_pass_cp = 0

        for _ in range(n_mc):
            u = rng.random(M)
            sizes = np.where(u < 0.75, 1, np.where(u < 0.95, rng.integers(2, 6, size=M), rng.integers(6, 16, size=M)))
            z_cl = (rng.random(M) < p_cl).astype(int)
            fp_in_cl = np.where(z_cl == 1, 1 + rng.binomial(sizes - 1, conc), 0)

            k_cl = int(z_cl.sum())
            ub_cp = clopper_pearson_upper_95(k_cl, M)
            if ub_cp >= p_cl:
                cp_cl_covers += 1
            if ub_cp <= 0.01:
                cert_pass_cp += 1

            # Cluster bootstrap 95% one-sided UB for email FPR
            tot_fp = int(fp_in_cl.sum())
            if tot_fp == 0:
                zero_fp_trials += 1
                ub_boot = 0.0
                if true_row_fpr > 0.0:
                    zero_fp_boot_fail += 1
            else:
                idx = rng.integers(0, M, size=(n_boot, M))
                b_fp = fp_in_cl[idx].sum(axis=1)
                b_sz = sizes[idx].sum(axis=1)
                ub_boot = float(np.percentile(b_fp / b_sz, 95))
            if ub_boot >= true_row_fpr:
                boot_row_covers += 1

        mc_scenarios.append({
            "M_neg_clusters": M,
            "true_cluster_fpr": p_cl,
            "fp_within_cluster_conc": conc,
            "true_row_fpr": round(true_row_fpr, 5),
            "n_mc_trials": n_mc,
            "cp95_cluster_coverage": round(cp_cl_covers / n_mc, 4),
            "boot95_row_coverage": round(boot_row_covers / n_mc, 4),
            "zero_fp_trial_fraction": round(zero_fp_trials / n_mc, 4),
            "zero_fp_bootstrap_miscoverage_count": zero_fp_boot_fail,
            "cp95_certifies_le_1pct_rate": round(cert_pass_cp / n_mc, 4),
        })

    return {
        "analytical_clopper_pearson_95_table": cp_table,
        "monte_carlo_coverage_scenarios": mc_scenarios,
        "methodological_rule_derived": (
            "Không bao giờ dùng riêng bootstrap 95% khi số FP = 0 vì cận trên bootstrap suy biến về 0% (độ phủ 0%). "
            "Cần ít nhất M >= 300 cụm thuần âm để ngay cả 0 FP mới đạt CP95 UB <= 1% (0,994%), và M ~ 1.000 cụm thuần âm "
            "để đạt công suất ~81,6% chứng nhận trần 1% khi FPR cụm thực = 0,3% (tối đa 4 cụm FP trên 1.000 cụm -> UB = 0,913%)."
        ),
    }


def extract_full_prompt_hash() -> dict:
    p1_path = BASE / "c2_c3_final_on_c1" / "run_phase1_colab_a100.py"
    src = p1_path.read_text(encoding="utf-8")
    # Extract SYSTEM_PROMPT_BASELINE, FEW_SHOT_MESSAGES, and build_prompt source slice
    import ast
    tree = ast.parse(src)
    sys_val = None
    fs_val = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "SYSTEM_PROMPT_BASELINE":
                    sys_val = ast.literal_eval(node.value)
                elif isinstance(t, ast.Name) and t.id == "FEW_SHOT_MESSAGES":
                    fs_val = ast.literal_eval(node.value)
    assert sys_val is not None and fs_val is not None, "Could not extract full prompt from run_phase1_colab_a100.py"
    user_wrapper = "<email_content>\n{body}\n</email_content>"
    full_prompt_bundle = json.dumps(
        {"system": sys_val, "few_shot": fs_val, "user_wrapper": user_wrapper},
        ensure_ascii=False,
        sort_keys=True,
    )
    return {
        "system_prompt_sha256": sha256_str(sys_val),
        "few_shot_messages_count": len(fs_val),
        "few_shot_sha256": sha256_str(json.dumps(fs_val, ensure_ascii=False, sort_keys=True)),
        "user_wrapper": user_wrapper,
        "full_prompt_complete_sha256": sha256_str(full_prompt_bundle),
        "phase1_runner_py_sha256": sha256_file(p1_path),
    }


def obtain_rfc3161_timestamp(lock_file: Path) -> dict:
    """
    Requests an independent third-party RFC 3161 cryptographic timestamp token (.tsr)
    for lock_file BEFORE any X04 dataset download occurs.
    """
    tsq = lock_file.with_suffix(".tsq")
    tsr = lock_file.with_suffix(".tsr")
    ca_crt = X04_DIR / "freetsa_cacert.pem"
    tsa_crt = X04_DIR / "freetsa_tsa.crt"

    def to_wsl(p: Path) -> str:
        s = str(p.resolve())
        return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"

    cmd = (
        f"openssl ts -query -data {to_wsl(lock_file)} -no_nonce -sha256 -cert -out {to_wsl(tsq)} && "
        f"curl -fsSL -H 'Content-Type: application/timestamp-query' --data-binary @{to_wsl(tsq)} "
        f"https://freetsa.org/tsr -o {to_wsl(tsr)} && "
        f"openssl ts -reply -in {to_wsl(tsr)} -text"
    )
    cp = subprocess.run(["wsl", "-e", "bash", "-lc", cmd], capture_output=True, text=True, timeout=45)
    tsa_provider = "https://freetsa.org/tsr"
    verified_cert = False
    verify_stdout = ""

    if cp.returncode == 0 and tsr.exists() and tsr.stat().st_size > 100:
        # Also fetch FreeTSA cert & CA cert to cryptographically verify the signature!
        vcmd = (
            f"curl -fsSL https://freetsa.org/files/cacert.pem -o {to_wsl(ca_crt)} && "
            f"curl -fsSL https://freetsa.org/files/tsa.crt -o {to_wsl(tsa_crt)} && "
            f"openssl ts -verify -data {to_wsl(lock_file)} -in {to_wsl(tsr)} "
            f"-CAfile {to_wsl(ca_crt)} -untrusted {to_wsl(tsa_crt)}"
        )
        vp = subprocess.run(["wsl", "-e", "bash", "-lc", vcmd], capture_output=True, text=True, timeout=45)
        verify_stdout = (vp.stdout + "\n" + vp.stderr).strip()
        verified_cert = (vp.returncode == 0 and "Verification: OK" in verify_stdout)
        reply_text = cp.stdout.strip()
    else:
        # Fallback to DigiCert RFC 3161 TSA
        tsa_provider = "http://timestamp.digicert.com"
        cmd2 = (
            f"curl -fsSL -H 'Content-Type: application/timestamp-query' --data-binary @{to_wsl(tsq)} "
            f"http://timestamp.digicert.com -o {to_wsl(tsr)} && "
            f"openssl ts -reply -in {to_wsl(tsr)} -text"
        )
        cp2 = subprocess.run(["wsl", "-e", "bash", "-lc", cmd2], capture_output=True, text=True, timeout=45)
        assert cp2.returncode == 0, f"Both RFC 3161 TSAs failed:\nFreeTSA: {cp.stderr}\nDigiCert: {cp2.stderr}"
        reply_text = cp2.stdout.strip()

    # Extract Time stamp line from openssl ts -reply -text
    ts_line = ""
    for line in reply_text.splitlines():
        if "Time stamp:" in line:
            ts_line = line.strip()
            break

    return {
        "tsa_provider": tsa_provider,
        "tsq_file": tsq.name,
        "tsr_file": tsr.name,
        "tsr_sha256": sha256_file(tsr),
        "lock_file_sha256": sha256_file(lock_file),
        "tsa_time_stamp_line": ts_line,
        "openssl_crypto_verify_ok": verified_cert,
        "openssl_verify_output": verify_stdout,
        "openssl_reply_excerpt": "\n".join(reply_text.splitlines()[:22]),
    }


def main():
    print("[X04-PREP] Step 1: Running cluster sample-size & 95% one-sided UB coverage simulation...")
    sim = run_cluster_power_and_coverage_simulation()
    (ART / "X04_sample_size_simulation.json").write_text(json.dumps(sim, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[X04-PREP] Step 2: Hashing ALL frozen artifacts (including complete system + few-shot + user prompt)...")
    prompt_info = extract_full_prompt_hash()

    lock_payload = {
        "schema_version": "round6_x04_confirmatory_protocol_lock_v1",
        "protocol_status": "PRE_DOWNLOAD_CONFIRMATORY_LOCK",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_unseen_source": {
            "name": "E-PhishLLM (Pajola et al., ACM CCS AISec 2025)",
            "repository": "https://github.com/pajola/e-phishGen",
            "raw_url": "https://raw.githubusercontent.com/pajola/e-phishGen/main/ephishLLM.json",
            "license": "CC-BY-4.0",
            "not_downloaded_at_lock_time": True,
            "schema_expected": {"subject_key": "Subject", "body_key": "Body", "label_key": "type", "lang_key": "Language"},
        },
        "frozen_artifacts_sha256": {
            "c1_track_a_best_pt": sha256_file(BASE / "c1_outputs" / "c1_track_a_best.pt"),
            "phase0_dev_gate_model_pkl": sha256_file(BASE / "c2_c3_final_on_c1" / "round4d_phase0_audit" / "phase0_dev_gate_model.pkl"),
            "round5_v25_sanitizer_py": sha256_file(BASE / "c2_c3_final_on_c1" / "round5_v25_sanitizer.py"),
            **prompt_info,
        },
        "frozen_decision_parameters": {
            "gate_name": "OODGate_1pct",
            "tau_gate": 0.07666882867847398,
            "gate_rule": "g4_dev_score >= tau_gate",
            "tau_c1_cp95": 0.07240966707468033,
            "tau_sys_closed": 0.08083929121494293,
            "tau_c1_val1": 0.231081,
            "tau_open_c1_twothr": 0.5,
            "c1_rule": "prob_phish_cal > tau",
            "llm_clip_bounds": [-20.0, 20.0],
            "qwen_model_id": "Qwen/Qwen3.5-9B",
            "qwen_precision": "nf4_4bit",
            "qwen_platt": {"a": 0.029659044077258574, "b": 0.3307117780943081},
            "gemma_model_id": "google/gemma-4-12B-it",
            "gemma_precision": "nf4_4bit",
            "gemma_platt": {"a": 0.007816792384993708, "b": 0.33875400257087923},
            "decoupled_llm_open_rule": "s2_logit_diff > 0.0 when gate_open==1 and s2_valid==1",
            "fallback_rule": "if gate_open==1 and s2_valid==0: C1 at tau_sys_closed (0.08083929121494293)",
        },
        "inclusion_exclusion_and_clustering": {
            "exclusion_rules": [
                "Drop records with missing/invalid binary label not in {0, 1}.",
                "Drop records whose cleaned canonical text via frozen clean_email_v2_5() is empty (< 5 chars).",
                "Drop any record matching exact text_sha256 or body_sha256 of ALL 134,853 Track-A/unseen rows OR 2,755 PhishPLENS/PhishVal rows (log exact drop count).",
            ],
            "clustering_rule": "Deterministic graph connected components on exact text_sha256 + TF-IDF (word 1-2gram, max_features=25000, sublinear_tf) cosine >= 0.85.",
            "deterministic_size_lock": (
                "If eligible corpus > 2,000 rows, sort all cluster_ids ascending by sha256(f'X04_20261213::{cluster_id}') "
                "BEFORE inspecting any labels or model scores, and include whole clusters sequentially until cumulative rows >= 2,000 "
                "(target ~1,000 pure-negative clusters per sample-size simulation; keeps whole clusters intact; NEVER retuned)."
            ),
            "target_rows_min": 2000,
        },
        "confirmatory_analysis_plan": {
            "primary_confirmatory_comparison": "Decoupled_Qwen (closed 0.080839 / open z>0) minus TwoThr_C1 (closed 0.080839 / open 0.5)",
            "primary_metric": "delta_Macro_F1 (percentage points), two-sided 95% CI via B=50,000 paired 2-stratum cluster bootstrap (seed=20261213)",
            "secondary_descriptive_controls": ["Decoupled_Gemma vs TwoThr_C1", "Decoupled_Qwen vs C1_0.072410", "Decoupled_Gemma vs C1_0.072410", "Locked_Platt vs Rule_A"],
            "budget_certification_rule_alpha_1pct": {
                "unit_primary": "pure_negative_cluster_FPR",
                "method_primary": "Exact one-sided 95% Clopper-Pearson upper bound <= 1.0% on pure-negative clusters (valid even at 0 FP; never use 0-FP bootstrap alone!)",
                "row_fpr_co_check": "Report email-level FPR, cluster-bootstrap 95% one-sided UB (only when FP > 0), and fixed-branch budget B = floor(0.01*N0) - FP(F).",
            },
            "conditional_recall_rule": (
                "Evaluate confirmatory recall gain at common 1% budget ONLY IF BOTH Decoupled_Qwen and TwoThr_C1 satisfy the locked budget certification rule. "
                "If either fails (or B < 0), publish the negative/unmet budget result honestly and DO NOT select a new threshold on this corpus."
            ),
            "zero_reuse_rule": "Run inference ONCE. Do NOT re-tune thresholds, gate, or Platt parameters on E-PhishLLM.",
        },
        "sample_size_simulation_summary": sim["methodological_rule_derived"],
    }

    lock_file = X04_DIR / "X04_confirmatory_protocol_lock.json"
    lock_file.write_text(json.dumps(lock_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[X04-PREP] Step 3: Requesting independent RFC 3161 cryptographic timestamp BEFORE any dataset download...")
    tsa = obtain_rfc3161_timestamp(lock_file)
    (X04_DIR / "X04_rfc3161_timestamp_receipt.json").write_text(json.dumps(tsa, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[X04-LOCK] SUCCESS!")
    print("  Lock SHA-256:", tsa["lock_file_sha256"])
    print("  TSA Provider:", tsa["tsa_provider"])
    print("  TSA Timestamp:", tsa["tsa_time_stamp_line"])
    print("  OpenSSL Crypto Verify OK:", tsa["openssl_crypto_verify_ok"])
    print("  Sim coverage check (M=1000, p=0.002 -> 0-FP bootstrap fails):",
          [s for s in sim["monte_carlo_coverage_scenarios"] if s["M_neg_clusters"] == 1000 and s["true_cluster_fpr"] == 0.002][0])


if __name__ == "__main__":
    main()
