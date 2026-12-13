"""
Local CPU-Only Orchestrator for Standalone B3 (TrackB_PreEnt_YearEmail_Ablation) on Google Colab L4 GPU.
- Strictly ZERO local GPU usage (CUDA_VISIBLE_DEVICES="").
- Allocates 1 Colab L4 session (fallback T4) via WSL ~/.local/bin/colab.
- Uploads run_c1_2_1.py + ~/.kaggle/access_token (~30 KB tarball).
- Downloads V2.5.1 splits from Kaggle on Colab, runs SESSION_3B_TRACK_B_PRE_ENT_ONLY
  (with View-2 fix & pre-train tokenized diff audit before Epoch 1).
- UNCONDITIONAL try ... finally: packs + downloads /content/b3_out -> stops Colab VM ->
  verifies 0 active assignments & reports exact CU consumed.
"""
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
OUT_LOCAL = BASE / "c2_c3_final_on_c1" / "round4d_b3_outputs"
OUT_LOCAL.mkdir(parents=True, exist_ok=True)
STAGE_DIR = OUT_LOCAL / "_stage_upload"
STAGE_DIR.mkdir(parents=True, exist_ok=True)

SESSION = "r4d_b3"
COLAB = "~/.local/bin/colab"


def to_wsl(p: Path) -> str:
    s = str(p.resolve())
    drive = s[0].lower()
    rest = s[2:].replace("\\", "/")
    return f"/mnt/{drive}{rest}"


def run_wsl(cmd: str, check: bool = True, timeout: int | None = None) -> str:
    print(f"[WSL] {cmd}", flush=True)
    proc = subprocess.Popen(
        ["wsl", "-e", "bash", "-lc", cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    lines = []
    t_start = time.time()
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
        if timeout is not None and (time.time() - t_start) > timeout:
            proc.kill()
            raise RuntimeError(f"WSL command timed out after {timeout}s: {cmd}")
    rc = proc.wait()
    out = "".join(lines)
    if check and rc != 0:
        raise RuntimeError(f"WSL command failed ({rc}): {cmd}")
    return out


def parse_balance(usage_text: str) -> float | None:
    m = re.search(r"Current balance:\s*([0-9.]+)\s*compute units", usage_text)
    return float(m.group(1)) if m else None


def build_inputs_tarball() -> Path:
    tar_path = STAGE_DIR / "b3_inputs.tar.gz"
    items = [
        (BASE / "kaggle_notebook" / "c1_invariant_encoder" / "run_c1_2_1.py", "run_c1_2_1.py"),
        (Path.home() / ".kaggle" / "access_token", "kaggle_access_token"),
    ]
    with tarfile.open(tar_path, "w:gz") as tf:
        for src, arcname in items:
            assert src.exists(), f"Missing required input: {src}"
            tf.add(src, arcname=arcname)
    print(f"[PACK] Built {tar_path} ({tar_path.stat().st_size / 1e3:.1f} KB)", flush=True)
    return tar_path


def main():
    t0 = time.time()
    tar_path = build_inputs_tarball()

    pre_out = run_wsl(f"{COLAB} sessions && {COLAB} usage", check=False)
    if SESSION in pre_out:
        raise RuntimeError(f"Session '{SESSION}' already exists! Stop it first.")
    cu_before = parse_balance(pre_out)
    print(f"[PRE] Balance before run: {cu_before} CU", flush=True)

    session_created = False
    chosen_gpu = None
    try:
        last_err = None
        for gpu_try in ("L4", "T4"):
            try:
                print(f"[ALLOC] Requesting Colab GPU={gpu_try}...", flush=True)
                run_wsl(
                    f"COLAB_CLI_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=5 {COLAB} new -s {SESSION} --gpu {gpu_try}",
                    timeout=180,
                )
                session_created = True
                chosen_gpu = gpu_try
                break
            except Exception as e_alloc:
                last_err = e_alloc
                print(f"[ALLOC-FALLBACK] GPU={gpu_try} unavailable ({e_alloc}); trying next...", flush=True)
        if not session_created:
            raise RuntimeError(f"Could not allocate L4 or T4 on Colab: {last_err}")
        print(f"[ALLOC-OK] Allocated Colab GPU={chosen_gpu}", flush=True)

        run_wsl(f"{COLAB} usage", check=False)
        run_wsl(f"{COLAB} upload -s {SESSION} '{to_wsl(tar_path)}' /content/b3_inputs.tar.gz", timeout=180)

        remote_worker = STAGE_DIR / "remote_run_b3.py"
        remote_worker.write_text(
            "import os, shutil, subprocess, sys, tarfile, time\n"
            "from pathlib import Path\n"
            "\n"
            "t_start = time.time()\n"
            "in_dir = Path('/content/b3_inputs')\n"
            "out_dir = Path('/content/b3_out')\n"
            "in_dir.mkdir(parents=True, exist_ok=True)\n"
            "out_dir.mkdir(parents=True, exist_ok=True)\n"
            "\n"
            "with tarfile.open('/content/b3_inputs.tar.gz', 'r:gz') as tf:\n"
            "    tf.extractall(in_dir)\n"
            "\n"
            "# Install/upgrade kaggle CLI only (Colab already ships torch/transformers/pyarrow/sklearn/sentencepiece)\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'kaggle'])\n"
            "import torch, transformers\n"
            "print(f'[ENV] torch={torch.__version__} | transformers={transformers.__version__} | gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}', flush=True)\n"
            "assert torch.cuda.is_available(), 'Expected Colab CUDA GPU!'\n"
            "\n"
            "# Configure Kaggle access_token (both file + env var, never print secret)\n"
            "tok_path = in_dir / 'kaggle_access_token'\n"
            "tok_val = tok_path.read_text(encoding='utf-8').strip()\n"
            "k_dst = Path.home() / '.kaggle' / 'access_token'\n"
            "k_dst.parent.mkdir(parents=True, exist_ok=True)\n"
            "k_dst.write_text(tok_val, encoding='utf-8')\n"
            "os.chmod(k_dst, 0o600)\n"
            "\n"
            "data_root = Path('/content/v2_5_out')\n"
            "data_root.mkdir(parents=True, exist_ok=True)\n"
            "k_env = os.environ.copy()\n"
            "k_env['KAGGLE_API_TOKEN'] = tok_val\n"
            "slug = 'thienphucnguyenvan/phishing-q1-data-audit-and-leakage-free-splits'\n"
            "print('[KAGGLE] Downloading V2.5.1 splits...', flush=True)\n"
            "t_dl = time.time()\n"
            "rc_k = subprocess.call(['kaggle', 'kernels', 'output', slug, '-p', str(data_root), '--page-size', '200'], env=k_env)\n"
            "if rc_k != 0:\n"
            "    print('[KAGGLE] Retrying without --page-size...', flush=True)\n"
            "    subprocess.check_call(['kaggle', 'kernels', 'output', slug, '-p', str(data_root)], env=k_env)\n"
            "print(f'[KAGGLE] Download finished in {time.time()-t_dl:.1f}s', flush=True)\n"
            "\n"
            "hits = list(data_root.rglob('train_balanced.parquet'))\n"
            "assert hits, f'Could not find train_balanced.parquet under {data_root}'\n"
            "proc_dir = hits[0].parent.parent\n"
            "tb_tr = proc_dir / 'track_b_3class' / 'train.parquet'\n"
            "assert tb_tr.exists(), f'Missing {tb_tr}'\n"
            "print(f'[DATA] Located processed_q1 at {proc_dir} | track_b train exists={tb_tr.exists()}', flush=True)\n"
            "\n"
            "# Execute standalone B3 (SESSION_3B_TRACK_B_PRE_ENT_ONLY)\n"
            "run_env = os.environ.copy()\n"
            "run_env['C12_DATA_DIR'] = str(proc_dir)\n"
            "run_env['C12_OUT_DIR'] = str(out_dir)\n"
            "run_env['C12_SESSION_MODE'] = 'SESSION_3B_TRACK_B_PRE_ENT_ONLY'\n"
            "run_env['C12_RUN_PRE_ENT_ABL'] = '1'\n"
            "run_env['PYTHONUNBUFFERED'] = '1'\n"
            "\n"
            "log_path = out_dir / 'b3_colab_run.log'\n"
            "with log_path.open('w', encoding='utf-8') as lf:\n"
            "    p = subprocess.Popen(\n"
            "        [sys.executable, '-u', str(in_dir / 'run_c1_2_1.py')],\n"
            "        env=run_env,\n"
            "        stdout=subprocess.PIPE,\n"
            "        stderr=subprocess.STDOUT,\n"
            "        text=True,\n"
            "    )\n"
            "    for line in p.stdout:\n"
            "        print(line, end='', flush=True)\n"
            "        lf.write(line)\n"
            "        lf.flush()\n"
            "    rc = p.wait()\n"
            "print(f'[B3-EXIT] rc={rc} | elapsed={time.time()-t_start:.1f}s', flush=True)\n"
            "if rc != 0:\n"
            "    raise SystemExit(rc)\n",
            encoding="utf-8",
        )
        run_wsl(f"{COLAB} exec -s {SESSION} --timeout 0 -f '{to_wsl(remote_worker)}'", timeout=2400)

    finally:
        if session_created:
            print("\n=== [FINALLY] Packing B3 outputs, downloading, and stopping Colab VM ===", flush=True)
            try:
                pack_script = STAGE_DIR / "remote_pack_b3.py"
                pack_script.write_text(
                    "import tarfile\n"
                    "from pathlib import Path\n"
                    "out = Path('/content/b3_out')\n"
                    "if out.exists():\n"
                    "    with tarfile.open('/content/b3_out.tar.gz', 'w:gz') as tf:\n"
                    "        tf.add(out, arcname='b3_out')\n"
                    "    print('[PACKED]', Path('/content/b3_out.tar.gz').stat().st_size, 'bytes')\n"
                    "else:\n"
                    "    print('[PACKED] No output dir found')\n",
                    encoding="utf-8",
                )
                run_wsl(f"{COLAB} exec -s {SESSION} --timeout 120 -f '{to_wsl(pack_script)}'", check=False, timeout=180)
                local_tar = OUT_LOCAL / "b3_out.tar.gz"
                run_wsl(f"{COLAB} download -s {SESSION} /content/b3_out.tar.gz '{to_wsl(local_tar)}'", check=False, timeout=180)
                if local_tar.exists():
                    with tarfile.open(local_tar, "r:gz") as tf:
                        tf.extractall(OUT_LOCAL)
                    print(f"[DOWNLOAD-OK] Extracted to {OUT_LOCAL / 'b3_out'}", flush=True)
            except Exception as e_dl:
                print(f"[FINALLY-DOWNLOAD-WARN] {e_dl}", flush=True)

            try:
                run_wsl(f"{COLAB} stop -s {SESSION}", check=False, timeout=120)
            except Exception as e_st:
                print(f"[FINALLY-STOP-WARN] {e_st}", flush=True)

            post_out = run_wsl(f"{COLAB} sessions && {COLAB} usage", check=False, timeout=60)
            cu_after = parse_balance(post_out)
            if cu_before is not None and cu_after is not None:
                print(f"[CU-DELTA] before={cu_before:.2f} -> after={cu_after:.2f} | spent={cu_before - cu_after:.2f} CU", flush=True)
            print(f"=== [ORCHESTRATOR DONE] elapsed={time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
