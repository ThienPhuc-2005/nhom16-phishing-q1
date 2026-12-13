"""
Local CPU-Only Orchestrator for Round 4D Phase 1 on 1 Single Google Colab Pro A100 Session.
- Strictly ZERO local GPU usage (CUDA_VISIBLE_DEVICES="").
- Creates 1 Colab A100 session via WSL ~/.local/bin/colab.
- Uploads packaged inputs + c1_track_a_best.pt.
- Installs transformers>=5.10.0, bitsandbytes, accelerate, kaggle.
- Runs run_phase1_colab_a100.py on A100.
- UNCONDITIONAL try ... finally: downloads /content/r4d_outputs.tar.gz -> stops Colab VM -> verifies 0 active sessions & prints remaining CU.
"""
import hashlib
import os
import re
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
OUT_LOCAL = BASE / "c2_c3_final_on_c1" / "round4d_a100_outputs"
OUT_LOCAL.mkdir(parents=True, exist_ok=True)
STAGE_DIR = OUT_LOCAL / "_stage_upload"
STAGE_DIR.mkdir(parents=True, exist_ok=True)

SESSION = "r4d_a100"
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


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def split_file_chunks(src: Path, out_dir: Path, chunk_mb: int = 48) -> tuple[list[Path], str]:
    chunk_dir = out_dir / "ckpt_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    for old in chunk_dir.glob("c1_part_*"):
        old.unlink()
    chunk_bytes = chunk_mb * 1024 * 1024
    parts = []
    h = hashlib.sha256()
    with src.open("rb") as f:
        idx = 0
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
            p = chunk_dir / f"c1_part_{idx:03d}"
            p.write_bytes(buf)
            parts.append(p)
            idx += 1
    digest = h.hexdigest()
    print(f"[CHUNK] Split {src.name} into {len(parts)} chunks (~{chunk_mb} MB each) | sha256={digest[:16]}...", flush=True)
    return parts, digest


def build_inputs_tarball() -> Path:
    tar_path = STAGE_DIR / "r4d_inputs_small.tar.gz"
    items = [
        (BASE / "c1_outputs" / "c1_track_a_val_c2_tune_preds_for_c2.parquet", "c1_track_a_val_c2_tune_preds_for_c2.parquet"),
        (BASE / "c1_outputs" / "c1_track_a_test_preds_for_c2.parquet", "c1_track_a_test_preds_for_c2.parquet"),
        (BASE / "c2_c3_final_on_c1" / "c1_unseen_8llm_ham_preds.parquet", "c1_unseen_8llm_ham_preds.parquet"),
        (BASE / "c2_c3_final_on_c1" / "c2_v2_ood_fusion" / "c1_embeddings_cache.npz", "c1_embeddings_cache.npz"),
        (BASE / "c2_c3_final_on_c1" / "c2_v2_ood_fusion" / "c2_stage2_val_preds_qwen3_5_9b.parquet", "c2_stage2_val_preds_qwen3_5_9b.parquet"),
        (BASE / "c2_c3_final_on_c1" / "qwen3_5_9b" / "c2_stage2_test_preds_qwen3_5_9b.parquet", "c2_stage2_test_preds_qwen3_5_9b.parquet"),
        (BASE / "c2_c3_final_on_c1" / "c2_v2_ood_fusion" / "c2_stage2_test_ood_delta_qwen3_5_9b.parquet", "c2_stage2_test_ood_delta_qwen3_5_9b.parquet"),
        (BASE / "c2_c3_final_on_c1" / "c2_v2_ood_fusion" / "c2_stage2_unseen_preds_qwen3_5_9b.parquet", "c2_stage2_unseen_preds_qwen3_5_9b.parquet"),
        (BASE / "kaggle_notebook" / "c1_invariant_encoder" / "run_c1_2_1.py", "run_c1_2_1.py"),
        (BASE / "c2_c3_final_on_c1" / "run_phase1_colab_a100.py", "run_phase1_colab_a100.py"),
        (Path.home() / ".kaggle" / "access_token", "kaggle_access_token"),
    ]
    p0_dir = BASE / "c2_c3_final_on_c1" / "round4d_phase0_audit"
    for p in sorted(p0_dir.glob("*")):
        items.append((p, f"round4d_phase0_audit/{p.name}"))
    prev_1ab = OUT_LOCAL / "r4d_outputs"
    if prev_1ab.exists() and (prev_1ab / "locked_system_config.json").exists():
        for p in sorted(prev_1ab.glob("*")):
            if p.is_file():
                items.append((p, f"r4d_1a1b_done/{p.name}"))

    with tarfile.open(tar_path, "w:gz") as tf:
        for src, arcname in items:
            assert src.exists(), f"Missing required input: {src}"
            tf.add(src, arcname=arcname)
    print(f"[PACK] Built {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return tar_path


def main():
    t0 = time.time()
    tar_small = build_inputs_tarball()
    ckpt_src = BASE / "c1_outputs" / "c1_track_a_best.pt"
    assert ckpt_src.exists()
    ckpt_parts, ckpt_sha = split_file_chunks(ckpt_src, STAGE_DIR, chunk_mb=48)

    # Check no stray session with same name
    sess_out = run_wsl(f"{COLAB} sessions && {COLAB} usage", check=False)
    if SESSION in sess_out:
        raise RuntimeError(f"Session '{SESSION}' already exists! Stop it first.")

    session_created = False
    chosen_gpu = None
    try:
        # 1. Create single Colab GPU session: try A100 first (fast fail), fallback cleanly to L4 (24GB, ~4.8 CU/hr)
        t_vm_start = time.time()
        last_err = None
        for gpu_try in ("A100", "L4"):
            try:
                print(f"[ALLOC] Requesting Colab GPU={gpu_try}...", flush=True)
                run_wsl(f"COLAB_CLI_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=5 {COLAB} new -s {SESSION} --gpu {gpu_try}", timeout=180)
                session_created = True
                chosen_gpu = gpu_try
                break
            except Exception as e_alloc:
                last_err = e_alloc
                print(f"[ALLOC-FALLBACK] GPU={gpu_try} unavailable ({e_alloc}); trying next...", flush=True)
        if not session_created:
            raise RuntimeError(f"Could not allocate A100 or L4 on Colab: {last_err}")
        print(f"[ALLOC-OK] Allocated Colab GPU={chosen_gpu}", flush=True)

        # 2. Check actual A100 usage rate from colab usage
        usage_live = run_wsl(f"{COLAB} usage", check=False)
        cu_rate = "12.5"
        import re

        m_r = re.search(r"Usage rate:\s*([0-9.]+)/hr", usage_live)
        if m_r and float(m_r.group(1)) > 0.1:
            cu_rate = m_r.group(1)
        print(f"[CU-RATE] Detected live usage rate: {cu_rate} CU/hr", flush=True)

        # 3. Upload small tarball (~60 MB) and chunked C1 checkpoint (48 MB parts with retry -> bypass Jupyter proxy body cap)
        run_wsl(f"{COLAB} upload -s {SESSION} '{to_wsl(tar_small)}' /content/r4d_inputs_small.tar.gz", timeout=300)

        def _upload_part(part_path: Path):
            remote = f"/content/{part_path.name}"
            for attempt in range(1, 4):
                try:
                    run_wsl(f"{COLAB} upload -s {SESSION} '{to_wsl(part_path)}' {remote}", timeout=240)
                    return part_path.name
                except Exception as e_up:
                    if attempt == 3:
                        raise
                    print(f"[UPLOAD-RETRY {attempt}/3] {part_path.name}: {e_up}", flush=True)
                    time.sleep(3)

        with ThreadPoolExecutor(max_workers=2) as ex:
            list(ex.map(_upload_part, ckpt_parts))

        # 4. Reassemble checkpoint (assert exact SHA-256!), unpack tarball & install dependencies
        setup_script = STAGE_DIR / "remote_setup.py"
        setup_script.write_text(
            "import hashlib, shutil, subprocess, sys, tarfile\n"
            "from pathlib import Path\n"
            "in_dir = Path('/content/r4d_inputs')\n"
            "in_dir.mkdir(parents=True, exist_ok=True)\n"
            "with tarfile.open('/content/r4d_inputs_small.tar.gz', 'r:gz') as tf:\n"
            "    tf.extractall(in_dir)\n"
            "parts = sorted(Path('/content').glob('c1_part_*'))\n"
            f"assert len(parts) == {len(ckpt_parts)}, f'Expected {len(ckpt_parts)} chunks, got {{len(parts)}}'\n"
            "ckpt_dst = in_dir / 'c1_track_a_best.pt'\n"
            "h = hashlib.sha256()\n"
            "with ckpt_dst.open('wb') as out_f:\n"
            "    for p in parts:\n"
            "        data = p.read_bytes()\n"
            "        h.update(data)\n"
            "        out_f.write(data)\n"
            "        p.unlink()\n"
            f"assert h.hexdigest() == '{ckpt_sha}', f'SHA mismatch: {{h.hexdigest()}}'\n"
            "print(f'[CKPT OK] Reassembled {ckpt_dst.stat().st_size/1e6:.2f} MB | sha256={h.hexdigest()[:16]}...')\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=5.10.0', 'bitsandbytes', 'accelerate', 'kaggle', 'sentencepiece', 'protobuf'])\n"
            "import transformers, torch\n"
            "print(f'[SETUP OK] torch={torch.__version__} | transformers={transformers.__version__} | gpu={torch.cuda.get_device_name(0)}')\n",
            encoding="utf-8",
        )
        run_wsl(f"{COLAB} exec -s {SESSION} --timeout 0 -f '{to_wsl(setup_script)}'", timeout=600)

        # 5. Measure already-spent CU from VM boot+upload+setup, then execute Phase 1 worker on Colab A100
        usage_pre = run_wsl(f"{COLAB} usage", check=False)
        m_r2 = re.search(r"Usage rate:\s*([0-9.]+)/hr", usage_pre)
        if m_r2 and float(m_r2.group(1)) > 0.1:
            cu_rate = m_r2.group(1)
        already_cu = round(((time.time() - t_vm_start) / 3600.0) * float(cu_rate), 3)
        print(f"[CU-PRE-RUN] rate={cu_rate}/hr | already_spent_cu={already_cu}", flush=True)

        run_cmd_script = STAGE_DIR / "remote_run_phase1.py"
        run_cmd_script.write_text(
            "import os, subprocess, sys\n"
            f"env = os.environ.copy()\n"
            f"env['R4D_IN_DIR'] = '/content/r4d_inputs'\n"
            f"env['R4D_OUT_DIR'] = '/content/r4d_outputs'\n"
            f"env['R4D_MAX_CU'] = '5.5'\n"
            f"env['R4D_CU_PER_HR'] = '{cu_rate}'\n"
            f"env['R4D_ALREADY_SPENT_CU'] = '{already_cu}'\n"
            "p = subprocess.Popen([sys.executable, '-u', '/content/r4d_inputs/run_phase1_colab_a100.py'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
            "for line in p.stdout:\n"
            "    print(line, end='', flush=True)\n"
            "rc = p.wait()\n"
            "if rc != 0:\n"
            "    raise SystemExit(rc)\n",
            encoding="utf-8",
        )
        run_wsl(f"{COLAB} exec -s {SESSION} --timeout 0 -f '{to_wsl(run_cmd_script)}'", timeout=3600)

    finally:
        # UNCONDITIONAL CLEANUP: pack+download whatever outputs exist -> stop VM -> verify 0 active VMs!
        if session_created:
            print("\n=== [FINALLY] Packing outputs, downloading, and stopping Colab A100 VM ===", flush=True)
            try:
                pack_script = STAGE_DIR / "remote_pack_out.py"
                pack_script.write_text(
                    "import tarfile\n"
                    "from pathlib import Path\n"
                    "out = Path('/content/r4d_outputs')\n"
                    "if out.exists():\n"
                    "    with tarfile.open('/content/r4d_outputs.tar.gz', 'w:gz') as tf:\n"
                    "        tf.add(out, arcname='r4d_outputs')\n"
                    "    print('[PACKED]', Path('/content/r4d_outputs.tar.gz').stat().st_size, 'bytes')\n"
                    "else:\n"
                    "    print('[PACKED] No output dir found')\n",
                    encoding="utf-8",
                )
                run_wsl(f"{COLAB} exec -s {SESSION} --timeout 180 -f '{to_wsl(pack_script)}'", check=False, timeout=240)
                dl_tar = OUT_LOCAL / "r4d_outputs.tar.gz"
                run_wsl(f"{COLAB} download -s {SESSION} /content/r4d_outputs.tar.gz '{to_wsl(dl_tar)}'", check=False, timeout=300)
                if dl_tar.exists() and dl_tar.stat().st_size > 100:
                    with tarfile.open(dl_tar, "r:gz") as tf:
                        tf.extractall(OUT_LOCAL)
                    print(f"[DOWNLOADED & EXTRACTED] {dl_tar} -> {OUT_LOCAL}", flush=True)
            except Exception as e_dl:
                print(f"[FINALLY-DOWNLOAD-WARN] {e_dl}", flush=True)

            try:
                run_wsl(f"{COLAB} stop -s {SESSION}", check=False, timeout=120)
            except Exception as e_st:
                print(f"[FINALLY-STOP-WARN] {e_st}", flush=True)

            run_wsl(f"{COLAB} sessions && {COLAB} usage", check=False, timeout=120)
        print(f"[ORCHESTRATOR EXIT] elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
