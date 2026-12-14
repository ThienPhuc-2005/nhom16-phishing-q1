"""
Bulletproof Local CPU-Only Orchestrator for Round 6 (3rd LLM Family Ministral-3-8B +
Symmetric 1-5% & Asymmetric Positive-Side Verification Gates) on Colab Pro (A100 -> L4).
"""
import base64
import hashlib
import os
import re
import subprocess
import tarfile
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
C2_DIR = BASE / "c2_c3_final_on_c1"
OUT_LOCAL = C2_DIR / "round6_outputs"
STAGE_DIR = OUT_LOCAL / "_stage_upload"
OUT_LOCAL.mkdir(parents=True, exist_ok=True)
STAGE_DIR.mkdir(parents=True, exist_ok=True)

SESSION = "r6_gpu"
COLAB = "~/.local/bin/colab"
RCLONE_CONF = Path(r"C:\Users\atlan\.rclone\rclone.conf")


def to_wsl(p: Path) -> str:
    s = str(p.resolve())
    return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def run_wsl(cmd: str, timeout: int = 90, check: bool = True) -> tuple[int, str]:
    wrapped = f"timeout -k 5 {int(timeout)} bash -lc {subprocess.list2cmdline([cmd])}"
    print(f"[WSL t={timeout}s] {cmd}", flush=True)
    try:
        cp = subprocess.run(
            ["wsl", "-e", "bash", "-lc", wrapped],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout + 20,
        )
        out = cp.stdout or ""
        if out:
            print(out, end="" if out.endswith("\n") else "\n", flush=True)
        if check and cp.returncode != 0:
            raise RuntimeError(f"WSL cmd failed (rc={cp.returncode}): {cmd}")
        return cp.returncode, out
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        if out:
            print(out, end="" if out.endswith("\n") else "\n", flush=True)
        if check:
            raise RuntimeError(f"WSL cmd timed out after {timeout}s: {cmd}")
        return 124, out


def parse_balance(usage_text: str) -> float | None:
    m = re.search(r"Current balance:\s*([0-9.]+)\s*compute units", usage_text)
    return float(m.group(1)) if m else None


def pack_and_upload_inputs() -> tuple[Path, str]:
    tar_local = STAGE_DIR / "r6_inputs.tar.gz"
    needed = [
        (STAGE_DIR / "r6_queue_ministral_full.parquet", "r6_queue_ministral_full.parquet"),
        (STAGE_DIR / "r6_queue_qwen_delta.parquet", "r6_queue_qwen_delta.parquet"),
        (STAGE_DIR / "r6_queue_gemma_delta.parquet", "r6_queue_gemma_delta.parquet"),
        (STAGE_DIR / "r6_latency50_open.parquet", "r6_latency50_open.parquet"),
        (STAGE_DIR / "round6_protocol_lock.json", "round6_protocol_lock.json"),
        (C2_DIR / "run_phase1_colab_a100.py", "run_phase1_colab_a100.py"),
        (C2_DIR / "run_round6_colab.py", "run_round6_colab.py"),
    ]
    for src, _ in needed:
        assert src.exists(), f"Missing required input: {src}"
    with tarfile.open(tar_local, "w:gz") as tf:
        for src, arc in needed:
            tf.add(src, arcname=arc)
    dig = sha256_file(tar_local)
    print(f"[PACK] {tar_local.name} = {tar_local.stat().st_size/1e6:.2f} MB | sha256={dig[:16]}...", flush=True)

    print("[RCLONE] Uploading r6_inputs.tar.gz to gdrive: ...", flush=True)
    cp = subprocess.run(
        ["rclone", "copyto", str(tar_local), "gdrive:r6_inputs.tar.gz", "--config", str(RCLONE_CONF)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=120,
    )
    if cp.stdout:
        print(cp.stdout, flush=True)
    if cp.returncode != 0:
        raise RuntimeError(f"rclone upload failed rc={cp.returncode}")
    print("[RCLONE-OK] Uploaded gdrive:r6_inputs.tar.gz", flush=True)
    return tar_local, dig


def main():
    t0 = time.time()
    _, tar_sha = pack_and_upload_inputs()
    rclone_b64 = base64.b64encode(RCLONE_CONF.read_bytes()).decode("ascii")

    _, pre_out = run_wsl(f"{COLAB} sessions && {COLAB} usage", timeout=45, check=False)
    if SESSION in pre_out:
        raise RuntimeError(f"Session '{SESSION}' already exists! Stop it first.")
    cu_before = parse_balance(pre_out)
    print(f"[PRE] Balance before run: {cu_before} CU", flush=True)

    ping_py = STAGE_DIR / "remote_ping_r6.py"
    ping_py.write_text(
        "import torch; print('COLAB_PING_OK', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_GPU', flush=True)\n",
        encoding="utf-8",
    )

    launcher_py = STAGE_DIR / "remote_detached_launch_r6.py"
    worker_src = (
        "import base64, configparser, hashlib, json, os, subprocess, sys, tarfile, time, urllib.parse, urllib.request\n"
        "from pathlib import Path\n"
        "in_dir = Path('/content/r6_inputs')\n"
        "out_dir = Path('/content/r6_out')\n"
        "in_dir.mkdir(parents=True, exist_ok=True)\n"
        "out_dir.mkdir(parents=True, exist_ok=True)\n"
        "status_p = Path('/content/r6_status.json')\n"
        "def set_status(st, extra=None):\n"
        "    d = {'status': st, 'ts': round(time.time(), 1), **(extra or {})}\n"
        "    status_p.write_text(json.dumps(d), encoding='utf-8')\n"
        "def gdrive_download(access_token, filename, dst, expected_sha):\n"
        "    qs = urllib.parse.urlencode({'q': f\"name = '{filename}' and trashed = false\", 'fields': 'files(id,name,size,modifiedTime)', 'orderBy': 'modifiedTime desc'})\n"
        "    with urllib.request.urlopen(urllib.request.Request(f'https://www.googleapis.com/drive/v3/files?{qs}', headers={'Authorization': f'Bearer {access_token}'}), timeout=30) as r:\n"
        "        files = json.loads(r.read().decode()).get('files', [])\n"
        "    assert files, f'{filename} not found on Google Drive!'\n"
        "    fid = files[0]['id']\n"
        "    t_s = time.time()\n"
        "    h = hashlib.sha256()\n"
        "    with urllib.request.urlopen(urllib.request.Request(f'https://www.googleapis.com/drive/v3/files/{fid}?alt=media', headers={'Authorization': f'Bearer {access_token}'}), timeout=300) as r, dst.open('wb') as f:\n"
        "        while True:\n"
        "            ch = r.read(4 * 1024 * 1024)\n"
        "            if not ch: break\n"
        "            h.update(ch)\n"
        "            f.write(ch)\n"
        "    dig = h.hexdigest()\n"
        "    assert dig == expected_sha, f'SHA mismatch for {filename}: got {dig}, expected {expected_sha}'\n"
        "    print(f'[GDRIVE OK] {filename} ({dst.stat().st_size/1e6:.2f} MB) in {time.time()-t_s:.1f}s | sha256={dig[:16]}...', flush=True)\n"
        "try:\n"
        "    set_status('gdrive_pull')\n"
        f"    cfg_txt = base64.b64decode('{rclone_b64}').decode('utf-8')\n"
        "    cfg = configparser.ConfigParser()\n"
        "    cfg.read_string(cfg_txt)\n"
        "    sec = cfg['gdrive']\n"
        "    tok = json.loads(sec['token'])\n"
        "    tok_req = urllib.request.Request('https://oauth2.googleapis.com/token', data=urllib.parse.urlencode({'client_id': sec.get('client_id',''), 'client_secret': sec.get('client_secret',''), 'refresh_token': tok['refresh_token'], 'grant_type': 'refresh_token'}).encode(), method='POST')\n"
        "    with urllib.request.urlopen(tok_req, timeout=30) as r:\n"
        "        access_token = json.loads(r.read().decode())['access_token']\n"
        f"    gdrive_download(access_token, 'r6_inputs.tar.gz', Path('/content/r6_inputs.tar.gz'), '{tar_sha}')\n"
        "    with tarfile.open('/content/r6_inputs.tar.gz', 'r:gz') as tf:\n"
        "        tf.extractall(in_dir)\n"
        "    set_status('pip_install')\n"
        "    print('[PIP] Installing transformers>=5.10.0 bitsandbytes accelerate sentencepiece protobuf mistral-common...', flush=True)\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=5.10.0', 'bitsandbytes', 'accelerate', 'sentencepiece', 'protobuf', 'mistral-common'])\n"
        "    set_status('running_r6')\n"
        "    env = os.environ.copy()\n"
        "    env['R6_IN_DIR'] = str(in_dir)\n"
        "    env['R6_OUT_DIR'] = str(out_dir)\n"
        f"    env['R6_SKIP_MODELS'] = {os.environ.get('R6_SKIP_MODELS', '')!r}\n"
        "    env['PYTHONUNBUFFERED'] = '1'\n"
        "    log_p = out_dir / 'r6_colab_run.log'\n"
        "    with log_p.open('w', encoding='utf-8') as lf:\n"
        "        proc = subprocess.Popen([sys.executable, '-u', str(in_dir / 'run_round6_colab.py')], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
        "        for ln in proc.stdout:\n"
        "            print(ln, end='', flush=True)\n"
        "            lf.write(ln)\n"
        "            lf.flush()\n"
        "        rc = proc.wait()\n"
        "    set_status('done' if rc == 0 else 'failed', {'rc': rc})\n"
        "except Exception as e:\n"
        "    import traceback\n"
        "    traceback.print_exc()\n"
        "    set_status('exception', {'error': repr(e)})\n"
    )
    worker_b64 = base64.b64encode(worker_src.encode("utf-8")).decode("ascii")
    launcher_py.write_text(
        "import base64, subprocess, sys\n"
        "from pathlib import Path\n"
        f"Path('/content/r6_bg_driver.py').write_bytes(base64.b64decode('{worker_b64}'))\n"
        "lf = open('/content/r6_master.log', 'w', encoding='utf-8')\n"
        "p = subprocess.Popen([sys.executable, '-u', '/content/r6_bg_driver.py'], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "Path('/content/r6_bg.pid').write_text(str(p.pid), encoding='utf-8')\n"
        "print(f'DETACHED_LAUNCH_OK pid={p.pid}', flush=True)\n",
        encoding="utf-8",
    )

    poll_py = STAGE_DIR / "remote_poll_r6.py"
    poll_py.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "st = json.loads(Path('/content/r6_status.json').read_text()) if Path('/content/r6_status.json').exists() else {'status': 'starting'}\n"
        "pid = int(Path('/content/r6_bg.pid').read_text().strip()) if Path('/content/r6_bg.pid').exists() else -1\n"
        "alive = False\n"
        "if pid > 0:\n"
        "    try:\n"
        "        os.kill(pid, 0)\n"
        "        alive = True\n"
        "    except OSError:\n"
        "        alive = False\n"
        "lines = Path('/content/r6_master.log').read_text(encoding='utf-8', errors='replace').splitlines() if Path('/content/r6_master.log').exists() else []\n"
        "print(f'POLL_STATUS={st.get(\"status\")} ALIVE={alive} LINES={len(lines)} EXTRA={st}', flush=True)\n"
        "for ln in lines[-12:]:\n"
        "    print('  |', ln, flush=True)\n",
        encoding="utf-8",
    )

    session_created = False
    chosen_gpu = None
    try:
        for round_idx in range(1, 5):
            for gpu_try in ("A100", "L4"):
                print(f"[ALLOC round={round_idx}/4] Requesting Colab GPU={gpu_try}...", flush=True)
                rc_new, _ = run_wsl(
                    f"COLAB_CLI_RETRIES=2 COLAB_CLI_RETRY_BACKOFF=5 {COLAB} new -s {SESSION} --gpu {gpu_try}",
                    timeout=150,
                    check=False,
                )
                if rc_new != 0:
                    print(f"[ALLOC-FALLBACK] GPU={gpu_try} failed (rc={rc_new}); trying next...", flush=True)
                    continue
                session_created = True
                chosen_gpu = gpu_try
                rc_ping, ping_out = run_wsl(
                    f"{COLAB} exec -s {SESSION} --timeout 35 -f '{to_wsl(ping_py)}'", timeout=50, check=False
                )
                if rc_ping == 0 and "COLAB_PING_OK" in ping_out:
                    print(f"[HEALTH-OK] GPU={chosen_gpu} kernel responsive!", flush=True)
                    break
                print(f"[HEALTH-FAIL] GPU={chosen_gpu} kernel wedged (rc={rc_ping}); stopping immediately!", flush=True)
                run_wsl(f"{COLAB} stop -s {SESSION}", timeout=45, check=False)
                session_created = False
                chosen_gpu = None
            if session_created:
                break
            if round_idx < 4:
                time.sleep(20)
        if not session_created:
            raise RuntimeError("Could not allocate a healthy A100 or L4 VM on Colab!")

        run_wsl(f"{COLAB} usage", timeout=30, check=False)

        launched = False
        for att in range(1, 4):
            rc_l, out_l = run_wsl(
                f"{COLAB} exec -s {SESSION} --timeout 45 -f '{to_wsl(launcher_py)}'", timeout=60, check=False
            )
            if rc_l == 0 and "DETACHED_LAUNCH_OK" in out_l:
                launched = True
                break
            print(f"[LAUNCH-RETRY {att}/3] rc={rc_l}", flush=True)
            time.sleep(5)
        if not launched:
            raise RuntimeError("Failed to launch detached Round 6 worker on Colab!")

        deadline = time.time() + 4200  # 70 min hard safety cap
        consec_err = 0
        while time.time() < deadline:
            time.sleep(45)
            rc_p, out_p = run_wsl(f"{COLAB} exec -s {SESSION} --timeout 40 -f '{to_wsl(poll_py)}'", timeout=55, check=False)
            if rc_p != 0 or "POLL_STATUS=" not in out_p:
                consec_err += 1
                print(f"[POLL-WARN] rc={rc_p} consec_err={consec_err}/4", flush=True)
                if consec_err >= 4:
                    print("[POLL-ABORT] 4 consecutive poll errors; downloading & stopping VM!", flush=True)
                    break
                continue
            consec_err = 0
            if "POLL_STATUS=done " in out_p:
                print("[WATCHDOG] Remote Round 6 finished cleanly!", flush=True)
                break
            if "POLL_STATUS=failed " in out_p or "POLL_STATUS=exception " in out_p:
                print("[WATCHDOG] Remote Round 6 reported failure/exception; downloading logs & stopping VM!", flush=True)
                break
            if "ALIVE=False" in out_p and "POLL_STATUS=starting" not in out_p:
                print("[WATCHDOG] Background PID exited; downloading outputs & stopping VM!", flush=True)
                break
    finally:
        if session_created:
            print("\n=== [FINALLY] Packing Round 6 outputs, downloading, and stopping Colab VM ===", flush=True)
            try:
                pack_py = STAGE_DIR / "remote_pack_r6.py"
                pack_py.write_text(
                    "import shutil, tarfile\n"
                    "from pathlib import Path\n"
                    "out = Path('/content/r6_out')\n"
                    "out.mkdir(parents=True, exist_ok=True)\n"
                    "if Path('/content/r6_master.log').exists():\n"
                    "    shutil.copy('/content/r6_master.log', out / 'r6_master.log')\n"
                    "with tarfile.open('/content/r6_out.tar.gz', 'w:gz') as tf:\n"
                    "    tf.add(out, arcname='r6_out')\n"
                    "print('[PACKED]', Path('/content/r6_out.tar.gz').stat().st_size, 'bytes', flush=True)\n",
                    encoding="utf-8",
                )
                run_wsl(f"{COLAB} exec -s {SESSION} --timeout 90 -f '{to_wsl(pack_py)}'", timeout=110, check=False)
                local_tar = OUT_LOCAL / "r6_out.tar.gz"
                run_wsl(f"{COLAB} download -s {SESSION} /content/r6_out.tar.gz '{to_wsl(local_tar)}'", timeout=180, check=False)
                if local_tar.exists() and local_tar.stat().st_size > 100:
                    with tarfile.open(local_tar, "r:gz") as tf:
                        tf.extractall(OUT_LOCAL)
                    print(f"[DOWNLOAD-OK] Extracted to {OUT_LOCAL / 'r6_out'}", flush=True)
            except Exception as e_dl:
                print(f"[FINALLY-DOWNLOAD-WARN] {e_dl}", flush=True)

            run_wsl(f"{COLAB} stop -s {SESSION}", timeout=60, check=False)
            _, post_out = run_wsl(f"{COLAB} sessions && {COLAB} usage", timeout=45, check=False)
            cu_after = parse_balance(post_out)
            if cu_before is not None and cu_after is not None:
                print(f"[CU-DELTA] before={cu_before:.2f} -> after={cu_after:.2f} | spent={cu_before - cu_after:.2f} CU", flush=True)
        summary_ok = (OUT_LOCAL / "r6_out" / "round6_colab_summary.json").exists()
        print(f"=== [ORCHESTRATOR DONE] elapsed={time.time() - t0:.1f}s | summary_ok={summary_ok} ===", flush=True)
        if not summary_ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
