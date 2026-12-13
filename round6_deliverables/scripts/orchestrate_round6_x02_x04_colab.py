"""
Bulletproof Local CPU-Only Orchestrator for Round 6 X02 + X04 on 1 Colab Pro Session (A100 -> L4).
Reuses existing r5_inputs_small.tar.gz & c1_track_a_best.pt already on Google Drive,
pushes tiny r6_x02_x04_delta.tar.gz (~1.5 MB) to Drive via Google Drive REST API (using rclone token!),
runs detached worker with 45s polling, downloads outputs, and UNCONDITIONALLY stops VM (0 active sessions).
"""
from __future__ import annotations

import base64
import configparser
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
C2_DIR = BASE / "c2_c3_final_on_c1"
R5_STAGE = C2_DIR / "round5_outputs" / "_stage_upload"
R6 = BASE / "round6_deliverables"
X04_DIR = R6 / "x04_confirmatory"
OUT_LOCAL = R6 / "colab_x02_x04_outputs"
STAGE_DIR = OUT_LOCAL / "_stage_upload"
STAGE_DIR.mkdir(parents=True, exist_ok=True)

SESSION = "r6_x02_x04"
COLAB = "~/.local/bin/colab"
RCLONE_CONF = Path(r"C:\Users\atlan\.rclone\rclone.conf")
EXPECTED_CKPT_SHA256 = "93a8eb7deae93e10fef791d2feeaeaf5d09d886fe4ffd160b1fea7405c1520a1"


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
        out = (e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))
        if out:
            print(out, end="" if out.endswith("\n") else "\n", flush=True)
        if check:
            raise RuntimeError(f"WSL cmd timed out after {timeout}s: {cmd}")
        return 124, out


def parse_balance(usage_text: str) -> float | None:
    m = re.search(r"Current balance:\s*([0-9.]+)\s*compute units", usage_text)
    return float(m.group(1)) if m else None


def get_gdrive_access_token() -> str:
    cfg = configparser.ConfigParser()
    cfg.read_string(RCLONE_CONF.read_text(encoding="utf-8"))
    sec = cfg["gdrive"]
    tok = json.loads(sec["token"])
    req = urllib.request.Request(
        "https://oauth2.googleapis.com/token",
        data=urllib.parse.urlencode({
            "client_id": sec.get("client_id", ""),
            "client_secret": sec.get("client_secret", ""),
            "refresh_token": tok["refresh_token"],
            "grant_type": "refresh_token",
        }).encode(),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())["access_token"]


def gdrive_upload_file(access_token: str, local_path: Path, remote_name: str) -> str:
    boundary = "===NHOM16_R6_UPLOAD==="
    meta = json.dumps({"name": remote_name}).encode("utf-8")
    data = local_path.read_bytes()
    body = (
        f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode()
        + meta
        + f"\r\n--{boundary}\r\nContent-Type: application/gzip\r\n\r\n".encode()
        + data
        + f"\r\n--{boundary}--\r\n".encode()
    )
    req = urllib.request.Request(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name,size",
        data=body,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": f"multipart/related; boundary={boundary}",
            "Content-Length": str(len(body)),
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        resp = json.loads(r.read().decode())
    print(f"[GDRIVE-UP] Uploaded {remote_name} ({len(data)/1e6:.2f} MB) -> id={resp['id']}", flush=True)
    return resp["id"]


def main():
    t0 = time.time()
    ckpt_sha = sha256_file(BASE / "c1_outputs" / "c1_track_a_best.pt")
    assert ckpt_sha == EXPECTED_CKPT_SHA256

    # Build self-contained inputs tarball (~25-30 MB; pulls 1.1 GB c1_track_a_best.pt directly from Drive!)
    inputs_tar = STAGE_DIR / "r6_x02_x04_inputs.tar.gz"
    pack_items = [
        (C2_DIR / "run_phase1_colab_a100.py", "run_phase1_colab_a100.py"),
        (C2_DIR / "round5_v25_sanitizer.py", "round5_v25_sanitizer.py"),
        (C2_DIR / "round4d_phase0_audit" / "phase0_dev_gate_model.pkl", "phase0_dev_gate_model.pkl"),
        (BASE / "c1_outputs" / "c1_track_a_test_preds_for_c2.parquet", "c1_track_a_test_preds_for_c2.parquet"),
        (C2_DIR / "round4d_a100_outputs" / "r4d_outputs" / "qwen_final_test_preds.parquet", "qwen_final_test_preds.parquet"),
        (R6 / "scripts" / "run_round6_x02_x04_colab.py", "run_round6_x02_x04_colab.py"),
        (X04_DIR / "x04_ephishllm_locked_sample.parquet", "x04_ephishllm_locked_sample.parquet"),
        (X04_DIR / "X04_confirmatory_protocol_lock.json", "X04_confirmatory_protocol_lock.json"),
    ]
    for src_p, _ in pack_items:
        assert src_p.exists(), f"Missing pack input: {src_p}"
    with tarfile.open(inputs_tar, "w:gz") as tf:
        for src_p, arc in pack_items:
            tf.add(src_p, arcname=arc)
    inputs_sha = sha256_file(inputs_tar)
    print(f"[STAGE] Built {inputs_tar.name} ({inputs_tar.stat().st_size/1e6:.2f} MB, sha256={inputs_sha[:16]}...)", flush=True)

    # Upload inputs tarball to Google Drive (so Colab pulls both inputs + 1.1 GB ckpt inside Google datacenter!)
    access_token = get_gdrive_access_token()
    inputs_file_id = gdrive_upload_file(access_token, inputs_tar, "r6_x02_x04_inputs.tar.gz")
    rclone_b64 = base64.b64encode(RCLONE_CONF.read_bytes()).decode("ascii")

    _, pre_out = run_wsl(f"{COLAB} sessions && {COLAB} usage", timeout=45, check=False)
    if SESSION in pre_out:
        raise RuntimeError(f"Session '{SESSION}' already exists! Stop it first.")
    cu_before = parse_balance(pre_out)
    print(f"[PRE] Balance before run: {cu_before} CU", flush=True)

    ping_py = STAGE_DIR / "remote_ping_r6.py"
    ping_py.write_text("import torch; print('COLAB_PING_OK', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_GPU', flush=True)\n", encoding="utf-8")

    worker_src = (
        "import base64, configparser, hashlib, json, os, subprocess, sys, tarfile, time, urllib.parse, urllib.request\n"
        "from pathlib import Path\n"
        "in_dir = Path('/content/r6_inputs')\n"
        "out_dir = Path('/content/r6_out')\n"
        "in_dir.mkdir(parents=True, exist_ok=True)\n"
        "out_dir.mkdir(parents=True, exist_ok=True)\n"
        "status_p = Path('/content/r6_status.json')\n"
        "def set_status(st, extra=None):\n"
        "    status_p.write_text(json.dumps({'status': st, 'ts': round(time.time(), 1), **(extra or {})}), encoding='utf-8')\n"
        "def gdrive_dl_id(tok, fid, dst, exp_sha, label):\n"
        "    t_s = time.time()\n"
        "    h = hashlib.sha256()\n"
        "    with urllib.request.urlopen(urllib.request.Request(f'https://www.googleapis.com/drive/v3/files/{fid}?alt=media', headers={'Authorization': f'Bearer {tok}'}), timeout=300) as r, dst.open('wb') as f:\n"
        "        while True:\n"
        "            ch = r.read(4*1024*1024)\n"
        "            if not ch: break\n"
        "            h.update(ch); f.write(ch)\n"
        "    dig = h.hexdigest()\n"
        "    assert dig == exp_sha, f'SHA mismatch {label}: {dig} != {exp_sha}'\n"
        "    print(f'[GDRIVE OK] {label} ({dst.stat().st_size/1e6:.2f} MB) in {time.time()-t_s:.1f}s', flush=True)\n"
        "def gdrive_dl_name(tok, fname, dst, exp_sha):\n"
        "    qs = urllib.parse.urlencode({'q': f\"name = '{fname}' and trashed = false\", 'fields': 'files(id,name)', 'orderBy': 'modifiedTime desc'})\n"
        "    with urllib.request.urlopen(urllib.request.Request(f'https://www.googleapis.com/drive/v3/files?{qs}', headers={'Authorization': f'Bearer {tok}'}), timeout=30) as r:\n"
        "        files = json.loads(r.read().decode()).get('files', [])\n"
        "    assert files, f'{fname} missing on Drive!'\n"
        "    gdrive_dl_id(tok, files[0]['id'], dst, exp_sha, fname)\n"
        "try:\n"
        "    set_status('gdrive_pull')\n"
        f"    cfg_txt = base64.b64decode('{rclone_b64}').decode('utf-8')\n"
        "    cfg = configparser.ConfigParser(); cfg.read_string(cfg_txt)\n"
        "    sec = cfg['gdrive']; tok = json.loads(sec['token'])\n"
        "    tok_req = urllib.request.Request('https://oauth2.googleapis.com/token', data=urllib.parse.urlencode({'client_id': sec.get('client_id',''), 'client_secret': sec.get('client_secret',''), 'refresh_token': tok['refresh_token'], 'grant_type': 'refresh_token'}).encode(), method='POST')\n"
        "    with urllib.request.urlopen(tok_req, timeout=30) as r:\n"
        "        access_token = json.loads(r.read().decode())['access_token']\n"
        f"    gdrive_dl_id(access_token, '{inputs_file_id}', Path('/content/r6_x02_x04_inputs.tar.gz'), '{inputs_sha}', 'r6_x02_x04_inputs.tar.gz')\n"
        "    with tarfile.open('/content/r6_x02_x04_inputs.tar.gz', 'r:gz') as tf: tf.extractall(in_dir)\n"
        f"    gdrive_dl_name(access_token, 'c1_track_a_best.pt', in_dir / 'c1_track_a_best.pt', '{ckpt_sha}')\n"
        "    set_status('pip_install')\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers>=5.10.0', 'bitsandbytes', 'accelerate', 'sentencepiece', 'protobuf'])\n"
        "    set_status('running_r6')\n"
        "    env = os.environ.copy(); env['R6_IN_DIR'] = str(in_dir); env['R6_OUT_DIR'] = str(out_dir); env['PYTHONUNBUFFERED'] = '1'\n"
        "    with (out_dir / 'r6_colab_run.log').open('w', encoding='utf-8') as lf:\n"
        "        proc = subprocess.Popen([sys.executable, '-u', str(in_dir / 'run_round6_x02_x04_colab.py')], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
        "        for ln in proc.stdout:\n"
        "            print(ln, end='', flush=True); lf.write(ln); lf.flush()\n"
        "        rc = proc.wait()\n"
        "    set_status('done' if rc == 0 else 'failed', {'rc': rc})\n"
        "except Exception as e:\n"
        "    import traceback; traceback.print_exc()\n"
        "    set_status('exception', {'error': repr(e)})\n"
    )
    worker_b64 = base64.b64encode(worker_src.encode("utf-8")).decode("ascii")
    launcher_py = STAGE_DIR / "remote_launch_r6.py"
    launcher_py.write_text(
        "import base64, subprocess, sys\nfrom pathlib import Path\n"
        f"Path('/content/r6_bg_driver.py').write_bytes(base64.b64decode('{worker_b64}'))\n"
        "lf = open('/content/r6_master.log', 'w', encoding='utf-8')\n"
        "p = subprocess.Popen([sys.executable, '-u', '/content/r6_bg_driver.py'], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "Path('/content/r6_bg.pid').write_text(str(p.pid), encoding='utf-8')\n"
        "print(f'DETACHED_LAUNCH_OK pid={p.pid}', flush=True)\n",
        encoding="utf-8",
    )

    poll_py = STAGE_DIR / "remote_poll_r6.py"
    poll_py.write_text(
        "import json, os\nfrom pathlib import Path\n"
        "st = json.loads(Path('/content/r6_status.json').read_text()) if Path('/content/r6_status.json').exists() else {'status': 'starting'}\n"
        "pid = int(Path('/content/r6_bg.pid').read_text().strip()) if Path('/content/r6_bg.pid').exists() else -1\n"
        "alive = False\n"
        "if pid > 0:\n"
        "    try:\n        os.kill(pid, 0); alive = True\n    except OSError:\n        alive = False\n"
        "lines = Path('/content/r6_master.log').read_text(encoding='utf-8', errors='replace').splitlines() if Path('/content/r6_master.log').exists() else []\n"
        "print(f'POLL_STATUS={st.get(\"status\")} ALIVE={alive} LINES={len(lines)} EXTRA={st}', flush=True)\n"
        "for ln in lines[-8:]:\n    print('  |', ln, flush=True)\n",
        encoding="utf-8",
    )

    session_created = False
    chosen_gpu = None
    try:
        for round_idx in range(1, 5):
            for gpu_try in ("A100", "L4"):
                print(f"[ALLOC round={round_idx}/4] Requesting Colab GPU={gpu_try}...", flush=True)
                rc_new, _ = run_wsl(f"COLAB_CLI_RETRIES=2 COLAB_CLI_RETRY_BACKOFF=5 {COLAB} new -s {SESSION} --gpu {gpu_try}", timeout=150, check=False)
                if rc_new != 0:
                    continue
                session_created = True
                chosen_gpu = gpu_try
                rc_ping, ping_out = run_wsl(f"{COLAB} exec -s {SESSION} --timeout 35 -f '{to_wsl(ping_py)}'", timeout=50, check=False)
                if rc_ping == 0 and "COLAB_PING_OK" in ping_out:
                    print(f"[HEALTH-OK] GPU={chosen_gpu} kernel responsive!", flush=True)
                    break
                print(f"[HEALTH-FAIL] GPU={chosen_gpu} wedged; stopping immediately!", flush=True)
                run_wsl(f"{COLAB} stop -s {SESSION}", timeout=45, check=False)
                session_created = False
                chosen_gpu = None
            if session_created:
                break
            time.sleep(20)
        if not session_created:
            raise RuntimeError("Could not allocate healthy A100 or L4 VM on Colab!")

        launched = False
        for att in range(1, 4):
            rc_l, out_l = run_wsl(f"{COLAB} exec -s {SESSION} --timeout 45 -f '{to_wsl(launcher_py)}'", timeout=60, check=False)
            if rc_l == 0 and "DETACHED_LAUNCH_OK" in out_l:
                launched = True
                break
            time.sleep(5)
        if not launched:
            raise RuntimeError("Failed to launch detached Round 6 worker!")

        # Poll every 45s, hard cap 55 min
        deadline = time.time() + 3300
        consec_err = 0
        while time.time() < deadline:
            time.sleep(45)
            rc_p, out_p = run_wsl(f"{COLAB} exec -s {SESSION} --timeout 40 -f '{to_wsl(poll_py)}'", timeout=55, check=False)
            if rc_p != 0 or "POLL_STATUS=" not in out_p:
                consec_err += 1
                if consec_err >= 4:
                    break
                continue
            consec_err = 0
            if "POLL_STATUS=done " in out_p:
                print("[WATCHDOG] Remote Round 6 X02+X04 finished cleanly!", flush=True)
                break
            if "POLL_STATUS=failed " in out_p or "POLL_STATUS=exception " in out_p:
                print("[WATCHDOG] Remote Round 6 reported failure; downloading logs & stopping VM!", flush=True)
                break
            if "ALIVE=False" in out_p and "POLL_STATUS=starting" not in out_p:
                print("[WATCHDOG] Background PID exited; downloading outputs & stopping VM!", flush=True)
                break
    finally:
        if session_created:
            print("\n=== [FINALLY] Packing outputs, downloading, and stopping Colab VM ===", flush=True)
            try:
                pack_py = STAGE_DIR / "remote_pack_r6.py"
                pack_py.write_text(
                    "import shutil, tarfile\nfrom pathlib import Path\n"
                    "out = Path('/content/r6_out'); out.mkdir(parents=True, exist_ok=True)\n"
                    "if Path('/content/r6_master.log').exists(): shutil.copy('/content/r6_master.log', out / 'r6_master.log')\n"
                    "with tarfile.open('/content/r6_out.tar.gz', 'w:gz') as tf: tf.add(out, arcname='r6_out')\n"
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

        summary_ok = (OUT_LOCAL / "r6_out" / "round6_x02_x04_colab_summary.json").exists()
        print(f"=== [ORCHESTRATOR DONE] elapsed={time.time() - t0:.1f}s | summary_ok={summary_ok} ===", flush=True)
        if not summary_ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
