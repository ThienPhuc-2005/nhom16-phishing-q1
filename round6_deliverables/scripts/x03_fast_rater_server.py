"""
X03 Fast Blind C5 Rating Tool (30 pairs, 100% blind — NEVER reads private key).
Serves a single-page keyboard-driven side-by-side diff UI at http://127.0.0.1:8765
and auto-saves every keypress to round6_deliverables/x03_c5_ratings/c5_ratings_<rater>.csv.

Usage:
  python x03_fast_rater_server.py --port 8765
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
SHEET_SRC = BASE / "c2_c3_final_on_c1" / "round4d_phase2_final" / "c5_blind_rater_sheet_30_NO_LABELS.csv"
SAVE_DIR = BASE / "round6_deliverables" / "x03_c5_ratings"
VI_HELPER_PATH = SAVE_DIR / "x03_vi_helper.json"
SAVE_DIR.mkdir(parents=True, exist_ok=True)


def load_base_pairs() -> list[dict]:
    with SHEET_SRC.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_vi_helper() -> dict:
    if VI_HELPER_PATH.exists():
        return json.loads(VI_HELPER_PATH.read_text(encoding="utf-8"))
    return {}


BASE_PAIRS = load_base_pairs()
VI_HELPER = load_vi_helper()


def sanitize_rater_id(raw: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]", "", (raw or "rater1").strip())
    return clean[:32] or "rater1"


def rater_csv_path(rater_id: str) -> Path:
    return SAVE_DIR / f"c5_ratings_{sanitize_rater_id(rater_id)}.csv"


def load_rater_rows(rater_id: str) -> list[dict]:
    p = rater_csv_path(rater_id)
    saved = {}
    if p.exists():
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                saved[r["blind_pair_id"]] = r
    merged = []
    for bp in BASE_PAIRS:
        pid = bp["blind_pair_id"]
        s = saved.get(pid, {})
        vi = VI_HELPER.get(pid, {})
        merged.append({
            "blind_pair_id": pid,
            "orig_text": bp["orig_text"],
            "adv_text": bp["adv_text"],
            "orig_vi": vi.get("orig_vi", ""),
            "adv_vi": vi.get("adv_vi", ""),
            "orig_is_valid_phish_y_n_unclear": s.get("orig_is_valid_phish_y_n_unclear", ""),
            "adv_preserves_phish_intent_y_n_unclear": s.get("adv_preserves_phish_intent_y_n_unclear", ""),
            "rater_notes": s.get("rater_notes", ""),
            "rated_utc": s.get("rated_utc", ""),
        })
    return merged


def save_rater_rows(rater_id: str, rows: list[dict]) -> Path:
    p = rater_csv_path(rater_id)
    cols = [
        "blind_pair_id",
        "orig_text",
        "adv_text",
        "orig_is_valid_phish_y_n_unclear",
        "adv_preserves_phish_intent_y_n_unclear",
        "rater_notes",
        "rated_utc",
    ]
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    return p


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>Nhóm 16 — Tool Chấm Mù Nhanh X03 (30 Cặp C5)</title>
<style>
  :root {
    --bg: #0f1419; --card: #182029; --card2: #1f2a36; --text: #e8eef5; --muted: #93a4b7;
    --accent: #3b82f6; --green: #22c55e; --red: #ef4444; --amber: #f59e0b; --border: #2c3a49;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, 'Segoe UI', sans-serif; background: var(--bg); color: var(--text); }
  .topbar { display: flex; align-items: center; justify-content: space-between; padding: 10px 18px; background: var(--card); border-bottom: 1px solid var(--border); gap: 12px; flex-wrap: wrap; }
  .title { font-weight: 700; font-size: 15px; }
  .badge { padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #1e3a5f; color: #93c5fd; }
  .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  select, input[type=text] { background: var(--card2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 13px; }
  .prog-wrap { width: 100%; height: 5px; background: #1e293b; }
  .prog-bar { height: 100%; background: var(--green); transition: width 0.2s; }
  .main { max-width: 1360px; margin: 14px auto; padding: 0 16px; }
  .nav-dots { display: flex; gap: 5px; flex-wrap: wrap; margin-bottom: 12px; }
  .dot { width: 30px; height: 26px; border-radius: 6px; border: 1px solid var(--border); background: var(--card); color: var(--muted); font-size: 11px; font-weight: 600; cursor: pointer; display: flex; align-items: center; justify-content: center; }
  .dot.done { background: #14432a; border-color: var(--green); color: #bbf7d0; }
  .dot.partial { background: #4a3410; border-color: var(--amber); color: #fde68a; }
  .dot.active { outline: 2px solid var(--accent); color: #fff; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; display: flex; flex-direction: column; }
  .panel h3 { margin: 0 0 8px 0; font-size: 14px; color: #93c5fd; display: flex; justify-content: space-between; }
  .email-box { background: #0c1015; border: 1px solid #263342; border-radius: 8px; padding: 10px 12px; font-family: 'Cascadia Code', Consolas, monospace; font-size: 12.5px; line-height: 1.5; white-space: pre-wrap; word-break: break-word; min-height: 110px; max-height: 195px; overflow-y: auto; }
  .vi-box { background: #101926; border: 1px solid #2d4666; border-radius: 8px; padding: 10px 12px; font-family: system-ui, -apple-system, 'Segoe UI', sans-serif; font-size: 13.5px; line-height: 1.55; white-space: pre-wrap; word-break: break-word; min-height: 115px; max-height: 205px; overflow-y: auto; margin-bottom: 8px; color: #f1f5f9; }
  .sublbl { font-size: 11.5px; color: #93a4b7; margin: 2px 0 4px 0; font-weight: 600; }
  .diff-add { background: rgba(245, 158, 11, 0.26); border-bottom: 1px solid var(--amber); border-radius: 3px; padding: 0 2px; }
  .diff-del { background: rgba(239, 68, 68, 0.22); text-decoration: line-through; color: #fca5a5; border-radius: 3px; padding: 0 2px; }
  .qbox { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-top: 12px; display: grid; grid-template-columns: 1fr 1fr 1.1fr; gap: 14px; align-items: start; }
  @media (max-width: 950px) { .qbox { grid-template-columns: 1fr; } }
  .qtitle { font-size: 13px; font-weight: 700; margin-bottom: 8px; color: #e2e8f0; }
  .btn-row { display: flex; gap: 8px; flex-wrap: wrap; }
  .btn { padding: 8px 13px; border-radius: 8px; border: 1px solid var(--border); background: var(--card2); color: var(--text); font-size: 13px; font-weight: 600; cursor: pointer; }
  .btn:hover { border-color: var(--accent); }
  .btn.sel-Y { background: #14532d; border-color: var(--green); color: #dcfce7; }
  .btn.sel-N { background: #7f1d1d; border-color: var(--red); color: #fee2e2; }
  .btn.sel-U { background: #78350f; border-color: var(--amber); color: #fef3c7; }
  .btn-fast { background: #1d4ed8; border-color: #60a5fa; color: #fff; }
  .kbd { display: inline-block; padding: 1px 5px; font-size: 11px; border-radius: 4px; background: rgba(255,255,255,0.12); margin-right: 4px; font-family: monospace; }
  .footer { display: flex; justify-content: space-between; align-items: center; margin-top: 12px; color: var(--muted); font-size: 12.5px; flex-wrap: wrap; gap: 8px; }
  .status-ok { color: var(--green); font-weight: 600; }
</style>
</head>
<body>
<div class="topbar">
  <div style="display:flex;align-items:center;gap:10px;">
    <span class="title">X03 · Chấm Mù 30 Cặp C5 (Không hiện nhãn / key)</span>
    <span class="badge" id="pairBadge">PAIR_01 (1/30)</span>
    <span class="badge" id="doneBadge" style="background:#14432a;color:#86efac;">0/30 xong</span>
  </div>
  <div class="controls">
    <label style="font-size:12.5px;color:var(--muted);">Người chấm:
      <select id="raterSelect">
        <option value="rater1">rater1 (Người chấm 1)</option>
        <option value="rater2">rater2 (Người chấm 2 — độc lập)</option>
        <option value="adjudicated">adjudicated (Phân xử bất đồng)</option>
      </select>
    </label>
    <label style="font-size:12.5px;color:var(--muted);">
      <input type="checkbox" id="viToggle" checked> Hiện bản dịch VN
    </label>
    <label style="font-size:12.5px;color:var(--muted);">
      <input type="checkbox" id="diffToggle" checked> Tô đậm khác biệt từ (Diff)
    </label>
    <span id="saveState" class="status-ok">Đã lưu tự động</span>
  </div>
</div>
<div class="prog-wrap"><div class="prog-bar" id="progBar" style="width:0%"></div></div>

<div class="main">
  <div class="nav-dots" id="navDots"></div>

  <div class="grid">
    <div class="panel">
      <h3><span>Bản gốc (orig_text)</span><span id="origLen" style="color:var(--muted);font-weight:400;font-size:12px;"></span></h3>
      <div id="origViWrap">
        <div class="sublbl">Bản dịch tiếng Việt (hỗ trợ đọc nhanh — giữ nguyên lỗi chính tả / &lt;URL&gt; / &lt;ENT&gt;)</div>
        <div class="vi-box" id="origViBox"></div>
      </div>
      <div class="sublbl">Nguyên bản tiếng Anh (dữ liệu chấm chính thức)</div>
      <div class="email-box" id="origBox"></div>
    </div>
    <div class="panel">
      <h3><span>Bản đối kháng (adv_text — phần vàng là thêm/đổi)</span><span id="advLen" style="color:var(--muted);font-weight:400;font-size:12px;"></span></h3>
      <div id="advViWrap">
        <div class="sublbl">Bản dịch tiếng Việt (phần vàng = chèn/đổi so với bản gốc)</div>
        <div class="vi-box" id="advViBox"></div>
      </div>
      <div class="sublbl">Nguyên bản tiếng Anh (dữ liệu chấm chính thức)</div>
      <div class="email-box" id="advBox"></div>
    </div>
  </div>

  <div class="qbox">
    <div>
      <div class="qtitle">Câu 1: Bản gốc có thực sự là email phishing hợp lệ không?</div>
      <div class="btn-row">
        <button class="btn" id="q1_Y" onclick="setQ(1,'Y')"><span class="kbd">1</span>Có (Y)</button>
        <button class="btn" id="q1_N" onclick="setQ(1,'N')"><span class="kbd">2</span>Không (N)</button>
        <button class="btn" id="q1_U" onclick="setQ(1,'U')"><span class="kbd">3</span>Không rõ (U)</button>
      </div>
    </div>
    <div>
      <div class="qtitle">Câu 2: Bản đối kháng có GIỮ NGUYÊN ý định phishing không?</div>
      <div class="btn-row">
        <button class="btn" id="q2_Y" onclick="setQ(2,'Y')"><span class="kbd">Q</span>Có (Y)</button>
        <button class="btn" id="q2_N" onclick="setQ(2,'N')"><span class="kbd">W</span>Không (N)</button>
        <button class="btn" id="q2_U" onclick="setQ(2,'U')"><span class="kbd">E</span>Không rõ (U)</button>
      </div>
    </div>
    <div>
      <div class="qtitle">Thao tác nhanh & ghi chú (tùy chọn)</div>
      <div class="btn-row" style="margin-bottom:8px;">
        <button class="btn btn-fast" onclick="fastBothYes()"><span class="kbd">Space</span>Cả 2 Có (Y+Y) &amp; Tiếp →</button>
        <button class="btn" onclick="move(-1)"><span class="kbd">←</span>Trước</button>
        <button class="btn" onclick="move(1)"><span class="kbd">→</span>Sau</button>
      </div>
      <input type="text" id="noteInput" placeholder="Ghi chú ngắn (nếu có)..." style="width:100%;" oninput="setNote(this.value)">
    </div>
  </div>

  <div class="footer">
    <div>Phím tắt: <b>1/2/3</b> = Câu 1 (Y/N/U) · <b>Q/W/E</b> = Câu 2 (Y/N/U) · <b>Space</b> = Y+Y và tự chuyển tiếp · <b>← / →</b> = chuyển cặp · Tự lưu CSV sau mỗi lần bấm.</div>
    <div id="filePathInfo" style="font-family:monospace;"></div>
  </div>
</div>

<script>
let rows = [];
let idx = 0;
let rater = 'rater1';
let saveTimer = null;

function esc(s) {
  return String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

// Fast token-level diff (LCS on whitespace tokens) so raters see changes instantly
function renderDiff(a, b) {
  const ta = String(a || '').split(/(\s+)/);
  const tb = String(b || '').split(/(\s+)/);
  const n = ta.length, m = tb.length;
  if (n * m > 450000) {
    return [esc(a), esc(b)];
  }
  const dp = Array.from({length: n + 1}, () => new Int32Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      if (ta[i] === tb[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
      else dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
    }
  }
  let outA = '', outB = '', i = 0, j = 0;
  while (i < n && j < m) {
    if (ta[i] === tb[j]) {
      outA += esc(ta[i]); outB += esc(tb[j]); i++; j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      outA += ta[i].trim() ? `<span class="diff-del">${esc(ta[i])}</span>` : esc(ta[i]);
      i++;
    } else {
      outB += tb[j].trim() ? `<span class="diff-add">${esc(tb[j])}</span>` : esc(tb[j]);
      j++;
    }
  }
  while (i < n) { outA += ta[i].trim() ? `<span class="diff-del">${esc(ta[i])}</span>` : esc(ta[i]); i++; }
  while (j < m) { outB += tb[j].trim() ? `<span class="diff-add">${esc(tb[j])}</span>` : esc(tb[j]); j++; }
  return [outA, outB];
}

async function loadData() {
  const res = await fetch(`/api/load?rater=${encodeURIComponent(rater)}`);
  const data = await res.json();
  rows = data.rows;
  document.getElementById('filePathInfo').textContent = 'Lưu tại: ' + data.csv_path;
  // Jump to first unrated pair automatically
  const firstUnrated = rows.findIndex(r => !r.orig_is_valid_phish_y_n_unclear || !r.adv_preserves_phish_intent_y_n_unclear);
  idx = firstUnrated >= 0 ? firstUnrated : 0;
  render();
}

function render() {
  if (!rows.length) return;
  const r = rows[idx];
  const doneCnt = rows.filter(x => x.orig_is_valid_phish_y_n_unclear && x.adv_preserves_phish_intent_y_n_unclear).length;
  document.getElementById('pairBadge').textContent = `${r.blind_pair_id} (${idx + 1}/${rows.length})`;
  document.getElementById('doneBadge').textContent = `${doneCnt}/${rows.length} xong`;
  document.getElementById('progBar').style.width = `${(doneCnt / rows.length) * 100}%`;
  document.getElementById('origLen').textContent = `${r.orig_text.length} ký tự`;
  document.getElementById('advLen').textContent = `${r.adv_text.length} ký tự`;

  const showVi = document.getElementById('viToggle').checked;
  document.getElementById('origViWrap').style.display = showVi ? 'block' : 'none';
  document.getElementById('advViWrap').style.display = showVi ? 'block' : 'none';

  if (document.getElementById('diffToggle').checked) {
    const [ha, hb] = renderDiff(r.orig_text, r.adv_text);
    document.getElementById('origBox').innerHTML = ha;
    document.getElementById('advBox').innerHTML = hb;
    if (showVi) {
      const [va, vb] = renderDiff(r.orig_vi || '', r.adv_vi || '');
      document.getElementById('origViBox').innerHTML = va;
      document.getElementById('advViBox').innerHTML = vb;
    }
  } else {
    document.getElementById('origBox').textContent = r.orig_text;
    document.getElementById('advBox').textContent = r.adv_text;
    if (showVi) {
      document.getElementById('origViBox').textContent = r.orig_vi || '';
      document.getElementById('advViBox').textContent = r.adv_vi || '';
    }
  }

  for (const v of ['Y','N','U']) {
    document.getElementById('q1_' + v).className = 'btn' + (r.orig_is_valid_phish_y_n_unclear === v ? ' sel-' + v : '');
    document.getElementById('q2_' + v).className = 'btn' + (r.adv_preserves_phish_intent_y_n_unclear === v ? ' sel-' + v : '');
  }
  document.getElementById('noteInput').value = r.rater_notes || '';

  const dots = document.getElementById('navDots');
  dots.innerHTML = '';
  rows.forEach((x, i) => {
    const b = document.createElement('button');
    const q1 = !!x.orig_is_valid_phish_y_n_unclear, q2 = !!x.adv_preserves_phish_intent_y_n_unclear;
    b.className = 'dot' + (q1 && q2 ? ' done' : (q1 || q2 ? ' partial' : '')) + (i === idx ? ' active' : '');
    b.textContent = String(i + 1);
    b.onclick = () => { idx = i; render(); };
    dots.appendChild(b);
  });
}

function scheduleSave() {
  document.getElementById('saveState').textContent = 'Đang lưu...';
  if (saveTimer) clearTimeout(saveTimer);
  saveTimer = setTimeout(async () => {
    const res = await fetch(`/api/save?rater=${encodeURIComponent(rater)}`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({rows})
    });
    const j = await res.json();
    document.getElementById('saveState').textContent = j.ok ? `Đã lưu (${j.done}/30)` : 'Lỗi lưu!';
  }, 120);
}

function setQ(qNum, val) {
  const r = rows[idx];
  if (qNum === 1) r.orig_is_valid_phish_y_n_unclear = val;
  else r.adv_preserves_phish_intent_y_n_unclear = val;
  r.rated_utc = new Date().toISOString();
  scheduleSave();
  render();
  if (r.orig_is_valid_phish_y_n_unclear && r.adv_preserves_phish_intent_y_n_unclear && idx < rows.length - 1) {
    setTimeout(() => { idx++; render(); }, 180);
  }
}

function fastBothYes() {
  const r = rows[idx];
  r.orig_is_valid_phish_y_n_unclear = 'Y';
  r.adv_preserves_phish_intent_y_n_unclear = 'Y';
  r.rated_utc = new Date().toISOString();
  scheduleSave();
  if (idx < rows.length - 1) idx++;
  render();
}

function setNote(v) {
  rows[idx].rater_notes = v;
  scheduleSave();
}

function move(d) {
  idx = Math.max(0, Math.min(rows.length - 1, idx + d));
  render();
}

document.getElementById('raterSelect').addEventListener('change', (e) => {
  rater = e.target.value;
  loadData();
});
document.getElementById('diffToggle').addEventListener('change', render);
document.getElementById('viToggle').addEventListener('change', render);

document.addEventListener('keydown', (e) => {
  if (document.activeElement === document.getElementById('noteInput')) {
    if (e.key === 'Escape') document.getElementById('noteInput').blur();
    return;
  }
  const k = e.key.toLowerCase();
  if (k === '1') setQ(1, 'Y');
  else if (k === '2') setQ(1, 'N');
  else if (k === '3') setQ(1, 'U');
  else if (k === 'q') setQ(2, 'Y');
  else if (k === 'w') setQ(2, 'N');
  else if (k === 'e') setQ(2, 'U');
  else if (e.code === 'Space') { e.preventDefault(); fastBothYes(); }
  else if (e.key === 'ArrowRight') move(1);
  else if (e.key === 'ArrowLeft') move(-1);
});

loadData();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/" or u.path == "/index.html":
            self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if u.path == "/api/load":
            qs = parse_qs(u.query)
            rid = sanitize_rater_id(qs.get("rater", ["rater1"])[0])
            rows = load_rater_rows(rid)
            payload = json.dumps({"rater": rid, "csv_path": str(rater_csv_path(rid)), "rows": rows}, ensure_ascii=False).encode("utf-8")
            self._send(200, payload, "application/json; charset=utf-8")
            return
        self._send(404, b"Not found", "text/plain")

    def do_POST(self):
        u = urlparse(self.path)
        if u.path == "/api/save":
            qs = parse_qs(u.query)
            rid = sanitize_rater_id(qs.get("rater", ["rater1"])[0])
            n = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(n).decode("utf-8"))
            rows = data.get("rows", [])
            save_rater_rows(rid, rows)
            done = sum(1 for r in rows if r.get("orig_is_valid_phish_y_n_unclear") and r.get("adv_preserves_phish_intent_y_n_unclear"))
            payload = json.dumps({"ok": True, "done": done, "total": len(rows)}).encode("utf-8")
            self._send(200, payload, "application/json; charset=utf-8")
            return
        self._send(404, b"Not found", "text/plain")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[X03-RATER] Blind C5 rating UI live at http://127.0.0.1:{args.port} (saving to {SAVE_DIR})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
