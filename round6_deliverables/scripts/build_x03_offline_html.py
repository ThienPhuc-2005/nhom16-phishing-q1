"""
Build a single self-contained offline HTML rating tool for X03 (30 blind C5 pairs)
so teammates can double-click and rate in any browser without Python or network setup,
then export c5_ratings_<rater>.csv in the exact schema expected by score_x03_c5_ratings.py.
STRICTLY BLIND: never reads c5_blind_rater_key_PRIVATE.csv.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
SHEET_SRC = BASE / "c2_c3_final_on_c1" / "round4d_phase2_final" / "c5_blind_rater_sheet_30_NO_LABELS.csv"
VI_HELPER_PATH = BASE / "round6_deliverables" / "x03_c5_ratings" / "x03_vi_helper.json"
OUT_HTML = BASE / "round6_deliverables" / "x03_c5_ratings" / "X03_Cham_Mu_30_Cap_C5_Offline.html"


def main() -> None:
    with SHEET_SRC.open("r", encoding="utf-8-sig", newline="") as f:
        raw_pairs = list(csv.DictReader(f))
    vi_map = json.loads(VI_HELPER_PATH.read_text(encoding="utf-8")) if VI_HELPER_PATH.exists() else {}

    embedded = []
    for bp in raw_pairs:
        pid = bp["blind_pair_id"]
        vi = vi_map.get(pid, {})
        embedded.append({
            "blind_pair_id": pid,
            "orig_text": bp["orig_text"],
            "adv_text": bp["adv_text"],
            "orig_vi": vi.get("orig_vi", ""),
            "adv_vi": vi.get("adv_vi", ""),
        })

    # Escape </script> safely inside inline JSON
    data_json = json.dumps(embedded, ensure_ascii=False).replace("</", "<\\/")

    html = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nhóm 16 — Chấm Mù 30 Cặp C5 (Bản Offline Gửi Nhóm)</title>
<style>
  :root {
    --bg: #0f1419; --card: #182029; --card2: #1f2a36; --text: #e8eef5; --muted: #93a4b7;
    --accent: #3b82f6; --green: #22c55e; --red: #ef4444; --amber: #f59e0b; --border: #2c3a49;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, 'Segoe UI', sans-serif; background: var(--bg); color: var(--text); }
  .topbar { display: flex; align-items: center; justify-content: space-between; padding: 10px 18px; background: var(--card); border-bottom: 1px solid var(--border); gap: 10px; flex-wrap: wrap; }
  .title { font-weight: 700; font-size: 15px; }
  .badge { padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #1e3a5f; color: #93c5fd; }
  .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  select, input[type=text] { background: var(--card2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 13px; }
  .prog-wrap { width: 100%; height: 5px; background: #1e293b; }
  .prog-bar { height: 100%; background: var(--green); transition: width 0.2s; }
  .main { max-width: 1360px; margin: 12px auto; padding: 0 16px 24px 16px; }
  .guide { background: #132235; border: 1px solid #2b4c73; border-radius: 8px; padding: 9px 13px; margin-bottom: 10px; font-size: 12.8px; color: #dbeafe; line-height: 1.5; }
  .nav-dots { display: flex; gap: 5px; flex-wrap: wrap; margin-bottom: 10px; }
  .dot { width: 30px; height: 26px; border-radius: 6px; border: 1px solid var(--border); background: var(--card); color: var(--muted); font-size: 11px; font-weight: 600; cursor: pointer; display: flex; align-items: center; justify-content: center; }
  .dot.done { background: #14432a; border-color: var(--green); color: #bbf7d0; }
  .dot.partial { background: #4a3410; border-color: var(--amber); color: #fde68a; }
  .dot.active { outline: 2px solid var(--accent); color: #fff; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; display: flex; flex-direction: column; }
  .panel h3 { margin: 0 0 6px 0; font-size: 14px; color: #93c5fd; display: flex; justify-content: space-between; }
  .email-box { background: #0c1015; border: 1px solid #263342; border-radius: 8px; padding: 10px 12px; font-family: 'Cascadia Code', Consolas, monospace; font-size: 12.5px; line-height: 1.5; white-space: pre-wrap; word-break: break-word; min-height: 105px; max-height: 190px; overflow-y: auto; }
  .vi-box { background: #101926; border: 1px solid #2d4666; border-radius: 8px; padding: 10px 12px; font-family: system-ui, -apple-system, 'Segoe UI', sans-serif; font-size: 13.5px; line-height: 1.55; white-space: pre-wrap; word-break: break-word; min-height: 110px; max-height: 200px; overflow-y: auto; margin-bottom: 8px; color: #f1f5f9; }
  .sublbl { font-size: 11.5px; color: #93a4b7; margin: 2px 0 4px 0; font-weight: 600; }
  .diff-add { background: rgba(245, 158, 11, 0.26); border-bottom: 1px solid var(--amber); border-radius: 3px; padding: 0 2px; }
  .diff-del { background: rgba(239, 68, 68, 0.22); text-decoration: line-through; color: #fca5a5; border-radius: 3px; padding: 0 2px; }
  .qbox { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-top: 12px; display: grid; grid-template-columns: 1fr 1fr 1.2fr; gap: 14px; align-items: start; }
  @media (max-width: 950px) { .qbox { grid-template-columns: 1fr; } }
  .qtitle { font-size: 13px; font-weight: 700; margin-bottom: 8px; color: #e2e8f0; }
  .btn-row { display: flex; gap: 8px; flex-wrap: wrap; }
  .btn { padding: 8px 13px; border-radius: 8px; border: 1px solid var(--border); background: var(--card2); color: var(--text); font-size: 13px; font-weight: 600; cursor: pointer; }
  .btn:hover { border-color: var(--accent); }
  .btn.sel-Y { background: #14532d; border-color: var(--green); color: #dcfce7; }
  .btn.sel-N { background: #7f1d1d; border-color: var(--red); color: #fee2e2; }
  .btn.sel-U { background: #78350f; border-color: var(--amber); color: #fef3c7; }
  .btn-fast { background: #1d4ed8; border-color: #60a5fa; color: #fff; }
  .btn-export { background: #15803d; border-color: #4ade80; color: #fff; padding: 7px 14px; }
  .btn-export.pulse { box-shadow: 0 0 0 3px rgba(74, 222, 128, 0.4); }
  .kbd { display: inline-block; padding: 1px 5px; font-size: 11px; border-radius: 4px; background: rgba(255,255,255,0.12); margin-right: 4px; font-family: monospace; }
  .footer { display: flex; justify-content: space-between; align-items: center; margin-top: 10px; color: var(--muted); font-size: 12.5px; flex-wrap: wrap; gap: 8px; }
  .status-ok { color: var(--green); font-weight: 600; font-size: 12.5px; }
  .banner-done { display: none; margin-bottom: 10px; padding: 11px 14px; border-radius: 8px; background: #14532d; border: 1px solid #4ade80; color: #dcfce7; font-weight: 600; font-size: 13.5px; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
</style>
</head>
<body>
<div class="topbar">
  <div style="display:flex;align-items:center;gap:10px;">
    <span class="title">X03 · Chấm Mù 30 Cặp C5 (Offline)</span>
    <span class="badge" id="pairBadge">PAIR_01 (1/30)</span>
    <span class="badge" id="doneBadge" style="background:#14432a;color:#86efac;">0/30 xong</span>
  </div>
  <div class="controls">
    <label style="font-size:12.5px;color:var(--muted);">Vai trò:
      <select id="raterSelect">
        <option value="rater1">rater1 (Người chấm 1)</option>
        <option value="rater2">rater2 (Người chấm 2 — độc lập)</option>
      </select>
    </label>
    <label style="font-size:12.5px;color:var(--muted);">
      <input type="checkbox" id="viToggle" checked> Bản dịch VN
    </label>
    <label style="font-size:12.5px;color:var(--muted);">
      <input type="checkbox" id="diffToggle" checked> Tô màu Diff
    </label>
    <button class="btn btn-export" id="exportBtn" onclick="exportCSV()">⬇ Tải file CSV kết quả</button>
    <span id="saveState" class="status-ok">Tự lưu trên trình duyệt</span>
  </div>
</div>
<div class="prog-wrap"><div class="prog-bar" id="progBar" style="width:0%"></div></div>

<div class="main">
  <div class="guide">
    <b>Hướng dẫn nhanh (~3–5 phút):</b> Chọn đúng <b>Vai trò</b> (<code>rater1</code> hoặc <code>rater2</code> — hai người chấm <b>không trao đổi trước</b>). Đọc bản gốc bên trái và bản bị sửa bên phải (chữ nền vàng là phần bị chèn/đổi). Trả lời 2 câu: <b>Câu 1</b> = bản gốc có thật sự là email lừa đảo (phishing) hợp lệ không (chuỗi từ rác vô nghĩa / không lừa đảo → chọn Không hoặc Không rõ); <b>Câu 2</b> = bản bên phải có vẫn <b>giữ nguyên ý định lừa đảo</b> không. Xong <b>30/30</b> bấm <b>⬇ Tải file CSV kết quả</b> rồi gửi lại file <code>.csv</code> đó!
  </div>

  <div class="banner-done" id="doneBanner">
    <span>Đã chấm đủ 30/30 cặp! Bấm nút bên phải để tải file CSV rồi gửi lại cho nhóm trưởng.</span>
    <button class="btn btn-export" onclick="exportCSV()">⬇ Tải file c5_ratings_<span id="bannerRater">rater1</span>.csv</button>
  </div>

  <div class="nav-dots" id="navDots"></div>

  <div class="grid">
    <div class="panel">
      <h3><span>Bản gốc (orig_text)</span><span id="origLen" style="color:var(--muted);font-weight:400;font-size:12px;"></span></h3>
      <div id="origViWrap">
        <div class="sublbl">Bản dịch tiếng Việt (hỗ trợ đọc nhanh — giữ nguyên &lt;URL&gt; / &lt;ENT&gt; / lỗi chính tả)</div>
        <div class="vi-box" id="origViBox"></div>
      </div>
      <div class="sublbl">Nguyên bản tiếng Anh</div>
      <div class="email-box" id="origBox"></div>
    </div>
    <div class="panel">
      <h3><span>Bản đối kháng (adv_text — phần vàng là thêm/đổi)</span><span id="advLen" style="color:var(--muted);font-weight:400;font-size:12px;"></span></h3>
      <div id="advViWrap">
        <div class="sublbl">Bản dịch tiếng Việt (phần vàng = chèn/đổi so với bản gốc)</div>
        <div class="vi-box" id="advViBox"></div>
      </div>
      <div class="sublbl">Nguyên bản tiếng Anh</div>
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
      <div class="qtitle">Thao tác nhanh &amp; ghi chú (tùy chọn)</div>
      <div class="btn-row" style="margin-bottom:8px;">
        <button class="btn btn-fast" onclick="fastBothYes()"><span class="kbd">Space</span>Cả 2 Có (Y+Y) &amp; Tiếp →</button>
        <button class="btn" onclick="move(-1)"><span class="kbd">←</span>Trước</button>
        <button class="btn" onclick="move(1)"><span class="kbd">→</span>Sau</button>
      </div>
      <input type="text" id="noteInput" placeholder="Ghi chú ngắn (nếu có)..." style="width:100%;" oninput="setNote(this.value)">
    </div>
  </div>

  <div class="footer">
    <div>Phím tắt: <b>1/2/3</b> = Câu 1 (Y/N/U) · <b>Q/W/E</b> = Câu 2 (Y/N/U) · <b>Space</b> = Y+Y &amp; chuyển tiếp · <b>← / →</b> = chuyển cặp. Tiến độ tự lưu trong trình duyệt.</div>
    <div><button class="btn" style="padding:4px 9px;font-size:11.5px;" onclick="resetCurrent()">Xóa làm lại vai trò này</button></div>
  </div>
</div>

<script>
const BASE_PAIRS = __EMBEDDED_DATA__;
let rater = 'rater1';
let rows = [];
let idx = 0;

function storageKey(r) { return 'nhom16_x03_c5_ratings_v1_' + r; }

function esc(s) {
  return String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function renderDiff(a, b) {
  const ta = String(a || '').split(/(\s+)/);
  const tb = String(b || '').split(/(\s+)/);
  const n = ta.length, m = tb.length;
  if (n * m > 450000) return [esc(a), esc(b)];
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

function loadState() {
  let saved = {};
  try {
    const raw = localStorage.getItem(storageKey(rater));
    if (raw) saved = JSON.parse(raw);
  } catch (e) {}
  rows = BASE_PAIRS.map(bp => {
    const s = saved[bp.blind_pair_id] || {};
    return {
      blind_pair_id: bp.blind_pair_id,
      orig_text: bp.orig_text,
      adv_text: bp.adv_text,
      orig_vi: bp.orig_vi,
      adv_vi: bp.adv_vi,
      orig_is_valid_phish_y_n_unclear: s.q1 || '',
      adv_preserves_phish_intent_y_n_unclear: s.q2 || '',
      rater_notes: s.note || '',
      rated_utc: s.utc || ''
    };
  });
  const firstUnrated = rows.findIndex(r => !r.orig_is_valid_phish_y_n_unclear || !r.adv_preserves_phish_intent_y_n_unclear);
  idx = firstUnrated >= 0 ? firstUnrated : 0;
  render();
}

function persistState() {
  const map = {};
  rows.forEach(r => {
    map[r.blind_pair_id] = {
      q1: r.orig_is_valid_phish_y_n_unclear,
      q2: r.adv_preserves_phish_intent_y_n_unclear,
      note: r.rater_notes,
      utc: r.rated_utc
    };
  });
  try { localStorage.setItem(storageKey(rater), JSON.stringify(map)); } catch (e) {}
  const done = rows.filter(x => x.orig_is_valid_phish_y_n_unclear && x.adv_preserves_phish_intent_y_n_unclear).length;
  document.getElementById('saveState').textContent = `Đã lưu tạm (${done}/${rows.length})`;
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
  document.getElementById('bannerRater').textContent = rater;
  document.getElementById('doneBanner').style.display = doneCnt === rows.length ? 'flex' : 'none';
  document.getElementById('exportBtn').className = 'btn btn-export' + (doneCnt === rows.length ? ' pulse' : '');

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

function setQ(qNum, val) {
  const r = rows[idx];
  if (qNum === 1) r.orig_is_valid_phish_y_n_unclear = val;
  else r.adv_preserves_phish_intent_y_n_unclear = val;
  r.rated_utc = new Date().toISOString();
  persistState();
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
  persistState();
  if (idx < rows.length - 1) idx++;
  render();
}

function setNote(v) {
  rows[idx].rater_notes = v;
  persistState();
}

function move(d) {
  idx = Math.max(0, Math.min(rows.length - 1, idx + d));
  render();
}

function csvCell(v) {
  const s = String(v == null ? '' : v);
  if (/[",\r\n]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
  return s;
}

function exportCSV() {
  const doneCnt = rows.filter(x => x.orig_is_valid_phish_y_n_unclear && x.adv_preserves_phish_intent_y_n_unclear).length;
  if (doneCnt < rows.length) {
    if (!confirm(`Mới chấm ${doneCnt}/${rows.length} cặp. Vẫn muốn tải file CSV ngay lúc này?`)) return;
  }
  const cols = [
    'blind_pair_id',
    'orig_text',
    'adv_text',
    'orig_is_valid_phish_y_n_unclear',
    'adv_preserves_phish_intent_y_n_unclear',
    'rater_notes',
    'rated_utc'
  ];
  const lines = [cols.join(',')];
  rows.forEach(r => lines.push(cols.map(c => csvCell(r[c])).join(',')));
  const blob = new Blob(['\uFEFF' + lines.join('\r\n')], {type: 'text/csv;charset=utf-8;'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `c5_ratings_${rater}.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function resetCurrent() {
  if (!confirm(`Xóa hết kết quả đang lưu của ${rater} để chấm lại?`)) return;
  try { localStorage.removeItem(storageKey(rater)); } catch (e) {}
  loadState();
}

document.getElementById('raterSelect').addEventListener('change', (e) => {
  rater = e.target.value;
  loadState();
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

loadState();
</script>
</body>
</html>
""".replace("__EMBEDDED_DATA__", data_json)

    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes, {len(embedded)} pairs)")


if __name__ == "__main__":
    main()
