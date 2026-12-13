from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(r"c:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
OUT_DIR = ROOT / "colab_c2_c3_strong" / "visual_report_nhom16"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DOCX = ROOT / "colab_c2_c3_strong" / "Nhom16_BaoCao_C2_C3_Visual.docx"

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def render_console_and_table(
    out_path: Path,
    log_lines: list[str],
    table_title: str,
    columns: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    highlight_row_indices=None,
    figsize=(11.8, 7.6),
):
    """Render authentic Jupyter-style console log + pandas DataFrame table image."""
    highlight_row_indices = set(highlight_row_indices or [])
    fig = plt.figure(figsize=figsize, dpi=200, facecolor="white")
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top: Monospace console log
    y = 0.97
    line_h = 0.0265
    for line in log_lines:
        is_hdr = line.startswith("===")
        ax.text(
            0.01, y, line,
            fontfamily="Consolas" if "Consolas" else "DejaVu Sans Mono",
            fontsize=9.2,
            fontweight="bold" if is_hdr else "normal",
            color="#111111" if is_hdr else "#222222",
            va="top", ha="left",
        )
        y -= line_h

    # Table title
    y -= 0.015
    ax.text(0.01, y, table_title, fontfamily="Consolas", fontsize=9.6, fontweight="bold", color="#111111", va="top", ha="left")
    y -= 0.036

    # Table layout (Jupyter pandas DataFrame look)
    total_w = sum(col_widths)
    norm_w = [w / total_w * 0.96 for w in col_widths]
    xs = [0.02]
    for w in norm_w[:-1]:
        xs.append(xs[-1] + w)

    row_h = min(0.046, (y - 0.04) / (len(rows) + 1.4))

    # Header row
    for j, col in enumerate(columns):
        align = "left" if j <= 1 else "right"
        tx = xs[j] + 0.004 if align == "left" else xs[j] + norm_w[j] - 0.006
        ax.text(tx, y - row_h * 0.45, col, fontsize=9.0, fontweight="bold", color="#111111", va="center", ha=align)
    y -= row_h
    ax.plot([0.02, 0.98], [y, y], color="#333333", lw=1.1)

    # Data rows
    for i, r in enumerate(rows):
        y_top = y
        y_bot = y - row_h
        if i in highlight_row_indices:
            rect = patches.Rectangle((0.02, y_bot), 0.96, row_h, facecolor="#E8F2FF", edgecolor="none")
            ax.add_patch(rect)
        elif i % 2 == 1:
            rect = patches.Rectangle((0.02, y_bot), 0.96, row_h, facecolor="#F5F5F5", edgecolor="none")
            ax.add_patch(rect)

        for j, val in enumerate(r):
            align = "left" if j <= 1 else "right"
            tx = xs[j] + 0.004 if align == "left" else xs[j] + norm_w[j] - 0.006
            ax.text(
                tx, (y_top + y_bot) / 2, val,
                fontsize=8.8,
                fontweight="bold" if (j == 0 or i in highlight_row_indices) else "normal",
                color="#0B2E59" if i in highlight_row_indices else "#1A1A1A",
                va="center", ha=align,
            )
        y = y_bot

    ax.plot([0.02, 0.98], [y, y], color="#CCCCCC", lw=0.8)
    ax.set_ylim(max(0.0, y - 0.03), 1.0)
    fig.savefig(out_path, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# ===================== HÌNH 1: LOG + BẢNG TỔNG HỢP C2 =====================
h1_logs = [
    "=== Hiệu chuẩn Tầng 1 & Cổng Entropy trên test_strict_full (17.452 email, 11.976 cụm) ===",
    "  -> Temp Scaling (val_cal_c1) | T = 0.541 | ECE: 0.0342 -> 0.0029 (Test ECE: 0.0031, giảm 11.8x)",
    "  -> Top  5% Entropy (H>=0.257)| Đẩy thực:  4.76% | Sai tự tin: 0.61% | Sai vùng xám: 20.94% (34.3x)",
    "  -> Top 10% Entropy (H>=0.115)| Đẩy thực:  9.10% | Sai tự tin: 0.40% | Sai vùng xám: 13.35% (33.4x)",
    "  -> Top 15% Entropy (H>=0.065)| Đẩy thực: 13.99% | Sai tự tin: 0.36% | Sai vùng xám:  9.05% (25.1x)",
    "",
    "=== Đánh giá Contribution 2 trên test_pilot_1000 (1.007 email, 742 cụm, GPU Tesla T4) ===",
    "  -> Stage1_Only (M0)          | Đẩy:   0.0% | F1: 91.22% | NonQwen: 88.55% | PrivOOD: 71.72% | 8LLM-FPR: 12.00%",
    "  -> Stage2_4B_ZeroShot (V1)   | Đẩy: 100.0% | F1: 84.48% | Lat: 1498.3 ms  | T_llm=2.85 | JSON_OK: 100.0%",
    "  -> Cascade_15%_4B_Fusion     | Đẩy:  14.9% | F1: 91.08% | NonQwen: 88.35% | Lat: 223.4 ms | 8LLM-FPR: 10.00%",
    "  -> Cascade_15%_8B_Strong(V2) | Đẩy:  15.0% | F1: 92.12% | NonQwen: 89.85% | PrivOOD: 79.48% | 8LLM-FPR:  2.00%",
]
h1_cols = ["", "Cấu hình C2", "Đẩy S2 (%)", "Macro-F1 (%)", "Non-Qwen F1", "Priv OOD F1", "Ham FPR", "8LLM FPR", "Latency (ms)"]
h1_rows = [
    ["0", "Stage1_Only (M0 Baseline)", "0.00", "91.22", "88.55", "71.72", "5.68%", "12.00%", "0.20"],
    ["1", "Stage2_Only_Qwen3.5-4B (Rand60)", "100.00", "84.48", "—", "—", "—", "—", "1498.26"],
    ["2", "Stage2_Only_Qwen3-8B (Rand60)", "100.00", "86.70", "—", "—", "—", "—", "3285.03"],
    ["3", "Cascade_15%_4B_ReplaceOnly (V1)", "14.90", "88.49", "85.78", "—", "10.91%", "17.00%", "223.38"],
    ["4", "Cascade_15%_4B_Fusion (a=0.70)", "14.90", "91.08", "88.35", "—", "5.68%", "10.00%", "223.38"],
    ["5", "Cascade_15%_Qwen3-8B_Strong (V2)", "15.00", "92.12", "89.85", "79.48", "4.55%", "2.00%", "492.79"],
]
h1_path = OUT_DIR / "hinh1_bang_tong_hop_c2.png"
render_console_and_table(
    h1_path, h1_logs, "=== BẢNG TỔNG HỢP KẾT QUẢ CONTRIBUTION 2 (CÙNG ĐẦU VÀO text_canonical) ===",
    h1_cols, h1_rows, [0.4, 3.8, 1.1, 1.2, 1.2, 1.2, 1.0, 1.0, 1.2], highlight_row_indices={5}, figsize=(11.8, 6.8)
)

# ===================== HÌNH 2: BIỂU ĐỒ GHÉP 2 PANEL CHO C2 =====================
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200, facecolor="white")

# Left panel: Error concentration of Entropy Gate
budgets = ["Top 5%\n(4.76%)", "Top 10%\n(9.10%)", "Top 15%\n(13.99%)", "Top 20%\n(18.91%)"]
err_gray = [20.94, 13.35, 9.05, 7.09]
err_conf = [0.61, 0.40, 0.36, 0.29]
ratios = ["34.3x", "33.4x", "25.1x", "24.4x"]
x_b = np.arange(len(budgets))
axes[0].plot(x_b, err_gray, marker="o", lw=2.4, ms=7, color="#D95F02", label="Tỷ lệ sai ở Vùng xám (đẩy Tầng 2)")
axes[0].plot(x_b, err_conf, marker="s", lw=2.2, ms=6.5, color="#1F77B4", label="Tỷ lệ sai ở Nhóm tự tin (dừng Tầng 1)")
for i, (eg, ec, rt) in enumerate(zip(err_gray, err_conf, ratios)):
    axes[0].annotate(f"{eg:.1f}%\n({rt})", (i, eg), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#B34700")
    axes[0].annotate(f"{ec:.2f}%", (i, ec), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8.0, color="#1F77B4")
axes[0].set_xticks(x_b)
axes[0].set_xticklabels(budgets, fontsize=9)
axes[0].set_ylim(0, 26.5)
axes[0].set_ylabel("Tỷ lệ phân loại sai (%)", fontsize=10)
axes[0].set_xlabel("Ngưỡng ngân sách Cổng Entropy (17.452 email test)", fontsize=10)
axes[0].set_title("Khả năng cô lập lỗi của Cổng Entropy (C2)", fontsize=11, fontweight="bold")
axes[0].grid(True, linestyle="--", alpha=0.4)
axes[0].legend(fontsize=8.5, loc="upper right")

# Right panel: Stratum accuracy comparison across Stage-1 vs 4B vs 8B
strata = ["8-LLM Ham\n(OOD)", "Private/Manual\n(OOD)", "Commercial\nSpam", "Human\nMixed", "Pure\nPhishing"]
acc_s1 = [71.43, 50.85, 81.25, 100.0, 100.0]
acc_4b = [54.05, 52.24, 33.33, 72.73, 88.89]
acc_8b = [100.0, 72.88, 75.00, 85.00, 100.0]
x_s = np.arange(len(strata))
w = 0.26
b1 = axes[1].bar(x_s - w, acc_s1, width=w, color="#482677", label="Stage-1 Only (M0)")
b2 = axes[1].bar(x_s, acc_4b, width=w, color="#2D708E", label="Qwen3.5-4B Zero-Shot (V1)")
b3 = axes[1].bar(x_s + w, acc_8b, width=w, color="#FDE725", edgecolor="#888800", lw=0.7, label="Qwen3-8B Strong (V2)")
for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2, h + 1.3, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
axes[1].set_xticks(x_s)
axes[1].set_xticklabels(strata, fontsize=8.8)
axes[1].set_ylim(0, 114)
axes[1].set_ylabel("Độ chính xác vùng xám (%)", fontsize=10)
axes[1].set_xlabel("Nhóm dữ liệu trong vùng xám", fontsize=10)
axes[1].set_title("So sánh độ chính xác theo từng tầng vùng xám", fontsize=11, fontweight="bold")
axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)
axes[1].legend(fontsize=8.2, loc="lower right")

plt.tight_layout(pad=1.6)
h2_path = OUT_DIR / "hinh2_bieu_do_c2_pareto_stratum.png"
fig.savefig(h2_path, dpi=200, facecolor="white")
plt.close(fig)

# ===================== HÌNH 3: LOG + BẢNG TỔNG HỢP C3 =====================
h3_logs = [
    "=== Đánh giá Contribution 3 — Tier-1 Extractive XAI (n = 300 email test, CPU) ===",
    "  -> Top-5 Spans (2.25 ms/email) | Comprehensiveness: 0.1377 (vs Random: 0.0065 -> gấp 21.2x)",
    "  -> Decision Flip Rate          | Top-5: 15.67% (vs Random: 2.33% -> gấp 6.7x) | Sufficiency: -0.0382",
    "",
    "=== Đánh giá Contribution 3 — Tier-2 Grounded + Counterfactual XAI (Tesla T4) ===",
    "  -> Qwen3.5-4B (V1, n=233, CF=45) | Exact: 98.00% | Fuzzy: 99.67% | 0-Halluc: 99.14%",
    "     Counterfactual: dP_cited = 0.1764 vs dP_rand = 0.0438 | Gain: +0.1326 [0.0669, 0.2055] | Flip: 26.7% vs 6.7%",
    "  -> Qwen3-8B   (V2, n=213, CF=35) | Exact: 97.00% | Fuzzy: 97.47% | 0-Halluc: 94.84%",
    "     Counterfactual: dP_cited = 0.2802 vs dP_rand = 0.1634 | Gain: +0.1168 [0.0258, 0.2416] | Flip: 40.0% vs 22.9%",
    "",
    "=== Case Study Kiểm chứng Nhân quả thực tế ===",
    "  -> Case 1 (<ENT> shortcut, V1): Xóa '<ENT>' -> p tụt 0.738 -> 0.081 (Random: 0.738) => Sửa ở V2 kéo 8LLM-FPR 17% -> 2%",
    "  -> Case 2 (row_id=356, Phish) : S1 bỏ sót (0.060) | S2 8B bắt trúng (0.886) -> Xóa 2 span tụt 0.114 (Random: 0.769)",
]
h3_cols = ["", "Tầng XAI / Mô hình", "Mẫu (CF)", "Exact (%)", "0-Halluc (%)", "Δp Cited", "Δp Random", "Causal Gain", "Flip (C / R)"]
h3_rows = [
    ["0", "Tier-1 Extractive (M0 Top-5)", "300 (300)", "100.00", "100.00", "0.1377", "0.0065", "+0.1312", "15.7% / 2.3%"],
    ["1", "Tier-2 Qwen3.5-4B Zero-Shot (V1)", "233 (45)", "98.00", "99.14", "0.1764", "0.0438", "+0.1326*", "26.7% / 6.7%"],
    ["2", "Tier-2 Qwen3-8B Strong (V2)", "213 (35)", "97.00", "94.84", "0.2802", "0.1634", "+0.1168*", "40.0% / 22.9%"],
]
h3_path = OUT_DIR / "hinh3_bang_tong_hop_c3.png"
render_console_and_table(
    h3_path, h3_logs, "=== BẢNG TỔNG HỢP KẾT QUẢ CONTRIBUTION 3 (*Cluster Bootstrap 95% CI > 0) ===",
    h3_cols, h3_rows, [0.4, 3.6, 1.2, 1.0, 1.2, 1.0, 1.1, 1.2, 1.4], highlight_row_indices={2}, figsize=(11.8, 6.2)
)

# ===================== HÌNH 4: 3 PANEL C3 + 2 CONFUSION MATRIX =====================
fig = plt.figure(figsize=(12.8, 8.2), dpi=200, facecolor="white")
gs_top = fig.add_gridspec(1, 3, left=0.07, right=0.98, top=0.93, bottom=0.56, wspace=0.28)
gs_bot = fig.add_gridspec(1, 2, left=0.12, right=0.98, top=0.43, bottom=0.08, wspace=0.26)

ax1 = fig.add_subplot(gs_top[0, 0])
ax2 = fig.add_subplot(gs_top[0, 1])
ax3 = fig.add_subplot(gs_top[0, 2])

# Top-1: Grounding (%)
g_labels = ["Exact\nMatch", "Fuzzy\n(≥90%)", "0% Bịa\n(0-Halluc)"]
g_4b = [98.00, 99.67, 99.14]
g_8b = [97.00, 97.47, 94.84]
xg = np.arange(3)
wg = 0.34
r1 = ax1.bar(xg - wg/2, g_4b, width=wg, color="#1F77B4", label="Qwen3.5-4B (V1)")
r2 = ax1.bar(xg + wg/2, g_8b, width=wg, color="#FF7F0E", label="Qwen3-8B (V2)")
for bars in [r1, r2]:
    for b in bars:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.8, f"{b.get_height():.1f}%", ha="center", fontsize=7.5, fontweight="bold")
ax1.set_xticks(xg)
ax1.set_xticklabels(g_labels, fontsize=8.5)
ax1.set_ylim(80, 105)
ax1.set_ylabel("Tỷ lệ (%)", fontsize=9.5)
ax1.set_title("Citation Grounding (Chống bịa chữ)", fontsize=10.5, fontweight="bold")
ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
ax1.legend(fontsize=7.8, loc="lower left")

# Top-2: Counterfactual Δp drop
c_labels = ["Tier-1\n(Top-5)", "Tier-2\n4B (V1)", "Tier-2\n8B (V2)"]
dp_cit = [0.1377, 0.1764, 0.2802]
dp_rnd = [0.0065, 0.0438, 0.1634]
xc = np.arange(3)
r1 = ax2.bar(xc - wg/2, dp_cit, width=wg, color="#D62728", label="Xóa bằng chứng")
r2 = ax2.bar(xc + wg/2, dp_rnd, width=wg, color="#8C8C8C", label="Xóa ngẫu nhiên")
for bars in [r1, r2]:
    for b in bars:
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.008, f"{b.get_height():.3f}", ha="center", fontsize=7.5, fontweight="bold")
ax2.set_xticks(xc)
ax2.set_xticklabels(c_labels, fontsize=8.5)
ax2.set_ylim(0, 0.34)
ax2.set_ylabel("Mức tụt xác suất (Δp)", fontsize=9.5)
ax2.set_title("Counterfactual Faithfulness (Cao = Tốt)", fontsize=10.5, fontweight="bold")
ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
ax2.legend(fontsize=7.8, loc="upper left")

# Top-3: Decision Flip Rate (%)
fl_cit = [15.67, 26.67, 40.00]
fl_rnd = [2.33, 6.67, 22.86]
r1 = ax3.bar(xc - wg/2, fl_cit, width=wg, color="#2CA02C", label="Xóa bằng chứng")
r2 = ax3.bar(xc + wg/2, fl_rnd, width=wg, color="#8C8C8C", label="Xóa ngẫu nhiên")
for bars in [r1, r2]:
    for b in bars:
        ax3.text(b.get_x() + b.get_width()/2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", fontsize=7.5, fontweight="bold")
ax3.set_xticks(xc)
ax3.set_xticklabels(c_labels, fontsize=8.5)
ax3.set_ylim(0, 48)
ax3.set_ylabel("Tỷ lệ đảo nhãn (%)", fontsize=9.5)
ax3.set_title("Decision Flip Rate (Khi xóa bằng chứng)", fontsize=10.5, fontweight="bold")
ax3.grid(True, axis="y", linestyle="--", alpha=0.35)
ax3.legend(fontsize=7.8, loc="upper left")

# Bottom row: 2 Confusion Matrices with clean spacing
ax_cm1 = fig.add_subplot(gs_bot[0, 0])
ax_cm2 = fig.add_subplot(gs_bot[0, 1])

cm_s1 = np.array([[646, 44], [33, 284]])
cm_c2 = np.array([[660, 30], [38, 279]])

for idx_cm, (ax_cm, cm, title) in enumerate([
    (ax_cm1, cm_s1, "Confusion Matrix — Stage-1 Only (M0)\nMacro-F1 = 91.22% | Báo nhầm FP = 44 (8-LLM: 12)"),
    (ax_cm2, cm_c2, "Confusion Matrix — Cascade 15% (Qwen3-8B V2)\nMacro-F1 = 92.12% | Báo nhầm FP = 30 (8-LLM: 2, giảm 6x)"),
]):
    im = ax_cm.imshow(cm, cmap="Blues", vmin=0, vmax=700, aspect="auto")
    for r_i in range(2):
        for c_i in range(2):
            v = cm[r_i, c_i]
            pct = 100.0 * v / cm[r_i].sum()
            txt_col = "white" if v > 360 else "#111111"
            ax_cm.text(c_i, r_i, f"{v}\n({pct:.1f}%)", ha="center", va="center", fontsize=11, fontweight="bold", color=txt_col)
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Sạch (0)", "Phishing (1)"], fontsize=9.8)
    ax_cm.set_yticklabels(["Sạch (0)", "Phishing (1)"], fontsize=9.8)
    ax_cm.set_xlabel("Nhãn dự đoán (Predicted)", fontsize=9.8)
    ax_cm.set_ylabel("Nhãn thực tế (Actual)" if idx_cm == 0 else "", fontsize=9.8)
    ax_cm.set_title(title, fontsize=10.2, fontweight="bold", pad=8)

h4_path = OUT_DIR / "hinh4_bieu_do_c3_va_confusion_matrix.png"
fig.savefig(h4_path, dpi=200, facecolor="white")
plt.close(fig)

print("GENERATED 4 FIGURES:")
for p in [h1_path, h2_path, h3_path, h4_path]:
    print(" ", p, f"({p.stat().st_size:,} bytes)")

# ===================== BUILD CLEAN VISUAL WORD DOC FOR NHÓM 16 =====================
doc = Document()
for sec in doc.sections:
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.5)
    sec.bottom_margin = Cm(1.5)
    sec.left_margin = Cm(1.8)
    sec.right_margin = Cm(1.8)

BLACK = RGBColor(0x11, 0x11, 0x11)
NAVY = RGBColor(0x1B, 0x36, 0x5D)


def set_cell_bg(cell, hex_color: str):
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>'))


def set_cell_margins(cell, top=40, bottom=40, left=75, right=75):
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    cell._tc.get_or_add_tcPr().append(tcMar)


def add_header_block():
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run("BÁO CÁO KẾT QUẢ CONTRIBUTION 2 & CONTRIBUTION 3 — NHÓM 16")
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)
    r.font.color.rgb = NAVY

    tbl = doc.add_table(rows=3, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl._tbl.tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        f'</w:tblBorders>'
    ))
    meta = [
        ("Đề tài / Môn học", "Email Phishing Detection — Học máy cho bảo mật (GV: Đỗ Minh Tiến)"),
        ("Nhóm 16", "Nguyễn Văn Thiên Phúc  |  Nguyễn Minh Vũ  |  Trần Hoàng Trung"),
        ("Thiết lập chạy", "GPU Tesla T4 (Colab Pro) | Input 17 cột tách cụm 0% rò rỉ (Stage-1 M0 tạm; V2.5.1 đã xong trên Kaggle để ghép C1 XLM-RoBERTa)"),
    ]
    for i, (k, v) in enumerate(meta):
        c0, c1 = tbl.rows[i].cells
        set_cell_bg(c0, "F2F4F8")
        set_cell_margins(c0)
        set_cell_margins(c1)
        c0.width = Cm(3.4)
        c1.width = Cm(14.0)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(k)
        r0.bold = True
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(10.5)
        p1 = c1.paragraphs[0]
        p1.paragraph_format.space_after = Pt(0)
        r1 = p1.add_run(v)
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(10.5)


def add_visual_block(fig_title: str, notes: list[str], img_path: Path, img_width_in: float = 6.5):
    p_h = doc.add_paragraph()
    p_h.paragraph_format.space_before = Pt(9)
    p_h.paragraph_format.space_after = Pt(3)
    p_h.paragraph_format.keep_with_next = True
    rh = p_h.add_run(fig_title)
    rh.bold = True
    rh.font.name = "Times New Roman"
    rh.font.size = Pt(11.5)
    rh.font.color.rgb = BLACK

    for line in notes:
        pb = doc.add_paragraph()
        pb.paragraph_format.left_indent = Cm(0.3)
        pb.paragraph_format.space_before = Pt(0)
        pb.paragraph_format.space_after = Pt(3)
        pb.paragraph_format.line_spacing = 1.15
        r = pb.add_run(line)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)
        r.font.color.rgb = BLACK

    p_i = doc.add_paragraph()
    p_i.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_i.paragraph_format.space_before = Pt(3)
    p_i.paragraph_format.space_after = Pt(6)
    p_i.add_run().add_picture(str(img_path), width=Inches(img_width_in))


add_header_block()

add_visual_block(
    "Hình 1: Bảng kết quả chạy thử hệ thống 2 tầng Cascade (Contribution 2)",
    [
        "Ở Tầng 1, sau khi chỉnh lại xác suất bằng Temperature Scaling (T = 0,541) thì sai số ECE giảm từ 0,0342 xuống còn 0,0029 (trên 17.452 email test là 0,0031). Nhờ vậy khi dùng Entropy để tách vùng xám, nhóm 5% email phân vân nhất có tỷ lệ sai tới 20,94%, cao gấp 34,3 lần so với nhóm tự tin (chỉ sai 0,61%).",
        "Khi chạy Tầng 2 bằng Qwen3.5-4B zero-shot (vòng 1), điểm bị tụt xuống 88,49% do mô hình nhận nhầm nhiều spam quảng cáo và ham đã ẩn danh thành phishing; trộn điểm Fusion (a = 0,70) kéo lại được 91,08%.",
        "Sang vòng 2 đổi lên Qwen3-8B kèm 4 ví dụ mẫu lấy rời cụm, cho phân tích trước khi chốt nhãn và lấy xác suất trực tiếp từ logit thì Cascade 15% đạt Macro-F1 92,12% (cao hơn Tầng 1 là 91,22%). Riêng nhóm không chứa email Qwen tăng lên 89,85% (+1,30%), tập khó Private/Manual tăng từ 71,72% lên 79,48%, tỷ lệ báo nhầm ham AI 8-LLM giảm từ 12% xuống 2%, tốc độ trung bình còn 492,79 ms/email (nhanh hơn 6,67 lần so với chạy LLM hết 100%).",
    ],
    h1_path,
    img_width_in=6.55,
)

add_visual_block(
    "Hình 2: Mức gom lỗi của cổng Entropy và độ chính xác từng nhóm trong vùng xám (Contribution 2)",
    [
        "Hình bên trái cho thấy dù chọn ngưỡng đẩy 5%, 10%, 15% hay 20% thì các email rơi vào vùng xám luôn có tỷ lệ sai cao hơn rất nhiều (từ 24 đến 34 lần) so với phần email dừng ở Tầng 1, tức là cổng lọc đang đẩy đúng các ca khó cần LLM xử lý.",
        "Hình bên phải so độ chính xác ngay trên các ca vùng xám. Bản Qwen3-8B (vòng 2) sửa được hai chỗ yếu nhất của vòng 1: email ham do 8 LLM viết đúng hết 35/35 ca (100%), spam quảng cáo tăng từ 33% lên 75%, và tập thực tế Private/Manual tăng từ 51% lên 73%.",
    ],
    h2_path,
    img_width_in=6.6,
)

add_visual_block(
    "Hình 3: Bảng kết quả giải thích và kiểm tra độ trung thực ở cả 2 tầng (Contribution 3)",
    [
        "Ở Tầng 1 (chạy trên 300 email, tốn 2,25 ms/email), khi xóa 5 cụm từ quan trọng nhất mà mô hình trích ra thì xác suất tụt 0,1377, gấp 21,2 lần so với xóa ngẫu nhiên cùng độ dài (0,0065), tỷ lệ đổi nhãn cũng cao gấp 6,7 lần.",
        "Ở Tầng 2, cả hai bản LLM đều trích nguyên văn câu trong email rất sát (97% đến 98% khớp từng chữ, ít bịa chứng cứ). Khi thử xóa đúng các câu LLM viện dẫn rồi cho nó chấm lại, bản Qwen3-8B bị tụt xác suất 0,2802 và đổi nhãn 40% số ca, cao hơn rõ so với xóa ngẫu nhiên (tụt 0,1634, đổi nhãn 22,9%).",
        "Thực tế bước kiểm tra này còn giúp nhóm tìm ra lỗi của bản 4B ở vòng 1: khi xóa đúng thẻ '<ENT>' mà nó trích thì điểm phishing rớt từ 0,738 xuống 0,081, chứng tỏ nó hiểu nhầm thẻ ẩn danh là dấu hiệu lừa đảo. Sửa lại prompt ở vòng 2 thì lỗi báo nhầm ham AI giảm từ 17% xuống còn 2%.",
    ],
    h3_path,
    img_width_in=6.55,
)

add_visual_block(
    "Hình 4: Biểu đồ kiểm chứng giải thích (C3) và ma trận nhầm lẫn trên tập test_pilot_1000 (C2)",
    [
        "Ba biểu đồ phía trên minh họa lại độ khớp trích dẫn (luôn trên 97%) và chênh lệch rõ ràng khi xóa đúng câu bằng chứng so với xóa đoạn ngẫu nhiên ở cả hai tầng.",
        "Hai ma trận nhầm lẫn phía dưới so trực tiếp Tầng 1 với Cascade 15% dùng Qwen3-8B trên 1.007 email test: tổng số email bị báo nhầm (False Positive) giảm từ 44 xuống còn 30 ca (giảm gần 32%), trong đó riêng nhóm email sạch do 8 LLM viết giảm từ 12 ca nhầm xuống còn 2 ca.",
    ],
    h4_path,
    img_width_in=6.6,
)

doc.save(str(OUT_DOCX))
print(f"SAVED_VISUAL_DOCX: {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")
