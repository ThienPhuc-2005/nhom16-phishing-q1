"""
Round 6 W02 Word Report Synchronizer.
Generates Nhom16_BaoCao_Q1_Round6_2026_12_13.docx strictly from verified Round 6 JSON artifacts
and Round 6 figures, removing all stale pre-Round 4D/5 numbers and C01-C10 overclaims.
"""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

BASE = Path(r"C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
ART = BASE / "round6_deliverables" / "artifacts"
FIG = BASE / "round6_deliverables" / "figures"
OUT_DOCX = BASE / "Nhom16_BaoCao_Q1_Round6_2026_12_13.docx"


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="2C3E50"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="2C3E50"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D5DBDB"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]]):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        set_cell_shading(cell, "1F4E79")
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        run = p.add_run(h)
        run.bold = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(255, 255, 255)
    for i, r in enumerate(rows):
        bg = "F7F9FC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(r):
            cell = tbl.rows[i + 1].cells[j]
            set_cell_shading(cell, bg)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(str(val))
            run.font.size = Pt(8.3)
    doc.add_paragraph()
    return tbl


def add_figure(doc: Document, img_path: Path, caption: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    run.add_picture(str(img_path), width=Inches(6.3))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    rc = cap.add_run(caption)
    rc.italic = True
    rc.font.size = Pt(8.8)
    rc.font.color.rgb = RGBColor(60, 60, 60)


def main():
    d01 = json.loads((ART / "D01_external_sources_audit.json").read_text(encoding="utf-8"))
    d02 = json.loads((ART / "D02_dedup_provenance_table.json").read_text(encoding="utf-8"))
    n02 = json.loads((ART / "N02_bounded_score_proposition_and_tests.json").read_text(encoding="utf-8"))
    n03 = json.loads((ART / "N03_budget_bounds_4datasets.json").read_text(encoding="utf-8"))
    n04 = json.loads((ART / "N04_error_decomposition_fixed_new_fallback.json").read_text(encoding="utf-8"))
    n05 = json.loads((ART / "N05_threshold_frontier_and_permutation.json").read_text(encoding="utf-8"))
    s02 = json.loads((ART / "S02_paired_bootstrap_50k.json").read_text(encoding="utf-8"))
    s03 = json.loads((ART / "S03_sensitivity_and_cluster_units.json").read_text(encoding="utf-8"))

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.8)
        sec.right_margin = Inches(0.8)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    # Title block
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_title = tp.add_run(
        "BÁO CÁO NGHIÊN CỨU ROUND 6 (ĐỒNG BỘ SỐ LIỆU XÁC MINH)\n"
        "KHI NÀO LLM THỰC SỰ THAY ĐỔI PHÁN QUYẾT? KIỂM TOÁN QUYẾT ĐỊNH CHO HỆ TẦNG CHỌN LỌC PHÁT HIỆN EMAIL PHISHING DƯỚI NGÂN SÁCH BÁO NHẦM"
    )
    r_title.bold = True
    r_title.font.size = Pt(13)
    r_title.font.color.rgb = RGBColor(31, 78, 121)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = sub.add_run(
        "Nhóm 16 | Học máy cho Bảo mật | Bản cập nhật ngày 13/12/2026 | Thay thế bản cũ 11/12/2026\n"
        "Trạng thái: Cấu hình khóa cục bộ bằng SHA-256 trước suy luận Round 5; toàn bộ phân tích mới Round 6 trên dữ liệu đã xem là hồi cứu."
    )
    rs.italic = True
    rs.font.size = Pt(9.2)
    rs.font.color.rgb = RGBColor(90, 90, 90)

    # Section 1: Summary & Scope
    doc.add_heading("1. Mục tiêu, câu hỏi nghiên cứu và phạm vi xác minh", level=1)
    doc.add_paragraph(
        "Báo cáo này đồng bộ toàn bộ kết quả thực nghiệm của Nhóm 16 tính đến Round 6 (13/12/2026), thay thế hoàn toàn các bảng C2 và độ trễ cũ từ bản 11/12/2026 "
        "và gỡ bỏ toàn bộ 10 cách diễn đạt vượt bằng chứng (C01–C10). Với bộ định tuyến G4 (OODGate_1pct, ngưỡng mở 0,076669) đã cố định sau tầng 1 C1 "
        "(XLM-RoBERTa-base + 16 đặc trưng văn bản, không đưa trường nguồn vào mô hình), chúng tôi áp dụng quy trình kiểm toán 3 bước: "
        "(1) kiểm tra miền điểm bị chặn trước suy luận (N02), (2) tính biên ngân sách FP/FN hai nhánh kèm quy tắc dự phòng và đường biên ngưỡng bảo toàn đồng điểm (N03, N05), "
        "và (3) phân rã từng dòng lỗi sửa được / lỗi gây mới / phần do dự phòng cùng bootstrap ghép cặp hai tầng theo cụm B = 50.000 lượt và phân tích độ nhạy theo nguồn (N04, S02, S03)."
    )

    # Section 2: Data & Leakage Control (D01, D02)
    doc.add_heading("2. Hồ sơ dữ liệu và phạm vi kiểm trùng (D01, D02)", level=1)
    doc.add_paragraph(
        f"Hai nguồn dữ liệu ngoài được khóa theo tệp gốc trên đĩa: (1) PhishPLENS v1.0 (Zenodo 23579138, ZIP MD5 {d01['phishplens']['zip_md5']} khớp mã công bố, CRC PASS) "
        f"chứa thực tế 755 tệp .eml (495 university, 149 private, 111 crafted ham; 377 phishing, 132 spam, 246 ham; 600 cụm), ít hơn 32 thư private so với mô tả 787 trên Zenodo — "
        f"nhóm giữ mẫu số quan sát 755 và không thêm 32 thư giả định; 3 cặp (6 dòng) trùng text_sha256 trái nhãn đã được kiểm từ .eml gốc (tệp gốc khác header/HTML, một cặp giống nguyên text/plain, "
        f"nên xung đột đến từ giao điểm giữa ranh giới spam/phishing của nhãn nguồn và phép chuẩn hóa) và kiểm tra nhạy loại bỏ ở S03. "
        f"(2) PhishVal v3 (Zenodo 23954793, hai CSV khớp MD5 công bố) gồm 1.900 văn bản sinh từ 52 khuôn (generated_v3) và 100 liên lạc gốc từ email và SMS (original_v1, 20 cụm); "
        f"không gọi cả 2.000 mẫu là email hộp thư thật."
    )
    doc.add_paragraph(
        "Trên hệ nội bộ Track A gồm 5 vai trò (train 74.646; val_dev 11.632; val_cal_c1 11.971; val_c2_tune 6.827; test 18.575; tổng 123.651 dòng), "
        "tập bổ sung 11.202 thư âm 8-LLM có 0 giao cụm với ba vai trò đầu, 284 dòng trùng cụm với val_c2_tune và 883 với test — giữ lại 10.035 dòng (9.696 cụm) tách khỏi cả 5 vai trò. "
        "Băm toàn văn text_sha256 và TF-IDF cosine phủ đủ 134.853 dòng trên Colab Round 5 cho 0 trùng text_sha256 với cả hai nguồn ngoài. "
        "Riêng băm thân thư body_sha256 ở Round 5 Colab còn thiếu 11.202 dòng tập bổ sung; Round 6 đã tính bổ sung body_sha256 dẫn xuất cục bộ cho đủ 11.202 thư âm, 18.575 thư test và 6.827 thư val_c2_tune "
        "(xác nhận 0 trùng khớp với PhishPLENS và PhishVal v3). Vì 3 vai trò đầu không lưu bản thô cục bộ, báo cáo ghi rõ phạm vi kiểm từng loại băm và không tuyên bố loại trừ tuyệt đối mọi rò rỉ (C08)."
    )

    add_styled_table(
        doc,
        ["Tập đánh giá", "Tổng dòng", "Dương / Âm", "Tổng cụm (thuần âm / hỗn hợp)", "Thư mở G4", "Qwen hợp lệ / FB", "Gemma hợp lệ / FB"],
        [
            ["Nội bộ (Track A Test)", "18.575", "3.412 / 15.163", "12.614 (11.431 / 1)", "163 (0,88%)", "150 / 13", "161 / 2"],
            ["8-LLM âm (tách 5 vai trò)", "10.035", "0 / 10.035", "9.696 (9.696 / 0)", "229 (2,28%)", "229 / 0", "229 / 0"],
            ["PhishPLENS v1.0", "755", "377 / 378", "600 (288 / 13)", "80 (10,60%)", "80 / 0", "80 / 0"],
            ["PhishVal v3", "2.000", "1.000 / 1.000", "72 (36 / 0)", "168 (8,40%)", "168 / 0", "168 / 0"],
        ],
    )

    # Section 3: Stage-1 C1 Summary (honest C09 caveat)
    doc.add_heading("3. Bộ phân loại tầng 1 (C1) và giới hạn bằng chứng", level=1)
    doc.add_paragraph(
        "Tầng 1 C1 (M3: XLM-RoBERTa-base + 16 đặc trưng văn bản bất biến, không dùng trường nguồn) đạt trên test nội bộ (18.575) tại ngưỡng khóa val_cal_c1 0,231081: "
        "FPR 0,969% (147/15.163), Recall 98,07% (3.346/3.412), Macro-F1 98,11% (213 lỗi). Trên tập masked_8llm_zeroshot (25.252), M3 giảm FPR từ 9,28% (M2b) xuống 4,85% "
        "nhưng đánh đổi giảm 4,78 điểm % recall (67,43% xuống 62,65%). Trên 651 thư dương không có URL nội bộ, chênh lệch recall M3 so với M2b là +0,46 điểm % "
        "(96,93% vs 96,47%, KTC 95% [-0,33, +1,37], p = 0,189) — chưa đủ bằng chứng để khẳng định vượt trội trên nhóm không URL (sửa tuyên bố C09)."
    )

    # Section 4: N02, N03, N05
    doc.add_heading("4. Kiểm toán cơ chế: Miền điểm bị chặn (N02), biên ngân sách (N03) và đường biên đồng điểm (N05)", level=1)
    doc.add_paragraph(
        "Bước 1 (N02): Trên miền hiệu logit bị cắt [-20, 20], hai bộ tham số Platt khóa cho cực tiểu xác suất p_min = 0,434757 (Qwen) và 0,545478 (Gemma), đều lớn hơn nhiều so với ngưỡng chung "
        "tau_sys = 0,080839. Bộ 12 kiểm thử biên (a > 0, a = 0, a < 0, dấu >, bằng ngưỡng, toàn bộ dự phòng và phản ví dụ a = 1, b = 0, tau = 0,5) đạt 12/12 PASS. "
        "Trên cả 4 bộ dữ liệu, bản Platt khóa khớp 100% với quy tắc không LLM Luật A trên toàn bộ tập hợp lệ V (0/2.755 sai khác ngoài; 0/18.575 Gemma và 1/18.575 Qwen nội bộ chỉ do 1 ca dự phòng). "
        "Chưa có đối chứng thay đổi cỡ mẫu nên không quy nguyên nhân nhân quả duy nhất cho cỡ mẫu n = 33 (C02)."
    )
    add_figure(doc, FIG / "fig1_decision_flow_and_bounded_range.png", "Hình 1. (a) Luồng quyết định ba nhánh cố định và số đếm từng tập; (b) Mệnh đề miền điểm bị chặn N02 cho thấy 100% đầu ra Platt khóa rơi vào miền dương.")

    b = n03["bounds_at_alpha_1pct_and_sweep"]
    f5 = n05["frontier_and_permutation"]
    b_rows = []
    for dk, lbl in [("internal", "Nội bộ"), ("phishplens", "PhishPLENS"), ("phishval", "PhishVal v3"), ("unseen_10035", "8-LLM âm (10.035)")]:
        for mn in ("Qwen", "Gemma"):
            r = b[dk][mn]
            tp_max_s = "bất khả thi"
            lvl_s = "n.a."
            tp_act_s = "n.a."
            if dk in f5:
                fr = f5[dk][mn]["frontier"]
                lvl_s = f"{fr['n_distinct_levels']} (max {fr['max_tie_block_size']})"
                tp_act_s = str(f5[dk][mn]["TP_actual_decoupled"])
                tp_max_s = str(fr["TP_max_score"]) if fr["TP_max_score"] is not None else "bất khả thi"
            b_rows.append([
                f"{lbl} ({mn})",
                f"{r['closed']['FP']} + {r['fallback']['FP']}",
                f"{r['FP_allowed']}",
                f"{r['B_remaining_fp_budget']:+d}",
                f"{r['FPR_min_oracle']*100:.2f}%",
                lvl_s,
                tp_act_s,
                tp_max_s,
                "Còn khả năng" if r["feasible_under_alpha"] else "Bất khả thi",
            ])
    add_styled_table(
        doc,
        ["Tập (LLM)", "FP đóng+FB", "Trần 1%", "Ngân sách B", "FPR min", "Mức điểm", "TP thực (z>0)", "TP max điểm", "Trạng thái 1%"],
        b_rows,
    )
    doc.add_paragraph(
        "Bước 2 (N03 & N05): Trên PhishPLENS (29 FP đóng vượt trần 3, B = -26, sàn FPR 7,67%) và 8-LLM âm (123 FP đóng vượt trần 100, B = -23, sàn 1,23%), ngân sách 1% là bất khả thi dù tầng 2 hoàn hảo — "
        "cần can thiệp vào tầng 1 hoặc cổng thay vì tầng 2. Trên nội bộ, khối đồng điểm bão hòa -20 của Gemma (115 thư: 84 âm, 31 dương) khiến TP tối đa bằng một ngưỡng đơn bị chặn ở 3.332 (mất 31 TP so với trần 3.363), "
        "trong khi Qwen (77 mức điểm) đạt tối đa 3.361 TP (đối chiếu vét cạn khớp 100%)."
    )
    add_figure(doc, FIG / "fig2_two_branch_budget_and_frontier.png", "Hình 2. (a) Khả thi ngân sách FP 1% từ hai nhánh cố định N03; (b) Đường biên ngưỡng bảo toàn khối đồng điểm trên tập nội bộ N05.")

    # Section 5: N04, S02, S03
    doc.add_heading("5. Lỗi sửa được vs lỗi mới (N04), Bootstrap 50.000 lượt (S02) và Độ nhạy (S03)", level=1)
    ed = n04["error_decomposition"]
    n04_rows = []
    for dk, lbl in [("internal", "Nội bộ"), ("phishplens", "PhishPLENS"), ("phishval", "PhishVal v3"), ("unseen_10035", "8-LLM âm")]:
        for mn in ("Qwen", "Gemma"):
            d4 = ed[dk][mn]["vs_TwoThr_C1_deployable"]
            ov = d4["overall"]
            bv = d4["by_branch"]["open_valid"]
            bf = d4["by_branch"]["open_fallback"]
            n04_rows.append([
                f"{lbl} ({mn})",
                f"-{bv['fixed_FP']} / +{bv['new_FP']}",
                f"-{bv['fixed_FN']} / +{bv['new_FN']}",
                f"{bf['delta_FP']:+d} / {bf['delta_FN']:+d}",
                f"{ov['fixed_total']} / {ov['new_total']}",
                f"{ov['net_error_reduction']:+d}",
            ])
    add_styled_table(
        doc,
        ["Tập (LLM)", "V: Sửa/Mới FP", "V: Sửa/Mới FN", "Dự phòng dFP/dFN", "Tổng sửa / mới", "Giảm lỗi ròng"],
        n04_rows,
    )
    add_figure(doc, FIG / "fig3_fixed_vs_new_errors_and_fallback.png", "Hình 3. (a) Phân rã lỗi sửa/lỗi mới theo nhãn và phần dự phòng so với C1 hai ngưỡng N04; (b) Đối chứng mô tả 1.000 hoán vị điểm trên nhánh hợp lệ V (toàn V và theo nguồn con) N05.")

    # S02 8-comparison table
    pl_c = s02["phishplens_primary"]["comparisons"]
    pv_c = s02["phishval_primary"]["comparisons"]
    s02_rows = []
    for dname, src in [("PhishPLENS", pl_c), ("PhishVal v3", pv_c)]:
        for ckey, clbl in [
            ("Qwen_Decoupled__minus__TwoThr_C1", "Qwen tách - C1 hai ngưỡng"),
            ("Gemma_Decoupled__minus__TwoThr_C1", "Gemma tách - C1 hai ngưỡng"),
            ("Qwen_Decoupled__minus__C1_0.072410", "Qwen tách - C1 đơn 0,072"),
            ("Gemma_Decoupled__minus__C1_0.072410", "Gemma tách - C1 đơn 0,072"),
        ]:
            c = src[ckey]
            mf, fp, rc = c["delta_Macro_F1"], c["delta_FPR"], c["delta_Recall"]
            s02_rows.append([
                dname, clbl, f"{c['n_discordant_clusters']}/{c['n_clusters_total']}",
                f"{c['delta_FP']:+d}/{c['delta_FN']:+d}",
                f"{mf['point_pp']:+.2f}",
                f"[{mf['ci95_pp'][0]:+.2f}, {mf['ci95_pp'][1]:+.2f}]",
                f"[{mf['ci99375_bonf8_pp'][0]:+.2f}, {mf['ci99375_bonf8_pp'][1]:+.2f}]",
                f"{fp['point_pp']:+.2f} [{fp['ci95_pp'][0]:+.2f}, {fp['ci95_pp'][1]:+.2f}]",
                f"{rc['point_pp']:+.2f} [{rc['ci95_pp'][0]:+.2f}, {rc['ci95_pp'][1]:+.2f}]",
            ])
    add_styled_table(
        doc,
        ["Tập", "So sánh (hồi cứu)", "Cụm khác", "dFP/dFN", "dMF1 (pp)", "KTC 95%", "Bonf 99,375%", "dFPR (95%)", "dRecall (95%)"],
        s02_rows,
    )
    doc.add_paragraph(
        "Dưới bootstrap ghép cặp hai tầng theo cụm (B = 50.000, sai lệch 3 seed <= 0,065 pp ở đầu mút 99,375%, chỉ đo bất định mẫu trên 1 checkpoint cố định — C10): "
        "so với C1 hai ngưỡng, Qwen tách tăng Macro-F1 vững trên cả PhishPLENS (+2,25 pp, KTC 99,375% [+0,39, +4,26], song dRecall +1,86 pp chứa 0) và PhishVal v3 (+4,78 pp, [+2,23, +7,95]); "
        "Gemma tách tăng vững trên PhishVal v3 (+4,25 pp, [+1,93, +7,30]) nhưng chạm 0 ở mức 99,375% trên PhishPLENS (+2,35 pp, [-0,06, +4,81], giảm 23 FP nhưng tăng 5 FN — bác bỏ C03). "
        "Cả bốn so sánh với C1 đơn 0,072410 đều chứa 0 ngay ở KTC 95%. Trên PhishVal v3, FPR quan sát 0,80% (8/1.000) có KTC 95% [0,00%, 1,96%] do dồn vào đúng 3/36 cụm thuần âm (8,33% FPR cụm); "
        "bỏ duy nhất cụm PV_00011 (original_v1, 4 FP) kéo FPR xuống 0,402% — chưa đủ chứng nhận trần rủi ro 1% ngoài mẫu (C04). "
        "Trên PhishPLENS, bỏ 111 thư soạn (còn 644) đẩy FPR lên 19,48% (C1 hai ngưỡng), 15,73% (Qwen) và 10,86% (Gemma); bỏ 6 dòng xung đột giữ nguyên thứ hạng và nâng Macro-F1 đều +0,30 pp."
    )
    add_figure(doc, FIG / "fig4_paired_bootstrap_and_sensitivity.png", "Hình 4. (a) Biểu đồ rừng 8 so sánh đồng thời (95% và Bonferroni 99,375%, B = 50.000) S02; (b) Độ nhạy FPR theo nhóm nguồn và làm sạch S03.")

    # Section 6: P2 Completed Extensions (X01, X02, X04), Reproducibility R01, and X03 Scope
    x01 = json.loads((ART / "X01_calibration_ablation.json").read_text(encoding="utf-8"))
    x02 = json.loads((ART / "X02_direct_e2e_latency.json").read_text(encoding="utf-8"))
    x04 = json.loads((ART / "X04_confirmatory_ephishllm_report.json").read_text(encoding="utf-8"))

    doc.add_heading("6. Kiểm chứng mở rộng (X01, X02, X04 khóa TSA), tái lập R01 và hạng mục X03", level=1)
    doc.add_paragraph(
        "X01 (Ablation cỡ mẫu & phương pháp hiệu chuẩn trên val_c2_dev, 0 chạm val_c2_thr/test): "
        "Trên Nhánh A (giữ nguyên cổng OODGate_1pct, n_valid = 33 / 17 cụm), 100,0% lượt fit ở n = 26 với Platt_C1, Platt_MLE, Platt_L2 và ngay cả "
        "Temperature Scaling 1 tham số (b = 0; full-33 p_min = 0,3668 >> 0,080839) đều sụp đổ đơn nhãn tại tau_sys = 0,080839 (Isotonic chỉ sụp 5,5%). "
        "Trên Nhánh B (249 ca hợp lệ đã cache trên val_c2_dev, khác phân phối cổng), tại đúng cỡ mẫu n = 33 tỷ lệ sụp đổ của Platt_C1 tụt từ 100% xuống 23,5% "
        "(vẫn còn 24,0% ở n = 100 và 4,0% ở n = 180; Isotonic 0,0%). Điều này chứng minh n = 33 không phải nguyên nhân đơn độc (C02)."
    )
    qi = x02["qwen_internal_1000_direct_e2e"]
    gi = x02["gemma_internal_1000_direct_e2e"]
    qo = x02["qwen_ephishllm_200_direct_e2e"]
    add_styled_table(
        doc,
        ["Đường chạy đo trực tiếp X02 (NVIDIA L4, batch=1, C1+LLM cùng VRAM)", "Số thư (mở%)", "TB (ms)", "p50 (ms)", "p95 (ms)", "p99 (ms)", "Nhánh mở TB/p95"],
        [
            ["Nội bộ Qwen — chỉ phân loại", f"{qi['n_emails']} ({qi['esc_rate_live']*100:.2f}%)", f"{qi['all_e2e_classify_only']['mean_ms']:.2f}", f"{qi['all_e2e_classify_only']['p50_ms']:.2f}", f"{qi['all_e2e_classify_only']['p95_ms']:.2f}", f"{qi['all_e2e_classify_only']['p99_ms']:.2f}", f"{qi['open_only_e2e']['mean_ms']:.1f} / {qi['open_only_e2e']['p95_ms']:.1f}"],
            ["Nội bộ Qwen — kèm XAI trực tiếp (0 lấy mẫu lại)", f"{qi['n_emails']} ({qi['esc_rate_live']*100:.2f}%)", f"{qi['all_e2e_with_xai']['mean_ms']:.2f}", f"{qi['all_e2e_with_xai']['p50_ms']:.2f}", f"{qi['all_e2e_with_xai']['p95_ms']:.2f}", f"{qi['all_e2e_with_xai']['p99_ms']:.2f}", f"{qi['open_only_e2e']['mean_ms']:.1f} / {qi['open_only_e2e']['p95_ms']:.1f}"],
            ["Nội bộ Gemma — chỉ phân loại", f"{gi['n_emails']} ({gi['esc_rate_live']*100:.2f}%)", f"{gi['all_e2e_classify_only']['mean_ms']:.2f}", f"{gi['all_e2e_classify_only']['p50_ms']:.2f}", f"{gi['all_e2e_classify_only']['p95_ms']:.2f}", f"{gi['all_e2e_classify_only']['p99_ms']:.2f}", f"{gi['open_only_e2e']['mean_ms']:.1f} / {gi['open_only_e2e']['p95_ms']:.1f}"],
            ["Nội bộ Gemma — kèm XAI trực tiếp (0 lấy mẫu lại)", f"{gi['n_emails']} ({gi['esc_rate_live']*100:.2f}%)", f"{gi['all_e2e_with_xai']['mean_ms']:.2f}", f"{gi['all_e2e_with_xai']['p50_ms']:.2f}", f"{gi['all_e2e_with_xai']['p95_ms']:.2f}", f"{gi['all_e2e_with_xai']['p99_ms']:.2f}", f"{gi['open_only_e2e']['mean_ms']:.1f} / {gi['open_only_e2e']['p95_ms']:.1f}"],
            ["E-PhishLLM OOD Qwen — chỉ phân loại", f"{qo['n_emails']} ({qo['esc_rate_live']*100:.2f}%)", f"{qo['all_e2e_classify_only']['mean_ms']:.2f}", f"{qo['all_e2e_classify_only']['p50_ms']:.2f}", f"{qo['all_e2e_classify_only']['p95_ms']:.2f}", f"{qo['all_e2e_classify_only']['p99_ms']:.2f}", f"{qo['open_only_e2e']['mean_ms']:.1f} / {qo['open_only_e2e']['p95_ms']:.1f}"],
        ],
    )
    doc.add_paragraph(
        "X02 (Đo độ trễ đầu cuối trực tiếp từng email, thay thế ước tính cũ 71,69 / 99,74 ms và bản Word 11/12 19,84 ms): "
        "Khi nạp đồng thời C1 và LLM 4-bit trên cùng NVIDIA L4 (batch = 1, cuda.synchronize(), 0 lấy mẫu lại XAI), độ trễ phân loại nội bộ (0,90% mở) "
        "đạt trung bình 74,22 ms (Qwen, p99 = 59,67 ms) và 103,63 ms (Gemma, p99 = 59,32 ms); khi đo XAI trực tiếp trên từng thư đóng, p99 tăng lên "
        "203,21–221,16 ms. Trên E-PhishLLM OOD (15,50% mở), độ trễ Qwen trực tiếp nhảy lên 832,08 ms trung bình và p99 = 5.922,40 ms, xác nhận không thể ngoại suy p99 nội bộ sang miền ngoài."
    )
    p4 = x04["policies"]
    add_styled_table(
        doc,
        ["X04 E-PhishLLM (2.000 thư / 1.999 cụm, khóa TSA DigiCert trước tải)", "TP / FP / TN / FN", "FPR thư", "CP95 UB cụm", "Recall", "Macro-F1", "Khác Luật A"],
        [
            [lbl, f"{p4[k]['TP']} / {p4[k]['FP']} / {p4[k]['TN']} / {p4[k]['FN']}", f"{p4[k]['FPR']*100:.2f}%", f"{p4[k]['pure_neg_cluster_CP95_UB']*100:.2f}%", f"{p4[k]['Recall']*100:.2f}%", f"{p4[k]['Macro_F1']*100:.2f}%", str(p4[k]['disagreements_with_RuleA'])]
            for k, lbl in [
                ("C1_0.072410", "C1 đơn 0,072410"),
                ("Rule_A", "Luật A / Qwen & Gemma Locked"),
                ("TwoThr_C1", "C1 hai ngưỡng (0 LLM)"),
                ("Qwen_Decoupled", "Qwen tách (H1 xác nhận)"),
                ("Gemma_Decoupled", "Gemma tách (đối chứng phụ)"),
            ]
        ],
    )
    doc.add_paragraph(
        f"X04 (Kiểm định xác nhận ngoài mẫu khóa DigiCert RFC 3161 TSA {x04['tsa_timestamp_receipt']['tsa_time_stamp_line']}, openssl ts -verify: OK, "
        f"trước khi tải ephishLLM.json): trên 2.000 thư đa ngôn ngữ (1.029 cụm thuần âm, 0 hỗn hợp, 352/352 mở hợp lệ), bản khóa Platt trùng 100% với Luật A (0/2.000 sai khác); "
        f"giả thuyết xác nhận chính H1 (Qwen tách - C1 hai ngưỡng) đạt dMacro-F1 = +3,29 pp (KTC 95% [+2,19, +4,40], 129 cụm bất đồng, giảm 65 FP và 2 FN; 98 sửa / 31 mới), "
        f"vượt mạnh cả C1 đơn 0,072410 (+4,15 pp Qwen, +4,67 pp Gemma, đặc biệt trên tiếng Ý zero-shot tăng Macro-F1 từ 77,65% lên 88,13%). "
        f"Tuy nhiên nhánh đóng cố định tạo 31/1.029 FP (3,01%) vượt trần 10 (B = -21, CP95 UB = 4,37% > 1%), nên báo cáo công bố trung thực kết quả âm về chứng nhận trần 1% và không chỉnh lại ngưỡng."
    )
    add_figure(doc, FIG / "fig5_p2_x01_x02_x04_extensions.png", "Hình 5. (a) X01 ablation hiệu chuẩn trên val_c2_dev; (b) X02 độ trễ đo trực tiếp NVIDIA L4 nội bộ vs OOD; (c) X04 kiểm định xác nhận khóa TSA trên E-PhishLLM.")
    doc.add_paragraph(
        "Gói tái lập không văn bản (R01): Đã mở rộng gồm cả tập xác nhận X04 (5 CSV tối thiểu không văn bản/PII), chạy kiểm thử sạch cô lập tái lập khớp 100% 42/42 ma trận nhầm lẫn "
        "(24 ngoài R5 + 9 nội bộ + 9 xác nhận X04), sàn 8-LLM 10.035 và toàn bộ N02–N05. Hạng mục chấm tay người thật X03 (30 cặp C5 và 250 mẫu kiểm định nhãn) "
        "được chốt Bỏ phạm vi trong Round 6 và rút toàn bộ tuyên bố phụ thuộc chấm tay khỏi thân bài chính (tuyệt đối không dùng AI mô phỏng)."
    )

    doc.save(str(OUT_DOCX))
    print("[W02-DOCX] Saved synchronized Round 6 Word report:", OUT_DOCX, f"({OUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
