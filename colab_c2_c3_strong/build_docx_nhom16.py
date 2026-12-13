from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(r"c:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
STRONG_DIR = ROOT / "colab_c2_c3_strong"
OUT_DOCX = STRONG_DIR / "Nhom16_BaoCao_C2_C3.docx"

BLACK = RGBColor(0x00, 0x00, 0x00)
GRAY = RGBColor(0x44, 0x44, 0x44)


def set_cell_bg(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=55, bottom=55, left=85, right=85):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_clean_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_section(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)
    r.font.color.rgb = BLACK
    return p


def add_sub(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.color.rgb = BLACK
    return p


def add_text(doc: Document, text: str, space_after: float = 4.5, italic: bool = False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.18
    r = p.add_run(text)
    r.italic = italic
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.color.rgb = GRAY if italic else BLACK
    return p


def add_line(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.first_line_indent = Cm(-0.35)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.16
    r = p.add_run("- " + text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.color.rgb = BLACK
    return p


def add_table(doc: Document, headers: list[str], rows: list[list[str]], bold_rows=None, font_size=9.5, right_cols=None):
    bold_rows = set(bold_rows or [])
    right_cols = set(right_cols or [])
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_clean_borders(tbl)

    hdr = tbl.rows[0]
    hdr._tr.get_or_add_trPr().append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for j, h in enumerate(headers):
        c = hdr.cells[j]
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_bg(c, "EEEEEE")
        set_cell_margins(c)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_cols else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.color.rgb = BLACK

    for i, vals in enumerate(rows):
        row = tbl.rows[i + 1]
        is_b = i in bold_rows
        for j, val in enumerate(vals):
            c = row.cells[j]
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(c)
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.bold = is_b
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.font.color.rgb = BLACK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 5.3):
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(6)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)
    r.font.color.rgb = GRAY


def build():
    doc = Document()
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(1.8)
        sec.bottom_margin = Cm(1.8)
        sec.left_margin = Cm(2.2)
        sec.right_margin = Cm(2.0)

    # Compact course report header
    p_t = doc.add_paragraph()
    p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t.paragraph_format.space_after = Pt(6)
    rt = p_t.add_run("BÁO CÁO TIẾN ĐỘ MÔN HỌC: HỌC MÁY CHO BẢO MẬT\nCONTRIBUTION 2 & CONTRIBUTION 3")
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(14)
    rt.font.color.rgb = BLACK

    # Info table (clean 2-col metadata block like standard class reports)
    info_tbl = doc.add_table(rows=5, cols=2)
    info_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_clean_borders(info_tbl)
    info_rows = [
        ("Đề tài", "Email Phishing Detection (Phát hiện email phishing do LLM sinh và phishing không chứa URL)"),
        ("Nhóm thực hiện", "Nhóm 16"),
        ("Thành viên", "Nguyễn Văn Thiên Phúc  |  Nguyễn Minh Vũ  |  Trần Hoàng Trung"),
        ("Giảng viên", "Đỗ Minh Tiến"),
        ("Môi trường chạy", "Google Colab Pro (GPU Tesla T4 15,6 GB) và Kaggle CPU (tiền xử lý dữ liệu V2.5.1)"),
    ]
    for i, (k, v) in enumerate(info_rows):
        c0, c1 = info_tbl.rows[i].cells
        set_cell_bg(c0, "F3F3F3")
        set_cell_margins(c0, top=45, bottom=45, left=80, right=80)
        set_cell_margins(c1, top=45, bottom=45, left=80, right=80)
        c0.width = Cm(3.8)
        c1.width = Cm(13.0)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(k)
        r0.bold = True
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(11)
        p1 = c1.paragraphs[0]
        p1.paragraph_format.space_after = Pt(0)
        r1 = p1.add_run(v)
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(11)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)

    # 1. Tong quan ngan gon
    add_section(doc, "1. Tóm tắt phần đã làm")
    add_text(
        doc,
        "Đề tài của nhóm dùng kiến trúc 2 tầng: Tầng 1 (C1) lọc nhanh các email rõ ràng; Tầng 2 (C2) dùng LLM mã nguồn mở "
        "chỉ đọc các email mà Tầng 1 còn phân vân (vùng xám) và trích câu bằng chứng giải thích (C3). "
        "Để chạy kịp báo cáo C2 và C3 trong khi tiền xử lý bản sạch V2.5.1 (400.604 email) vừa hoàn tất trên Kaggle CPU và chuẩn bị train "
        "XLM-RoBERTa ở C1, nhóm dùng chuẩn đầu vào 17 cột với Tầng 1 tạm là M0 (TF-IDF + 16 đặc trưng văn phong + Logistic Regression). "
        "Dữ liệu đã chia tách cụm không trùng giữa train, val_cal_c1, val_c2_tune và test.",
    )

    # 2. Contribution 2
    add_section(doc, "2. Contribution 2: Phân luồng hai tầng theo độ bất định (Cascade)")

    add_sub(doc, "2.1. Cách làm")
    add_line(doc, "Hiệu chuẩn xác suất Tầng 1 bằng Temperature Scaling trên tập val_cal_c1 (T = 0,541), giúp sai số hiệu chuẩn ECE giảm 11,8 lần (từ 0,0342 xuống 0,0029; trên 17.452 email test đạt 0,0031).")
    add_line(doc, "Tính độ bất định Entropy của Tầng 1 và chọn ngưỡng trên val_c2_tune: 85–95% email tự tin dừng ở Tầng 1 (0,20 ms/email), chỉ đẩy 5–15% ca phân vân nhất sang Tầng 2.")
    add_line(doc, "Thử nghiệm 2 cấu hình Tầng 2 trên cùng dữ liệu text_canonical (đã ẩn danh link thành <URL> và thực thể thành <ENT>): Vòng 1 chạy Qwen/Qwen3.5-4B 4-bit zero-shot; Vòng 2 nâng lên Qwen/Qwen3-8B 4-bit kèm 4 ví dụ mẫu (lấy rời cụm từ val_c2_tune), khai báo <URL>/<ENT> trung tính, yêu cầu phân tích trước khi chốt nhãn và lấy xác suất trực tiếp từ token logits.")

    add_sub(doc, "2.2. Kết quả thực nghiệm C2")
    add_text(doc, "Bảng 1. Khả năng lọc vùng lỗi của cổng Entropy trên 17.452 email test:", space_after=2)
    add_table(
        doc,
        headers=["Mức đẩy Tầng 2", "Ngưỡng Entropy", "Tỷ lệ đẩy thực", "Sai ở nhóm tự tin", "Sai ở vùng xám", "Mức gom lỗi"],
        rows=[
            ["Top 5%", "H ≥ 0,2574", "4,76%", "0,61%", "20,94%", "34,3 lần"],
            ["Top 10%", "H ≥ 0,1145", "9,10%", "0,40%", "13,35%", "33,4 lần"],
            ["Top 15%", "H ≥ 0,0650", "13,99%", "0,36%", "9,05%", "25,1 lần"],
        ],
        bold_rows={0},
        font_size=9.5,
        right_cols={1, 2, 3, 4, 5},
    )

    add_text(doc, "Bảng 2. So sánh hiệu năng và tốc độ trên test_pilot_1000 (1.007 email, 742 cụm):", space_after=2)
    add_table(
        doc,
        headers=["Cấu hình", "Đẩy S2", "Latency (ms)", "Macro-F1", "Non-Qwen F1", "Private OOD F1", "Ham FPR", "8-LLM Ham FPR"],
        rows=[
            ["Stage-1 Only (M0)", "0%", "0,20", "0,9122", "0,8855", "0,7172", "5,68%", "12,00%"],
            ["Stage-2 Only — Qwen3.5-4B (60 mẫu)", "100%", "1.498,26", "0,8448", "—", "—", "—", "—"],
            ["Stage-2 Only — Qwen3-8B (60 mẫu)", "100%", "3.285,03", "0,8670", "—", "—", "—", "—"],
            ["Cascade 15% — 4B ReplaceOnly", "14,9%", "223,38", "0,8849", "0,8578", "—", "10,91%", "17,00%"],
            ["Cascade 15% — 4B Fusion (α=0,70)", "14,9%", "223,38", "0,9108", "0,8835", "—", "5,68%", "10,00%"],
            ["Cascade 15% — Qwen3-8B (Vòng 2)", "15,0%", "492,79", "0,9212", "0,8985", "0,7948", "4,55%", "2,00%"],
        ],
        bold_rows={5},
        font_size=9.0,
        right_cols={1, 2, 3, 4, 5, 6, 7},
    )

    add_text(doc, "Bảng 3. Độ chính xác chi tiết theo từng nhóm trong vùng xám:", space_after=2)
    add_table(
        doc,
        headers=["Nhóm dữ liệu vùng xám", "Số mẫu", "Stage-1 M0", "Qwen3.5-4B (V1)", "Qwen3-8B (V2)"],
        rows=[
            ["unseen_8llm_ham_ood (ham do 8 LLM viết)", "35–37", "71,43%", "54,05%", "100,00% (35/35)"],
            ["private_manual (OOD thực tế)", "59–67", "50,85%", "52,24%", "72,88%"],
            ["phishfuzzer_commercial_spam (quảng cáo = 0)", "16–18", "81,25%", "33,33%", "75,00%"],
            ["human_mixed (ham cũ)", "20–22", "100,00%", "72,73%", "85,00%"],
            ["pure_phishing / public_seeded / spam_mixed", "9 / 5 / 7", "100 / 100 / 100%", "88,9 / 80 / 100%", "100 / 100 / 100%"],
            ["modern_bec_2llm (BEC tinh vi)", "62–68", "85,48%", "67,65%", "59,68%"],
        ],
        bold_rows={0, 1, 2},
        font_size=9.5,
        right_cols={1, 2, 3, 4},
    )

    add_figure(
        doc,
        STRONG_DIR / "c2_pareto_strong.png",
        "Hình 1. Biểu đồ so sánh độ trễ và Macro-F1 của hệ thống Cascade (Qwen3-8B 4-bit trên Tesla T4).",
        width_in=5.2,
    )

    add_text(
        doc,
        "Nhận xét C2: Cổng Entropy lọc trúng nhóm dễ sai (sai cao gấp 34,3 lần ở Top-5%). Ở Vòng 1, Qwen3.5-4B zero-shot hay "
        "nhận nhầm spam và ham thành phishing nên ReplaceOnly tụt xuống 0,8849 (nhưng Fusion α=0,70 kéo lại được 0,9108). "
        "Sang Vòng 2 với Qwen3-8B (4-shot + phân tích trước + logit thật), Cascade 15% vượt Stage-1 (0,9122 lên 0,9212; nhóm "
        "Non-Qwen tăng từ 0,8855 lên 0,8985), đẩy Private/Manual lên 0,7948 (+7,8%), giảm báo nhầm ham 8-LLM từ 12% xuống 2%, "
        "và nhanh hơn 6,67 lần so với chạy LLM toàn bộ.",
    )

    # 3. Contribution 3
    add_section(doc, "3. Contribution 3: Giải thích neo bằng chứng và kiểm định trung thực (XAI)")

    add_sub(doc, "3.1. Cách làm")
    add_line(doc, "Tier-1 XAI (85–90% email dừng Tầng 1): trích Top-5 cụm từ quan trọng nhất (2,25 ms/email), kiểm tra bằng Comprehensiveness (xóa Top-5 so với xóa ngẫu nhiên) và Sufficiency.")
    add_line(doc, "Tier-2 XAI (10–15% email lên LLM): ép LLM trích nguyên văn 1–3 câu bằng chứng (evidence_spans) từ email. Đo 2 chỉ số: Citation Grounding (kiểm tra câu trích có tồn tại thật trong email không) và Counterfactual Faithfulness (xóa đúng các câu LLM trích rồi chạy lại chính LLM đó, so độ tụt xác suất với xóa ngẫu nhiên cùng độ dài, kiểm định Bootstrap CI 95% theo cụm).")

    add_sub(doc, "3.2. Kết quả thực nghiệm C3")
    add_text(doc, "Bảng 4. Kết quả kiểm định XAI ở cả hai tầng:", space_after=2)
    add_table(
        doc,
        headers=["Tầng & Chỉ số đánh giá", "Bằng chứng trích xuất", "Xóa ngẫu nhiên đối chứng", "Ghi chú"],
        rows=[
            ["Tier-1 (n=300): Comprehensiveness (Δp)", "0,1377", "0,0065", "Gấp 21,2 lần (2,25 ms/email)"],
            ["Tier-1 (n=300): Decision Flip Rate", "15,67%", "2,33%", "Gấp 6,7 lần; Sufficiency = -0,0382"],
            ["Tier-2 Qwen3.5-4B: Exact / Fuzzy Grounding", "98,00% / 99,67%", "—", "99,14% email 0% bịa (233 email)"],
            ["Tier-2 Qwen3.5-4B: Counterfactual Δp / Flip (n=45)", "0,1764 / 26,67%", "0,0438 / 6,67%", "Gain +0,1326 CI [+0,0669; +0,2055]"],
            ["Tier-2 Qwen3-8B: Exact / Fuzzy Grounding", "97,00% / 97,47%", "—", "94,84% email 0% bịa (213 email)"],
            ["Tier-2 Qwen3-8B: Counterfactual Δp / Flip (n=35)", "0,2802 / 40,00%", "0,1634 / 22,86%", "Gain +0,1168 CI [+0,0258; +0,2416]"],
        ],
        bold_rows={0, 4, 5},
        font_size=9.2,
        right_cols={1, 2},
    )

    add_figure(
        doc,
        STRONG_DIR / "c3_faithfulness_strong.png",
        "Hình 2. Tỷ lệ trích đúng nguyên văn (trái) và kiểm định Counterfactual Faithfulness trên Qwen3-8B (phải).",
        width_in=5.3,
    )

    add_sub(doc, "3.3. Hai ví dụ thực tế đáng chú ý từ C3")
    add_line(
        doc,
        "C3 phát hiện lỗi hiểu nhầm thẻ <ENT> của bản 4B (và giúp sửa ở bản 8B): Trên email BEC không URL ('Strategic Partnership Opportunity | Dear <ENT>...'), Qwen3.5-4B báo phishing (p = 0,738) và chỉ ra đúng 1 bằng chứng là '<ENT>'. Khi xóa chữ '<ENT>', xác suất tụt xuống 0,081 (xóa ngẫu nhiên vẫn 0,738). Nhờ phát hiện này, sang bản 8B nhóm khai báo rõ <ENT> là thẻ ẩn danh nên tỷ lệ báo nhầm ham 8-LLM giảm từ 17% xuống còn 2%.",
    )
    add_line(
        doc,
        "Ca Tầng 1 bỏ sót nhưng Tầng 2 bắt trúng và giải thích chuẩn (row_id = 356, nhãn thật Phishing): Email giả ResearchGate gửi giảng viên bị Tầng 1 M0 bỏ sót (p = 0,0604), nhưng Qwen3-8B bắt trúng (p = 0,8858) và trích 2 câu 'Click here to proceed: <URL>' và 'Your prompt attention to this matter is greatly appreciated'. Xóa đúng 2 câu này khiến xác suất tụt thẳng xuống 0,1142 (đổi nhãn), còn xóa ngẫu nhiên cùng độ dài vẫn giữ 0,7692.",
    )

    # 4. Viec lam tiep
    add_section(doc, "4. Hạn chế còn lại và bước tiếp theo")
    add_line(doc, "Ghép Tầng 1 thật: thay M0 bằng mô hình XLM-RoBERTa-base (C1.2.1) chạy trên dữ liệu chuẩn V2.5.1 vừa xử lý xong trên Kaggle.")
    add_line(doc, "Cải thiện nhánh modern_bec_2llm (hiện mới đạt 59,68% trên Qwen3-8B): bổ sung thêm 2 ví dụ BEC không URL vào prompt (6-shot) và tune lại trọng số trộn α trên tập val_c2_tune đầy đủ (6.827 mẫu) của V2.5.1.")
    add_line(doc, "Chạy thêm 1 LLM khác họ Qwen (như Llama-3.1-8B) và hoàn thiện phần tấn công né tránh thích ứng (C5) sau khi ghép xong C1 + C2.")

    doc.save(str(OUT_DOCX))
    print(f"SAVED_NHOM16_DOCX: {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build()
