from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(r"c:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat")
STRONG_DIR = ROOT / "colab_c2_c3_strong"
OUT_DOCX = STRONG_DIR / "BAO_CAO_C2_C3_NOP_THAY.docx"

BLACK = RGBColor(0x00, 0x00, 0x00)
GRAY = RGBColor(0x44, 0x44, 0x44)


def set_cell_bg(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=70, bottom=70, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_academic_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_h1(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)
    r.font.color.rgb = BLACK
    return p


def add_h2(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)
    r.font.color.rgb = BLACK
    return p


def add_body(doc: Document, text: str, indent: bool = True, space_after: float = 6, italic: bool = False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.25
    if indent:
        p.paragraph_format.first_line_indent = Cm(1.0)
    r = p.add_run(text)
    r.italic = italic
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)
    r.font.color.rgb = BLACK
    return p


def add_simple_item(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(1.0)
    p.paragraph_format.first_line_indent = Cm(-0.4)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.22
    r = p.add_run("- " + text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(13)
    r.font.color.rgb = BLACK
    return p


def add_table_caption(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    r.font.color.rgb = BLACK


def add_academic_table(doc: Document, headers: list[str], rows: list[list[str]], bold_rows=None, font_size=10.0, right_cols=None):
    bold_rows = set(bold_rows or [])
    right_cols = set(right_cols or [])
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_academic_table_borders(tbl)

    # Header row
    hdr = tbl.rows[0]
    hdr._tr.get_or_add_trPr().append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for j, h in enumerate(headers):
        c = hdr.cells[j]
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_bg(c, "EAEAEA")
        set_cell_margins(c, top=70, bottom=70, left=75, right=75)
        tcPr = c._tc.get_or_add_tcPr()
        tcPr.append(parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            f'</w:tcBorders>'
        ))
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
            set_cell_margins(c, top=55, bottom=55, left=75, right=75)
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            r = p.add_run(val)
            r.bold = is_b
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.font.color.rgb = BLACK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(5)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 5.6):
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(11)
    r.font.color.rgb = GRAY


def build_doc():
    doc = Document()

    # Standard Vietnamese academic A4 margins (left 3cm, right 2cm, top/bottom 2cm)
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(3.0)
        sec.right_margin = Cm(2.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(13)
    normal.font.color.rgb = BLACK

    # Header block (clean university report style)
    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_uni.paragraph_format.space_after = Pt(2)
    r = p_uni.add_run("TRƯỜNG ĐẠI HỌC CÔNG THƯƠNG TP. HỒ CHÍ MINH\nHọc phần: Học máy cho bảo mật   |   Giảng viên: Đỗ Minh Tiến")
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.color.rgb = BLACK

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(10)
    p_title.paragraph_format.space_after = Pt(4)
    rt = p_title.add_run("BÁO CÁO THỰC NGHIỆM CONTRIBUTION 2 VÀ CONTRIBUTION 3")
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(15)
    rt.font.color.rgb = BLACK

    p_topic = doc.add_paragraph()
    p_topic.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_topic.paragraph_format.space_after = Pt(12)
    rtop = p_topic.add_run(
        "Đề tài: Phát hiện email phishing do LLM sinh và phishing không chứa URL\n"
        "(C2: Hệ thống phân luồng hai tầng theo độ bất định; C3: Giải thích neo bằng chứng và kiểm định độ trung thực)"
    )
    rtop.italic = True
    rtop.font.name = "Times New Roman"
    rtop.font.size = Pt(12)
    rtop.font.color.rgb = GRAY

    # ==================== INTRO ====================
    add_h1(doc, "1. Bối cảnh và thiết lập thực nghiệm")
    add_body(
        doc,
        "Trong đề tài phát hiện email phishing do LLM sinh và phishing không chứa URL, nhóm em chia hệ thống thành "
        "hai tầng xử lý chính. Tầng 1 (Contribution 1) là mô hình nhỏ có giám sát để lọc nhanh phần lớn email rõ ràng. "
        "Tầng 2 (Contribution 2 và Contribution 3) là mô hình ngôn ngữ lớn mã nguồn mở (open-weight LLM chạy 4-bit) "
        "chỉ nhận các email mà Tầng 1 còn phân vân để phân tích sâu hơn và trích ra câu bằng chứng giải thích.",
    )
    add_body(
        doc,
        "Để C2 và C3 có thể chạy và kiểm định độc lập trong lúc hoàn thiện tiền xử lý bản V2.5.1 (400.604 email, vừa chạy xong "
        "trên Kaggle CPU) và chuẩn bị train mô hình XLM-RoBERTa ở C1, nhóm em chốt trước chuẩn dữ liệu giao tiếp gồm 17 cột "
        "giữa Tầng 1 và Tầng 2. Trong báo cáo này, đầu vào Tầng 1 sử dụng mô hình baseline M0 (TF-IDF kết hợp 16 đặc trưng văn phong "
        "và hồi quy logistic đã hiệu chuẩn), chạy trên tập dữ liệu đã tách cụm để không trùng cluster_group_id giữa 4 phần: "
        "train, val_cal_c1 (dùng để hiệu chuẩn Tầng 1), val_c2_tune (dùng để chọn ngưỡng và hiệu chuẩn Tầng 2), và test. "
        "Toàn bộ thử nghiệm Tầng 2 và C3 được chạy thực tế trên Google Colab Pro (GPU Tesla T4 15,6 GB). Khi train xong "
        "XLM-RoBERTa ở C1, nhóm chỉ cần thay đúng hai file parquet đầu vào là chạy lại được toàn bộ kết quả cuối.",
    )

    # ==================== PART 2: CONTRIBUTION 2 ====================
    add_h1(doc, "2. Contribution 2: Hệ thống phân luồng hai tầng theo độ bất định (Cascade)")

    add_h2(doc, "2.1. Ý tưởng và cách triển khai")
    add_body(
        doc,
        "Mô hình nhỏ ở Tầng 1 xử lý rất nhanh (trung bình 0,20 ms mỗi email trên CPU) nhưng dễ sai ở những ca khó hoặc khác "
        "phân phối dữ liệu train, ví dụ email doanh nghiệp không chứa URL, tập dữ liệu thực tế Private/Manual, hoặc email hợp lệ "
        "do các LLM khác viết (tỷ lệ báo nhầm lên tới 12,0%). Nếu bỏ Tầng 1 và đưa toàn bộ 100% email qua LLM thì thời gian xử lý "
        "tăng lên hàng giây mỗi email, đồng thời qua thực nghiệm nhóm cũng thấy LLM chạy chay (zero-shot) không hề thắng mô hình "
        "có giám sát trên dữ liệu phổ thông.",
    )
    add_body(
        doc,
        "Vì vậy nhóm em thiết kế cơ chế phân luồng hai tầng gồm 3 bước. Thứ nhất, hiệu chuẩn lại xác suất đầu ra của Tầng 1 "
        "bằng Temperature Scaling trên tập val_cal_c1 để xác suất phản ánh đúng độ tin cậy thực tế. Thứ hai, tính độ bất định "
        "Shannon Entropy từ xác suất đã hiệu chuẩn và chọn ngưỡng cắt trên tập val_c2_tune: khoảng 85% đến 95% email mà Tầng 1 "
        "tự tin sẽ kết luận ngay, chỉ đẩy 5% đến 15% ca vùng xám (entropy cao nhất) sang Tầng 2. Thứ ba, ở Tầng 2, nội dung email "
        "được đặt trong thẻ <email_content> để hạn chế prompt injection, yêu cầu LLM trả về định dạng JSON và hỗ trợ trộn xác suất "
        "hai tầng (Calibrated Fusion: p = α·p1 + (1−α)·p2).",
    )
    add_body(
        doc,
        "Nhóm em thử nghiệm 2 phiên bản Tầng 2 trên cùng dữ liệu đầu vào text_canonical (đã chuẩn hóa link thành <URL> và thực thể "
        "thành <ENT> để so sánh công bằng, tránh rò rỉ metadata giữa các bộ dữ liệu):",
    )
    add_simple_item(
        doc,
        "Vòng 1 dùng Qwen/Qwen3.5-4B (4-bit NF4), chạy zero-shot, tắt chế độ suy luận (enable_thinking=False) và lấy con số "
        "prob_phish do mô hình tự viết trong JSON.",
    )
    add_simple_item(
        doc,
        "Vòng 2 dùng Qwen/Qwen3-8B (4-bit NF4, chiếm tối đa 9,70 GB VRAM trên T4) sau khi rút kinh nghiệm từ các lỗi mà C3 "
        "chỉ ra ở Vòng 1. Cụ thể, nhóm em bổ sung 4 điểm: ghi rõ trong prompt rằng <URL> và <ENT> là thẻ ẩn danh trung tính "
        "(không phải dấu hiệu lừa đảo); thêm 4 ví dụ mẫu (few-shot) rút từ phần dư của val_c2_tune (đã kiểm tra bằng assert "
        "không trùng cụm nào với val và test) để phân biệt rõ email bình thường, spam quảng cáo, phishing BEC không URL và "
        "phishing đánh cắp tài khoản; yêu cầu mô hình viết phần phân tích ngắn và câu bằng chứng trước rồi mới chốt nhãn; "
        "và lấy xác suất trực tiếp từ hiệu logit của token dự đoán ('ph' so với 'non') ngay trong quá trình sinh thay vì dùng "
        "con số mô hình tự gõ.",
    )

    add_h2(doc, "2.2. Kết quả hiệu chuẩn Tầng 1 và khả năng lọc vùng xám")
    add_body(
        doc,
        "Sau khi hiệu chuẩn bằng Temperature Scaling (T = 0,541 trên val_cal_c1), sai số hiệu chuẩn ECE giảm 11,8 lần "
        "(từ 0,0342 xuống 0,0029 trên tập val_cal_c1 và đạt 0,0031 trên toàn bộ 17.452 email của tập test_strict_full, với "
        "Macro-F1 = 0,9725 và ROC-AUC = 0,9969). Kiểm tra trên 17.452 email test ở Bảng 1 cho thấy cổng Entropy gom đúng "
        "nhóm dễ sai vào vùng xám: chỉ cần đẩy 4,76% email có entropy cao nhất, tỷ lệ sai của nhóm này lên tới 20,94%, cao gấp "
        "34,3 lần so với phần 95,24% email còn lại (chỉ sai 0,61%).",
    )

    add_table_caption(doc, "Bảng 1. Tỷ lệ sai của Tầng 1 giữa nhóm tự tin và nhóm vùng xám trên 17.452 email test.")
    add_academic_table(
        doc,
        headers=[
            "Ngân sách đẩy (val_c2_tune)",
            "Ngưỡng Entropy",
            "Tỷ lệ đẩy thực",
            "Tỷ lệ sai nhóm tự tin",
            "Tỷ lệ sai vùng xám",
            "Tỷ lệ tập trung lỗi",
        ],
        rows=[
            ["Top 5%", "H ≥ 0,2574", "4,76%", "0,61%", "20,94%", "34,3 lần"],
            ["Top 10%", "H ≥ 0,1145", "9,10%", "0,40%", "13,35%", "33,4 lần"],
            ["Top 15%", "H ≥ 0,0650", "13,99%", "0,36%", "9,05%", "25,1 lần"],
            ["Top 20%", "H ≥ 0,0404", "18,91%", "0,29%", "7,09%", "24,4 lần"],
        ],
        bold_rows={0},
        font_size=10.0,
        right_cols={1, 2, 3, 4, 5},
    )

    add_h2(doc, "2.3. So sánh hiệu năng và độ trễ giữa hai vòng Tầng 2")
    add_body(
        doc,
        "Nhóm em đánh giá hệ thống hai tầng trên tập test_pilot_1000 (gồm 1.007 email thuộc 742 cụm, được lấy phân tầng có đủ "
        "các ca khó như Private/Manual, BEC không URL, spam quảng cáo và ham do 8 LLM sinh). Bảng 2 và Hình 1 tổng hợp kết quả "
        "đo thực tế trên GPU T4.",
    )

    add_table_caption(doc, "Bảng 2. So sánh hiệu năng và tốc độ trên tập test_pilot_1000 (cùng đầu vào text_canonical).")
    add_academic_table(
        doc,
        headers=[
            "Cấu hình thử nghiệm",
            "Đẩy S2",
            "Tốc độ TB (ms)",
            "Macro-F1",
            "Non-Qwen F1",
            "Private OOD F1",
            "Ham FPR",
            "Spam FPR",
            "8-LLM Ham FPR",
        ],
        rows=[
            ["Stage-1 Only (M0)", "0,0%", "0,20", "0,9122", "0,8855", "0,7172", "5,68%", "4,67%", "12,00%"],
            ["Stage-2 Only — Qwen3.5-4B (60 mẫu)*", "100%", "1.498,26", "0,8448", "—", "—", "—", "—", "—"],
            ["Stage-2 Only — Qwen3-8B (60 mẫu)*", "100%", "3.285,03", "0,8670", "—", "—", "—", "—", "—"],
            ["Cascade 15% — 4B ReplaceOnly (α=0)", "14,9%", "223,38", "0,8849", "0,8578", "—", "10,91%", "8,00%", "17,00%"],
            ["Cascade 15% — 4B Fusion (α=0,70)", "14,9%", "223,38", "0,9108", "0,8835", "—", "5,68%", "5,33%", "10,00%"],
            ["Cascade 15% — Qwen3-8B Strong", "15,0%", "492,79", "0,9212", "0,8985", "0,7948", "4,55%", "5,33%", "2,00%"],
        ],
        bold_rows={5},
        font_size=9.0,
        right_cols={1, 2, 3, 4, 5, 6, 7, 8},
    )
    add_body(
        doc,
        "*Ghi chú: Trên cùng 60 mẫu lấy ngẫu nhiên để đo Stage-2 Only, mô hình Tầng 1 (M0) đạt Macro-F1 = 0,9250. "
        "Khi chỉ đẩy 15% vùng xám lên Qwen3-8B, tốc độ trung bình là 492,79 ms/email, nhanh hơn 6,67 lần so với chạy LLM 100%.",
        indent=False,
        space_after=6,
        italic=True,
    )

    add_figure(
        doc,
        STRONG_DIR / "c2_pareto_strong.png",
        "Hình 1. Tương quan giữa thời gian xử lý trung bình và Macro-F1 trên tập test_pilot_1000 (Qwen/Qwen3-8B 4-bit trên Tesla T4).",
        width_in=5.5,
    )

    add_body(
        doc,
        "Nhìn vào Bảng 2 và bảng phân rã 8 nhóm dữ liệu trong vùng xám ở Bảng 3, có thể rút ra 3 kết quả chính. "
        "Thứ nhất, ở Vòng 1 khi chạy Qwen3.5-4B zero-shot và tắt suy luận, mô hình bị quá tự tin (T_llm = 2,85) và hay nhận nhầm "
        "spam quảng cáo cũng như ham đã ẩn danh thành phishing, nên nếu thay hẳn quyết định Tầng 1 (ReplaceOnly) thì Macro-F1 tụt "
        "từ 0,9122 xuống 0,8849; lúc này cơ chế trộn điểm Calibrated Fusion (α = 0,70) giúp giữ lại điểm số (lên 0,9108, ROC-AUC đạt 0,9714).",
    )
    add_body(
        doc,
        "Thứ hai, sau khi đổi sang Qwen3-8B kèm 4-shot, yêu cầu phân tích trước khi chốt nhãn và lấy xác suất từ logit thật "
        "(NLL giảm từ 0,3822 xuống 0,3737), Cascade 15% vượt hẳn Tầng 1 lẫn Stage-2 Only: Macro-F1 tổng tăng từ 0,9122 lên 0,9212, "
        "riêng trên nhóm Private/Manual (phần khó nhất mà Tầng 1 chỉ đúng 50,85%) tăng từ 0,7172 lên 0,7948 (độ chính xác tăng "
        "22 điểm phần trăm lên 72,88%). Đặc biệt, tỷ lệ báo nhầm trên tập email hợp lệ do 8 LLM khác viết (unseen_8llm_ham_ood) "
        "giảm từ 12,0% xuống còn 2,0% (đúng 35/35 email trong vùng xám), còn độ chính xác trên commercial spam tăng từ 33,33% lên 75,00%.",
    )
    add_body(
        doc,
        "Thứ ba, để kiểm tra xem việc dùng Qwen3-8B có bị thiên vị với các email do Qwen3-30B sinh ra hay không, nhóm em đo riêng "
        "chỉ số Non-Qwen Macro-F1 (loại hết mẫu có nguồn Qwen). Kết quả nhóm Non-Qwen còn tăng mạnh hơn tổng thể (+1,30%, từ 0,8855 "
        "lên 0,8985), cho thấy mức cải thiện không đến từ thiên vị cùng họ mô hình.",
    )

    add_table_caption(doc, "Bảng 3. Độ chính xác theo từng nhóm dữ liệu trong vùng xám được đẩy lên Tầng 2.")
    add_academic_table(
        doc,
        headers=[
            "Nhóm dữ liệu vùng xám",
            "Số mẫu (dương)",
            "Stage-1 M0",
            "Qwen3.5-4B (Vòng 1)",
            "4B Fusion (α=0,70)",
            "Qwen3-8B (Vòng 2)",
        ],
        rows=[
            ["unseen_8llm_ham_ood (ham 8 LLM)", "35–37 (0)", "71,43%", "54,05%", "75,68%", "100,00% (35/35)"],
            ["private_manual (OOD thực tế)", "59–67 (24–29)", "50,85%", "52,24%", "55,22%", "72,88%"],
            ["phishfuzzer_commercial_spam", "16–18 (0)", "81,25%", "33,33%", "72,22%", "75,00%"],
            ["human_mixed (ham cũ)", "20–22 (0)", "100,00%", "72,73%", "100,00%", "85,00%"],
            ["pure_phishing / public / spam_mixed", "9 / 5 / 7", "100 / 100 / 100%", "88,9 / 80,0 / 100%", "88,9 / 100 / 100%", "100 / 100 / 100%"],
            ["modern_bec_2llm (BEC tinh vi)", "62–68 (27–30)", "85,48%", "67,65%", "83,82%", "59,68%"],
        ],
        bold_rows={0, 1, 2},
        font_size=9.5,
        right_cols={1, 2, 3, 4, 5},
    )

    # ==================== PART 3: CONTRIBUTION 3 ====================
    add_h1(doc, "3. Contribution 3: Giải thích neo bằng chứng và kiểm định độ trung thực (XAI)")

    add_h2(doc, "3.1. Cách thiết kế giải thích hai tầng và tiêu chí đo")
    add_body(
        doc,
        "Một hạn chế hay gặp khi dùng LLM giải thích kết quả phát hiện phishing là mô hình dễ bịa ra câu chữ không có trong email "
        "(hallucination), hoặc viết lý do nghe hợp lý nhưng thực tế không phải nguyên nhân khiến mô hình ra quyết định. Để giải quyết "
        "vấn đề này và giữ đúng cấu trúc hai tầng của C2, nhóm em triển khai XAI theo hai mức:",
    )
    add_simple_item(
        doc,
        "Mức 1 (Tier-1 XAI, áp dụng cho 85% đến 90% email dừng ở Tầng 1): rút trực tiếp 5 cụm từ có trọng số đóng góp lớn nhất "
        "với tốc độ trung bình 2,25 ms/email trên CPU, sau đó đánh giá bằng Comprehensiveness (xóa 5 cụm từ này xem xác suất tụt "
        "bao nhiêu so với xóa ngẫu nhiên cùng độ dài) và Sufficiency (chỉ giữ lại đúng 5 cụm từ đó).",
    )
    add_simple_item(
        doc,
        "Mức 2 (Tier-2 XAI, áp dụng cho 10% đến 15% email lên LLM): bắt buộc LLM trích nguyên văn 1 đến 3 đoạn ngắn (evidence_spans) "
        "từ nội dung email rồi kiểm định theo hai bước. Bước 1 đo Citation Grounding (tỷ lệ đoạn trích có mặt thật trong email, khớp "
        "chính xác từng ký tự hoặc khớp mờ từ 90% trở lên). Bước 2 đo Counterfactual Faithfulness: xóa đúng các đoạn LLM vừa trích "
        "khỏi email rồi đưa lại cho chính LLM chấm lần nữa, so mức tụt xác suất (Δp) và tỷ lệ đổi nhãn với trường hợp xóa một đoạn "
        "ngẫu nhiên cùng độ dài, kiểm định khoảng tin cậy 95% bằng Cluster Bootstrap (1.000 lần theo cluster_group_id).",
    )

    add_h2(doc, "3.2. Kết quả kiểm định Tier-1 và Tier-2 XAI")
    add_body(
        doc,
        "Trên 300 email test ở Tier-1 (Bảng 4), khi xóa đúng 5 cụm từ được trích xuất thì xác suất trung bình giảm 0,1377 "
        "(gấp 21,2 lần mức giảm 0,0065 khi xóa ngẫu nhiên cùng độ dài) và tỷ lệ đảo quyết định đạt 15,67% (gấp 6,7 lần xóa ngẫu nhiên). "
        "Chỉ số Sufficiency đạt -0,0382 cho thấy chỉ giữ 5 cụm từ này vẫn bảo toàn đủ tín hiệu phân loại.",
    )

    add_table_caption(doc, "Bảng 4. Kết quả kiểm định Tier-1 Extractive XAI trên 300 email test (2,25 ms/email).")
    add_academic_table(
        doc,
        headers=["Chỉ số đánh giá (n = 300)", "Top-5 cụm từ trích xuất", "Xóa ngẫu nhiên cùng độ dài", "So sánh"],
        rows=[
            ["Comprehensiveness (mức tụt xác suất khi xóa)", "0,1377", "0,0065", "Gấp 21,2 lần"],
            ["Tỷ lệ đảo quyết định (Decision Flip Rate)", "15,67%", "2,33%", "Gấp 6,7 lần"],
            ["Sufficiency (độ lệch khi chỉ giữ Top-5)", "-0,0382", "—", "Đủ tín hiệu"],
        ],
        bold_rows={0, 1},
        font_size=10.0,
        right_cols={1, 2},
    )

    add_body(
        doc,
        "Ở Tier-2 (Bảng 5 và Hình 2), cả hai mô hình đều tuân thủ tốt ràng buộc trích nguyên văn (tỷ lệ khớp chính xác đạt 98,0% "
        "ở Qwen3.5-4B và 97,0% ở Qwen3-8B). Khi xóa các câu bằng chứng mà Qwen3-8B trích dẫn trên 35 email phishing, xác suất trung "
        "bình giảm 0,2802 và có 40,0% email bị lật ngược quyết định sang không phải phishing, cao hơn rõ rệt so với xóa ngẫu nhiên "
        "cùng độ dài (giảm 0,1634, lật 22,86%). Mức chênh lệch nhân quả (Causal Gain) đều dương có ý nghĩa thống kê với khoảng tin "
        "cậy 95% nằm hoàn toàn trên 0 ở cả hai mô hình.",
    )

    add_table_caption(doc, "Bảng 5. Kết quả Citation Grounding và Counterfactual Faithfulness của Tier-2 XAI.")
    add_academic_table(
        doc,
        headers=["Chỉ số kiểm định Tier-2 XAI", "Qwen3.5-4B (Vòng 1)", "Qwen3-8B (Vòng 2)"],
        rows=[
            ["Số email / tổng số đoạn trích kiểm tra Grounding", "233 email / 599 đoạn", "213 email / 434 đoạn"],
            ["Tỷ lệ JSON đúng định dạng", "100,00%", "99,53% (100% tập CF)"],
            ["Exact Grounding (khớp nguyên văn)", "98,00% (587/599)", "97,00% (421/434)"],
            ["Fuzzy Grounding (khớp mờ ≥ 90%)", "99,67%", "97,47%"],
            ["Tỷ lệ email không bịa chứng cứ (0% Hallucination)", "99,14% (231/233)", "94,84% (202/213)"],
            ["Số mẫu kiểm định Counterfactual (số cụm)", "45 email (35 cụm)", "35 email (24 cụm)"],
            ["Mean Δp khi xóa bằng chứng LLM trích (Cited)", "0,1764", "0,2802"],
            ["Mean Δp khi xóa ngẫu nhiên cùng độ dài (Random)", "0,0438", "0,1634"],
            ["Causal Gain (Cited − Random) & 95% Cluster CI", "+0,1326 [+0,0669; +0,2055]", "+0,1168 [+0,0258; +0,2416]"],
            ["Decision Flip Rate (xóa bằng chứng vs ngẫu nhiên)", "26,67% vs 6,67%", "40,00% vs 22,86%"],
        ],
        bold_rows={2, 6, 8, 9},
        font_size=9.5,
        right_cols={1, 2},
    )

    add_figure(
        doc,
        STRONG_DIR / "c3_faithfulness_strong.png",
        "Hình 2. Kết quả Citation Grounding (trái) và Counterfactual Faithfulness so với đối chứng ngẫu nhiên (phải) trên Qwen/Qwen3-8B.",
        width_in=5.7,
    )

    add_h2(doc, "3.3. Phân tích tình huống thực tế và tác dụng phát hiện lỗi mô hình của C3")
    add_body(
        doc,
        "Ngoài việc giải thích cho người đọc hiểu lý do cảnh báo, bài kiểm tra Counterfactual ở C3 còn giúp nhóm em tìm ra đúng "
        "nguyên nhân khiến Tầng 2 Vòng 1 (Qwen3.5-4B) báo nhầm quá nhiều, từ đó sửa được ở Vòng 2. Dưới đây là 3 ví dụ cụ thể "
        "rút trực tiếp từ kết quả chạy thật:",
    )
    add_simple_item(
        doc,
        "Tình huống 1 (Phát hiện lỗi hiểu nhầm thẻ <ENT> ở Vòng 1 và khắc phục ở Vòng 2): Trên một email BEC không chứa URL "
        "('Strategic Partnership Opportunity | Dear <ENT>, I hope you are doing well...'), bản Qwen3.5-4B đánh nhãn phishing "
        "(p = 0,738) và trích đúng một bằng chứng duy nhất là '<ENT>' kèm giải thích rằng biến giữ chỗ là dấu hiệu của email "
        "giả mạo tự động. Khi xóa chữ '<ENT>', xác suất tụt ngay từ 0,738 xuống 0,081 trong khi xóa ngẫu nhiên vẫn giữ 0,738. "
        "Điều này lý giải vì sao bản 4B báo nhầm 17,0% email hợp lệ đã ẩn danh ở tập unseen_8llm_ham_ood. Sau khi nhóm em ghi rõ "
        "trong prompt của Qwen3-8B rằng <URL> và <ENT> chỉ là thẻ ẩn danh trung tính, tỷ lệ báo nhầm này giảm xuống còn 2,0% (35/35 "
        "email vùng xám được phân loại đúng).",
    )
    add_simple_item(
        doc,
        "Tình huống 2 (Tầng 2 cứu ca Tầng 1 bỏ sót và giải thích khớp nhân quả, row_id = 356, tập Private/Manual, nhãn thật là "
        "Phishing): Email giả danh ResearchGate gửi cho giảng viên ('Action Required: Your Paper ... on ResearchGate'). Tầng 1 M0 "
        "bỏ lọt hoàn toàn với xác suất chỉ 0,0604. Khi chuyển sang Tầng 2, Qwen3-8B phát hiện đúng phishing (p = 0,8858) và trích "
        "2 câu bằng chứng: 'Click here to proceed: <URL>' và 'Your prompt attention to this matter is greatly appreciated'. "
        "Khi xóa đúng 2 câu này, xác suất tụt từ 0,8858 xuống 0,1142 (lật sang không phải phishing), còn xóa một đoạn ngẫu nhiên "
        "cùng độ dài thì xác suất vẫn giữ ở mức 0,7692.",
    )
    add_simple_item(
        doc,
        "Tình huống 3 (Hỗ trợ phát hiện nhanh cảnh báo sai, tập Private/Manual, nhãn thật là email hợp lệ không URL): Một email "
        "hoàn vé máy bay thật ('Norwegian partial refund N9LKOO | ... ticket(s): 546-95772396281') bị Tầng 2 nhận nhầm là phishing "
        "(p = 0,738) với hai đoạn trích là 'Norwegian partial refund N9LKOO' và '546-95772396281'. Khi xóa hai đoạn này, xác suất "
        "tụt xuống 0,081 (xóa ngẫu nhiên vẫn là 0,738). Dù mô hình đoán sai, lời giải thích vẫn phản ánh đúng yếu tố làm mô hình "
        "nghi ngờ, giúp người vận hành nhanh chóng nhận ra đây là mã hoàn vé hợp lệ để bỏ qua cảnh báo.",
    )

    # ==================== PART 4: LIMITATIONS & NEXT STEPS ====================
    add_h1(doc, "4. Hạn chế hiện tại và kế hoạch hoàn thiện")
    add_body(
        doc,
        "Từ các số liệu đo được ở trên, nhóm em ghi nhận 3 điểm hạn chế cần xử lý tiếp để hoàn thiện toàn bộ hệ thống cho bài báo:",
    )
    add_simple_item(
        doc,
        "Thay Tầng 1 tạm bằng mô hình C1 hoàn chỉnh: Kết quả trong báo cáo này dùng M0 làm Tầng 1 tạm. Hiện pipeline tiền xử lý "
        "V2.5.1 (50 file parquet, đã tách sạch 5 phần train / val_dev / val_cal_c1 / val_c2_tune / test) đã chạy xong trên Kaggle "
        "CPU. Ngay sau bước huấn luyện XLM-RoBERTa-base (C1.2.1), nhóm sẽ thay đúng hai file đầu vào 17 cột để chạy lại toàn bộ C2 và C3.",
    )
    add_simple_item(
        doc,
        "Cải thiện nhánh modern_bec_2llm và hiệu chuẩn lại trọng số trộn α: Ở bản Qwen3-8B hiện tại, nhánh modern_bec_2llm chỉ đạt "
        "59,68% do 4-shot mới có 1 ví dụ BEC (mô hình hơi thận trọng trước các email BEC viết lịch sự), đồng thời tập val pilot "
        "trên T4 chỉ có 90 mẫu nên tối ưu hóa đẩy α về 1,0. Ở lượt chạy chính thức trên V2.5.1, nhóm sẽ mở rộng thành 6-shot "
        "(thêm 2 ví dụ BEC rời cụm từ tập val_c2_tune gồm 6.827 mẫu) và hiệu chuẩn lại α trên ít nhất 300–500 cụm vùng xám.",
    )
    add_simple_item(
        doc,
        "Kiểm chứng chéo họ mô hình và tấn công thích ứng (C5): Nhóm sẽ chạy đối chứng thêm một LLM khác họ với Qwen (như "
        "Llama-3.1-8B hoặc Nanbeige4.2-3B) để loại trừ hoàn toàn yếu tố cùng họ mô hình, sau đó mới đánh giá tấn công thích ứng "
        "(né cổng định tuyến và indirect prompt injection) trên hệ thống C1 + C2 đã ghép hoàn chỉnh.",
    )

    doc.save(str(OUT_DOCX))
    print(f"SAVED_NATURAL_DOCX: {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_doc()
