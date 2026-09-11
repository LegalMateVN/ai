from docx.document import Document as DocumentObject
from docx.oxml.ns import qn


def _roman(n: int, upper: bool) -> str:
    values = [
        (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"),
        (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
        (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
    ]
    result = []
    remaining = n
    for value, symbol in values:
        count, remaining = divmod(remaining, value)
        result.append(symbol * count)
    text = "".join(result)
    return text.upper() if upper else text


def _letter(n: int, upper: bool) -> str:
    # 1 -> a, 26 -> z, 27 -> aa... (Word's lowerLetter/upperLetter behavior).
    letters = []
    remaining = n
    while remaining > 0:
        remaining, rem = divmod(remaining - 1, 26)
        letters.append(chr(ord("a") + rem))
    text = "".join(reversed(letters))
    return text.upper() if upper else text


def _format_counter(value: int, num_fmt: str | None) -> str | None:
    if num_fmt == "decimal":
        return str(value)
    if num_fmt == "decimalZero":
        return f"{value:02d}"
    if num_fmt == "lowerLetter":
        return _letter(value, upper=False)
    if num_fmt == "upperLetter":
        return _letter(value, upper=True)
    if num_fmt == "lowerRoman":
        return _roman(value, upper=False)
    if num_fmt == "upperRoman":
        return _roman(value, upper=True)
    # "bullet", "none", hoặc numFmt lạ khác — không có "số" nào để chèn vào
    # text (bullet là 1 ký hiệu cố định, không mang thông tin cấu trúc điều
    # luật như Khoản/Điểm), giữ nguyên hành vi cũ (không chèn gì).
    return None


class DocxListNumberer:
    """Dựng lại số thứ tự Word auto-numbered list (vd "1.", "a)") mà
    python-docx's `paragraph.text` KHÔNG bao giờ trả về — số đó do Word tự
    tính lúc hiển thị dựa trên numbering.xml (w:numPr/w:numId/w:ilvl trỏ tới
    w:abstractNum), không phải ký tự nằm trong nội dung đoạn văn. Nếu bỏ qua,
    các điều luật dùng Numbered List cho cấp Khoản (thay vì gõ tay "1.") sẽ
    mất trắng số Khoản trong text trích xuất -> LegalStructureDetector không
    nhận diện được -> citation thiếu "Khoản", DocumentCitationViewer không
    cuộn được tới đúng khoản/điểm (xem góp ý người dùng dẫn tới file này).

    CHỈ áp dụng cho đoạn văn CÓ numPr — đoạn nào tác giả đã gõ tay số/chữ cái
    thành text thật (như nhiều điểm trong bộ luật hiện tại, xem ví dụ "đ)"/
    "g)" bị tác giả gõ tay thay vì dùng list cấp 2 — có lẽ để né lỗi Word chỉ
    biết bảng chữ cái tiếng Anh, không có "đ" hay bỏ qua "e/f" theo đúng thứ
    tự tiếng Việt) thì giữ nguyên, không đụng vào.
    """

    def __init__(self, document: DocumentObject) -> None:
        self._levels: dict[str, dict[int, dict]] = {}
        self._counters: dict[str, dict[int, int]] = {}

        try:
            numbering_element = document.part.numbering_part.element
        except (AttributeError, KeyError):
            # Không có numbering.xml (docx không chứa list nào) — mọi lookup
            # sau đó trả None, DocxParser giữ nguyên hành vi cũ.
            numbering_element = None

        if numbering_element is not None:
            self._load(numbering_element)

    def _load(self, numbering_element) -> None:
        abstract_by_id: dict[str, dict[int, dict]] = {}
        for abstract_el in numbering_element.findall(qn("w:abstractNum")):
            abstract_id = abstract_el.get(qn("w:abstractNumId"))
            if abstract_id is None:
                continue

            lvls: dict[int, dict] = {}
            for lvl_el in abstract_el.findall(qn("w:lvl")):
                ilvl_raw = lvl_el.get(qn("w:ilvl"))
                if ilvl_raw is None:
                    continue

                num_fmt_el = lvl_el.find(qn("w:numFmt"))
                lvl_text_el = lvl_el.find(qn("w:lvlText"))
                start_el = lvl_el.find(qn("w:start"))

                lvls[int(ilvl_raw)] = {
                    "num_fmt": num_fmt_el.get(qn("w:val")) if num_fmt_el is not None else None,
                    "lvl_text": lvl_text_el.get(qn("w:val")) if lvl_text_el is not None else None,
                    "start": int(start_el.get(qn("w:val"))) if start_el is not None else 1,
                }

            abstract_by_id[abstract_id] = lvls

        for num_el in numbering_element.findall(qn("w:num")):
            num_id = num_el.get(qn("w:numId"))
            abstract_ref_el = num_el.find(qn("w:abstractNumId"))
            abstract_id = abstract_ref_el.get(qn("w:val")) if abstract_ref_el is not None else None

            if num_id is None or abstract_id not in abstract_by_id:
                continue

            # copy() vì lvlOverride bên dưới chỉnh riêng cho từng numId cụ
            # thể — không được sửa chung vào abstract_by_id (nhiều numId có
            # thể tái dùng cùng 1 abstractNum).
            lvls = {ilvl: dict(cfg) for ilvl, cfg in abstract_by_id[abstract_id].items()}

            for override_el in num_el.findall(qn("w:lvlOverride")):
                ilvl_raw = override_el.get(qn("w:ilvl"))
                if ilvl_raw is None or int(ilvl_raw) not in lvls:
                    continue
                start_override_el = override_el.find(qn("w:startOverride"))
                if start_override_el is not None:
                    lvls[int(ilvl_raw)]["start"] = int(start_override_el.get(qn("w:val")))

            self._levels[num_id] = lvls

    def next_marker(self, num_id: str, ilvl: int) -> str | None:
        lvls = self._levels.get(num_id)
        if not lvls or ilvl not in lvls:
            return None

        counters = self._counters.setdefault(num_id, {})

        current = counters.get(ilvl, lvls[ilvl]["start"] - 1) + 1
        counters[ilvl] = current

        # Word reset đếm của các cấp SÂU HƠN mỗi khi cấp nông hơn tăng (vd
        # sang Khoản 2 thì Điểm lại bắt đầu từ "a" — không phải tiếp tục từ
        # điểm cuối của Khoản 1).
        for deeper_ilvl in list(counters.keys()):
            if deeper_ilvl > ilvl:
                del counters[deeper_ilvl]

        lvl_text = lvls[ilvl]["lvl_text"]
        num_fmt = lvls[ilvl]["num_fmt"]

        # numFmt của CHÍNH cấp này không phải 1 định dạng đếm được (bullet,
        # none...) -> lvlText (vd "•") chỉ là 1 ký hiệu cố định, không mang
        # thông tin cấu trúc điều luật nào để chèn vào text (khác nhánh lỗi
        # ở dưới, nơi 1 cấp CHA được %N tham chiếu tới lại là bullet).
        if _format_counter(current, num_fmt) is None:
            return None

        if not lvl_text:
            return _format_counter(current, num_fmt)

        rendered = lvl_text
        for referenced_ilvl in range(9):
            placeholder = f"%{referenced_ilvl + 1}"
            if placeholder not in rendered:
                continue

            if referenced_ilvl == ilvl:
                value = current
                fmt = num_fmt
            else:
                value = counters.get(referenced_ilvl, lvls.get(referenced_ilvl, {}).get("start", 1))
                fmt = lvls.get(referenced_ilvl, {}).get("num_fmt")

            formatted = _format_counter(value, fmt)
            if formatted is None:
                return None
            rendered = rendered.replace(placeholder, formatted)

        return rendered
