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
    # "bullet", "none", or some other unrecognized numFmt — there's no
    # "number" to insert into the text (a bullet is a fixed symbol, it
    # carries no article-structure information like Khoản/Điểm), preserves
    # the old behavior (insert nothing).
    return None


class DocxListNumberer:
    """Reconstructs Word auto-numbered list markers (e.g. "1.", "a)") that
    python-docx's `paragraph.text` NEVER returns — that number is computed
    by Word itself at display time from numbering.xml (w:numPr/w:numId/
    w:ilvl pointing to w:abstractNum), it's not a character present in the
    paragraph's actual content. If ignored, articles that use a Numbered
    List for the Khoản level (instead of typing "1." by hand) lose their
    Khoản number entirely in the extracted text -> LegalStructureDetector
    can't recognize it -> the citation is missing "Khoản", and
    DocumentCitationViewer can't scroll to the right khoản/điểm (see the
    user feedback that led to this file).

    ONLY applies to paragraphs that HAVE numPr — a paragraph where the
    author already typed the number/letter as real text (like many points
    in the current legal code, e.g. "đ)"/"g)" typed by hand instead of
    using a level-2 list — likely to work around Word only knowing the
    English alphabet, having no "đ", or skipping "e/f" per correct
    Vietnamese ordering) is left untouched.
    """

    def __init__(self, document: DocumentObject) -> None:
        self._levels: dict[str, dict[int, dict]] = {}
        self._counters: dict[str, dict[int, int]] = {}

        try:
            numbering_element = document.part.numbering_part.element
        except (AttributeError, KeyError, NotImplementedError):
            # No numbering.xml (the docx contains no list at all). python-docx's
            # numbering_part getter swallows its own KeyError and tries to
            # auto-create a NumberingPart via NumberingPart.new(), which it
            # doesn't implement — that raises NotImplementedError instead of
            # propagating the KeyError. Every lookup afterward returns None,
            # DocxParser keeps its old behavior.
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

            # copy() because lvlOverride below customizes per specific
            # numId — must not mutate abstract_by_id directly (multiple
            # numIds can reuse the same abstractNum).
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

        # Word resets the counters of DEEPER levels whenever a shallower
        # level increments (e.g. moving to Khoản 2 resets Điểm back to "a"
        # — it doesn't continue from Khoản 1's last point).
        for deeper_ilvl in list(counters.keys()):
            if deeper_ilvl > ilvl:
                del counters[deeper_ilvl]

        lvl_text = lvls[ilvl]["lvl_text"]
        num_fmt = lvls[ilvl]["num_fmt"]

        # This level's OWN numFmt isn't a countable format (bullet,
        # none...) -> lvlText (e.g. "•") is just a fixed symbol, carrying
        # no article-structure information to insert into the text
        # (different from the failure branch below, where a PARENT level
        # referenced via %N turns out to be a bullet).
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
