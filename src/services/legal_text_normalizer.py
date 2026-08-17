import re
import unicodedata


class LegalTextNormalizer:
    def normalize(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text)

        text = text.replace("\r\n", "\n").replace("\r", "\n")

        lines = []
        for line in text.split("\n"):
            clean_line = re.sub(r"[ \t]+", " ", line).strip()
            lines.append(clean_line)

        normalized_lines = []
        previous_blank = False

        for line in lines:
            is_blank = not line

            if is_blank and previous_blank:
                continue

            normalized_lines.append(line)
            previous_blank = is_blank

        normalized_text = "\n".join(normalized_lines).strip()

        return self._fix_common_pdf_vietnamese_spacing(normalized_text)

    def _fix_common_pdf_vietnamese_spacing(self, text: str) -> str:
        replacements = {
            "ngư ời": "người",
            "đ ộng": "động",
            "trư ờng": "trường",
            "tu ần": "tuần",
            "thư ờng": "thường",
            "quy ền": "quyền",
            "ngh ĩa": "nghĩa",
            "đư ợc": "được",
            "trư ớc": "trước",
            "sử d ụng": "sử dụng",
            "lao đ ộng": "lao động",
            "nư ớc": "nước",
            "vi ệc": "việc",
        }

        for wrong, correct in replacements.items():
            text = text.replace(wrong, correct)

        return text