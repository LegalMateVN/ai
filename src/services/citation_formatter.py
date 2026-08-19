class CitationFormatter:
    def format_label(self, metadata: dict) -> str:
        parts: list[str] = []

        for key in ("van_ban", "phan", "chuong", "muc", "tieu_muc"):
            value = metadata.get(key)
            if value:
                parts.append(value)

        dieu = metadata.get("dieu")
        khoan = metadata.get("khoan")
        diem = metadata.get("diem")

        if dieu and khoan and diem:
            parts.append(f"{diem} {khoan} {dieu}")
        elif dieu and khoan:
            parts.append(f"{khoan} {dieu}")
        elif dieu:
            parts.append(dieu)

        ten_dieu = metadata.get("ten_dieu")
        if ten_dieu:
            parts.append(ten_dieu)

        return " - ".join(parts)
