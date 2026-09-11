class CitationFormatter:
    def format_label(self, metadata: dict) -> str:
        parts: list[str] = []

        for key in ("document_title", "part", "chapter", "section", "sub_section"):
            value = metadata.get(key)
            if value:
                parts.append(value)

        article = metadata.get("article")
        clause = metadata.get("clause")
        point = metadata.get("point")

        # 4 nhánh riêng (không phải elif nối tiếp theo mức "đầy đủ nhất") vì
        # point có thể tồn tại mà KHÔNG có clause — nhiều điều luật liệt kê
        # thẳng "a) b) c)..." dưới article, không qua cấp "Khoản" trung gian
        # (xem LegalStructureDetector). Nhánh cũ chỉ xử lý "có cả clause lẫn
        # point" hoặc "chỉ có clause", nên citation có point nhưng không có
        # clause bị rơi thẳng xuống nhánh "chỉ có article" — point bị bỏ mất,
        # khiến 2 điểm khác nhau của cùng 1 điều (vd "Điểm đ" và "Điểm g")
        # hiện ra với nhãn giống hệt nhau, trông như bị trích dẫn trùng lặp.
        if article and clause and point:
            parts.append(f"{point} {clause} {article}")
        elif article and clause:
            parts.append(f"{clause} {article}")
        elif article and point:
            parts.append(f"{point} {article}")
        elif article:
            parts.append(article)

        article_title = metadata.get("article_title")
        if article_title:
            parts.append(article_title)

        return " - ".join(parts)
