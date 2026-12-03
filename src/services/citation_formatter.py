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

        # 4 separate branches (not a chain of elifs from "most complete" on
        # down) because a point can exist WITHOUT a clause — many legal
        # articles list "a) b) c)..." directly under the article, with no
        # intermediate "Khoản" level (see LegalStructureDetector). The old
        # branching only handled "has both clause and point" or "has only
        # clause", so a citation with a point but no clause fell straight
        # through to the "article only" branch — the point got dropped,
        # making two different points of the same article (e.g. "Điểm đ"
        # and "Điểm g") show up with the exact same label, looking like a
        # duplicate citation.
        if article and clause and point:
            parts.append(f"{point} {clause} {article}")
        elif article and clause:
            parts.append(f"{clause} {article}")
        elif article and point:
            parts.append(f"{point} {article}")
        elif article:
            parts.append(article)

        # "Khoản 22 Điều 1 (sửa Điều 134)" of an amending law: its own number
        # says nothing to the reader.
        amended = metadata.get("amends_articles")
        if article and isinstance(amended, list) and amended:
            shown = ", ".join(str(item) for item in amended[:3])
            more = "…" if len(amended) > 3 else ""
            parts[-1] += f" (sửa {shown}{more})"

        article_title = metadata.get("article_title")
        if article_title:
            parts.append(article_title)

        return " - ".join(parts)
