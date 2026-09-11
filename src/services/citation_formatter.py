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

        if article and clause and point:
            parts.append(f"{point} {clause} {article}")
        elif article and clause:
            parts.append(f"{clause} {article}")
        elif article:
            parts.append(article)

        article_title = metadata.get("article_title")
        if article_title:
            parts.append(article_title)

        return " - ".join(parts)
