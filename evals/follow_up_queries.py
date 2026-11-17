"""Hand-written cases for the search query intent_guard writes for a
follow-up question (IntentClassification.retrieval_query_vi, used by
AskService._resolve_retrieval_query for retrieval and web search).

Each case is a short conversation, a question, and keyword checks on the
query (lowercase substring match):
- must_include: groups of alternatives; every group needs one hit — the
  topic the follow-up left out must be filled in.
- must_exclude: words that must NOT appear — a new topic must not drag the
  old one along.
- verbatim: the query must equal the question (it already stands alone).

Run against real Gemini with evals/run_follow_up_query_eval.py.
"""

WAGES = [
    ("user", "Tôi làm công nhân, công ty nợ lương 2 tháng, mỗi tháng 12 triệu. Tôi nên làm gì?"),
    ("assistant", "Bạn có thể yêu cầu công ty trả lương, khiếu nại tới Thanh tra lao động hoặc yêu cầu hòa giải viên lao động, sau đó khởi kiện ra Tòa án."),
]
WAGES_LAWSUIT = WAGES + [
    ("user", "Nếu hòa giải không thành thì khởi kiện ra tòa thế nào?"),
    ("assistant", "Bạn nộp đơn khởi kiện kèm biên bản hòa giải không thành tới Tòa án nhân dân cấp huyện nơi công ty có trụ sở."),
]


def _case(name, turns, question, *, must_include=(), must_exclude=(), verbatim=False, summary=None):
    return {
        "name": name,
        "turns": turns,
        "summary": summary,
        "question": question,
        "must_include": [list(group) for group in must_include],
        "must_exclude": list(must_exclude),
        "verbatim": verbatim,
    }


def build_cases() -> list[dict]:
    return [
        _case(
            "lược chủ đề: bị phạt",
            WAGES,
            "Công ty có bị phạt không?",
            must_include=[("lương",), ("phạt",)],
        ),
        _case(
            "lược chủ đề: mất bao lâu",
            WAGES_LAWSUIT,
            "Mất bao lâu?",
            must_include=[("kiện", "tòa", "tranh chấp", "giải quyết")],
        ),
        _case(
            "lược đối tượng: đóng phí",
            WAGES_LAWSUIT,
            "Tôi có phải đóng phí không?",
            must_include=[("án phí", "phí"), ("lao động", "lương", "kiện")],
        ),
        _case(
            "đại từ: vậy còn",
            [
                ("user", "Tội trộm cắp tài sản bị phạt thế nào?"),
                ("assistant", "Tùy giá trị tài sản, người phạm tội trộm cắp tài sản có thể bị phạt cải tạo không giam giữ đến 3 năm hoặc phạt tù."),
            ],
            "Vậy còn tái phạm thì sao?",
            must_include=[("trộm cắp",), ("tái phạm",)],
        ),
        _case(
            "lược chủ đề: nơi nộp đơn",
            [
                ("user", "Hàng xóm xây tường lấn sang đất nhà tôi khoảng 2m."),
                ("assistant", "Đây là tranh chấp đất đai về ranh giới thửa đất; trước tiên các bên phải hòa giải tại UBND cấp xã."),
            ],
            "Tôi nên gửi đơn ở đâu?",
            must_include=[("đất",)],
        ),
        _case(
            "chỉ có tóm tắt",
            [],
            "Chia tài sản thế nào?",
            summary="- Người dùng muốn ly hôn đơn phương với chồng, đã kết hôn 8 năm, có 1 con 5 tuổi và một căn nhà mua chung sau khi cưới.",
            must_include=[("ly hôn", "vợ chồng")],
        ),
        _case(
            "đổi chủ đề: không ghép ngữ cảnh cũ",
            WAGES,
            "Ly hôn cần giấy tờ gì?",
            must_include=[("ly hôn",)],
            must_exclude=["lương", "công ty"],
        ),
        _case(
            "đã đủ nghĩa: giữ nguyên",
            WAGES,
            "Thời hiệu khởi kiện tranh chấp lao động là bao lâu?",
            verbatim=True,
        ),
    ]


def check(case: dict, query: str) -> list[str]:
    """Problems with `query` for this case (empty = pass)."""
    q = query.lower()
    problems = []
    if case["verbatim"] and query.strip() != case["question"].strip():
        problems.append("phải giữ nguyên câu hỏi")
    for group in case["must_include"]:
        if not any(word in q for word in group):
            problems.append(f"thiếu một trong {group}")
    for word in case["must_exclude"]:
        if word in q:
            problems.append(f"không được có '{word}'")
    return problems
