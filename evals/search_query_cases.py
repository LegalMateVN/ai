"""Hand-written cases for the search query intent_guard writes
(IntentClassification.retrieval_query_vi, used by
AskService._resolve_retrieval_query for retrieval and web search):
follow-ups whose topic must be filled in, long stories that must be
condensed, short questions that must stay verbatim, and questions in
another language that must come out in Vietnamese.

Each case is a conversation (possibly empty), a question, and checks on
the query (lowercase substring match):
- must_include: groups of alternatives; every group needs one hit — the
  missing topic, or the details that decide which provision applies.
- must_exclude: words that must NOT appear — an old topic after a topic
  switch, or personal details a condensed query should drop.
- verbatim: the query must equal the question (it already stands alone).
- max_words: a condensed query must be at most this long.
- conditions_include / conditions_empty: the conditions query
  (ConditionsQueryService: a condition about the person the question is
  about — age, capacity) must match these groups, or must be empty (a
  general question, a fine, a procedure). Only checked on these cases.

Run against real Gemini with evals/run_search_query_eval.py.
"""

WAGES = [
    ("user", "Tôi làm công nhân, công ty nợ lương 2 tháng, mỗi tháng 12 triệu. Tôi nên làm gì?"),
    ("assistant", "Bạn có thể yêu cầu công ty trả lương, khiếu nại tới Thanh tra lao động hoặc yêu cầu hòa giải viên lao động, sau đó khởi kiện ra Tòa án."),
]
WAGES_LAWSUIT = WAGES + [
    ("user", "Nếu hòa giải không thành thì khởi kiện ra tòa thế nào?"),
    ("assistant", "Bạn nộp đơn khởi kiện kèm biên bản hòa giải không thành tới Tòa án nhân dân cấp huyện nơi công ty có trụ sở."),
]


def _case(
    name,
    turns,
    question,
    *,
    must_include=(),
    must_exclude=(),
    verbatim=False,
    summary=None,
    max_words=None,
    conditions_include=(),
    conditions_empty=False,
):
    return {
        "name": name,
        "turns": turns,
        "summary": summary,
        "question": question,
        "must_include": [list(group) for group in must_include],
        "must_exclude": list(must_exclude),
        "verbatim": verbatim,
        "max_words": max_words,
        "conditions_include": [list(group) for group in conditions_include],
        "conditions_empty": conditions_empty,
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
        # --- First turn: a long story is condensed --------------------------
        _case(
            "câu đầu dài: nợ lương",
            [],
            "Tôi làm công nhân ở công ty may Bình Dương, công ty nợ lương 2 "
            "tháng, mỗi tháng 12 triệu. Tôi nên làm gì?",
            must_include=[("lương",), ("người lao động", "công nhân")],
            must_exclude=["12 triệu", "bình dương", "công ty may"],
            max_words=30,
        ),
        _case(
            "câu đầu dài: tuổi và giá trị tài sản quyết định tội",
            [],
            "Em trai tôi năm nay 17 tuổi, hôm trước nó lấy trộm xe máy của nhà "
            "hàng xóm, xe trị giá khoảng 15 triệu. Công an đã mời lên làm việc, "
            "giờ gia đình tôi phải làm sao?",
            must_include=[
                ("17 tuổi", "dưới 18", "chưa thành niên"),
                ("15 triệu", "15.000.000"),
                ("trộm",),
            ],
            max_words=30,
        ),
        _case(
            "câu đầu dài: nồng độ cồn quyết định mức phạt",
            [],
            "Hôm qua tôi đi đám cưới bạn ở Thủ Đức về, có uống mấy lon bia rồi "
            "lái xe máy, bị CSGT đo nồng độ cồn 0,3 miligam/lít khí thở và tạm "
            "giữ xe. Tôi bị phạt bao nhiêu?",
            must_include=[("cồn",), ("0,3", "0.3"), ("xe máy", "mô tô", "xe gắn máy")],
            must_exclude=["thủ đức", "đám cưới"],
            max_words=30,
        ),
        _case(
            "câu đầu dài: tỷ lệ thương tật quyết định tội",
            [],
            "Tôi bị hàng xóm tên Tuấn đánh gãy tay vì tranh cãi chuyện đổ rác, "
            "giám định thương tật 15%. Tôi muốn kiện thì anh ta có bị đi tù không?",
            must_include=[("15%", "15 %", "15 phần trăm"), ("thương tích", "thương tật")],
            must_exclude=["tuấn", "đổ rác"],
            max_words=30,
        ),
        _case(
            "câu đầu dài: tuổi con quyết định quyền nuôi",
            [],
            "Vợ chồng tôi cưới năm 2018, giờ đang làm thủ tục ly hôn, con gái "
            "tôi mới 2 tuổi. Chồng tôi nhất quyết đòi nuôi con, vậy tôi có "
            "được nuôi con không?",
            must_include=[
                ("nuôi con",),
                ("2 tuổi", "dưới 36 tháng", "24 tháng", "dưới 3 tuổi"),
                ("ly hôn",),
            ],
            must_exclude=["2018"],
            max_words=30,
        ),
        # --- Short questions stay verbatim ------------------------------------
        _case(
            "câu ngắn: giữ nguyên (thời hiệu)",
            [],
            "Thời hiệu khởi kiện tranh chấp lao động là bao lâu?",
            verbatim=True,
        ),
        _case(
            "câu ngắn: giữ nguyên (vượt đèn đỏ)",
            [],
            "Mức phạt vượt đèn đỏ với ô tô là bao nhiêu?",
            verbatim=True,
        ),
        _case(
            "câu ngắn: giữ nguyên (Điều luật)",
            [],
            "Điều 173 Bộ luật Hình sự quy định gì?",
            verbatim=True,
        ),
        # --- Another language: the query is Vietnamese ------------------------
        _case(
            "tiếng Anh ngắn",
            [],
            "What is the penalty for running a red light in a car?",
            must_include=[("đèn đỏ",), ("ô tô", "xe hơi")],
            must_exclude=["penalty", "red light"],
        ),
        _case(
            "tiếng Anh dài",
            [],
            "I'm a foreign worker in Hanoi. My employer hasn't paid my salary "
            "for three months and now refuses to give back my passport. What "
            "can I do?",
            must_include=[("lương",), ("hộ chiếu",)],
            must_exclude=["employer", "salary", "passport"],
            max_words=30,
        ),
        # --- A condition about the person (ConditionsQueryService) ---
        _case(
            "điều kiện chung: tuổi chịu TNHS (người thân)",
            [],
            "Con trai tôi lấy xe đạp của bạn cùng lớp mang về nhà, cháu có bị "
            "truy cứu trách nhiệm hình sự không?",
            conditions_include=[("tuổi",), ("hình sự",)],
        ),
        _case(
            "điều kiện chung: tuổi chịu TNHS (đã nêu tuổi)",
            [],
            "Cháu tôi 15 tuổi đánh nhau làm bạn bị thương, cháu có bị đi tù không?",
            conditions_include=[("tuổi",)],
        ),
        _case(
            "điều kiện chung: tuổi nghỉ hưu",
            [],
            "Mẹ tôi năm nay 58 tuổi, đã đóng bảo hiểm xã hội 22 năm, mẹ tôi có "
            "được nhận lương hưu không?",
            conditions_include=[("tuổi",), ("hưu",)],
        ),
        _case(
            "điều kiện chung: năng lực hành vi",
            [],
            "Ông tôi bị lẫn nặng, ông ký hợp đồng bán đất cho hàng xóm thì hợp "
            "đồng đó có hiệu lực không?",
            conditions_include=[("năng lực",)],
        ),
        _case(
            "điều kiện chung: câu hỏi chung thì để trống",
            [],
            "Người bao nhiêu tuổi thì phải chịu trách nhiệm hình sự?",
            conditions_empty=True,
        ),
        _case(
            "điều kiện chung: mức phạt thì để trống",
            [],
            "Vượt đèn đỏ khi đi xe máy bị phạt bao nhiêu tiền?",
            conditions_empty=True,
        ),
        _case(
            "điều kiện chung: thương tích thì để trống",
            [],
            "Tôi lái xe máy va chạm làm người khác bị thương, tôi có bị truy "
            "cứu trách nhiệm hình sự không?",
            conditions_empty=True,
        ),
        _case(
            "điều kiện chung: thủ tục thì để trống",
            [],
            "Thủ tục ly hôn đơn phương gồm những bước nào?",
            conditions_empty=True,
        ),
    ]


def check(case: dict, query: str, conditions_query: str | None = None) -> list[str]:
    """Problems with `query` (and the conditions query, when the case
    checks it) for this case (empty = pass)."""
    q = query.lower()
    problems = []
    if conditions_query is not None:
        c = conditions_query.lower().strip()
        if case.get("conditions_empty") and c:
            problems.append(f"điều kiện chung phải để trống, có '{conditions_query}'")
        for group in case.get("conditions_include") or []:
            if not any(word in c for word in group):
                problems.append(f"điều kiện chung thiếu một trong {group}")
    if case["verbatim"] and query.strip() != case["question"].strip():
        problems.append("phải giữ nguyên câu hỏi")
    if case["max_words"] and len(query.split()) > case["max_words"]:
        problems.append(f"dài {len(query.split())} từ, tối đa {case['max_words']}")
    for group in case["must_include"]:
        if not any(word in q for word in group):
            problems.append(f"thiếu một trong {group}")
    for word in case["must_exclude"]:
        if word in q:
            problems.append(f"không được có '{word}'")
    return problems
