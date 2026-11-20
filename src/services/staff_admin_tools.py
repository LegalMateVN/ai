"""The admin's data tools for StaffAssistantService (fe-be
staff-ai-assistant.md §11): what each one reads on fe-be's
/assistant-data/admin routes and which admin pages an answer built on it
links to. The links come from code, never from the model."""

import re
from typing import Any

from google.genai import types

from src.schemas.ask import AskLink

DATE_PARAM = {"type": "string", "description": "Ngày YYYY-MM-DD (giờ Việt Nam)"}
RANGE_PROPERTIES = {
    "from": {**DATE_PARAM, "description": "Ngày đầu, YYYY-MM-DD, tính cả ngày này"},
    "to": {**DATE_PARAM, "description": "Ngày cuối, YYYY-MM-DD, tính cả ngày này"},
}
DAYS_PROPERTY = {
    "days": {
        "type": "integer",
        "description": "Số ngày gần nhất tính tới hôm nay (1-366, mặc định 30)",
    }
}

# A consultation is named by its slug, a UUID; the admin may paste the whole
# page address, so the first UUID in the argument is the one.
UUID = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE
)


def _consultation_path(args: dict[str, Any]) -> str:
    match = UUID.search(str(args.get("slug") or ""))
    if not match:
        raise ValueError(
            "Cần mã phiên (dạng UUID, có trong địa chỉ trang chi tiết phiên)."
        )
    return f"/consultations/{match.group(0).lower()}"


def _page(label_vi: str, label_en: str, href: str):
    return lambda result, english, args: [
        AskLink(label=label_en if english else label_vi, href=href)
    ]


# The queues of get_pending_queues, in the order an admin usually works
# through them: (name the model may ask about, result keys, card).
QUEUES = [
    (
        "lawyers",
        ("lawyerProfiles", "credentialUpdates"),
        ("Duyệt hồ sơ luật sư", "Lawyer reviews", "/admin/lawyers"),
    ),
    ("withdrawals", ("withdrawals",), ("Lệnh rút tiền", "Withdrawals", "/admin/withdrawals")),
    ("reports", ("reports",), ("Báo cáo, khiếu nại", "Reports", "/admin/reports")),
    (
        "overdue",
        ("overdueConsultations",),
        ("Phiên quá giờ", "Overdue consultations", "/admin/consultations?tab=overdue"),
    ),
]


def _pending_links(
    result: dict[str, Any], english: bool, args: dict[str, Any]
) -> list[AskLink]:
    """The queue the admin asked about, even when it is empty (that is
    where they act), then one card per queue that has something in it."""
    asked = args.get("queue")
    return [
        AskLink(label=label_en if english else label_vi, href=href)
        for name, keys, (label_vi, label_en, href) in sorted(
            QUEUES, key=lambda queue: queue[0] != asked
        )
        if name == asked or any((result.get(key) or {}).get("count") for key in keys)
    ]


def _top_lawyer_links(
    result: dict[str, Any], english: bool, args: dict[str, Any]
) -> list[AskLink]:
    links = [AskLink(label="Lawyers" if english else "Luật sư", href="/admin/lawyers")]
    for item in (result.get("items") or [])[:2]:
        links.append(AskLink(label=item["lawyer"], href=item["link"]))
    return links


def _area_links(
    result: dict[str, Any], english: bool, args: dict[str, Any]
) -> list[AskLink]:
    return [
        AskLink(
            label="Popular questions" if english else "Câu hỏi phổ biến",
            href="/admin/questions",
        ),
        AskLink(
            label="Practice areas" if english else "Lĩnh vực",
            href="/admin/practice-areas",
        ),
    ]


def _consultation_links(
    result: dict[str, Any], english: bool, args: dict[str, Any]
) -> list[AskLink]:
    links = [
        AskLink(
            label="Consultation" if english else "Chi tiết phiên",
            href=result["link"],
        )
    ]
    for report in (result.get("reports") or [])[:1]:
        links.append(
            AskLink(label="Report" if english else "Báo cáo", href=report["link"])
        )
    return links


def _user_links(
    result: dict[str, Any], english: bool, args: dict[str, Any]
) -> list[AskLink]:
    links: list[AskLink] = []
    for item in (result.get("items") or [])[:3]:
        if item.get("lawyer"):
            links.append(AskLink(label=item["name"], href=item["link"]))
        else:
            links.append(
                AskLink(label="Users" if english else "Người dùng", href=item["link"])
            )
    return links


# Each tool: the route it reads (a path, or a function of the arguments),
# how its arguments become query parameters, and the cards it adds.
ADMIN_TOOLS: dict[str, dict[str, Any]] = {
    "get_overview": {
        "path": "/overview",
        "params": {"from": "from", "to": "to"},
        "links": _page("Tổng quan", "Dashboard", "/admin/dashboard"),
    },
    "get_finance": {
        "path": "/finance",
        "params": {"from": "from", "to": "to", "group_by": "groupBy"},
        "links": _page("Tài chính", "Finance", "/admin/finance"),
    },
    "get_pending_queues": {
        "path": "/pending",
        "params": {},
        "links": _pending_links,
    },
    "get_top_lawyers": {
        "path": "/top-lawyers",
        "params": {"from": "from", "to": "to", "metric": "metric", "limit": "limit"},
        "links": _top_lawyer_links,
    },
    "get_area_supply_demand": {
        "path": "/areas",
        "params": {"days": "days"},
        "links": _area_links,
    },
    "lookup_consultation": {
        "path": _consultation_path,
        "params": {},
        "links": _consultation_links,
    },
    "lookup_user": {
        "path": "/users",
        "params": {"query": "query"},
        "links": _user_links,
    },
    "get_documents_status": {
        "path": "/documents",
        "params": {},
        "links": _page("Tài liệu", "Documents", "/admin/documents"),
    },
    "get_question_stats": {
        "path": "/questions",
        "params": {"days": "days"},
        "links": _page("Câu hỏi phổ biến", "Popular questions", "/admin/questions"),
    },
}


def admin_tool_declarations() -> list[types.FunctionDeclaration]:
    return [
        types.FunctionDeclaration(
            name="get_overview",
            description=(
                "Tổng quan nền tảng trong khoảng ngày: tài khoản mới (khách, "
                "luật sư), luật sư được duyệt, phiên tư vấn được đặt (theo "
                "trạng thái hiện tại, tổng giá trị); kèm số tài khoản, số luật "
                "sư đã duyệt và đang chờ duyệt hiện tại."
            ),
            parameters_json_schema={"type": "object", "properties": RANGE_PROPERTIES},
        ),
        types.FunctionDeclaration(
            name="get_finance",
            description=(
                "Tài chính: số liệu HIỆN TẠI của màn Tài chính (tiền đang giữ "
                "ESCROW, doanh thu nền tảng, số dư người dùng, tổng nạp/rút từ "
                "đầu, lệnh rút chờ, phiên quá giờ đang giữ tiền, kiểm tra cân "
                "đối) và dòng tiền theo từng kỳ trong khoảng ngày (nạp, giữ khi "
                "đặt, giải ngân cho luật sư, phí nền tảng, hoàn cho khách, chi "
                "trả rút tiền)."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    **RANGE_PROPERTIES,
                    "group_by": {
                        "type": "string",
                        "enum": ["day", "week", "month"],
                        "description": "Gom theo ngày, tuần (từ thứ Hai) hay tháng",
                    },
                },
            },
        ),
        types.FunctionDeclaration(
            name="get_pending_queues",
            description=(
                "Việc admin cần xử lý NGAY BÂY GIỜ, cũ nhất trước: hồ sơ luật sư "
                "chờ duyệt, yêu cầu cập nhật chứng chỉ, lệnh rút tiền chờ duyệt, "
                "báo cáo/khiếu nại đang mở, phiên quá giờ chưa có kết quả (tiền "
                "còn giữ); mỗi hàng có tổng số và tối đa 10 mục. Luôn trả cả 5 "
                "hàng; queue chỉ để biết admin đang hỏi hàng nào."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "queue": {
                        "type": "string",
                        "enum": [name for name, _, _ in QUEUES],
                        "description": (
                            "Hàng admin đang hỏi riêng (lawyers = hồ sơ luật sư, "
                            "withdrawals = rút tiền, reports = báo cáo/khiếu nại, "
                            "overdue = phiên quá giờ); bỏ trống khi hỏi chung"
                        ),
                    }
                },
            },
        ),
        types.FunctionDeclaration(
            name="get_top_lawyers",
            description=(
                "Xếp hạng luật sư: earnings = thu nhập đã giải ngân trong khoảng "
                "ngày (trừ phần hoàn khi khiếu nại); consultations = số phiên "
                "hoàn thành trong khoảng ngày; rating = điểm đánh giá hiện tại "
                "(không theo khoảng ngày). Mỗi luật sư kèm điểm, số đánh giá và "
                "completedAllTime = số phiên hoàn thành TỪ TRƯỚC TỚI NAY (không "
                "phải trong khoảng ngày)."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    **RANGE_PROPERTIES,
                    "metric": {
                        "type": "string",
                        "enum": ["earnings", "consultations", "rating"],
                    },
                    "limit": {"type": "integer", "description": "Số luật sư (1-50)"},
                },
            },
        ),
        types.FunctionDeclaration(
            name="get_area_supply_demand",
            description=(
                "Từng lĩnh vực pháp luật trong N ngày gần nhất: số câu hỏi khách "
                "gửi Trợ lý AI (và số câu AI không trả lời được), số phiên tư "
                "vấn được đặt, số luật sư đã duyệt nhận lĩnh vực đó — để thấy "
                "lĩnh vực nào thiếu luật sư hay thiếu tài liệu."
            ),
            parameters_json_schema={"type": "object", "properties": DAYS_PROPERTY},
        ),
        types.FunctionDeclaration(
            name="lookup_consultation",
            description=(
                "Tra MỘT phiên tư vấn theo mã phiên (UUID, hoặc dán cả địa chỉ "
                "trang chi tiết): khách, luật sư, trạng thái, tiền đang nằm "
                "đâu, kết quả tư vấn, đánh giá, báo cáo và nhật ký sự kiện."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {"slug": {"type": "string", "description": "Mã phiên"}},
                "required": ["slug"],
            },
        ),
        types.FunctionDeclaration(
            name="lookup_user",
            description=(
                "Tra tài khoản theo email (chính xác) hoặc một phần tên (tối đa "
                "5, cả tài khoản đã xoá): vai trò, trạng thái khoá/xoá, ngày "
                "tham gia, số dư ví, số phiên; với luật sư thêm trạng thái "
                "duyệt, điểm, số phiên, số lần vắng mặt."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Email hoặc tên"}
                },
                "required": ["query"],
            },
        ),
        types.FunctionDeclaration(
            name="get_documents_status",
            description=(
                "Kho văn bản pháp luật của Trợ lý AI: tổng số, số văn bản theo "
                "trạng thái nạp (đã xong, lỗi, đang xử lý…) và hiệu lực, các văn "
                "bản nạp lỗi gần nhất kèm lỗi, văn bản đang được đọc."
            ),
            parameters_json_schema={"type": "object", "properties": {}},
        ),
        types.FunctionDeclaration(
            name="get_question_stats",
            description=(
                "Thống kê câu hỏi KHÁCH gửi Trợ lý AI trong N ngày gần nhất: số "
                "câu hỏi, số cuộc trò chuyện, số câu theo kết quả trả lời, lĩnh "
                "vực hỏi nhiều, cụm từ và câu hỏi lặp lại nhiều, các câu AI "
                "không trả lời được gần nhất."
            ),
            parameters_json_schema={"type": "object", "properties": DAYS_PROPERTY},
        ),
    ]
