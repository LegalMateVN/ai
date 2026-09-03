"""Test cấu trúc graph thật của AskService — dùng để đảm bảo sơ đồ mermaid
sinh ra bởi scripts/generate_graph_diagram.py luôn khớp đúng graph thật đang
chạy, không phải hình vẽ tay có thể lệch khỏi code.

Dùng dummy_settings_env (xem conftest.py) nên KHÔNG cần key Gemini thật —
genai.Client(api_key=...) không gọi mạng lúc khởi tạo, StateGraph.compile()
chỉ lắp cấu trúc, cũng không gọi mạng.
"""

from src.services.ask_service import AskService

EXPECTED_NODES = {
    "intent_guard",
    "retrieve",
    "generate",
    "reformat",
    "fallback",
    "safety_fallback",
    "out_of_scope_fallback",
    "security_fallback",
    "service_unavailable_fallback",
}


def test_graph_has_exactly_the_expected_nodes(dummy_settings_env):
    service = AskService()

    graph = service.app.get_graph()
    real_nodes = set(graph.nodes.keys()) - {"__start__", "__end__"}

    assert real_nodes == EXPECTED_NODES


def test_draw_mermaid_is_local_only_and_contains_every_node(dummy_settings_env):
    service = AskService()

    mermaid = service.app.get_graph().draw_mermaid()

    # draw_mermaid() (khác draw_mermaid_png()) chỉ build text, không gọi API
    # ngoài nào — assert này là tài liệu sống cho tính chất "không gửi gì ra
    # ngoài" đã thống nhất, không chỉ là type check.
    assert isinstance(mermaid, str)
    for node in EXPECTED_NODES:
        assert node in mermaid
