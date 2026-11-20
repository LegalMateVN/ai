"""The sensor that replaced the 4.8 leak guard (ai-upgrade-plan.md F3): it
measures and logs how much of an answer was copied verbatim from the
system prompt, and never changes the answer.

Uses dummy_settings_env (no real Gemini key); the Gemini client is faked.
"""

from types import SimpleNamespace

from src.prompts import load_prompt
from src.services.generation_service import GenerationService
from src.services.prompt_overlap import NOTABLE_RUN_CHARS, longest_shared_run

# What the 20/11/2026 leak looked like: condition (c) of the old
# clarify_allowed.md (since removed) copied word for word, then reasoning.
OLD_CONDITION_C = (
    "(c) tuỳ sự kiện đó mà câu trả lời cho người dùng là CÓ hay KHÔNG (trái\n"
    '    ngược nhau), nên trả lời ngay chỉ có thể là "còn tuỳ".'
)
LEAKED_OPENING = (
    'đó mà câu trả lời cho người dùng là CÓ hay KHÔNG (trái ngược nhau), '
    'nên trả lời ngay chỉ có thể là "còn tuỳ". Notice the exact logic: if '
    "you were to answer right away without knowing that fact..."
)
CLEAN_ANSWER = (
    "Theo khoản 1 Điều 33 Luật Hôn nhân và gia đình 2014, quyền sử dụng "
    "đất có được sau khi kết hôn là tài sản chung của vợ chồng.[[1]] Khi "
    "ly hôn, tài sản chung được chia đôi nhưng có xem xét công sức đóng "
    "góp của mỗi bên.[[2]]"
)
# The warning rule 3a makes the model write — it shares 61 characters with
# the prompt, which the 4.8 guard wrongly treated as a leak.
VALIDITY_WARNING = (
    "Văn bản này đã hết hiệu lực một phần, bạn nên kiểm tra điều khoản đang "
    "dẫn còn được áp dụng hay không.[[1]]"
)


def test_measures_the_old_leak_and_ignores_case_and_line_breaks():
    run = longest_shared_run(LEAKED_OPENING, f"Quy tắc:\n{OLD_CONDITION_C}\n")
    assert len(run) >= 100
    assert run.startswith("đó mà câu trả lời")


def test_ordinary_answers_share_little():
    system = load_prompt("generation/system.md")
    assert len(longest_shared_run(CLEAN_ANSWER, system)) < NOTABLE_RUN_CHARS


def test_empty_inputs():
    assert longest_shared_run("", "abc") == ""
    assert longest_shared_run("abc", "") == ""
    assert longest_shared_run("xyz", "abc") == ""


class _FakeModels:
    def __init__(self, answer: str):
        self.answer = answer

    def generate_content_stream(self, **kwargs):
        usage = SimpleNamespace(
            prompt_token_count=10,
            candidates_token_count=5,
            thoughts_token_count=1,
            cached_content_token_count=0,
            total_token_count=16,
        )
        for start in range(0, len(self.answer), 40):
            yield SimpleNamespace(
                text=self.answer[start : start + 40],
                usage_metadata=usage,
                candidates=[SimpleNamespace(finish_reason="STOP")],
                model_version="gemini-test",
            )


def _stream(answer: str) -> tuple[str, GenerationService]:
    generator = GenerationService()
    generator.client = SimpleNamespace(models=_FakeModels(answer))
    text = "".join(generator.generate_answer_stream("q", "", "TÀI LIỆU 1"))
    return text, generator


def test_the_sensor_never_changes_the_answer(dummy_settings_env, capsys):
    # A sentence rule 3a asks for verbatim: measured and logged, but the user
    # gets every word of it, at once — nothing held back, retried or cut.
    text, generator = _stream(VALIDITY_WARNING)

    assert text == VALIDITY_WARNING
    assert generator.last_prompt_overlap >= NOTABLE_RUN_CHARS
    assert "shares" in capsys.readouterr().out


def test_clean_answer_is_measured_quietly(dummy_settings_env, capsys):
    text, generator = _stream(CLEAN_ANSWER)

    assert text == CLEAN_ANSWER
    assert 0 < generator.last_prompt_overlap < NOTABLE_RUN_CHARS
    assert "shares" not in capsys.readouterr().out
