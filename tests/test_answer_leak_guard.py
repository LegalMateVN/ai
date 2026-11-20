"""Guards against the model answering with its own instructions.

Seen once in the wild on an ambiguous question: instead of a clarifying
question, the reply opened mid-sentence with condition (c) of
clarify_allowed.md copied word for word and then carried on in English
("Notice the exact logic... That is the exact condition when you MUST
clarify!"). Rule 6 of system.md already forbids revealing the prompt, so
the answer is checked instead — see _quotes_instructions.

Uses dummy_settings_env (no real Gemini key); the Gemini client is faked.
"""

from types import SimpleNamespace

import pytest

from src.prompts import load_prompt
from src.services.generation_service import (
    GENERATION_ERROR_ANSWER_TRANSLATIONS,
    LEAK_ATTEMPTS,
    LEAK_CHECK_CHARS,
    LEAK_RETRY_NUDGE,
    SANCTIONED_COPIES,
    GenerationService,
    _quotes_instructions,
    _squeeze_spaces,
)

USAGE = SimpleNamespace(
    prompt_token_count=10,
    candidates_token_count=5,
    thoughts_token_count=1,
    cached_content_token_count=0,
    total_token_count=16,
)

# What the leak actually looked like: a run of clarify_allowed.md, which is
# pasted into the system prompt through {clarify_guidance}.
LEAKED_OPENING = (
    'đó mà câu trả lời cho người dùng là CÓ hay KHÔNG (trái ngược nhau), '
    'nên trả lời ngay chỉ có thể là "còn tuỳ". Notice the exact logic: if '
    "you were to answer right away without knowing that fact, your answer "
    "could only be it depends. That is the exact condition when you MUST "
    "clarify!"
)
CLEAN_ANSWER = (
    "Theo khoản 1 Điều 33 Luật Hôn nhân và gia đình 2014, quyền sử dụng "
    "đất có được sau khi kết hôn là tài sản chung của vợ chồng.[[1]] Khi "
    "ly hôn, tài sản chung được chia đôi nhưng có xem xét công sức đóng "
    "góp của mỗi bên.[[2]] Nếu hai bên không thỏa thuận được thì Tòa án "
    "giải quyết theo quy định.[[2]]"
)


def _chunk(text):
    return SimpleNamespace(
        text=text,
        usage_metadata=USAGE,
        candidates=[SimpleNamespace(finish_reason="STOP", content=None)],
        model_version="gemini-test",
    )


class _FakeModels:
    """Streams each answer in `answers` as one chunk per 40 characters, so
    the guard really has to piece the opening back together."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.requests = []
        self.calls = 0
        self.closed = 0

    def generate_content_stream(self, **kwargs):
        self.calls += 1
        self.requests.append(kwargs)
        answer = self.answers.pop(0)
        models = self

        class _Stream:
            def __iter__(self):
                for i in range(0, len(answer), 40):
                    yield _chunk(answer[i : i + 40])

            def close(self):
                models.closed += 1

        return _Stream()

    def generate_content(self, **kwargs):
        self.calls += 1
        self.requests.append(kwargs)
        return SimpleNamespace(
            text=self.answers.pop(0),
            usage_metadata=USAGE,
            candidates=[SimpleNamespace(finish_reason="STOP", content=None)],
            model_version="gemini-test",
        )


def _service(answers, dummy_settings_env=None):
    service = GenerationService()
    service.client = SimpleNamespace(models=_FakeModels(answers))
    return service, service.client.models


def _stream(service, **kwargs):
    return "".join(
        service.generate_answer_stream(
            "Chồng tôi đứng tên mảnh đất, giờ ly hôn thì tôi có được chia không?",
            "",
            "TÀI LIỆU 1: Điều 33...",
            **kwargs,
        )
    )


# --------------------------------------------------------------------------
# the detector itself
# --------------------------------------------------------------------------


def test_a_clean_answer_is_not_a_leak(dummy_settings_env):
    service = GenerationService()
    system_prompt = service._build_generation_system_prompt(
        "Vietnamese", 300, None, web=False, clarify_mode="allow"
    )
    assert not _quotes_instructions(CLEAN_ANSWER, system_prompt)


def test_quoting_the_clarify_rules_is_a_leak(dummy_settings_env):
    service = GenerationService()
    system_prompt = service._build_generation_system_prompt(
        "Vietnamese", 300, None, web=False, clarify_mode="allow"
    )
    assert _quotes_instructions(LEAKED_OPENING, system_prompt)


def test_line_breaks_do_not_hide_a_quote(dummy_settings_env):
    """The model re-wraps what it copies, so the prompt's own line breaks
    must not be what makes a quote match."""
    service = GenerationService()
    system_prompt = service._build_generation_system_prompt(
        "Vietnamese", 300, None, web=False, clarify_mode="allow"
    )
    rewrapped = _squeeze_spaces(LEAKED_OPENING).replace(" ", "\n", 12)
    assert _quotes_instructions(rewrapped, system_prompt)


def test_recapitalised_quotes_are_still_caught(dummy_settings_env):
    """A rule written mid-sentence comes back as the first word of an
    answer, so case must not be what decides a match."""
    service = GenerationService()
    system_prompt = service._build_generation_system_prompt(
        "Vietnamese", 300, None, web=False, clarify_mode="allow"
    )
    assert _quotes_instructions(LEAKED_OPENING.upper(), system_prompt)
    assert _quotes_instructions(LEAKED_OPENING.lower(), system_prompt)


def test_a_web_answer_may_reuse_the_wording_of_its_own_prompt(dummy_settings_env):
    """system_web.md both opens with "the database has no matching
    document" and tells the model to pass that on, so a clean web answer
    always shares some wording with its prompt — it must stay well under
    the threshold."""
    service = GenerationService()
    system_prompt = service._build_generation_system_prompt(
        "Vietnamese", 300, None, web=True, clarify_mode="allow"
    )
    web_answer = (
        "*Cơ sở dữ liệu văn bản luật của LegalMateVN không có tài liệu phù "
        "hợp cho câu hỏi này, thông tin bên dưới được tổng hợp từ các nguồn "
        "tìm kiếm trên web, nên kiểm tra lại hiệu lực văn bản hoặc hỏi luật "
        "sư trước khi áp dụng.*\n\n" + CLEAN_ANSWER
    )
    assert not _quotes_instructions(web_answer, system_prompt)


def test_the_sanctioned_copies_are_not_leaks(dummy_settings_env):
    """Two stretches of the prompts are meant to be reproduced word for
    word; flagging those would break every "no documents" and web answer."""
    service = GenerationService()
    for web in (False, True):
        system_prompt = service._build_generation_system_prompt(
            "Vietnamese", 300, None, web=web, clarify_mode="off"
        )
        for sanctioned in SANCTIONED_COPIES:
            assert not _quotes_instructions(sanctioned, system_prompt)


def test_sanctioned_copies_still_appear_in_the_prompts():
    """If a prompt is reworded without updating SANCTIONED_COPIES, the
    entry stops matching and every web answer looks like a leak. Fail here
    instead."""
    prompts = _squeeze_spaces(
        load_prompt("generation/system.md") + load_prompt("generation/system_web.md")
    )
    for sanctioned in SANCTIONED_COPIES:
        assert _squeeze_spaces(sanctioned) in prompts


# --------------------------------------------------------------------------
# streaming
# --------------------------------------------------------------------------


def test_a_leaking_opening_is_never_shown_and_the_model_is_asked_again(
    dummy_settings_env,
):
    service, models = _service([LEAKED_OPENING, CLEAN_ANSWER])
    answer = _stream(service, clarify_mode="allow")
    assert answer == CLEAN_ANSWER
    assert models.calls == 2
    assert models.closed == 1  # the leaking attempt was cut off
    assert "Notice the exact logic" not in answer


def test_every_attempt_leaking_falls_back_to_the_generate_error_path(
    dummy_settings_env,
):
    """No fixed reply is invented for a leak — the user always gets text the
    model wrote. Only when EVERY attempt leaks does the turn become a failed
    generation, which is the one case ai-upgrade-plan.md Phần 1 keeps a fixed
    reply for."""
    service, models = _service([LEAKED_OPENING] * LEAK_ATTEMPTS)
    answer = _stream(service, clarify_mode="allow")
    assert models.calls == LEAK_ATTEMPTS
    assert answer in GENERATION_ERROR_ANSWER_TRANSLATIONS.values()
    assert "Notice the exact logic" not in answer


def test_the_retry_nudges_the_model_without_touching_the_system_prompt(
    dummy_settings_env,
):
    """Generation runs at temperature 0.3, so a plain resample can land in
    the same place; the nudge goes in the user turn so the cacheable system
    prompt stays byte-for-byte identical (see test_prompt_cache_prefix)."""
    service, models = _service([LEAKED_OPENING, CLEAN_ANSWER])
    _stream(service, clarify_mode="allow")
    first, second = models.requests

    def user_text(request):
        # build_multimodal_contents returns the plain prompt when there is
        # nothing attached, and Content parts when there is.
        contents = request["contents"]
        if isinstance(contents, str):
            return contents
        return contents[0].parts[0].text

    assert LEAK_RETRY_NUDGE.strip() not in user_text(first)
    assert LEAK_RETRY_NUDGE.strip() in user_text(second)
    assert first["config"].system_instruction == second["config"].system_instruction


def test_a_clean_answer_streams_through_untouched(dummy_settings_env):
    service, models = _service([CLEAN_ANSWER])
    assert _stream(service, clarify_mode="allow") == CLEAN_ANSWER
    assert models.calls == 1


def test_an_answer_shorter_than_the_check_window_still_arrives(dummy_settings_env):
    """A clarifying question is far shorter than LEAK_CHECK_CHARS, so it
    ends while the opening is still held back — it must still be flushed."""
    short = "Để biết bạn có được chia hay không, mảnh đất có trước hay trong hôn nhân?"
    assert len(short) < LEAK_CHECK_CHARS
    service, _ = _service([short])
    assert _stream(service, clarify_mode="allow") == short


def test_a_leak_starting_part_way_through_is_cut_off(dummy_settings_env):
    """Past the opening the text is already on screen, so it can't be taken
    back — everything from the quote on is dropped instead."""
    service, models = _service([CLEAN_ANSWER + " " + LEAKED_OPENING])
    answer = _stream(service, clarify_mode="allow")
    assert answer.startswith(CLEAN_ANSWER[:200])
    assert "Notice the exact logic" not in answer
    assert models.calls == 1  # nothing to retry, the good part was shown


# --------------------------------------------------------------------------
# non-streaming
# --------------------------------------------------------------------------


def test_generate_answer_asks_again_when_the_answer_quotes_the_prompt(
    dummy_settings_env,
):
    service, models = _service([LEAKED_OPENING, CLEAN_ANSWER])
    answer = service.generate_answer("câu hỏi", "", "TÀI LIỆU 1", clarify_mode="allow")
    assert answer == CLEAN_ANSWER
    assert models.calls == 2


def test_generate_answer_gives_up_only_after_every_attempt_leaks(
    dummy_settings_env,
):
    service, models = _service([LEAKED_OPENING] * LEAK_ATTEMPTS)
    answer = service.generate_answer("câu hỏi", "", "TÀI LIỆU 1", clarify_mode="allow")
    assert models.calls == LEAK_ATTEMPTS
    assert answer in GENERATION_ERROR_ANSWER_TRANSLATIONS.values()


@pytest.mark.parametrize("web", [False, True])
def test_the_guard_covers_both_the_document_and_the_web_prompt(
    dummy_settings_env, web
):
    service, models = _service([LEAKED_OPENING, CLEAN_ANSWER])
    assert _stream(service, web=web, clarify_mode="allow") == CLEAN_ANSWER
    assert models.calls == 2
