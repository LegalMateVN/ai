from typing import Any

from pydantic import BaseModel


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    # Only tokens of the text actually shown to the user — does NOT
    # include thinking_tokens (see the field below). Used to be folded
    # into one "completion_tokens" field, matching how OpenAI bills
    # reasoning models, but split out separately for clarity since the
    # project is still under active development with no old data that
    # needs to stay compatible.
    answer_tokens: int = 0
    # Tokens the model uses to "think" internally before answering
    # (Gemini's thinking_config.thinking_budget) — not shown in the
    # answer, but still billed like an output token. 0 if thinking is
    # disabled or the model doesn't support it.
    thinking_tokens: int = 0
    # Taken directly from the API's total_token_count, NOT computed by
    # summing the 3 fields above — so it doesn't drift if Gemini starts
    # billing some other token type (cache, tool-call...) later that this
    # code hasn't been updated to handle yet.
    total_tokens: int = 0
    # Gemini's embedding API doesn't return a token count, only a billed
    # character count — kept as its own field, not folded into
    # total_tokens, to avoid the impression that they're the same unit.
    embedding_characters: int = 0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            answer_tokens=self.answer_tokens + other.answer_tokens,
            thinking_tokens=self.thinking_tokens + other.thinking_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            embedding_characters=self.embedding_characters + other.embedding_characters,
        )


def usage_from_response(usage_metadata: Any) -> TokenUsage:
    """Converts the usage_metadata returned by Gemini's
    generate_content/generate_content_stream into a TokenUsage.
    """
    if usage_metadata is None:
        return TokenUsage()

    return TokenUsage(
        prompt_tokens=usage_metadata.prompt_token_count or 0,
        answer_tokens=usage_metadata.candidates_token_count or 0,
        thinking_tokens=usage_metadata.thoughts_token_count or 0,
        total_tokens=usage_metadata.total_token_count or 0,
    )
