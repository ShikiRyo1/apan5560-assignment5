"""Bounded, explicit request contracts, including the Module 9 field names."""
from typing import Annotated, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    prompt: Annotated[str, Field(min_length=1, max_length=2000,
                                 validation_alias=AliasChoices("prompt", "start_word"))]
    max_new_tokens: Annotated[int, Field(ge=1, le=128,
                                         validation_alias=AliasChoices("max_new_tokens", "length"))] = 64
    do_sample: bool = False
    temperature: Annotated[float, Field(gt=0, le=2, allow_inf_nan=False)] = 1.0
    seed: Annotated[int, Field(ge=0, le=2147483647)] = 42

    @model_validator(mode="before")
    @classmethod
    def reject_duplicate_aliases(cls, value):
        if isinstance(value, dict):
            for canonical, legacy in (("prompt", "start_word"), ("max_new_tokens", "length")):
                if canonical in value and legacy in value:
                    raise ValueError(f"Use either {canonical} or {legacy}, not both.")
        return value

    @field_validator("prompt")
    @classmethod
    def reject_blank_prompt(cls, value):
        if not value.strip():
            raise ValueError("The prompt must contain non-whitespace text.")
        return value


class FormatResult(BaseModel):
    prefix: bool
    terminal_period: bool
    single_paragraph: bool
    body_length: bool
    no_extra_turn: bool
    word_count: int
    compliant: bool


class GenerationResponse(BaseModel):
    generated_text: str
    completion: str
    generated_token_ids: list[int]
    prompt_tokens: int = Field(gt=0)
    completion_tokens: int = Field(ge=1)
    format: FormatResult
    stage: Literal["sft", "rl"]
    adapter_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    base_revision: str = Field(pattern="^[0-9a-f]{40}$")
    seed: int
    do_sample: bool
    temperature: float | None
    model_forward_calls: int = Field(ge=1)
    inference_seconds: float = Field(ge=0)
