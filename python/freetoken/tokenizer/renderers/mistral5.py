from __future__ import annotations

from typing import Any

from ..mistral_chat import order_tool_results
from .jinja import JinjaRenderer


class Mistral5Renderer(JinjaRenderer):
    """The Tekken tokenizer's own v15 template, which sorts tool results by call."""

    @classmethod
    def prepare_request(
        cls, messages: list[dict[str, Any]], chat_template_kwargs: dict[str, Any] | None
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        # sorted before the image refs are collected, so that each image fills its own slot
        return order_tool_results(messages), chat_template_kwargs
