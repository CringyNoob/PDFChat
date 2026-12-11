"""Grounded Gemini 2.5 Flash QA engine with AST math tool calling and citation enforcement."""

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types

from app.qa.prompts import (
    SYSTEM_PROMPT,
    format_chunks_for_prompt,
    format_history_for_prompt,
)
from app.qa.python_math import MathEvaluationError, UnsafeMathExpressionError, evaluate_math
from app.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk
from app.schemas import AskResponse, ChatTurn, DocumentChunk, SourceItem

# Gemini 2.5 Flash approximate public pricing per 1M tokens (USD) for telemetry estimates
FLASH_INPUT_COST_PER_M = 0.15
FLASH_OUTPUT_COST_PER_M = 0.60


class LLMServiceError(RuntimeError):
    """Raised when the upstream Gemini API fails after bounded retries."""


@dataclass
class UsageMetrics:
    """Latency and token/cost telemetry for a single QA call."""

    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


MATH_TOOL_DECLARATION = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="evaluate_math",
            description=(
                "Safely evaluate Python arithmetic expressions or multi-line variable "
                "assignments using standard operators (+, -, *, /, **), math functions "
                "(exp, log, log2, sqrt, round, sum, min, max), sigmoid(z), and softmax(list). "
                "Use this for EVERY numerical calculation rather than computing mentally."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "expression_or_script": types.Schema(
                        type=types.Type.STRING,
                        description="Valid Python arithmetic expression or assignment script.",
                    )
                },
                required=["expression_or_script"],
            ),
        )
    ]
)


def _evaluate_math_tool(expression_or_script: str) -> dict[str, Any]:
    """Tool wrapper exposed to Gemini for safe multi-step Python arithmetic."""
    try:
        return evaluate_math(expression_or_script)
    except (UnsafeMathExpressionError, MathEvaluationError) as exc:
        return {"error": str(exc)}


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse strict JSON from model text, handling optional ```json code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


_CHUNK_TAG = r"\[?CHUNK_\d+\]?"


def scrub_chunk_tags(text: str) -> str:
    """Remove internal CHUNK_i identifiers that occasionally leak into answer prose."""
    cleaned = re.sub(rf"\(\s*{_CHUNK_TAG}(?:\s*,\s*{_CHUNK_TAG})*\s*\)", "", text)
    cleaned = re.sub(rf"\s*,\s*{_CHUNK_TAG}", "", cleaned)
    cleaned = re.sub(rf"{_CHUNK_TAG}\s*,\s*", "", cleaned)
    cleaned = re.sub(_CHUNK_TAG, "", cleaned)
    cleaned = re.sub(r"\s+([.,;:)])", r"\1", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def build_sources_from_chunk_ids(
    used_ids: list[str],
    ref_map: dict[str, DocumentChunk],
) -> list[SourceItem]:
    """Map LLM-selected CHUNK_i IDs deterministically to deduplicated SourceItem objects."""
    seen: set[tuple[str, int, str, str]] = set()
    sources: list[SourceItem] = []
    for ref_id in used_ids:
        chunk = ref_map.get(ref_id)
        if chunk is None:
            continue
        key = (chunk.section, chunk.page, chunk.type, chunk.label)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            SourceItem(
                section=chunk.section,
                page=chunk.page,
                type=chunk.type,
                label=chunk.label,
            )
        )
    return sources


class QAEngine:
    """Orchestrates hybrid retrieval, Gemini 2.5 Flash tool loop, and citation enforcement."""

    def __init__(
        self,
        retriever: HybridRetriever,
        api_key: str,
        model_name: str = "gemini-3.5-flash-lite",
        top_k: int = 6,
        timeout_seconds: int = 30,
        max_retries: int = 2,
    ) -> None:
        self.retriever = retriever
        self.api_key = api_key
        self.model_name = model_name
        self.top_k = top_k
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._client = (
            genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=timeout_seconds * 1000),
            )
            if api_key
            else None
        )

    def _call_gemini_with_retries(
        self,
        contents: list[Any],
        config: types.GenerateContentConfig,
    ) -> Any:
        if self._client is None:
            raise LLMServiceError("GEMINI_API_KEY is not configured.")

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                last_exc = exc
                err_text = str(exc)
                if "PerDay" in err_text or "404 NOT_FOUND" in err_text:
                    break
                if attempt < self.max_retries:
                    time.sleep(0.6 * (2**attempt))
        raise LLMServiceError(f"Gemini API request failed: {last_exc}") from last_exc

    def answer_with_telemetry(
        self,
        question: str,
        history: list[ChatTurn] | None = None,
    ) -> tuple[AskResponse, UsageMetrics]:
        """Run retrieval + Gemini tool loop + deterministic citation/abstention enforcement."""
        t0 = time.perf_counter()
        recent_history = (history or [])[-6:]

        last_user_q = ""
        last_assistant_sources: list[SourceItem] = []
        for turn in reversed(recent_history):
            if not last_user_q and turn.role == "user":
                last_user_q = turn.content
            if not last_assistant_sources and turn.role == "assistant" and turn.sources:
                last_assistant_sources = turn.sources
            if last_user_q and last_assistant_sources:
                break

        effective_top_k = max(self.top_k, 5) if recent_history else self.top_k
        retrieved: list[RetrievedChunk] = self.retriever.retrieve(
            question,
            top_k=effective_top_k,
            pinned_sources=last_assistant_sources or None,
            context_hint=last_user_q,
        )

        ref_map: dict[str, DocumentChunk] = {}
        chunks_for_prompt: list[tuple[str, str]] = []
        for idx, item in enumerate(retrieved, start=1):
            ref_id = f"CHUNK_{idx}"
            ref_map[ref_id] = item.chunk
            chunks_for_prompt.append((ref_id, item.chunk.text))

        evidence_block = format_chunks_for_prompt(chunks_for_prompt)
        history_block = format_history_for_prompt(recent_history)
        if history_block:
            user_prompt = (
                f"Recent conversation history (for reference/tone only — all facts must come from [CHUNK_i]):\n"
                f"{history_block}\n\n"
                f"Current follow-up question: {question}\n\n"
                f"Retrieved textbook excerpts:\n{evidence_block}\n\n"
                "Respond with the required JSON object."
            )
        else:
            user_prompt = (
                f"Question: {question}\n\n"
                f"Retrieved textbook excerpts:\n{evidence_block}\n\n"
                "Respond with the required JSON object."
            )

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
            tools=[MATH_TOOL_DECLARATION],
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
        )

        contents: list[Any] = [user_prompt]
        prompt_tokens = 0
        completion_tokens = 0
        final_text = ""

        # Up to 3 tool-calling rounds + final response
        for _ in range(4):
            response = self._call_gemini_with_retries(contents, config)
            usage = getattr(response, "usage_metadata", None)
            if usage is not None:
                prompt_tokens += int(getattr(usage, "prompt_token_count", 0) or 0)
                completion_tokens += int(getattr(usage, "candidates_token_count", 0) or 0)

            function_calls = getattr(response, "function_calls", None)
            if function_calls:
                contents.append(response.candidates[0].content)
                tool_parts = []
                for fc in function_calls:
                    args = dict(fc.args) if fc.args else {}
                    expr = str(args.get("expression_or_script", ""))
                    result = _evaluate_math_tool(expr)
                    tool_parts.append(
                        types.Part.from_function_response(
                            name=fc.name,
                            response=result,
                        )
                    )
                contents.append(types.Content(role="user", parts=tool_parts))
                continue

            final_text = (response.text or "").strip()
            break

        if not final_text:
            raise LLMServiceError("Gemini returned an empty response.")

        try:
            parsed_json = _extract_json_object(final_text)
        except Exception as exc:
            raise LLMServiceError(
                f"Gemini returned non-JSON structured output: {final_text[:200]}"
            ) from exc

        verdict = str(parsed_json.get("verdict", "answered")).strip().lower()
        answer_text = str(parsed_json.get("answer", "")).strip()
        answer_text = re.sub(
            r"\\u([0-9a-fA-F]{4})",
            lambda m: chr(int(m.group(1), 16)),
            answer_text,
        )
        answer_text = scrub_chunk_tags(answer_text)
        raw_used_ids = parsed_json.get("used_chunk_ids", [])
        used_ids = [str(cid).strip() for cid in raw_used_ids] if isinstance(raw_used_ids, list) else []

        # Deterministic Citation & Abstention Enforcer
        if verdict == "unanswerable":
            sources: list[SourceItem] = []
            if not answer_text:
                answer_text = "I don't know — this is not covered in Machine Learning Essentials."
        else:
            sources = build_sources_from_chunk_ids(used_ids, ref_map)
            if not answer_text:
                answer_text = "I don't know — I could not generate a grounded answer from the book."
                sources = []

        latency_ms = (time.perf_counter() - t0) * 1000.0
        est_cost = (
            (prompt_tokens / 1_000_000.0) * FLASH_INPUT_COST_PER_M
            + (completion_tokens / 1_000_000.0) * FLASH_OUTPUT_COST_PER_M
        )
        metrics = UsageMetrics(
            latency_ms=round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost_usd=round(est_cost, 6),
        )
        return AskResponse(answer=answer_text, sources=sources), metrics

    def answer(
        self,
        question: str,
        history: list[ChatTurn] | None = None,
    ) -> AskResponse:
        """Convenience wrapper returning only AskResponse."""
        resp, _ = self.answer_with_telemetry(question, history=history)
        return resp
