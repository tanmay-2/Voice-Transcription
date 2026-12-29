from __future__ import annotations

import json
import logging
import re

import httpx

from app.config import Settings
from app.schemas.transcription import RagMatch, TranscriptInsights

logger = logging.getLogger(__name__)

_STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "were", "been",
    "will", "would", "could", "should", "about", "there", "their", "what", "when",
    "where", "which", "your", "into", "just", "like", "then", "than", "also", "some",
    "very", "more", "most", "only", "such", "here", "they", "them", "these", "those",
}


def _heuristic_insights(text: str) -> TranscriptInsights:
    """Extractive fallback when no external/vLLM endpoint is reachable."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    summary = " ".join(sentences[:3]) if sentences else text[:300]

    action_markers = ("need to", "should", "must", "will ", "todo", "action", "follow up", "send ", "schedule")
    action_items = [s for s in sentences if any(m in s.lower() for m in action_markers)][:5]

    words = re.findall(r"[a-zA-Z]{4,}", text.lower())
    freq: dict[str, int] = {}
    for w in words:
        if w not in _STOP_WORDS:
            freq[w] = freq.get(w, 0) + 1
    key_topics = [w for w, _ in sorted(freq.items(), key=lambda kv: kv[1], reverse=True)[:5]]

    return TranscriptInsights(
        summary=summary,
        actionItems=action_items,
        keyTopics=key_topics,
        sentiment="neutral",
        provider="heuristic",
    )


class LLMPostProcessor:
    """OpenAI-compatible LLM client (vLLM / Ollama / OpenAI) with graceful local fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def _chat_json(self, system_prompt: str, user_prompt: str) -> dict | None:
        url = f"{self.settings.llm_base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {self.settings.llm_api_key}"}
        payload = {
            "model": self.settings.llm_model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                return json.loads(content)
        except Exception as exc:
            logger.info("LLM endpoint unavailable (%s); using fallback", exc)
            return None

    async def summarize(self, text: str, language: str | None = None) -> TranscriptInsights:
        clean_text = text.strip()
        if not clean_text:
            return TranscriptInsights(summary="", provider="heuristic")

        system_prompt = (
            "You analyze voice/video transcripts. Return valid JSON with keys: "
            "summary (string), actionItems (array of strings), keyTopics (array of strings), "
            "sentiment ('positive' | 'neutral' | 'negative')."
        )
        lang_hint = f"Transcript language: {language}\n" if language else ""
        data = await self._chat_json(system_prompt, f"{lang_hint}Transcript:\n{clean_text[:16000]}")
        if data:
            return TranscriptInsights(
                summary=str(data.get("summary", "")),
                actionItems=[str(x) for x in data.get("actionItems", [])],
                keyTopics=[str(x) for x in data.get("keyTopics", [])],
                sentiment=str(data.get("sentiment", "neutral")),
                provider=f"llm:{self.settings.llm_model}",
            )
        return _heuristic_insights(clean_text)

    async def answer_with_context(self, question: str, matches: list[RagMatch]) -> tuple[str, str]:
        if not matches:
            return "No indexed transcript segments matched your question.", "heuristic"

        context_lines = [
            f"[{m.fileName} {m.start:.1f}s-{m.end:.1f}s{f' ({m.speaker})' if m.speaker else ''}]: {m.text}"
            for m in matches
        ]
        context_block = "\n".join(context_lines)
        system_prompt = (
            "Answer the question strictly using the provided transcript excerpts. "
            "Return JSON with key 'answer' (string)."
        )
        data = await self._chat_json(
            system_prompt,
            f"Question: {question}\n\nExcerpts:\n{context_block}",
        )
        if data and data.get("answer"):
            return str(data["answer"]), f"llm:{self.settings.llm_model}"

        top = matches[0]
        fallback = (
            f"Most relevant excerpt from {top.fileName} ({top.start:.1f}s-{top.end:.1f}s): "
            f"{top.text}"
        )
        return fallback, "extractive"
