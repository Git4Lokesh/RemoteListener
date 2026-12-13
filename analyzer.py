"""Financial transcript analyzer with Groq and Ollama support.

Supports two LLM providers:
- Groq: Cloud API with 128K context (fast, free tier)
- Ollama: Local LLM instance (offline, smaller context)

For large transcripts, uses chunk-and-merge: splits text into chunks,
analyzes each independently, then consolidates with a second LLM pass.
"""

import json
import logging
import math
import os
import re
from datetime import datetime
from typing import List, Optional

from models import AnalysisConfig, AnalysisResult, EntityAnalysis

logger = logging.getLogger(__name__)

VALID_SENTIMENTS = {"bullish", "bearish", "neutral"}
VALID_SOURCE_TYPES = {"management_guidance", "analyst_commentary", "unknown"}

# Rough estimate: 1 token ≈ 4 characters
CHARS_PER_TOKEN = 4


class TranscriptAnalyzer:
    """Analyzes financial transcripts using Groq or Ollama LLMs."""

    def __init__(self, config: AnalysisConfig) -> None:
        self._config = config
        self._provider = config.provider

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_extraction_prompt(transcript_text: str) -> str:
        """Build the per-chunk extraction prompt."""
        return f"""Analyze the following financial broadcast transcript. For each UNIQUE stock or company mentioned, extract ONE consolidated entry with all insights combined.

Return a JSON object with this exact structure:
{{
  "entities": [
    {{
      "company_name": "Company or Stock Name",
      "sentiment": "bullish" or "bearish" or "neutral",
      "source_type": "management_guidance" or "analyst_commentary" or "unknown",
      "rationale": "Consolidated summary of all discussion points about this company (2-3 sentences)",
      "supporting_facts": ["Key fact 1", "Key fact 2", "Key number or quote"]
    }}
  ]
}}

Rules:
- IMPORTANT: Each company must appear ONLY ONCE. Merge all mentions of the same company into a single entry.
- Determine the overall sentiment by weighing all discussion points together
- Only include companies/stocks that are explicitly discussed with actionable insight
- Exclude political parties, government bodies, and non-financial entities
- sentiment must be exactly one of: "bullish", "bearish", "neutral"
- source_type: use "management_guidance" if the speaker is from the company, "analyst_commentary" if from an analyst/expert, "unknown" if unclear
- supporting_facts should be specific numbers, quotes, or data points from the transcript
- If no stocks/companies are discussed with actionable insight, return {{"entities": []}}

TRANSCRIPT:
{transcript_text}

Respond with ONLY the JSON object, no other text."""

    @staticmethod
    def _build_merge_prompt(all_entities_json: str) -> str:
        """Build the consolidation prompt for merging chunk results."""
        return f"""You are given multiple analysis results from different segments of a financial broadcast. Each segment was analyzed independently. Your job is to consolidate them into one final analysis.

Rules:
- Merge entities with the same or similar company name into ONE entry
- Determine the overall sentiment by weighing all data points together
- Combine supporting facts (deduplicate)
- Write a consolidated rationale that covers all discussion points
- Each company must appear ONLY ONCE in the final output
- Exclude political parties, government bodies, and non-financial entities

Return a JSON object with this exact structure:
{{
  "entities": [
    {{
      "company_name": "Company or Stock Name",
      "sentiment": "bullish" or "bearish" or "neutral",
      "source_type": "management_guidance" or "analyst_commentary" or "unknown",
      "rationale": "Consolidated summary (2-3 sentences)",
      "supporting_facts": ["Key fact 1", "Key fact 2"]
    }}
  ]
}}

RAW ANALYSIS RESULTS FROM ALL SEGMENTS:
{all_entities_json}

Respond with ONLY the JSON object, no other text."""

    # ------------------------------------------------------------------
    # LLM calls — Groq and Ollama
    # ------------------------------------------------------------------

    def _call_llm(self, prompt: str) -> str:
        """Route to the configured LLM provider."""
        if self._provider == "cerebras":
            return self._call_cerebras(prompt)
        if self._provider == "groq":
            return self._call_groq(prompt)
        return self._call_ollama(prompt)


    def _call_cerebras(self, prompt: str) -> str:
        """Call Cerebras cloud API (OpenAI-compatible)."""
        import httpx

        url = "https://api.cerebras.ai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._config.cerebras_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._config.cerebras_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_completion_tokens": 8192,
            "response_format": {"type": "json_object"},
        }

        try:
            with httpx.Client(
                timeout=httpx.Timeout(connect=10.0, read=120.0, write=10.0, pool=10.0)
            ) as client:
                response = client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]
        except httpx.ConnectError as exc:
            raise ConnectionError(
                "Cannot connect to Cerebras API. Check your internet connection."
            ) from exc
        except httpx.TimeoutException as exc:
            raise ConnectionError("Cerebras API request timed out.") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 401:
                raise ConnectionError(
                    "Invalid Cerebras API key. Check config.yaml analysis.cerebras_api_key"
                ) from exc
            raise RuntimeError(
                f"Cerebras API error ({exc.response.status_code}): {exc.response.text[:200]}"
            ) from exc

    def _call_groq(self, prompt: str) -> str:
        """Call Groq cloud API."""
        import httpx

        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._config.groq_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._config.groq_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_completion_tokens": 8192,
            "response_format": {"type": "json_object"},
        }

        try:
            with httpx.Client(
                timeout=httpx.Timeout(connect=10.0, read=120.0, write=10.0, pool=10.0)
            ) as client:
                response = client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]
        except httpx.ConnectError as exc:
            raise ConnectionError(
                "Cannot connect to Groq API. Check your internet connection."
            ) from exc
        except httpx.TimeoutException as exc:
            raise ConnectionError(
                "Groq API request timed out."
            ) from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 401:
                raise ConnectionError(
                    "Invalid Groq API key. Check config.yaml analysis.groq_api_key"
                ) from exc
            raise RuntimeError(
                f"Groq API error ({exc.response.status_code}): {exc.response.text[:200]}"
            ) from exc

    def _call_ollama(self, prompt: str) -> str:
        """Call local Ollama API."""
        import httpx

        endpoint = self._config.ollama_endpoint.rstrip("/")
        url = f"{endpoint}/api/generate"
        payload = {
            "model": self._config.ollama_model,
            "prompt": prompt,
            "format": "json",
            "stream": False,
        }

        try:
            with httpx.Client(
                timeout=httpx.Timeout(connect=10.0, read=120.0, write=10.0, pool=10.0)
            ) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                return data.get("response", "")
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Cannot connect to Ollama at {endpoint}. "
                "Is Ollama running? Start it with: ollama serve"
            ) from exc
        except httpx.TimeoutException as exc:
            raise ConnectionError(
                "Ollama request timed out. The model may be loading "
                "or the transcript may be too long."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"Ollama API error ({exc.response.status_code}): "
                f"{exc.response.text[:200]}"
            ) from exc

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def parse_response(self, raw_response: str) -> List[EntityAnalysis]:
        """Parse JSON response into EntityAnalysis objects."""
        try:
            data = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            logger.error("LLM response is not valid JSON: %s", exc)
            raise RuntimeError(
                f"Failed to parse LLM response as JSON: {exc}"
            ) from exc

        raw_entities = data.get("entities", [])
        if not isinstance(raw_entities, list):
            return []

        entities: List[EntityAnalysis] = []
        for idx, entry in enumerate(raw_entities):
            if not isinstance(entry, dict):
                continue

            company_name = str(entry.get("company_name", "")).strip()
            if not company_name or company_name.lower() == "none":
                continue

            sentiment = str(entry.get("sentiment", "")).lower().strip()
            if sentiment not in VALID_SENTIMENTS:
                sentiment = "neutral"

            source_type = str(entry.get("source_type", "")).lower().strip()
            if source_type not in VALID_SOURCE_TYPES:
                source_type = "unknown"

            rationale = str(entry.get("rationale", ""))
            supporting_facts = entry.get("supporting_facts", [])
            if not isinstance(supporting_facts, list):
                supporting_facts = []
            supporting_facts = [str(f) for f in supporting_facts]

            entities.append(
                EntityAnalysis(
                    company_name=company_name,
                    sentiment=sentiment,
                    source_type=source_type,
                    rationale=rationale,
                    supporting_facts=supporting_facts,
                )
            )

        logger.info("Parsed %d entities from LLM response", len(entities))
        return entities

    # ------------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------------

    @staticmethod
    def _split_into_chunks(text: str, max_chunk_tokens: int) -> List[str]:
        """Split transcript text into chunks of approximately max_chunk_tokens."""
        max_chars = max_chunk_tokens * CHARS_PER_TOKEN
        lines = text.split("\n")
        chunks = []
        current_chunk = []
        current_len = 0

        for line in lines:
            line_len = len(line) + 1  # +1 for newline
            if current_len + line_len > max_chars and current_chunk:
                chunks.append("\n".join(current_chunk))
                current_chunk = []
                current_len = 0
            current_chunk.append(line)
            current_len += line_len

        if current_chunk:
            chunks.append("\n".join(current_chunk))

        return chunks

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, transcript_text: str) -> AnalysisResult:
        """Analyze transcript text and return structured results.

        For short transcripts: single LLM call.
        For long transcripts: chunk → analyze each → merge with second LLM call.
        """
        model_name = {
            "cerebras": self._config.cerebras_model,
            "groq": self._config.groq_model,
            "ollama": self._config.ollama_model,
        }.get(self._provider, self._config.ollama_model)
        logger.info(
            "Starting analysis with %s/%s (%d chars)",
            self._provider, model_name, len(transcript_text),
        )

        estimated_tokens = len(transcript_text) // CHARS_PER_TOKEN
        groq_limit = 150000  # Use Groq for transcripts up to 150K tokens

        if self._provider in ("groq", "cerebras") and estimated_tokens <= groq_limit:
            # Short enough for Groq — singl            # Short enough for Groq — singl            # Short enokens, limit %d)", estimated_tokens, groq_limit)
            entities = self._single_pass(transcript_text)
        elif self._provider in ("groq", "cerebras") and estimated_tokens > groq_limit:
            # Too large for Groq free tier — fall back to Ollama with chunking
            logger.info(
                "Transcript too large for Groq (%d tokens > %d). "
                "Falling back to Ollama with chunking.",
                estimated_tokens, groq_limit,
            )
            original_provider = self._provider
            self._provider = "ollama"
            entities = self._chunk_and_merge(transcript_text)
            self._provider = original_provider
        elif estimated_tokens <= self._config.max_chunk_tokens:
            # Ollama provider — small enough for single pass
            logger.info("Using Ollama single pass (%d tokens)", estimated_tokens)
            entities = self._single_pass(transcript_text)
        else:
            # Ollama provider — chunk and merge
            logger.info("Using Ollama chunking (%d tokens, %d per chunk)", estimated_tokens, self._config.max_chunk_tokens)
            entities = self._chunk_and_merge(transcript_text)

        result = AnalysisResult(
            analyzed_at=datetime.now().isoformat(),
            model=f"{self._provider}/{model_name}",
            entities=entities,
        )
        logger.info("Analysis complete: %d entities extracted", len(entities))
        return result

    def _single_pass(self, text: str) -> List[EntityAnalysis]:
        """Analyze text in a single LLM call."""
        prompt = self._build_extraction_prompt(text)
        raw = self._call_llm(prompt)
        return self.parse_response(raw)

    def _chunk_and_merge(self, text: str) -> List[EntityAnalysis]:
        """Split text into chunks, analyze each, then consolidate."""
        chunks = self._split_into_chunks(text, self._config.max_chunk_tokens)
        logger.info("Splitting transcript into %d chunks for analysis", len(chunks))

        # Pass 1: Analyze each chunk
        all_entities: List[EntityAnalysis] = []
        for i, chunk in enumerate(chunks):
            logger.info("Analyzing chunk %d/%d (%d chars)", i + 1, len(chunks), len(chunk))
            try:
                prompt = self._build_extraction_prompt(chunk)
                raw = self._call_llm(prompt)
                entities = self.parse_response(raw)
                all_entities.extend(entities)
            except Exception as exc:
                logger.warning("Chunk %d analysis failed: %s", i + 1, exc)
                continue

        if not all_entities:
            return []

        # Pass 2: Consolidate all entities with a merge prompt
        logger.info("Consolidating %d entities from %d chunks", len(all_entities), len(chunks))
        entities_json = json.dumps(
            [e.to_dict() for e in all_entities], indent=2
        )

        try:
            merge_prompt = self._build_merge_prompt(entities_json)
            raw_merge = self._call_llm(merge_prompt)
            merged = self.parse_response(raw_merge)
            return merged
        except Exception as exc:
            logger.warning("Merge pass failed: %s — returning unmerged entities", exc)
            return all_entities

    # ------------------------------------------------------------------
    # Static helper methods
    # ------------------------------------------------------------------

    @staticmethod
    def extract_latest_session(transcript_content: str) -> str:
        """Extract the transcript text from the last complete session block."""
        started_marker = "=== SESSION STARTED"
        paused_marker = "=== SESSION PAUSED"

        lines = transcript_content.splitlines()

        pairs: list[tuple[int, int]] = []
        last_start: int | None = None
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith(started_marker):
                last_start = idx
            elif stripped.startswith(paused_marker) and last_start is not None:
                pairs.append((last_start, idx))
                last_start = None

        separator_re = re.compile(r"^=+$")

        def _is_marker(line: str) -> bool:
            s = line.strip()
            return (
                s.startswith(started_marker)
                or s.startswith(paused_marker)
                or bool(separator_re.match(s))
            )

        if pairs:
            start_idx, end_idx = pairs[-1]
            session_lines = [
                l for l in lines[start_idx + 1 : end_idx] if not _is_marker(l)
            ]
            return "\n".join(session_lines)

        filtered = [l for l in lines if not _is_marker(l)]
        return "\n".join(filtered)

    @staticmethod
    def generate_analysis_path(
        output_base_dir: str, brand: str, dt: datetime
    ) -> str:
        """Build the analysis JSON output path."""
        date_str = dt.strftime("%Y-%m-%d")
        filename = f"{brand}_{date_str}_analysis.json"
        path = os.path.join(output_base_dir, brand, date_str, filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    @staticmethod
    def persist_result(result: AnalysisResult, path: str) -> None:
        """Write AnalysisResult as JSON."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(result.to_dict(), fh, indent=2)

    @staticmethod
    def load_result(path: str) -> Optional[AnalysisResult]:
        """Load AnalysisResult from JSON file. Returns None on error."""
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return AnalysisResult.from_dict(data)
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            logger.warning("Failed to load analysis from %s: %s", path, exc)
            return None


# Backward compatibility alias
OllamaAnalyzer = TranscriptAnalyzer
