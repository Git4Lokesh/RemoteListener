"""Ollama-based financial transcript analyzer.

Sends transcript text to a local Ollama LLM and extracts structured
per-company sentiment, source type, rationale, and supporting facts.

Static helper methods (extract_latest_session, generate_analysis_path,
persist_result, load_result) are added in task 2.2.
"""

import json
import logging
import os
import re
from datetime import datetime
from typing import List, Optional

from models import AnalysisResult, EntityAnalysis

logger = logging.getLogger(__name__)

VALID_SENTIMENTS = {"bullish", "bearish", "neutral"}
VALID_SOURCE_TYPES = {"management_guidance", "analyst_commentary", "unknown"}


class OllamaAnalyzer:
    """Calls a local Ollama LLM to analyze financial broadcast transcripts."""

    def __init__(
        self,
        model: str = "llama3.2",
        endpoint: str = "http://localhost:11434",
    ):
        self._model = model
        self._endpoint = endpoint.rstrip("/")

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def _build_prompt(self, transcript_text: str) -> str:
        """Build the structured extraction prompt."""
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

    # ------------------------------------------------------------------
    # Ollama HTTP call
    # ------------------------------------------------------------------

    def _call_ollama(self, prompt: str) -> str:
        """Call the Ollama API and return the raw response text.

        Raises:
            ConnectionError: If Ollama is unreachable or times out.
            RuntimeError: If Ollama returns an HTTP error.
        """
        import httpx

        url = f"{self._endpoint}/api/generate"
        payload = {
            "model": self._model,
            "prompt": prompt,
            "format": "json",
            "stream": False,
        }

        try:
            with httpx.Client(
                timeout=httpx.Timeout(
                    connect=10.0, read=120.0, write=10.0, pool=10.0
                )
            ) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                return data.get("response", "")
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self._endpoint}. "
                f"Is Ollama running? Start it with: ollama serve"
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
        """Parse the raw JSON string from Ollama into EntityAnalysis objects.

        Invalid or malformed entries are logged and skipped so that a
        partially-valid response still returns usable results.

        Args:
            raw_response: JSON string returned by Ollama.

        Returns:
            List of validated EntityAnalysis instances.

        Raises:
            RuntimeError: If the response is not valid JSON at all.
        """
        try:
            data = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            logger.error("Ollama response is not valid JSON: %s", exc)
            raise RuntimeError(
                f"Failed to parse Ollama response as JSON: {exc}"
            ) from exc

        raw_entities = data.get("entities", [])
        if not isinstance(raw_entities, list):
            logger.warning(
                "Expected 'entities' to be a list, got %s — returning empty",
                type(raw_entities).__name__,
            )
            return []

        entities: List[EntityAnalysis] = []
        for idx, entry in enumerate(raw_entities):
            if not isinstance(entry, dict):
                logger.warning("Skipping non-dict entity at index %d", idx)
                continue

            company_name = str(entry.get("company_name", "")).strip()
            if not company_name:
                logger.warning("Skipping entity at index %d: missing company_name", idx)
                continue

            sentiment = str(entry.get("sentiment", "")).lower().strip()
            if sentiment not in VALID_SENTIMENTS:
                logger.warning(
                    "Entity '%s' has invalid sentiment '%s', defaulting to 'neutral'",
                    company_name,
                    sentiment,
                )
                sentiment = "neutral"

            source_type = str(entry.get("source_type", "")).lower().strip()
            if source_type not in VALID_SOURCE_TYPES:
                logger.warning(
                    "Entity '%s' has invalid source_type '%s', defaulting to 'unknown'",
                    company_name,
                    source_type,
                )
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

        logger.info("Parsed %d entities from Ollama response", len(entities))
        return entities

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, transcript_text: str) -> AnalysisResult:
        """Analyze transcript text and return structured results.

        Args:
            transcript_text: The raw transcript session text.

        Returns:
            AnalysisResult with extracted entities.

        Raises:
            ConnectionError: If Ollama is not reachable.
            RuntimeError: On API or parsing errors.
        """
        from datetime import datetime

        logger.info(
            "Starting analysis with model '%s' (%d chars of transcript)",
            self._model,
            len(transcript_text),
        )

        prompt = self._build_prompt(transcript_text)
        raw_response = self._call_ollama(prompt)
        entities = self.parse_response(raw_response)

        result = AnalysisResult(
            analyzed_at=datetime.now().isoformat(),
            model=self._model,
            entities=entities,
        )
        logger.info(
            "Analysis complete: %d entities extracted", len(entities)
        )
        return result

    # ------------------------------------------------------------------
    # Static helper methods (task 2.2)
    # ------------------------------------------------------------------

    @staticmethod
    def extract_latest_session(transcript_content: str) -> str:
        """Extract the transcript text from the last complete session block.

        A session block is delimited by "=== SESSION STARTED" and
        "=== SESSION PAUSED" markers.  Lines that are pure separator
        markers (e.g. "====") are excluded from the returned text.

        If no complete session pair is found the full content is returned
        with any marker / separator lines stripped out.
        """
        started_marker = "=== SESSION STARTED"
        paused_marker = "=== SESSION PAUSED"

        lines = transcript_content.splitlines()

        # Find all (start_idx, end_idx) pairs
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
            # Return lines between start and end markers (exclusive)
            session_lines = [
                l for l in lines[start_idx + 1 : end_idx] if not _is_marker(l)
            ]
            return "\n".join(session_lines)

        # No complete pair – return everything minus markers
        filtered = [l for l in lines if not _is_marker(l)]
        return "\n".join(filtered)

    @staticmethod
    def generate_analysis_path(
        output_base_dir: str, brand: str, dt: datetime
    ) -> str:
        """Build the analysis JSON output path and ensure parent dirs exist.

        Returns:
            ``{output_base_dir}/{brand}/{YYYY-MM-DD}/{brand}_{YYYY-MM-DD}_analysis.json``
        """
        date_str = dt.strftime("%Y-%m-%d")
        filename = f"{brand}_{date_str}_analysis.json"
        path = os.path.join(output_base_dir, brand, date_str, filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    @staticmethod
    def persist_result(result: AnalysisResult, path: str) -> None:
        """Serialise *result* as pretty-printed JSON and write it to *path*.

        Parent directories are created automatically if they don't exist.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(result.to_dict(), fh, indent=2)

    @staticmethod
    def load_result(path: str) -> Optional[AnalysisResult]:
        """Load an ``AnalysisResult`` from a JSON file.

        Returns ``None`` when the file does not exist or cannot be parsed.
        Warnings are logged on errors.
        """
        if not os.path.isfile(path):
            logger.warning("Analysis file not found: %s", path)
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return AnalysisResult.from_dict(data)
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            logger.warning("Failed to load analysis from %s: %s", path, exc)
            return None
