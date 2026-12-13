"""Shared data models for the Multi-Stream Listener & Transcriber application.

Defines core enums, dataclasses for internal use, and Pydantic models for
API request/response serialization.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class StreamState(str, Enum):
    """Possible states for a stream lifecycle."""
    IDLE = "idle"
    CONNECTING = "connecting"
    LISTENING = "listening"
    RECONNECTING = "reconnecting"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Dataclasses (internal domain objects)
# ---------------------------------------------------------------------------

@dataclass
class StreamSource:
    """A configured stream entry with unique ID, brand name, and URL."""
    id: str
    brand: str
    url: str


@dataclass
class AnalysisConfig:
    """LLM configuration for transcript analysis.
    
    Supports two providers:
    - 'groq': Groq cloud API (fast, free tier, 128K context)
    - 'ollama': Local Ollama instance (offline, smaller context)
    """
    provider: str = "cerebras"  # "cerebras", "groq", or "ollama"
    cerebras_api_key: str = ""
    cerebras_model: str = "gpt-oss-120b"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    ollama_model: str = "llama3.2"
    ollama_endpoint: str = "http://localhost:11434"
    max_chunk_tokens: int = 10000  # For chunking large transcripts


@dataclass
class EntityAnalysis:
    """Per-company financial analysis extracted by the LLM."""
    company_name: str
    sentiment: str  # "bullish", "bearish", "neutral"
    source_type: str  # "management_guidance", "analyst_commentary", "unknown"
    rationale: str
    supporting_facts: list[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "company_name": self.company_name,
            "sentiment": self.sentiment,
            "source_type": self.source_type,
            "rationale": self.rationale,
            "supporting_facts": self.supporting_facts,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            company_name=data.get("company_name", ""),
            sentiment=data.get("sentiment", "neutral"),
            source_type=data.get("source_type", "unknown"),
            rationale=data.get("rationale", ""),
            supporting_facts=data.get("supporting_facts", []),
        )


@dataclass
class AnalysisResult:
    """Complete analysis result for a single session transcript."""
    analyzed_at: str  # ISO format timestamp
    model: str
    entities: list[EntityAnalysis] = field(default_factory=list)
    session_start: str = ""
    session_end: str = ""

    def to_dict(self):
        return {
            "analyzed_at": self.analyzed_at,
            "model": self.model,
            "entities": [e.to_dict() for e in self.entities],
            "session_start": self.session_start,
            "session_end": self.session_end,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            analyzed_at=data.get("analyzed_at", ""),
            model=data.get("model", ""),
            entities=[EntityAnalysis.from_dict(e) for e in data.get("entities", [])],
            session_start=data.get("session_start", ""),
            session_end=data.get("session_end", ""),
        )


@dataclass
class AppConfig:
    """Application-wide configuration loaded from config.yaml."""
    max_concurrent_streams: int = 5
    chunk_duration_seconds: int = 10
    whisper_model: str = "base.en"
    output_base_dir: str = ""  # Resolved dynamically at runtime
    playwright_timeout_seconds: int = 15
    playwright_auto_click_play: bool = True
    ollama: AnalysisConfig = field(default_factory=AnalysisConfig)
    streams: list[StreamSource] = field(default_factory=list)

    def __post_init__(self):
        """Resolve output_base_dir: TRANSCRIPT_DIR env var > ~/Desktop/transcripts."""
        if not self.output_base_dir:
            import os
            from pathlib import Path as _P
            self.output_base_dir = os.environ.get(
                'TRANSCRIPT_DIR',
                str(_P.home() / 'Desktop' / 'transcripts')
            )


@dataclass
class StreamStatus:
    """Runtime status snapshot for a single stream."""
    id: str
    brand: str
    url: str
    state: StreamState
    error_message: Optional[str] = None
    reconnect_attempt: Optional[int] = None
    has_transcript: bool = False
    extractor_type: Optional[str] = None
    daily_file_path: Optional[str] = None
    analysis_status: Optional[str] = None  # "analyzing", "completed", "failed", None
    analysis_error: Optional[str] = None


# ---------------------------------------------------------------------------
# Pydantic models (API request / response schemas)
# ---------------------------------------------------------------------------

class AddStreamRequest(BaseModel):
    """Request body for adding a new stream source."""
    brand: str = Field(..., min_length=1, max_length=100)
    url: str = Field(..., min_length=1, max_length=2048)


class UpdateStreamRequest(BaseModel):
    """Request body for editing an existing stream source."""
    brand: Optional[str] = Field(None, min_length=1, max_length=50)
    url: Optional[str] = Field(None, min_length=1, max_length=2048)


class StreamStatusResponse(BaseModel):
    """Response model mirroring StreamStatus for API consumers."""
    id: str
    brand: str
    url: str
    state: str
    error_message: Optional[str] = None
    reconnect_attempt: Optional[int] = None
    has_transcript: bool = False
    extractor_type: Optional[str] = None
    daily_file_path: Optional[str] = None
    analysis_status: Optional[str] = None
    analysis_error: Optional[str] = None


class StartAllResponse(BaseModel):
    """Response model for the start-all endpoint."""
    started: list[str]
    failed: list[dict]
    skipped: list[str]


class ErrorResponse(BaseModel):
    """Standard error response body."""
    detail: str
