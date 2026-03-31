"""Pydantic schemas for request and response models."""

from pydantic import BaseModel, Field
from typing import Optional, Any
from enum import Enum


class SourceType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    PPTX = "pptx"
    TXT = "txt"
    MD = "markdown"
    HTML = "html"
    CSV = "csv"
    URL = "url"


class IngestRequest(BaseModel):
    source_type: SourceType
    url: Optional[str] = Field(None, description="URL for web-based sources")
    namespace: str = Field("default", description="Pinecone namespace for isolation")
    metadata: Optional[dict] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    status: str
    chunks_indexed: int
    namespace: str
    source_name: str


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    namespace: str = "default"
    namespaces: list[str] = Field(default_factory=list)
    top_k: int = Field(5, ge=1, le=20)
    use_agent: bool = Field(True, description="Use DeepAgent for reasoning")
    use_rerank: bool = Field(False, description="Rerank results via LLM scoring")
    approach: str | None = None
    compare: bool = False
    approaches: list[str] = Field(default_factory=list)
    kb_only: Optional[bool] = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict] = Field(default_factory=list)
    namespace: str
    metrics: Optional[dict] = Field(None, description="RAG evaluation metrics")
    verification: Optional[dict] = Field(None, description="Verification contract results")
    blocked: bool = Field(False, description="True if guardrail blocked the request")
    compare_results: Optional[dict[str, Any]] = Field(None, description="Resultados por abordagem quando compare=true")
    best_approach: Optional[str] = None
    trace_id: Optional[str] = None
    debug: Optional[dict[str, Any]] = None


class NamespaceInfo(BaseModel):
    namespace: str
    vector_count: int


class HealthResponse(BaseModel):
    status: str
    pinecone_connected: bool
    index_name: str