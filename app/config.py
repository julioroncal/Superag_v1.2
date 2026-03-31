from __future__ import annotations

from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Carrega .env para os SDKs externos também enxergarem as variáveis.
# override=False mantém prioridade para variáveis já definidas no ambiente.
load_dotenv(override=False)


class Settings(BaseSettings):
    # ------------------------------------------------------------------
    # Core app
    # ------------------------------------------------------------------
    app_env: Literal["dev", "test", "prod"] = "dev"
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    session_cookie_secure: bool = False
    context_store_root: str = ".superag_context"

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------
    superag_api_key_hash: str = ""
    superag_api_key_salt: str = ""
    bootstrap_admin_token: str = ""
    allow_unauthenticated_api: bool = False

    # ------------------------------------------------------------------
    # Provider selection
    # ------------------------------------------------------------------
    llm_provider: Literal["openai", "azure", "oss120b_http", "oss20b_http"] = "azure"

    # ------------------------------------------------------------------
    # OpenAI padrão
    # ------------------------------------------------------------------
    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_model: str = "gpt-4o"

    # ------------------------------------------------------------------
    # Azure OpenAI
    # ------------------------------------------------------------------
    azure_openai_api_key: str = ""
    azure_openai_endpoint: str = ""
    azure_openai_api_version: str = "2024-02-15-preview"

    # deployment names do Azure
    azure_openai_chat_deployment: str = "gpt-4o"
    azure_openai_embedding_deployment: str = "text-embedding-3-small"

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536

    # ------------------------------------------------------------------
    # Pinecone
    # ------------------------------------------------------------------
    pinecone_api_key: str = ""
    pinecone_index_name: str = "superag"
    pinecone_environment: str = "us-east-1"

    # ------------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------------
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # ------------------------------------------------------------------
    # Langfuse
    # ------------------------------------------------------------------
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""

    # ------------------------------------------------------------------
    # Retrieval / grounding policy
    # ------------------------------------------------------------------
    retrieval_score_mode: Literal["similarity", "distance"] = "similarity"
    retrieval_threshold_default: float = 0.35
    retrieval_min_visible_docs: int = 3
    retrieval_adaptive_floor: float = 0.08
    retrieval_auto_fallback_to_summary: bool = True
    strict_kb_grounding: bool = True

    # ------------------------------------------------------------------
    # Local observability / session memory
    # ------------------------------------------------------------------
    trace_log_dir: str = "trace_logs"
    trace_jsonl_enabled: bool = True
    trace_console_debug: bool = True
    session_state_path: str = "conversation_state.json"
    workspace_state_path: str = "workspace_state.json"
    response_feedback_db_path: str = "response_feedback.db"
    max_upload_bytes: int = 10 * 1024 * 1024
    allowed_upload_extensions: str = "pdf,docx,doc,pptx,txt,md,html,csv"
    allowed_image_mime_types: str = "image/png,image/jpeg,image/webp,image/gif"

    # ------------------------------------------------------------------
    # Advanced orchestration / hybrid retrieval
    # ------------------------------------------------------------------
    hybrid_data_dir: str = "data_hybrid"
    hybrid_fts_path: str = "data_hybrid/fts/fts.db"
    hybrid_claims_path: str = "data_hybrid/cag/claims.db"
    hybrid_graph_path: str = "data_hybrid/graph/graph.db"

    llm_subcall_provider: Literal["oss20b_http", "oss120b_http", "azure_gpt4o", "openai"] = "oss20b_http"
    llm_judge_provider: Literal["oss20b_http", "oss120b_http", "azure_gpt4o", "openai"] = "oss120b_http"

    oss20b_url: str = ""
    oss20b_model: str = "openai/gpt-oss-20b"
    oss20b_auth_bearer: str = ""

    oss120b_url: str = ""
    oss120b_model: str = "openai/gpt-oss-120b"
    oss120b_auth_bearer: str = ""

    request_timeout_s: int = 90
    max_root_iters: int = 4
    max_subcalls: int = 18
    subcall_concurrency: int = 4
    candidates_lex: int = 30
    candidates_vec: int = 30
    rerank_top: int = 20
    min_sources_kb: int = 2
    judge_llm_enabled: bool = True
    subcalls_enabled: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @model_validator(mode="before")
    @classmethod
    def _strip_strings(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data

        cleaned: dict[str, object] = {}
        for key, value in data.items():
            if isinstance(value, str):
                cleaned[key] = value.strip()
            else:
                cleaned[key] = value
        return cleaned

    @model_validator(mode="after")
    def _validate_settings(self) -> "Settings":
        if self.chunk_size <= 0:
            raise ValueError("chunk_size deve ser > 0")

        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap deve ser >= 0")

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap deve ser menor que chunk_size")

        if self.embedding_dimension <= 0:
            raise ValueError("embedding_dimension deve ser > 0")

        if not (0.0 <= self.retrieval_threshold_default <= 1.0):
            raise ValueError("retrieval_threshold_default deve estar entre 0 e 1")

        if self.retrieval_min_visible_docs < 1:
            raise ValueError("retrieval_min_visible_docs deve ser >= 1")

        if not (0.0 <= self.retrieval_adaptive_floor <= 1.0):
            raise ValueError("retrieval_adaptive_floor deve estar entre 0 e 1")

        if self.request_timeout_s <= 0:
            raise ValueError("request_timeout_s deve ser > 0")
        if self.max_root_iters <= 0:
            raise ValueError("max_root_iters deve ser > 0")
        if self.max_subcalls <= 0:
            raise ValueError("max_subcalls deve ser > 0")
        if self.subcall_concurrency <= 0:
            raise ValueError("subcall_concurrency deve ser > 0")

        if self.app_env == "prod":
            self.session_cookie_secure = True

        # normalizações seguras e independentes de provedores externos
        self.azure_openai_endpoint = self.azure_openai_endpoint.rstrip("/")
        self.openai_base_url = self.openai_base_url.rstrip("/")
        self.context_store_root = self.context_store_root.strip() or ".superag_context"
        self.oss20b_url = self.oss20b_url.rstrip("/")
        self.oss120b_url = self.oss120b_url.rstrip("/")

        return self



    def validate_vectorstore_config(self) -> "Settings":
        if not self.pinecone_api_key:
            raise ValueError("PINECONE_API_KEY não configurado")
        if not self.pinecone_index_name:
            raise ValueError("PINECONE_INDEX_NAME não configurado")
        if not self.pinecone_environment:
            raise ValueError("PINECONE_ENVIRONMENT não configurado")
        return self

    def validate_llm_config(self) -> "Settings":
        if self.llm_provider == "azure":
            if not self.azure_openai_api_key:
                raise ValueError("AZURE_OPENAI_API_KEY não configurado")
            if not self.azure_openai_endpoint:
                raise ValueError("AZURE_OPENAI_ENDPOINT não configurado")
            if not self.azure_openai_chat_deployment:
                raise ValueError("AZURE_OPENAI_CHAT_DEPLOYMENT não configurado")
            if not self.azure_openai_embedding_deployment:
                raise ValueError("AZURE_OPENAI_EMBEDDING_DEPLOYMENT não configurado")
        elif self.llm_provider == "openai":
            if not self.openai_api_key:
                raise ValueError("OPENAI_API_KEY não configurado")
        return self

    def validate_retrieval_stack(self) -> "Settings":
        self.validate_vectorstore_config()
        self.validate_llm_config()
        return self

    @property
    def use_azure_openai(self) -> bool:
        return self.llm_provider == "azure"

    @property
    def effective_chat_model(self) -> str:
        """
        Para Azure, o identificador efetivo é o deployment name.
        Para OpenAI padrão, é o model name.
        """
        if self.use_azure_openai:
            return self.azure_openai_chat_deployment
        return self.openai_model

    @property
    def effective_embedding_model(self) -> str:
        """
        Para Azure, o identificador efetivo é o deployment name.
        Para OpenAI padrão, continua sendo o embedding_model.
        """
        if self.use_azure_openai:
            return self.azure_openai_embedding_deployment
        return self.embedding_model


@lru_cache()
def get_settings() -> Settings:
    return Settings()