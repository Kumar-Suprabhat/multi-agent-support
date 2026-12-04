"""Environment-driven settings loaded through pydantic-settings."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from support_agent.config.constants import ENV_FILE, GateMode, ModelBackend


class Settings(BaseSettings):
    """All secrets and environment-specific settings. See .env.example."""

    # protected_namespaces is cleared because MODEL_* settings are the documented names.
    # env_ignore_empty lets a blank optional value in .env mean "not set", e.g. a blank price.
    model_config = SettingsConfigDict(
        env_file=ENV_FILE, extra="ignore", protected_namespaces=(), env_ignore_empty=True
    )

    model_backend: ModelBackend = ModelBackend.OPENROUTER

    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_upstream_provider: str = "anthropic"
    openrouter_model_cheap: str = "anthropic/claude-haiku-5.5"
    openrouter_model_mid: str = "anthropic/claude-sonnet-5.5"
    openrouter_model_strong: str = "anthropic/claude-opus-5.5"

    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model_cheap: str = ""
    openai_model_mid: str = ""
    openai_model_strong: str = ""
    # Off by default: in live tests on 2026-11-01, gpt-5.4, gpt-5.4-mini and gpt-5.5 rejected
    # reasoning_effort combined with function tools on /v1/chat/completions.
    openai_send_reasoning_effort: bool = False
    # OpenAI returns no cost, so spend is calculated from these.
    openai_cheap_input_usd_per_million_tokens: float | None = None
    openai_cheap_cached_input_usd_per_million_tokens: float | None = None
    openai_cheap_output_usd_per_million_tokens: float | None = None
    openai_mid_input_usd_per_million_tokens: float | None = None
    openai_mid_cached_input_usd_per_million_tokens: float | None = None
    openai_mid_output_usd_per_million_tokens: float | None = None
    openai_strong_input_usd_per_million_tokens: float | None = None
    openai_strong_cached_input_usd_per_million_tokens: float | None = None
    openai_strong_output_usd_per_million_tokens: float | None = None

    vllm_base_url: str = "http://localhost:8000/v1"
    vllm_api_key: SecretStr = SecretStr("")
    vllm_model_cheap: str = ""
    vllm_model_mid: str = ""
    vllm_model_strong: str = ""

    model_max_tokens: int = 16000
    model_timeout_seconds: float = 300.0
    model_max_retries: int = 4

    mcp_retail_tools_host: str = "127.0.0.1"
    mcp_retail_tools_port: int = 8765
    mcp_policy_knowledge_host: str = "127.0.0.1"
    mcp_policy_knowledge_port: int = 8766
    mcp_call_timeout_seconds: float = 60.0

    database_url: SecretStr = SecretStr("")
    database_connect_timeout_seconds: int = 5

    # Local fastembed models, so retrieval works without a key on every model backend.
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    reranker_model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    retrieval_candidate_count: int = 20
    retrieval_result_count: int = 6
    retrieval_fusion_rank_constant: int = 60

    gate_mode: GateMode = GateMode.AUTO
    # How long a turn may wait at the approval gate before its thread expires. LangGraph keeps
    # a paused thread forever, so the service enforces this itself.
    approval_ttl_seconds: int = 86400

    api_host: str = "127.0.0.1"
    api_port: int = 8080

    # Where thin clients, the Streamlit UI and mcp-support-agent, reach the API. A whole turn
    # streams in one request, so the timeout covers every model call of the turn.
    support_api_url: str = "http://127.0.0.1:8080"
    support_api_timeout_seconds: float = 600.0
    mcp_support_agent_host: str = "127.0.0.1"
    mcp_support_agent_port: int = 8767

    # Traces go to self-hosted Langfuse over OTLP (`make up-langfuse`). Off by default, so tests
    # and CI never try to export.
    tracing_enabled: bool = False
    # Prompts and replies inside model-call spans, which Langfuse shows. The trace store then
    # holds conversation text: fine for the benchmark's synthetic customers, not for real ones.
    tracing_capture_content: bool = True
    tracing_export_timeout_seconds: float = 10.0
    langfuse_host: str = "http://127.0.0.1:3000"
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")

    eval_seed: int = 300
    eval_max_steps: int = 200
    eval_max_errors: int = 10
    eval_max_concurrency: int = 3
    eval_timeout_seconds: float = 1800.0


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings.

    Returns:
        Settings loaded from the environment and .env.

    Raises:
        pydantic.ValidationError: A setting has an invalid value.
    """
    return Settings()
