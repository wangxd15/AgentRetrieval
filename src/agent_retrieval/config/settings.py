"""Settings from AR_* environment variables and the repo-root .env."""

from pathlib import Path
from typing import Final, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/agent_retrieval/config/settings.py -> repository root
REPO_ROOT: Final = Path(__file__).resolve().parents[3]

_MNT: Final = Path("/mnt")


class ConfigError(RuntimeError):
    """Configuration or secret-loading failure. Messages name paths, never contents."""


def _reject_mnt(name: str, path: Path) -> Path:
    resolved = path.resolve()
    if resolved == _MNT or _MNT in resolved.parents:
        raise ValueError(f"ENV: {name} must not be under /mnt/ (9p): {resolved}")
    return path


class Settings(BaseSettings):
    """Paths and non-secret settings. Key values are loaded strictly via ``load_secret``."""

    model_config = SettingsConfigDict(
        env_prefix="AR_",
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="forbid",
        hide_input_in_errors=True,
    )

    var_dir: Path = Field(default=REPO_ROOT / "var", validate_default=True)
    shared_datasets_dir: Path | None = None
    sag2_dir: Path | None = None

    # Primary OpenAI-compatible provider configuration
    llm_provider: Literal["openai_compat", "glm", "deepseek"] = "openai_compat"
    openai_api_key_file: Path | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-5"
    openai_preprocess_model: str | None = None
    openai_effort: Literal["low", "medium", "high"] = "medium"
    openai_preprocess_effort: Literal["low", "medium", "high"] = "low"

    # Optional GLM (Anthropic-compatible wire) and DeepSeek provider fields
    glm_key_file: Path | None = None
    glm_model: str = "glm-5.3"
    preprocess_model: str = "glm-5.3-flash"
    glm_effort: Literal["low", "medium", "high", "max"] = "high"

    deepseek_key_file: Path | None = None
    deepseek_model: str | None = None
    deepseek_effort: Literal["off", "low", "high", "max"] = "off"

    # Optional JEV classifier service (SORT_ONLY reranking)
    jev_key_file: Path | None = None
    jev_model: str = "jev-1.14.0"

    # Cache policies and optional local assets
    agent_cache: Literal["off", "read_write", "read_only"] = "off"
    jev_cache: Literal["off", "read_write", "read_only"] = "off"
    cache_dir: Path | None = None
    enterprise_parquet_dir: Path | None = None
    enterprise_bench_dir: Path | None = None
    sparse_model_dir: Path | None = None
    wixqa_dir: Path | None = None
    herb_dir: Path | None = None
    entities_dir: Path | None = None
    answer_judge_model: str | None = None

    # Retained optional external extractor settings
    gliner_model_dir: Path | None = None
    gliner_url: str = "http://127.0.0.1:8717"

    @field_validator("var_dir")
    @classmethod
    def _var_dir_absolute_and_not_on_9p(cls, value: Path) -> Path:
        absolute = value if value.is_absolute() else REPO_ROOT / value
        return _reject_mnt("AR_VAR_DIR", absolute)

    @property
    def effective_entities_dir(self) -> Path:
        return self.entities_dir if self.entities_dir is not None else self.var_dir / "entities"

    @property
    def effective_cache_dir(self) -> Path:
        return self.cache_dir if self.cache_dir is not None else self.var_dir / "cache"

    @property
    def effective_datasets_dir(self) -> Path:
        return (
            self.shared_datasets_dir
            if self.shared_datasets_dir is not None
            else REPO_ROOT / "datasets"
        )

    @property
    def effective_openai_preprocess_model(self) -> str:
        return self.openai_preprocess_model or self.openai_model

    @property
    def effective_sag2_dir(self) -> Path | None:
        if self.sag2_dir is not None and self.sag2_dir.is_dir():
            return self.sag2_dir
        fallback = self.effective_datasets_dir / "SAG-Benchmark" / "sag2"
        return fallback if fallback.is_dir() else self.sag2_dir

    @property
    def effective_sparse_model_dir(self) -> Path | None:
        if self.sparse_model_dir is not None:
            return self.sparse_model_dir
        for candidate in (
            REPO_ROOT / "models" / "opensearch-neural-sparse-encoding-multilingual-v1",
            self.var_dir.parent / "models" / "opensearch-neural-sparse-encoding-multilingual-v1",
        ):
            if candidate.is_dir():
                return candidate
        return None
