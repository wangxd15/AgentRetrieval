"""Configuration and secret loading for AgentRetrieval."""

from pathlib import Path
from typing import Final

from agent_retrieval.config.live_lock import LOCK_NAME, LiveLockHeld, live_lock
from agent_retrieval.config.secrets import SecretKind, load_secret
from agent_retrieval.config.settings import REPO_ROOT, ConfigError, Settings

DEEPSEEK_PRICES_PATH: Final = Path(__file__).with_name("deepseek_prices.json")
GLM_PRICES_PATH: Final = Path(__file__).with_name("glm_prices.json")
OPENAI_COMPAT_PRICES_PATH: Final = Path(__file__).with_name("openai_compat_prices.json")

__all__ = [
    "DEEPSEEK_PRICES_PATH",
    "GLM_PRICES_PATH",
    "LOCK_NAME",
    "OPENAI_COMPAT_PRICES_PATH",
    "REPO_ROOT",
    "ConfigError",
    "LiveLockHeld",
    "SecretKind",
    "Settings",
    "live_lock",
    "load_secret",
]
