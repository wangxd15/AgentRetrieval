"""Secret loading from environment variables or restricted key files."""

import logging
import os
import stat
from typing import Literal, get_args

from pydantic import SecretStr

from agent_retrieval.config.settings import ConfigError, Settings

SecretKind = Literal["jev", "deepseek", "glm", "openai_compat"]

_ENV_VALUE_VARS: dict[SecretKind, tuple[str, ...]] = {
    "jev": ("AR_JEV_API_KEY", "TYPESAFE_API_KEY"),
    "deepseek": ("AR_DEEPSEEK_API_KEY", "DEEPSEEK_API_KEY"),
    "glm": ("AR_GLM_API_KEY",),
    "openai_compat": ("AR_OPENAI_API_KEY", "OPENAI_API_KEY"),
}

_PATH_FIELD: dict[SecretKind, str] = {
    "jev": "jev_key_file",
    "deepseek": "deepseek_key_file",
    "glm": "glm_key_file",
    "openai_compat": "openai_api_key_file",
}

_PATH_VAR: dict[SecretKind, str] = {
    "jev": "AR_JEV_KEY_FILE",
    "deepseek": "AR_DEEPSEEK_KEY_FILE",
    "glm": "AR_GLM_KEY_FILE",
    "openai_compat": "AR_OPENAI_KEY_FILE",
}


def normalize_secret_token(raw: str) -> str:
    """Strip UTF-8 BOM and surrounding whitespace/newlines from an API token."""
    return raw.lstrip("\ufeff").strip()


_log = logging.getLogger(__name__)


def load_secret(kind: SecretKind, settings: Settings | None = None) -> SecretStr:
    """Resolve an API key from env variables first, then configured key files."""
    if kind not in get_args(SecretKind):
        raise ConfigError(f"ENV: unknown secret kind {kind!r}")

    for env_var in _ENV_VALUE_VARS[kind]:
        raw_env = os.environ.get(env_var)
        if raw_env:
            token = normalize_secret_token(raw_env)
            if token:
                return SecretStr(token)

    cfg = settings if settings is not None else Settings()
    path = getattr(cfg, _PATH_FIELD[kind])
    var = _PATH_VAR[kind]
    if path is None:
        env_hint = "/".join(_ENV_VALUE_VARS[kind])
        raise ConfigError(f"ENV: neither {env_hint} nor {var} is configured")
    try:
        mode = path.stat().st_mode
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"ENV: key file does not exist: {path}") from None
    except PermissionError:
        raise ConfigError(f"ENV: key file is not readable (permission denied): {path}") from None
    except IsADirectoryError:
        raise ConfigError(f"ENV: key file path is a directory, not a file: {path}") from None
    except UnicodeDecodeError:
        raise ConfigError(f"ENV: key file is not valid UTF-8 text: {path}") from None
    except OSError:
        raise ConfigError(f"ENV: key file cannot be read: {path}") from None
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        _log.warning("key file %s is accessible to group/other; consider chmod 600", path)
    value = normalize_secret_token(raw)
    if not value:
        raise ConfigError(f"ENV: key file is empty: {path}")
    return SecretStr(value)
