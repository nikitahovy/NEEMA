"""Central configuration.

Precedence (highest → lowest):
1. environment variables / `.env`   (secrets + `FACEID_*` overrides)
2. `config.yaml`                     (non-secret defaults)
3. field defaults

Access everything through `get_settings()`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

# Repo root = two levels up from this file (src/faceid/config.py -> repo/).
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_YAML = REPO_ROOT / "config.yaml"

# Load .env once, early, so os.environ is populated before Settings reads it.
load_dotenv(REPO_ROOT / ".env")


def _flatten_yaml() -> dict[str, Any]:
    """Map the nested config.yaml onto flat Settings field names."""
    y: dict = {}
    if CONFIG_YAML.exists():
        with CONFIG_YAML.open() as fh:
            y = yaml.safe_load(fh) or {}
    model = y.get("model", {})
    alignment = y.get("alignment", {})
    match = y.get("match", {})
    nim = y.get("nim", {})
    store = y.get("store", {})
    index = y.get("index", {})
    ratelimit = y.get("ratelimit", {})
    flat = {
        "detector_backend": y.get("detector_backend"),
        "store_backend": store.get("backend"),
        "index_backend": index.get("backend"),
        "ratelimit_backend": ratelimit.get("backend"),
        "ratelimit_max": ratelimit.get("max"),
        "ratelimit_window_s": ratelimit.get("window_s"),
        "model_pack": model.get("pack"),
        "det_size": model.get("det_size"),
        "ctx_id": model.get("ctx_id"),
        "recognition_model": model.get("recognition"),
        "embedding_dim": model.get("embedding_dim"),
        "image_size": alignment.get("image_size"),
        "match_threshold": match.get("threshold"),
        "match_top_k": match.get("top_k"),
        "nim_timeout_s": nim.get("timeout_s"),
    }
    return {k: v for k, v in flat.items() if v is not None}


class _YamlSource(PydanticBaseSettingsSource):
    """Settings source that serves the flattened config.yaml. Ranked below env."""

    def get_field_value(self, field, field_name):  # pragma: no cover - required abstract hook
        return _flatten_yaml().get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        return _flatten_yaml()


class Settings(BaseSettings):
    """Runtime settings. Env (`FACEID_*` / explicit aliases) overrides config.yaml."""

    model_config = SettingsConfigDict(
        env_prefix="FACEID_",
        env_file=REPO_ROOT / ".env",
        extra="ignore",
        protected_namespaces=(),
    )

    # --- Detection ---
    detector_backend: str = "insightface"  # FACEID_DETECTOR_BACKEND

    # --- Gallery storage + index ---
    store_backend: str = "postgres"  # FACEID_STORE_BACKEND: postgres | memory
    index_backend: str = "faiss"  # FACEID_INDEX_BACKEND: faiss | pgvector
    faiss_index_path: Path = REPO_ROOT / "data" / "index" / "gallery.faiss"

    # --- Model / alignment ---
    model_pack: str = "buffalo_l"
    det_size: tuple[int, int] = (640, 640)
    ctx_id: int = -1
    recognition_model: str = "w600k_r50"  # embedding model; versioned (see config.yaml)
    embedding_dim: int = 512
    image_size: int = 112

    # --- Matching ---
    match_threshold: float = 0.35
    match_top_k: int = 5

    # --- Paths ---
    models_dir: Path = REPO_ROOT / "data" / "models"

    # --- Supabase (env only, secret) ---
    supabase_db_url: str | None = Field(default=None, alias="SUPABASE_DB_URL")

    # --- NVIDIA NIM (env only, secret) ---
    nvidia_nim_api_key: str | None = Field(default=None, alias="NVIDIA_NIM_API_KEY")
    nvidia_nim_endpoint: str | None = Field(default=None, alias="NVIDIA_NIM_ENDPOINT")
    nim_timeout_s: int = 30

    # --- Rate limiting (/match) ---
    ratelimit_backend: str = "memory"  # FACEID_RATELIMIT_BACKEND: memory | redis
    ratelimit_max: int = 60
    ratelimit_window_s: float = 60.0
    redis_url: str | None = Field(default=None, alias="REDIS_URL")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # env/.env win over config.yaml, which wins over field defaults.
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _YamlSource(settings_cls),
            file_secret_settings,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
