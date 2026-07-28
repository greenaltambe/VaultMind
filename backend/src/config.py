import os


def _positive_int_from_env(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, default))
    except ValueError:
        return default
    return value if value > 0 else default


# Backend-local configurations loaded from environment
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
VAULT_PATH = os.environ.get("VAULT_PATH", "sample_vault")
# Default completion cap for clients that do not provide a per-request value.
MAX_OUTPUT_TOKENS = _positive_int_from_env("MAX_OUTPUT_TOKENS", 4096)
