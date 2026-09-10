"""Package-owned checkpoint metadata and non-downloading path resolution.

Single source of truth for "where is checkpoint X" -- both `download.py`
(fetching) and `session.py`'s `cache_info()` (reporting) call the functions
here rather than each re-deriving the cache path or artifact metadata, per
the house rule that a checkpoint's location must have exactly one owner.
Shaped after `rosvot-infer/src/rosvot_infer/checkpoints.py`, simplified for
beat_this's one-file-per-checkpoint layout (no zip to split).

Reads: config/checkpoints.toml.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

DEFAULT_CHECKPOINT = "final0"
CACHE_DIR_ENV = "BEAT_THIS_INFER_CACHE"
WEIGHTS_ENV = "BEAT_THIS_INFER_WEIGHTS"


def checkpoint_config_path() -> Path:
    return Path(__file__).with_name("config") / "checkpoints.toml"


def load_checkpoints(path=None) -> dict:
    """Parse and lightly validate `checkpoints.toml`.

    A checkpoint's `sha256` is allowed to be empty (recorded as a pending
    TODO -- see the config file's header and CHANGELOG.md for which ones);
    `download.py` is what refuses to fetch those, not this loader.
    """
    path = Path(path) if path else checkpoint_config_path()
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"invalid checkpoint config: {path}") from exc
    if data.get("schema", {}).get("version") != 1 or not isinstance(data.get("models"), dict):
        raise ValueError("checkpoint config must define schema.version=1 and models")
    for key, model in data["models"].items():
        for artifact in model.get("artifacts", []):
            digest = artifact.get("sha256", "")
            if digest and len(digest) != 64:
                raise ValueError(f"invalid sha256 for checkpoint {key}")
    return data


def available_checkpoints(path=None) -> list[str]:
    return sorted(load_checkpoints(path)["models"].keys())


def checkpoint_metadata(name: str, path=None) -> dict:
    try:
        return dict(load_checkpoints(path)["models"][name])
    except KeyError as exc:
        raise KeyError(
            f"unknown checkpoint shortname: {name!r}. "
            f"See available_checkpoints() for the full list."
        ) from exc


def checkpoint_artifact(name: str, path=None) -> dict:
    metadata = checkpoint_metadata(name, path=path)
    return dict(next(a for a in metadata["artifacts"] if a.get("kind") == "checkpoint"))


def default_cache_dir(cache_dir=None) -> Path:
    """Resolve the cache directory: explicit arg > `$BEAT_THIS_INFER_CACHE` > `~/.cache/beat-this-infer`."""
    if cache_dir:
        return Path(cache_dir)
    env = os.environ.get(CACHE_DIR_ENV)
    if env:
        return Path(env)
    return Path.home() / ".cache" / "beat-this-infer"


def default_checkpoint_path(name: str = DEFAULT_CHECKPOINT, cache_dir=None) -> Path:
    """Return the loader's cache path for `name` without downloading or checking existence.

    Does not consult `$BEAT_THIS_INFER_WEIGHTS` -- that env var names a
    literal checkpoint file and bypasses shortname resolution entirely; see
    `download.py::resolve_weights_override`.
    """
    base = default_cache_dir(cache_dir)
    return base / checkpoint_artifact(name)["name"]


__all__ = [
    "DEFAULT_CHECKPOINT", "CACHE_DIR_ENV", "WEIGHTS_ENV",
    "checkpoint_config_path", "load_checkpoints", "available_checkpoints",
    "checkpoint_metadata", "checkpoint_artifact", "default_cache_dir",
    "default_checkpoint_path",
]
