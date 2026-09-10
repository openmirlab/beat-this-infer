"""Download and verify a Beat This! checkpoint by shortname.

Each shortname (`final0`, `small0`, `fold3`, ...) resolves to one file at
`{source}` in `config/checkpoints.toml`, fetched with plain `urllib` (a
direct HTTPS URL, no Google-Drive-style confirm-token dance) and verified
against the pinned sha256 on every download AND every cache hit. Mirrors
`rmvpe-infer/src/rmvpe_infer/download.py`'s shape (env override, cache dir,
checksum-on-hit) extended for beat_this's many named checkpoints instead of
one.

Reads: .checkpoints (artifact/path metadata).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from urllib.request import urlretrieve

from .checkpoints import (
    DEFAULT_CHECKPOINT,
    WEIGHTS_ENV,
    checkpoint_artifact,
    default_checkpoint_path,
)


class ChecksumMismatchError(RuntimeError):
    """Raised when a downloaded or cached checkpoint's sha256 doesn't match the pinned value."""


class MissingChecksumError(RuntimeError):
    """Raised when a checkpoint's sha256 is not yet recorded in checkpoints.toml."""


def _sha256_of_file(path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum(path: Path, expected_sha256: str, what: str) -> None:
    actual = _sha256_of_file(path)
    if actual != expected_sha256:
        raise ChecksumMismatchError(
            f"{what} at {path} failed its integrity check: "
            f"expected sha256={expected_sha256}, got sha256={actual}. "
            "It may be corrupted, truncated, or from a different release -- "
            "delete it and retry."
        )


def resolve_weights_override() -> Path | None:
    """Return the `$BEAT_THIS_INFER_WEIGHTS` path if set, else None.

    This env var names a literal checkpoint file and bypasses shortname
    resolution, the cache directory, and the network entirely -- for
    offline use, tests, and users with their own copy.
    """
    env = os.environ.get(WEIGHTS_ENV)
    return Path(env) if env else None


def ensure_checkpoint(name: str = DEFAULT_CHECKPOINT, cache_dir=None, force: bool = False) -> Path:
    """Return the local path to checkpoint `name`, downloading it if needed.

    Honors `$BEAT_THIS_INFER_WEIGHTS` first (see `resolve_weights_override`);
    otherwise resolves the cache path via `checkpoints.default_checkpoint_path`
    (itself honoring `$BEAT_THIS_INFER_CACHE`), downloads if missing, and
    verifies sha256 both on a fresh download and on a cache hit.
    """
    override = resolve_weights_override()
    if override is not None:
        if not override.exists():
            raise FileNotFoundError(f"${WEIGHTS_ENV}={override} does not exist")
        return override

    artifact = checkpoint_artifact(name)
    sha256 = artifact.get("sha256", "")
    if not sha256:
        raise MissingChecksumError(
            f"checkpoint {name!r} has no recorded sha256 in checkpoints.toml yet "
            "(see that file's TODO markers and CHANGELOG.md) -- refusing to "
            "download an unverifiable checkpoint. Use $BEAT_THIS_INFER_WEIGHTS "
            "to point at a local copy you trust instead."
        )

    dest = default_checkpoint_path(name, cache_dir=cache_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force:
        try:
            verify_checksum(dest, sha256, f"cached checkpoint {name!r}")
            return dest
        except ChecksumMismatchError:
            pass  # fall through and re-download

    tmp_path = dest.with_name(dest.name + ".part")
    print(f"Downloading beat_this checkpoint {name!r} from {artifact['source']}")
    urlretrieve(artifact["source"], str(tmp_path))
    verify_checksum(tmp_path, sha256, f"downloaded checkpoint {name!r}")
    tmp_path.rename(dest)
    return dest


def main() -> None:
    """CLI entry point: `python -m beat_this_infer.download`."""
    import argparse

    parser = argparse.ArgumentParser(description="Download a Beat This! checkpoint by shortname")
    parser.add_argument("name", nargs="?", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    path = ensure_checkpoint(args.name, cache_dir=args.cache_dir, force=args.force)
    print(f"{args.name}: {path}")


if __name__ == "__main__":
    main()


__all__ = [
    "ChecksumMismatchError", "MissingChecksumError", "verify_checksum",
    "resolve_weights_override", "ensure_checkpoint",
]
