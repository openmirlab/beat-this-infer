"""Checkpoint-catalog integrity contract: every artifact must be sha256-verifiable.

Covers the org checkpoint-catalog contract's "never invent, but never leave
silently unverifiable either" rule: `checkpoints.toml` must record either a
real 64-lowercase-hex sha256 (plus a byte size) or an explicit
`integrity = "unavailable"` marker for any artifact that is genuinely
unobtainable. This is the regression test that failed against `main` before
the 2026-09-14 checkpoint-hashing pass (22 -- actually 39, see CHANGELOG.md
-- artifacts had `sha256 = ""`) and passes after it. Also covers
`download.py`'s checksum-mismatch behavior, including on a cache hit (not
just a fresh download), and an opt-in liveness check against the real
Nextcloud host for every artifact's `source` URL.

Reads: config/checkpoints.toml, checkpoints.py, download.py.
"""

from __future__ import annotations

import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest

from beat_this_infer.checkpoints import available_checkpoints, checkpoint_artifact, load_checkpoints
from beat_this_infer.download import ChecksumMismatchError, ensure_checkpoint, verify_checksum

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _all_artifacts():
    data = load_checkpoints()
    for key, model in data["models"].items():
        for artifact in model.get("artifacts", []):
            if artifact.get("kind") == "checkpoint":
                yield key, artifact


@pytest.mark.parametrize("name,artifact", list(_all_artifacts()), ids=lambda x: x if isinstance(x, str) else "")
def test_every_checkpoint_artifact_has_verifiable_integrity(name, artifact):
    """Every artifact must have a real sha256, or an explicit 'unavailable' marker -- never neither."""
    sha256 = artifact.get("sha256", "")
    integrity = artifact.get("integrity", "")

    if integrity == "unavailable":
        # Explicit, documented escape hatch -- no sha256 required, but must
        # not also claim a bogus one.
        assert not sha256, f"{name}: integrity='unavailable' but sha256 is also set"
        return

    assert sha256, (
        f"{name}: has neither a real sha256 nor an explicit "
        f"integrity='unavailable' marker -- checkpoint-catalog contract violation"
    )
    assert _SHA256_RE.match(sha256), f"{name}: sha256 {sha256!r} is not 64 lowercase hex chars"
    assert artifact.get("size", 0) > 0, f"{name}: has a real sha256 but size is not recorded"


def test_available_checkpoints_matches_toml_model_count():
    data = load_checkpoints()
    assert available_checkpoints() == sorted(data["models"].keys())
    assert len(available_checkpoints()) >= 24  # sanity floor, not an exact pin


def test_verify_checksum_raises_on_mismatch(tmp_path):
    path = tmp_path / "bogus.ckpt"
    path.write_bytes(b"not a real checkpoint")
    with pytest.raises(ChecksumMismatchError):
        verify_checksum(path, "0" * 64, "test artifact")


def test_ensure_checkpoint_reverifies_a_corrupted_cache_hit_and_redownloads(tmp_path, monkeypatch):
    """A cached file that no longer matches its pinned sha256 must be re-fetched,
    not silently trusted -- this is the behavior `download.py`'s
    `dest.exists() and not force` branch already implements; this test proves
    it, rather than merely asserting it from reading the source.
    """
    name = "final0"
    artifact = checkpoint_artifact(name)
    dest = tmp_path / artifact["name"]
    dest.write_bytes(b"corrupted cached content, wrong hash")

    calls = []

    def _fake_urlretrieve(url, filename):
        calls.append((url, filename))
        # We cannot fabricate real checkpoint bytes, so instead verify the
        # redownload path is actually taken (urlretrieve called) and that a
        # fresh checksum mismatch (still-wrong bytes) is detected rather than
        # silently accepted.
        with open(filename, "wb") as f:
            f.write(b"still wrong bytes")

    monkeypatch.setattr("beat_this_infer.download.urlretrieve", _fake_urlretrieve)

    with pytest.raises(ChecksumMismatchError):
        ensure_checkpoint(name, cache_dir=tmp_path, force=False)

    assert calls, "corrupted cache hit did not trigger a redownload attempt"


@pytest.mark.network
@pytest.mark.parametrize("name,artifact", list(_all_artifacts()), ids=lambda x: x if isinstance(x, str) else "")
def test_checkpoint_source_url_is_live(name, artifact):
    """Opt-in liveness check: HEAD every artifact's real source URL.

    Skips (rather than fails) on a genuine network/DNS failure so this stays
    usable offline with -m network passed by mistake; a real HTTP error
    (4xx/5xx) from a reachable host is a real failure, not skipped.
    """
    url = artifact["source"]
    try:
        with urlopen(Request(url, method="HEAD"), timeout=30) as resp:
            status = resp.status
    except HTTPError as exc:
        pytest.fail(f"{name}: {url} returned HTTP {exc.code}")
    except URLError as exc:
        if isinstance(exc.reason, OSError):
            pytest.skip(f"{name}: network unavailable ({exc.reason})")
        raise
    assert status == 200, f"{name}: {url} returned status {status}"
