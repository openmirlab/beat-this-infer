"""Single source of truth for the package version.

Read by both `pyproject.toml` (via `[tool.hatch.version] path = ...`, so the
built wheel/sdist metadata always matches) and `beat_this_infer/__init__.py`
(so `beat_this_infer.__version__` matches too). Never hand-edit a version
literal anywhere else.
"""

__version__ = "0.1.0"
