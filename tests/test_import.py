"""Import smoke test: importing the package must not pull in madmom or scipy.

The whole point of this package (see `beat_this_infer/__init__.py`) is that
its DBN bar-tracking path is a native numpy-only port with no runtime
dependency on the real `madmom` package, and `bar_tracking/hmm.py`'s sparse
transition builder avoids `scipy.sparse` for the same reason. This test runs
in a fresh subprocess (not just checking `sys.modules` in-process) so an
import performed by an earlier-collected test module (e.g.
`test_make_sparse.py` importing real scipy for comparison) cannot taint the
result.
"""

import subprocess
import sys


def test_importing_package_does_not_load_madmom_or_scipy():
    code = (
        "import sys\n"
        "import beat_this_infer\n"
        "assert 'madmom' not in sys.modules, 'madmom was imported'\n"
        "assert 'scipy' not in sys.modules, 'scipy was imported'\n"
        "print('OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    assert "OK" in result.stdout
