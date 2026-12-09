"""CHORD — an EEG foundation model with Cross-Channel Low-Rank Coupling (CLC).

Importing this package puts the bundled third-party packages under
``<repo>/vendor`` on ``sys.path``, so no PYTHONPATH setup is required.
"""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VENDOR = os.path.join(_REPO_ROOT, "vendor")
if os.path.isdir(_VENDOR) and _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)
