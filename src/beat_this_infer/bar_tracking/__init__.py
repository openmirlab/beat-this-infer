"""Self-contained, numpy-only bar-tracking DBN package.

Reproduces `madmom_infer.features.downbeats.DBNDownBeatTrackingProcessor`
exactly (verbatim extraction, see each submodule's header) with no runtime
dependency on madmom or madmom_infer, so beat-this-infer can decode
beat/downbeat activations into bar positions on its own.

Reads: beat_this_infer.bar_tracking.tracker (BarTracker, DBNDownBeatTrackingProcessor)
"""

from .tracker import BarTracker, DBNDownBeatTrackingProcessor

__all__ = ["BarTracker", "DBNDownBeatTrackingProcessor"]
