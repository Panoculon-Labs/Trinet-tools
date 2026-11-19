#!/usr/bin/env python3
"""Convert a Trinet recording to MCAP (Foxglove / ROS 2).

    python scripts/to_mcap.py /data/take0004            # stereo: take0004_L/_R.mp4 ...
    python scripts/to_mcap.py /data/take0004_L.mp4 -o out/take0004.mcap
    python scripts/to_mcap.py /data/recording4_1.mp4    # single camera
    python scripts/to_mcap.py /data/kit_folder/         # a wrist kit: every camera on the head's clock
    python scripts/to_mcap.py /data/kit_folder/ --t0-ns T0 --t1-ns T1   # a time window (master clock, ns)

Works for kits, stereo and single-camera recordings, global and rolling shutter, H.264 and H.265. Video is
copied frame by frame, never re-encoded, with no external tool. The same as
``python -m trinet_tools.mcap_export``; see docs/mcap_export.md (topics, times) and docs/mcap.md (the exact
file layout).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trinet_tools.mcap_export import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
