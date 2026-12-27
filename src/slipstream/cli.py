"""The ``slipstream`` command."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from slipstream import __version__


def main(argv: Sequence[str] | None = None) -> int:
    """Start the app, or run one of the small helper actions."""
    parser = argparse.ArgumentParser(
        prog="slipstream",
        description="A wind tunnel and race car aero game in your terminal. Just type: slipstream",
    )
    parser.add_argument("--version", action="version", version=f"slipstream {__version__}")
    parser.add_argument("--warmup", action="store_true", help="compile the solver now, then exit")
    parser.add_argument("--bench", action="store_true", help="measure solver speed, then exit")
    parser.add_argument("--where", action="store_true", help="print the save folder, then exit")
    args = parser.parse_args(argv)
    if args.where:
        from slipstream import paths

        print(paths.home())
        return 0
    if args.warmup or args.bench:
        from slipstream import bench

        print("Getting the solver ready (first time takes a few seconds)...")
        bench.warm_up()
        if args.bench:
            print(bench.report())
        return 0
    if not sys.stdout.isatty() or not sys.stdin.isatty():
        print("Slipstream needs a real terminal window. Open one and type: slipstream")
        return 1
    from slipstream.ui.app import SlipstreamApp

    SlipstreamApp().run()
    return 0
