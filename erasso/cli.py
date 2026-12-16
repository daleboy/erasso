"""Command-line interface for Erasso."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

from . import __version__
from .pipeline import WatermarkRemovalPipeline

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _expand_inputs(patterns):
    """Expand files, directories, and glob patterns into a deduplicated list."""
    collected = []
    for raw in patterns:
        matches = glob.glob(raw, recursive=True)
        if not matches:
            matches = [raw]
        for match in matches:
            if os.path.isdir(match):
                for name in sorted(os.listdir(match)):
                    full = os.path.join(match, name)
                    if (
                        os.path.isfile(full)
                        and os.path.splitext(name)[1].lower() in SUPPORTED_EXTENSIONS
                    ):
                        collected.append(full)
            elif os.path.isfile(match):
                collected.append(match)

    unique = []
    seen = set()
    for path in collected:
        key = os.path.abspath(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def build_parser():
    """Build the argparse parser."""
    parser = argparse.ArgumentParser(
        prog="erasso",
        description="Remove visible watermarks from AI-generated images.",
    )
    parser.add_argument("inputs", nargs="+", help="Image files, directories, or globs.")
    parser.add_argument(
        "-o", "--output", default="output", help="Output directory (default: output)."
    )
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable JSON metadata."
    )
    parser.add_argument(
        "--debug", action="store_true", help="Save debug and mask images."
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default=None)
    parser.add_argument("--version", action="version", version=f"erasso {__version__}")
    return parser


def main(argv=None):
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    paths = _expand_inputs(args.inputs)
    if not paths:
        print("No input images found.", file=sys.stderr)
        return 1

    pipeline = WatermarkRemovalPipeline(device=args.device, verbose=not args.json)

    def on_progress(done, total, metadata):
        if not args.json:
            print(f"[{done}/{total}] {os.path.basename(metadata['input'])}: {metadata['status']}")

    results = pipeline.process_batch(
        paths, args.output, save_debug=args.debug, callback=on_progress
    )
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        for meta in results:
            print(f"{meta['input']} -> {meta['output']} ({meta['status']})")
    return 0 if all(meta["status"] != "partial" for meta in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
