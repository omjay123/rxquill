#!/usr/bin/env python3
"""Generate HealthVision benchmark images through the RxQuill application."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rxquill.application import RxQuillApplication


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate HealthVision benchmark images with ComfyUI."
    )

    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--image-id",
        help="Generate one image, e.g. HV-IMG-001.",
    )
    selection.add_argument(
        "--all",
        action="store_true",
        help="Generate every image in the scene specifications.",
    )

    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow replacing an existing benchmark image.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.width < 256 or args.height < 256:
        raise SystemExit("Width and height must be at least 256.")

    if args.width > 1536 or args.height > 1536:
        raise SystemExit("Width and height must not exceed 1536.")

    app = RxQuillApplication(project_root=PROJECT_ROOT)

    if args.image_id:
        results = [
            app.generate_benchmark_image(
                image_id=args.image_id,
                seed=args.seed,
                width=args.width,
                height=args.height,
                overwrite=args.overwrite,
            )
        ]
    else:
        results = app.generate_benchmark_dataset(
            seed=args.seed,
            width=args.width,
            height=args.height,
            overwrite=args.overwrite,
        )

    print("\n========== GENERATION RESULTS ==========")
    for result in results:
        print(json.dumps(result, indent=2, ensure_ascii=False))

    print(f"\nGenerated {len(results)} benchmark image(s).")
    print(
        "Manifest:",
        PROJECT_ROOT
        / "data/generated/benchmark/image_generation_manifest.json",
    )


if __name__ == "__main__":
    main()
