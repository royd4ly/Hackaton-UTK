"""Command-line interface for FluCam on-axis image review."""

import argparse
from pathlib import Path
from zipfile import BadZipFile

from .detection_review import run_detection
from .offline_review import run_review
from .prepare import prepare


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m kikuchi")
    commands = parser.add_subparsers(dest="command", required=True)
    inventory = commands.add_parser("prepare", help="inventory a FluCam archive or directory")
    detector = commands.add_parser("detect", help="generate band proposals and overlays")
    review = commands.add_parser("review", help="rank on-axis candidates and show abstentions")
    for command in (inventory, detector, review):
        command.add_argument("--input", type=Path, required=True, help="FluCam ZIP or directory (or one TIFF for detect/review)")
        command.add_argument("--out", type=Path, required=True, help="directory for generated reports")
    for command in (detector, review):
        command.add_argument("--manifest", type=Path, help="optional inventory manifest for input selection and recorded settings")
    for command in (inventory, review):
        command.add_argument("--reference", type=Path, help="optional acquisition-confirmed on-axis reference")
    detector.add_argument("--annotations", type=Path, help="optional manual traces for comparison overlays")
    args = parser.parse_args()

    try:
        if args.command == "prepare":
            report = prepare(args.input, args.out, args.reference)
            print(f"Inventoried {report['known_flucam_tiffs']} FluCam TIFFs with recorded settings "
                  f"and {report['unlabeled_flucam_tiffs']} unlabeled FluCam TIFFs.")
            output = args.out / "data_report.json"
        elif args.command == "detect":
            report = run_detection(args.input, args.manifest, args.annotations, args.out)
            print(f"Found unindexed band candidates in {report['frames_with_candidates']} of {report['frames_processed']} frames.")
            output = args.out / "detections.json"
        else:
            report = run_review(args.input, args.manifest, args.reference, args.out)
            print(f"Ranked {report['ranked_frames']} of {report['frames_processed']} frames for on-axis review.")
            output = args.out / "review.html"
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        parser.exit(1, f"{args.command}: {error}\n")
    print(f"Reported {len(report['issues'])} input issues. See {output}.")
    if args.command != "prepare" and not report["frames_processed"]:
        parser.exit(1, f"{args.command}: no supported FluCam TIFFs processed\n")


if __name__ == "__main__":
    main()
