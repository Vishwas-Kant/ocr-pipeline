"""
CLI tool for batch processing a directory of documents.

Usage
─────
  # Process a directory with 4 workers (default)
  python scripts/run_pipeline.py --input ./data/advertisements --output ./outputs

  # Use 8 workers for maximum throughput
  python scripts/run_pipeline.py --input ./data --workers 8

  # Use a specific engine
  python scripts/run_pipeline.py --input ./data/emails --engine tesseract

  # Enable LLM enhancement
  python scripts/run_pipeline.py --input ./data --llm

  # Generate insights after processing
  python scripts/run_pipeline.py --input ./data --insights

  # Dry run (show file count only)
  python scripts/run_pipeline.py --input ./data --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from tqdm import tqdm
from config.settings import settings
from src.utils.file_utils import collect_image_files, serializer
from src.utils.logger import setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OCR Document Pipeline - Batch CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        type=Path,
        help="Input directory containing TIFF/PNG/JPG files",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=settings.output_dir,
        help=f"Output directory (default: {settings.output_dir})",
    )
    parser.add_argument(
        "--engine", "-e",
        choices=["paddleocr", "tesseract", "easyocr", "deepseek_ocr"],
        default=settings.ocr_engine,
        help=f"OCR engine (default: {settings.ocr_engine})",
    )
    parser.add_argument(
        "--format", "-f",
        choices=["json", "csv", "both"],
        default=settings.output_format,
        help="Output format",
    )
    parser.add_argument(
        "--llm",
        action="store_true",
        default=settings.enable_llm_extraction,
        help="Enable LLM-based extraction enhancement",
    )
    parser.add_argument(
        "--insights",
        action="store_true",
        help="Generate insights report after processing",
    )
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=4,
        help="Number of parallel worker processes (default: 4)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of files to process (for testing)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print file count and exit without processing",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Print evaluation metrics after processing",
    )
    return parser.parse_args()


def main() -> int:
    setup_logger()
    args = parse_args()

    input_dir = args.input.resolve()
    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        return 1

    files = collect_image_files(input_dir)
    if args.limit:
        files = files[: args.limit]

    if not files:
        logger.error("No supported image files found.")
        return 1

    est_per_image = 20  # seconds
    est_sequential = len(files) * est_per_image
    est_parallel = est_sequential / args.workers

    print(f"\n{'='*60}")
    print(f"OCR Document Pipeline — Batch Processor")
    print(f"{'='*60}")
    print(f"Input dir  : {input_dir}")
    print(f"Files found: {len(files)}")
    print(f"OCR engine : {args.engine}")
    print(f"Workers    : {args.workers}")
    print(f"Output fmt : {args.format}")
    print(f"LLM boost  : {'Yes' if args.llm else 'No'}")
    print(f"Est. time  : ~{est_parallel/60:.0f} min "
          f"(vs ~{est_sequential/60:.0f} min sequential)")
    print(f"{'='*60}\n")

    if args.dry_run:
        print("Dry run complete. Exiting.")
        return 0

    settings.ocr_engine = args.engine
    settings.output_format = args.format
    settings.enable_llm_extraction = args.llm
    settings.output_dir = args.output

    from src.pipeline.document_pipeline import pipeline

    start = time.perf_counter()
    pbar = tqdm(total=len(files), unit="doc", desc="Processing")

    def on_progress(completed: int, total: int):
        pbar.update(1)

    results_objs = pipeline.process_batch(files, progress_callback=on_progress)
    results = [r.to_dict() for r in results_objs]
    pbar.close()

    elapsed = time.perf_counter() - start
    throughput = len(results) / elapsed if elapsed > 0 else 0
    failed = sum(1 for r in results if r.get("errors"))

    print(f"\n{'='*60}")
    print(f"Completed: {len(results) - failed} documents")
    print(f"Failed   : {failed}")
    print(f"Time     : {elapsed:.1f}s ({throughput:.2f} docs/sec)")
    print(f"Workers  : {args.workers}")
    print(f"{'='*60}")

    if results:
        batch_id = f"cli_{int(time.time())}"
        output_files = serializer.save(
            [r for r in results if not r.get("errors")],
            batch_id=batch_id,
            format_=args.format,
        )
        print(f"\nOutput files:")
        for fmt, path in output_files.items():
            print(f"   [{fmt.upper()}] {path}")

        if args.evaluate:
            from src.evaluation.ocr_evaluator import evaluator
            evaluator.print_report(results)

        if args.insights:
            from src.insights.insights_generator import insights_generator
            print("\nGenerating insights...")
            report = insights_generator.generate(results)
            insights_path = args.output / "json" / f"insights_{batch_id}.json"
            insights_path.parent.mkdir(parents=True, exist_ok=True)
            with open(insights_path, "w") as f:
                json.dump(report.to_dict(), f, indent=2, default=str)

            print(report.to_markdown())
            print(f"Insights saved → {insights_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
