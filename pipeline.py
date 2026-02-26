"""
OCR Pipeline — Main Orchestrator
=================================
Chains all 8 processing steps into a single end-to-end pipeline for
handwritten document OCR.

Usage:
    python pipeline.py --image path/to/image.jpg
    python pipeline.py --image path/to/image.jpg --output result.txt --gpu

Pipeline stages:
    Step 01 — Physical preparation  (blur / brightness / glare check)
    Step 02 — Image preprocessing   (denoise, deskew, binarise, CLAHE)
    Step 03 — OCR                   (PaddleOCR word-level detection)
    Step 04 — Language identification
    Step 05 — Spell correction       (SymSpell + bigram re-ranking)
    Step 06 — Context verification   (BERT coherence + NER protection)
    Step 07 — Formatting & layout    (paragraph / column reconstruction)
    Step 08 — Quality check          (CER / WER scoring)
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from step_01_physical_prep import run_quality_check, ImageQualityReport
from step_02_preprocessing import run_preprocessing_pipeline, PreprocessingResult
from step_03_ocr import run_ocr, format_ocr_result_as_text, OCRResult
from step_04_language_id import run_language_identification
from step_05_spell_correction import run_spell_correction
from step_06_context_verification import run_context_verification
from step_07_formatting_layout import run_formatting_pipeline
from step_08_quality_check import run_quality_evaluation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


# ---------------------------------------------------------------------------
# Pipeline result container
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """Aggregated output from all 8 pipeline stages."""

    image_path: str = ""
    quality_report: Optional[ImageQualityReport] = None
    preprocessing_result: Optional[PreprocessingResult] = None
    ocr_result: Optional[OCRResult] = None
    raw_text: str = ""
    language_identified: str = "en"
    spell_corrected_text: str = ""
    context_verified_text: str = ""
    formatted_text: str = ""
    cer: float = 0.0
    wer: float = 0.0
    passed_quality_gate: bool = True
    warnings: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

def run_pipeline(
    image_path: str,
    confidence_threshold: float = 0.60,
    use_gpu: bool = False,
    ground_truth_path: Optional[str] = None,
    skip_quality_gate: bool = False,
) -> PipelineResult:
    """
    Runs the full 8-step OCR pipeline on a single image.

    Args:
        image_path:           Path to the input image file.
        confidence_threshold: Minimum OCR confidence to retain a token.
        use_gpu:              Enable GPU acceleration for PaddleOCR.
        ground_truth_path:    Optional path to ground-truth text for CER/WER.
        skip_quality_gate:    If True, proceed even if Step 01 rejects the image.

    Returns:
        PipelineResult containing outputs from all stages.
    """
    result = PipelineResult(image_path=image_path)
    image_path_obj = Path(image_path)

    if not image_path_obj.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # ── Step 01: Physical preparation ─────────────────────────────────────
    logger.info("[1/8] Physical preparation — %s", image_path_obj.name)
    quality_report = run_quality_check(image_path)
    result.quality_report = quality_report

    if quality_report.overall_quality == "reject" and not skip_quality_gate:
        logger.warning("Image rejected by quality gate: %s", quality_report.warnings)
        result.passed_quality_gate = False
        result.warnings.extend(quality_report.warnings)
        return result

    if quality_report.overall_quality == "warn":
        logger.warning("Quality warnings: %s", quality_report.warnings)
        result.warnings.extend(quality_report.warnings)

    # ── Step 02: Image preprocessing ──────────────────────────────────────
    logger.info("[2/8] Preprocessing — deskew · denoise · binarise · CLAHE")
    raw_image = cv2.imread(image_path)
    if raw_image is None:
        raise ValueError(f"Could not decode image: {image_path}")

    preprocessing_result = run_preprocessing_pipeline(raw_image)
    result.preprocessing_result = preprocessing_result
    preprocessed_image = preprocessing_result.preprocessed_image or raw_image

    # ── Step 03: OCR ──────────────────────────────────────────────────────
    logger.info("[3/8] OCR — PaddleOCR word-level detection")
    ocr_result = run_ocr(
        image=preprocessed_image,
        image_path=image_path,
        confidence_threshold=confidence_threshold,
        use_gpu=use_gpu,
    )
    result.ocr_result = ocr_result
    result.raw_text = format_ocr_result_as_text(ocr_result)
    logger.info(
        "      %d lines · %d tokens · mean conf %.1f%%",
        len(ocr_result.lines),
        sum(len(ln.tokens) for ln in ocr_result.lines),
        ocr_result.mean_confidence * 100,
    )

    if not result.raw_text.strip():
        logger.warning("No text detected — aborting remaining steps.")
        result.passed_quality_gate = False
        return result

    # ── Step 04: Language identification ──────────────────────────────────
    logger.info("[4/8] Language identification")
    lang_result = run_language_identification(ocr_result)
    result.language_identified = getattr(lang_result, 'dominant_language', 'en')

    # ── Step 05: Spell correction ──────────────────────────────────────────
    logger.info("[5/8] Spell correction — SymSpell · Norvig · TF-IDF · bigram")
    spell_result = run_spell_correction(ocr_result)
    result.spell_corrected_text = getattr(spell_result, 'corrected_text', result.raw_text)

    # ── Step 06: Context verification ─────────────────────────────────────
    logger.info("[6/8] Context verification — BERT coherence · NER protection")
    context_result = run_context_verification(spell_result)
    result.context_verified_text = getattr(context_result, 'verified_text', result.spell_corrected_text)

    # ── Step 07: Formatting & layout ───────────────────────────────────────
    logger.info("[7/8] Formatting — paragraph clustering · hyphenation repair")
    format_result = run_formatting_pipeline(context_result, ocr_result)
    result.formatted_text = getattr(format_result, 'formatted_text', result.context_verified_text)

    # ── Step 08: Quality check ─────────────────────────────────────────────
    logger.info("[8/8] Quality check — CER · WER · diff report")
    ground_truth = None
    if ground_truth_path:
        try:
            ground_truth = Path(ground_truth_path).read_text(encoding="utf-8").strip()
        except Exception as exc:
            logger.warning("Could not load ground truth: %s", exc)

    quality_eval = run_quality_evaluation(result.formatted_text, ground_truth)
    result.cer = getattr(quality_eval, 'cer', 0.0)
    result.wer = getattr(quality_eval, 'wer', 0.0)

    logger.info(
        "Pipeline complete — CER: %.2f%%  WER: %.2f%%",
        result.cer * 100,
        result.wer * 100,
    )
    return result


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pipeline",
        description="Handwritten OCR Pipeline — 8-step end-to-end processor",
    )
    parser.add_argument("--image",       required=True,  help="Path to input image")
    parser.add_argument("--output",      default=None,   help="Save final text to this file")
    parser.add_argument("--ground-truth",default=None,   help="Ground-truth text file for CER/WER")
    parser.add_argument("--conf",        type=float, default=0.60,
                        help="OCR confidence threshold (default: 0.60)")
    parser.add_argument("--gpu",         action="store_true", help="Enable GPU acceleration")
    parser.add_argument("--skip-gate",   action="store_true",
                        help="Proceed even if image fails quality gate")
    parser.add_argument("--verbose",     action="store_true", help="Enable DEBUG logging")
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        result = run_pipeline(
            image_path=args.image,
            confidence_threshold=args.conf,
            use_gpu=args.gpu,
            ground_truth_path=args.ground_truth,
            skip_quality_gate=args.skip_gate,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        sys.exit(1)

    final_text = result.formatted_text or result.raw_text

    print("\n" + "=" * 70)
    print("FINAL OUTPUT")
    print("=" * 70)
    print(final_text)
    print("=" * 70)

    if result.cer or result.wer:
        print(f"CER: {result.cer:.2%}    WER: {result.wer:.2%}")

    if result.warnings:
        print("\nWarnings:")
        for w in result.warnings:
            print(f"  • {w}")

    if args.output:
        Path(args.output).write_text(final_text, encoding="utf-8")
        logger.info("Output saved to: %s", args.output)


if __name__ == "__main__":
    main()
