"""Conservative, model-free OCR quality checks; source images stay authoritative.

This module does not claim semantic verification. Tesseract confidence is only an
indicator of character recognition quality, not correctness of meaning.
"""
from __future__ import annotations
from dataclasses import dataclass
from statistics import median
import io

@dataclass(frozen=True)
class OCRReading:
    text: str
    confidence: float
    accepted: bool
    possible_code: bool
    word_count: int
    low_confidence_ratio: float = 0.0
    strong_word_count: int = 0


def _read_image(image, *, fast: bool=False, psm: int=3) -> OCRReading:
    from PIL import Image, ImageOps, ImageEnhance
    import pytesseract
    from pytesseract import Output

    image = ImageOps.exif_transpose(image).convert('RGB')
    if image.width * image.height > 26_000_000:
        return OCRReading('', 0, False, False, 0)
    # Screenshots often contain tiny characters. Upscale only small images to
    # keep memory use and multi-page PDF processing bounded.
    if min(image.size) < 650 and max(image.size) < 1800:
        scale = min(2.0, 1800 / max(image.size))
        if scale > 1.15:
            image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    image = ImageEnhance.Contrast(ImageOps.grayscale(image)).enhance(1.3)
    if fast:
        # Same preprocessing / Tesseract PSM / quality gate, but no temp
        # files and no OpenMP oversubscription across parallel OCR jobs.
        import subprocess, os, csv
        # PGM is a lossless, uncompressed grayscale raster accepted by Leptonica.
        # Avoid PNG compression/decompression for transient OCR input.
        raster = f'P5\n{image.width} {image.height}\n255\n'.encode('ascii') + image.tobytes()
        child_env = dict(os.environ, OMP_THREAD_LIMIT='1', OMP_NUM_THREADS='1')
        proc = subprocess.run([str(pytesseract.pytesseract.tesseract_cmd),
            'stdin', 'stdout', '--psm', str(psm), 'tsv'], input=raster,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=child_env, check=True, timeout=30)
        records = csv.DictReader(io.StringIO(proc.stdout.decode('utf-8', errors='replace')),
                                 delimiter='\t', quoting=csv.QUOTE_NONE)
        keys = ('text','conf','page_num','block_num','par_num','line_num')
        data = {key: [] for key in keys}
        for rec in records:
            for key in keys:
                data[key].append(rec.get(key) or '')
    else:
        data = pytesseract.image_to_data(image, output_type=Output.DICT, config=f'--psm {psm}', timeout=30)
    lines = []
    group = None
    words = []
    valid_confidences = []
    for i, raw in enumerate(data.get('text', [])):
        word = str(raw).strip()
        if not word:
            continue
        try:
            c = float(data['conf'][i])
        except (TypeError, ValueError, IndexError, KeyError):
            c = -1
        if c < 0:
            continue
        key = tuple(data[k][i] for k in ('page_num', 'block_num', 'par_num', 'line_num'))
        if group is not None and key != group and words:
            lines.append(' '.join(words))
            words = []
        group = key
        words.append(word)
        valid_confidences.append(c)
    if words:
        lines.append(' '.join(words))
    text = '\n'.join(lines).strip()
    if not valid_confidences:
        return OCRReading('', 0, False, False, 0)
    score = median(valid_confidences)
    # Reject obviously low-quality transcriptions instead of feeding guessed
    # words into a downstream model. Keep the original image for vision.
    accepted = score >= 60 and (len(valid_confidences) < 4 or sum(c < 35 for c in valid_confidences) / len(valid_confidences) <= 0.5)
    import re
    possible_code = bool(re.search(r'\b(def|class|return|import|function|const|let|if|sudo|mysql>)\b|[{};]', text))
    low = sum(c < 55 for c in valid_confidences) / len(valid_confidences)
    strong = sum(c >= 75 for c in valid_confidences)
    return OCRReading(text, round(score, 1), accepted, possible_code,
                      len(valid_confidences), round(low, 3), strong)


def read_image(image, *, fast=False):
    """Try bounded alternative layouts and contrast; keep complete OCR readings."""
    from PIL import ImageOps, ImageFilter
    primary = _read_image(image, fast=fast)
    if (primary.accepted and primary.confidence >= 90
            and primary.low_confidence_ratio <= .10):
        return primary
    if image.width * image.height > 8_000_000:
        return primary  # Avoid an expensive retry on huge images.
    best = primary
    # Do not delete low-confidence words or merge guesses from different passes.
    # A replacement pass must retain coverage and improve measured quality.
    attempts = [(image, 11)]
    enhanced = ImageOps.autocontrast(ImageOps.grayscale(image), cutoff=1)
    attempts.append((enhanced.filter(ImageFilter.SHARPEN), 6))
    for frame, psm in attempts:
        try:
            alternate = _read_image(frame, fast=fast, psm=psm)
            coverage = alternate.word_count >= max(2, primary.word_count * .90)
            higher_quality = (
                alternate.strong_word_count >= best.strong_word_count and
                (alternate.confidence >= best.confidence + 3
                 or alternate.low_confidence_ratio <= best.low_confidence_ratio - .10)
            )
            if alternate.accepted and coverage and (not best.accepted or higher_quality):
                best = alternate
        except Exception:
            continue
    return best
