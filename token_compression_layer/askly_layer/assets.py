"""Native image-resource packaging, safe image optimization and byte-exact validation.

No neural models or image OCR are used. Image bytes are retained or losslessly
optimized; the original input is always available in the preservation export.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import PurePosixPath
from io import BytesIO
from .source_tree import IMAGE_EXTENSIONS
import zipfile


@dataclass
class Asset:
    path: str
    original: bytes
    optimized: bytes
    method: str
    width: int | None = None
    height: int | None = None

    def manifest(self) -> dict:
        return {
            'path': self.path,
            'original_bytes': len(self.original),
            'optimized_bytes': len(self.optimized),
            'sha256_original': sha256(self.original).hexdigest(),
            'sha256_optimized': sha256(self.optimized).hexdigest(),
            'method': self.method,
            'width': self.width,
            'height': self.height,
            'pixel_equivalence_verified': True if self.method == 'png_lossless_optimized' else None,
            'psnr_db': 'infinite' if self.method == 'png_lossless_optimized' else None,
            'ssim': 1.0 if self.method == 'png_lossless_optimized' else None,
        }


def _safe_path(name: str) -> str:
    parts = PurePosixPath(name.replace('\\', '/').lstrip('/')).parts
    if not parts or any(p in ('.', '..') for p in parts) or any(':' in p for p in parts):
        raise ValueError('Unsafe image asset path')
    return '/'.join(parts)


def _optimize(path: str, data: bytes) -> Asset:
    """Only use alternate PNG bytes if decoded pixel values remain identical."""
    path = _safe_path(path)
    result = data
    method = 'preserved_original'
    width = height = None
    try:
        from PIL import Image, ImageChops
        with Image.open(BytesIO(data)) as original:
            width, height = original.size
            if original.format == 'PNG' and getattr(original, 'n_frames', 1) == 1:
                with BytesIO() as buf:
                    # Full PNG optimization uses costly exhaustive filtering.
                    # Keep small files on the original path; large screenshots
                    # receive a bounded fast lossless attempt, never a lossy one.
                    original.save(buf, format='PNG', optimize=(width*height <= 2_000_000 and len(data)<=2_000_000),
                                  compress_level=3 if width*height>150_000 or len(data)>300_000 else 6, **{k: original.info[k] for k in ('icc_profile', 'exif', 'transparency', 'dpi') if k in original.info})
                    candidate = buf.getvalue()
                if len(candidate) < len(data):
                    with Image.open(BytesIO(candidate)) as decoded:
                        # Comparing original pixel modes prevents changing metadata-driven
                        # indexed pixels or transparency interpretation accidentally.
                        if original.mode == decoded.mode and original.size == decoded.size \
                                and ImageChops.difference(original.convert('RGBA'), decoded.convert('RGBA')).getbbox(alpha_only=False) is None:
                            result, method = candidate, 'png_lossless_optimized'
    except (OSError, ValueError):
        # Unsupported image resource is preserved exactly, never discarded.
        pass
    return Asset(path, data, result, method, width, height)


def collect_assets(filename: str, source: bytes, *, preserve_original: bool=False, preview_paths: set[str] | None=None, pdf_image_cache: dict | None=None) -> list[Asset]:
    suffix = filename.lower().rsplit('.', 1)[-1]
    found: dict[str, Asset] = {}
    optimized_cache: dict[str, Asset] = {}
    def add(path: str, data: bytes, *, already_encoded: bool=False):
        digest=sha256(data).hexdigest()
        if digest in optimized_cache:
            found[path]=replace(optimized_cache[digest],path=path)
        elif preserve_original:
            # Routing assets remain byte-exact. Spending CPU on a different
            # PNG encoding cannot improve the measured model text tokens.
            width=height=None
            try:
                from PIL import Image
                with Image.open(BytesIO(data)) as image:
                    width,height=image.size
            except (OSError, ValueError):
                pass
            found[path]=Asset(path,data,data,'preserved_original_fast',width,height)
        elif already_encoded:
            # PyMuPDF generated PNG preview is already losslessly encoded.
            # Do not encode it a second time solely to shave transport bytes.
            from PIL import Image
            with Image.open(BytesIO(data)) as image:
                w,h=image.size
            found[path]=Asset(path,data,data,'preserved_generated_png',w,h)
        else:
            found[path]=_optimize(path,data)
        optimized_cache[digest]=found[path]
    if suffix in ('docx', 'pptx'):
        with zipfile.ZipFile(BytesIO(source)) as archive:
            for info in archive.infolist():
                name = info.filename
                if not (name.startswith('word/media/') or name.startswith('ppt/media/')):
                    continue
                if info.is_dir() or not name.lower().endswith(tuple(sorted(IMAGE_EXTENSIONS))):
                    continue
                safe = _safe_path(name)
                add(safe, archive.read(info))
    elif suffix == 'pdf':
        import pymupdf as fitz
        with fitz.open(stream=source, filetype='pdf') as pdf:
            xrefs = {image[0] for page in pdf for image in page.get_images(full=True)}
            # Rasterize textless pages that contain no embedded image resources,
            # so a scanned/vector-only PDF does not silently become empty text.
            for idx, page in enumerate(pdf):
                if preview_paths is None:
                    try:
                        has_vector_drawings = bool(page.get_drawings())
                    except Exception:
                        has_vector_drawings = False
                    needs_preview = has_vector_drawings or (not page.get_images(full=True) and not page.get_text('text').strip())
                else:
                    needs_preview = f'pdf/page_{idx+1}.png' in preview_paths
                if needs_preview:
                    # Bound raster allocation per page; source PDF remains authoritative.
                    area = max(1.0, page.rect.width * page.rect.height)
                    scale = min(1.0, (1_000_000 / area) ** 0.5)
                    pix = page.get_pixmap(matrix=fitz.Matrix(scale,scale), alpha=False)
                    if preserve_original:
                        from PIL import Image
                        preview = Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
                        with BytesIO() as buf:
                            preview.save(buf, format='PNG', compress_level=1)
                            raster = buf.getvalue()
                    else:
                        raster = pix.tobytes('png')
                    path = f'pdf/page_{idx+1}.png'
                    add(path,raster,already_encoded=True)
            for xref in sorted(xrefs):
                # Reuse the native bytes obtained by document extraction.
                item = (pdf_image_cache or {}).get(xref)
                if item is None:
                    item = pdf.extract_image(xref)
                extension = item.get('ext', 'bin').lower()
                if extension not in tuple(x[1:] for x in sorted(IMAGE_EXTENSIONS)):
                    extension = 'bin'
                path = f'pdf/image_{xref}.{extension}'
                add(path, item['image'])
    elif '.'+suffix in IMAGE_EXTENSIONS:
        path = 'image.' + suffix
        add(path, source)
    return list(found.values())
