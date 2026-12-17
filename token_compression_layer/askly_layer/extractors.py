"""Input layer: extract *ordered* structured content; never modify original files."""
from __future__ import annotations
import ast
import hashlib
import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from collections import deque
from pathlib import Path
from .models import DocumentNode, DocumentTree

from .source_tree import CODE_EXTENSIONS, IMAGE_EXTENSIONS, XML_EXTENSIONS, NOTEBOOK_EXTENSIONS, CodeStructure
from .audio_delta import AUDIO_EXTENSIONS, inspect_wav
SUPPORTED = {'.pdf','.docx','.pptx','.txt','.md','.markdown','.json','.jsonl','.csv','.tsv','.xlsx'} | CODE_EXTENSIONS | IMAGE_EXTENSIONS | XML_EXTENSIONS | NOTEBOOK_EXTENSIONS | AUDIO_EXTENSIONS
MAX_FILE_SIZE = 50 * 1024 * 1024

class DocumentExtractor:
    def __init__(self, ocr: bool = False, ocr_workers: int = 1):
        self.ocr = ocr
        self.ocr_workers = max(1,min(8,ocr_workers))
        self._pool = None
        self._pending = deque()
        self.ocr_tasks = 0
        self.ocr_cache_hits = 0
        self._scan_cache = {}
        self.pdf_image_cache = {}

    def extract(self, filename: str, data: bytes) -> DocumentTree:
        safe_name = Path(filename).name
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED:
            raise ValueError(f"Unsupported file type {ext}; supported: {sorted(SUPPORTED)}")
        if not data or len(data) > MAX_FILE_SIZE:
            raise ValueError("File empty or larger than 50 MB")
        sha = hashlib.sha256(data).hexdigest()
        doc_id = 'doc_' + sha[:20]
        root = DocumentNode('root', 'document', title=safe_name, source=safe_name)
        tree = DocumentTree(doc_id, safe_name, root, sha)
        if self.ocr and (ext in {'.pdf', '.docx', '.pptx'} or ext in IMAGE_EXTENSIONS):
            from .ocr_health import ocr_status
            status = ocr_status()
            if not status['available']:
                tree.warnings.append('OCR requested but not available: ' + status['reason'] + '. Image preserved for vision-capable model.')
        self.ocr_tasks = 0
        self.ocr_cache_hits = 0
        self._scan_cache.clear()
        self.pdf_image_cache.clear()
        if self.ocr and self.ocr_workers > 1:
            self._pool = ThreadPoolExecutor(max_workers=self.ocr_workers,
                                            thread_name_prefix='askly-ocr')
        try:
            if ext == '.pdf': self._pdf(data, tree)
            elif ext in AUDIO_EXTENSIONS:
                layout = inspect_wav(data)
                meta = layout.metadata()
                self._add(tree,'audio',f'Audio attachment: PCM WAV, {layout.channels} channel(s), {layout.sample_rate} Hz, {layout.sample_width*8}-bit, {layout.frames} frames. No transcription; attach decoded audio to an audio-capable model.',meta=meta)
                tree.warnings.append('Audio is preserved losslessly in a separate audio payload; Markdown is metadata only, not a transcript.')
            elif ext == '.docx': self._docx(data, tree)
            elif ext == '.pptx': self._pptx(data, tree)
            elif ext == '.xlsx': self._xlsx(data, tree)
            elif ext in IMAGE_EXTENSIONS: self._image(data, tree, ext)
            elif ext in XML_EXTENSIONS: self._xml(data, tree, ext)
            elif ext in NOTEBOOK_EXTENSIONS: self._notebook(data, tree)
            else: self._plain(data, tree, ext)
            while self._pending:
                self._finish_ocr(tree)
            # Unaccepted placeholders never enter Markdown. Keep the same
            # relative accepted transcript positions as the sequential path.
            tree.root.children[:] = [node for node in tree.root.children
                                     if node.kind != 'ocr_rejected']
            for i,node in enumerate(tree.root.children,1):
                node.node_id = f'n{i}'
        except Exception as ex:
            raise ValueError(f"Failed to extract {safe_name}: {ex}") from ex
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True, cancel_futures=True)
                self._pool = None
            self._pending.clear()
            self._scan_cache.clear()
        return tree

    def _add(self, tree: DocumentTree, kind: str, text: str, title: str = '', page: int | None = None, slide: int | None = None, meta: dict | None = None, parent: DocumentNode | None = None) -> DocumentNode:
        # Source locations are stable within each parsed document.
        idx = len(tree.root.children) + 1
        node = DocumentNode(f'n{idx}', kind, title, text, page, slide, tree.filename, meta or {})
        (parent or tree.root).children.append(node)
        return node

    def _plain(self, data: bytes, tree: DocumentTree, ext: str) -> None:
        text = data.decode('utf-8-sig', errors='replace')
        if ext in CODE_EXTENSIONS:
            structure = CodeStructure(text, ext)
            self._add(tree, 'code', text, title='Code source', meta={'language': ext[1:], 'structural_analysis': structure.report()})
            return
        if ext == '.json':
            parsed = json.loads(text)
            self._add(tree, 'data', text, title='JSON', meta={'valid_json': True, 'root_type': type(parsed).__name__})
            return
        if ext in {'.csv','.tsv'}:
            self._add(tree, 'table', text, title='CSV', meta={'format': 'csv'})
            return
        current_heading = ''
        for paragraph in re.split(r'\n\s*\n', text):
            part = paragraph.strip('\n')
            if not part.strip(): continue
            if ext in {'.md','.markdown'} and part.startswith('#'):
                first, _, rest = part.partition('\n')
                current_heading = first.lstrip('#').strip()
                self._add(tree, 'heading', first, title=current_heading)
                if rest.strip(): self._add(tree, 'paragraph', rest, title=current_heading)
            else:
                self._add(tree, 'paragraph', part, title=current_heading)

    def _ocr_embedded(self, data: bytes, tree: DocumentTree, *, title: str,
                      page: int | None = None, slide: int | None = None,
                      seen: set[str] | None = None) -> None:
        """Optional OCR on raster assets. Text is UNVERIFIED; original image retained.

        Skip repeated asset bytes to prevent multiplying the prompt with the
        same extracted transcript. Never change source images or overwrite text.
        """
        if not self.ocr:
            return
        digest = hashlib.sha256(data).hexdigest()
        if seen is not None:
            if digest in seen:
                return
            seen.add(digest)
        try:
            from .ocr_health import ocr_status
            if not ocr_status()['available']:
                return  # A clear warning is already reported at extraction entry.
            from PIL import Image, ImageSequence
            import pytesseract
            with Image.open(io.BytesIO(data)) as img:
                for index, frame in enumerate(ImageSequence.Iterator(img)):
                    if index >= 20:
                        tree.warnings.append(f'{title}: OCR checked only first 20 frames')
                        break
                    if frame.width * frame.height > 26_000_000:
                        tree.warnings.append(f'{title}: OCR skipped image above 26 megapixels')
                        continue
                    label = title if index == 0 else f'{title}, frame {index + 1}'
                    self._ocr_frame(frame, tree, label, page=page, slide=slide)
        except Exception as exc:
            tree.warnings.append(f'{title}: OCR could not read image ({type(exc).__name__}); original retained')

    def _ocr_frame(self, frame, tree: DocumentTree, title: str,
                   *, page: int | None = None, slide: int | None = None, cache_key=None) -> None:
        """Only high-enough confidence OCR enters Markdown; images stay available."""
        from .ocr_quality import read_image
        if self._pool is not None:
            # Reserve the exact document position before OCR begins. The
            # executor may complete tasks in any order; output order is fixed.
            if len(self._pending) >= 2*self.ocr_workers:
                self._finish_ocr(tree)
            node = self._add(tree,'ocr_pending','',title=title,page=page,slide=slide)
            future = self._scan_cache.get(cache_key) if cache_key is not None else None
            if future is None:
                self.ocr_tasks += 1
                future = self._pool.submit(read_image,frame.copy(),fast=True)
                if cache_key is not None:
                    self._scan_cache[cache_key] = future
            else:
                self.ocr_cache_hits += 1
            self._pending.append((node, future))
        else:
            self.ocr_tasks += 1
            result = read_image(frame)
            self._record_ocr(tree, result, title, page=page, slide=slide)

    def _finish_ocr(self, tree):
        # Resolve an already-completed job first. Waiting on the oldest
        # slow OCR task can leave the other workers idle. Nodes are reserved
        # in source order before submission, so completion order cannot
        # reorder extracted content.
        done = next((i for i,(_,f) in enumerate(self._pending) if f.done()),None)
        if done is None:
            wait([f for _,f in self._pending],return_when=FIRST_COMPLETED)
            done = next(i for i,(_,f) in enumerate(self._pending) if f.done())
        node, future = self._pending[done]
        del self._pending[done]
        try:
            result = future.result()
            self._record_ocr(tree,result,node.title,page=node.page,slide=node.slide,node=node)
        except Exception as exc:
            node.kind = 'ocr_rejected'
            tree.warnings.append(f'{node.title}: OCR failed ({type(exc).__name__}); original retained')

    def _record_ocr(self, tree, result, title, *, page=None, slide=None, node=None):
        if not result.text:
            tree.warnings.append(f'{title}: OCR found no readable text; image preserved')
        elif not result.accepted:
            tree.warnings.append(f'{title}: OCR rejected low-confidence text '
                                 f'(median {result.confidence:.0f}/100); image preserved for vision')
        else:
            if getattr(result, 'low_confidence_ratio', 0) > .20:
                tree.warnings.append(f'{title}: many OCR words have low confidence; verify against original image')
            if result.possible_code:
                tree.warnings.append(f'{title}: OCR may contain code or commands; '
                                     'spacing/syntax unverified, use original image as authority')
            meta={'ocr_confidence_median':result.confidence,'ocr_unverified':True,
                  'possible_code':result.possible_code}
            if node is None:
                self._add(tree,'ocr_unverified',result.text,title=title,page=page,slide=slide,meta=meta)
            else:
                node.kind='ocr_unverified'; node.text=result.text; node.metadata=meta
            return
        if node is not None:
            node.kind='ocr_rejected'

    def _pdf(self, data: bytes, tree: DocumentTree) -> None:
        import pymupdf as fitz
        with fitz.open(stream=data, filetype='pdf') as pdf:
            if pdf.page_count > 500:
                raise ValueError('PDF exceeds 500 pages')
            ocr_seen: set[str] = set()
            image_cache = self.pdf_image_cache
            vector_count = 0
            vector_complete = True
            for page_i, page in enumerate(pdf):
                # Native PDF lines/blocks are retained with original reading-order metadata.
                blocks = sorted(page.get_text('blocks'), key=lambda block: (round(block[1]/12), block[0]))
                page_has_text = False
                for block in blocks:
                    if len(block) < 7 or block[6] != 0: continue
                    value = block[4].strip()
                    if not value: continue
                    page_has_text = True
                    self._add(tree, 'paragraph', value, title=f'Page {page_i + 1}', page=page_i+1)
                images = page.get_images(full=True)
                if images:
                    for image in images:
                        xref=image[0]
                        if xref not in image_cache:
                            image_cache[xref]=pdf.extract_image(xref)
                        image_data=image_cache[xref]
                        ext=image_data.get('ext','bin')
                        asset_name=f'pdf/image_{xref}.{ext}'
                        tree.assets.append({'kind':'image','page':page_i+1,'xref':xref,'path':asset_name})
                        self._add(tree,'image_ref','',page=page_i+1,
                                  meta={'part':asset_name})
                        if self.ocr and page_has_text:
                            self._ocr_embedded(image_data['image'], tree, title=f'PDF page {page_i+1} embedded image', page=page_i+1, seen=ocr_seen)
                try:
                    page_vectors = len(page.get_drawings())
                    vector_count += page_vectors
                    has_vector_drawings = bool(page_vectors)
                except Exception:
                    vector_complete = False
                    has_vector_drawings = False
                # Render a visual preview if native extraction misses a textless
                # page, or if vector drawings could disappear from Markdown.
                # Preview is supplemental and cannot replace the source PDF.
                needs_preview = has_vector_drawings or (not images and not page_has_text)
                if needs_preview:
                    self._add(tree, 'image_ref', '', page=page_i+1,
                              meta={'part':f'pdf/page_{page_i+1}.png'})
                    tree.assets.append({'kind':'image','page':page_i+1,
                                        'path':f'pdf/page_{page_i+1}.png'})
                    if has_vector_drawings:
                        tree.warnings.append(f'PDF page {page_i+1}: vector drawings included as raster page preview; not vector-exact')
                if not page_has_text:
                    if self.ocr:
                        try:
                            import pytesseract
                            from PIL import Image
                            scale = min(2.5, (8_000_000 / max(1, page.rect.width * page.rect.height)) ** 0.5)
                            pix = page.get_pixmap(matrix=fitz.Matrix(scale,scale), colorspace=fitz.csRGB, alpha=False)
                            # Avoid a PNG encode/decode for a raster that is already RGB.
                            pixels = pix.samples
                            image = Image.frombytes('RGB', (pix.width,pix.height), pixels)
                            key = (pix.width,pix.height,hashlib.sha256(pixels).digest()) if self._pool is not None else None
                            self._ocr_frame(image, tree, f'Scanned page {page_i+1}', page=page_i+1, cache_key=key)
                        except Exception as ex:
                            tree.warnings.append(f'Page {page_i+1}: OCR unavailable ({type(ex).__name__}); original retained')
                    else:
                        tree.warnings.append(f'Page {page_i+1}: no native text; enable OCR for scanned content')

        if vector_complete:
            tree.root.metadata['pdf_vector_drawing_count'] = vector_count

    def _docx(self, data: bytes, tree: DocumentTree) -> None:
        from docx import Document
        from docx.oxml.ns import qn
        doc = Document(io.BytesIO(data))
        # Iterating body XML preserves table/paragraph order; no arbitrary media cap.
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        current_heading = ''
        ocr_seen: set[str] = set()
        for child in doc.element.body.iterchildren():
            if child.tag == qn('w:p'):
                p = Paragraph(child, doc)
                if p.text.strip():
                    if p.style and p.style.name.lower().startswith('heading'):
                        current_heading = p.text.strip()
                        self._add(tree, 'heading', p.text, title=current_heading)
                    else:
                        self._add(tree, 'paragraph', p.text, title=current_heading)
                # Capture image occurrence anchors at the paragraph, including duplicates.
                for blip in p._p.xpath('.//a:blip'):
                    rel_id = blip.get(qn('r:embed'))
                    if rel_id and rel_id in doc.part.related_parts:
                        target = doc.part.related_parts[rel_id]
                        self._add(tree,'image_ref','',title=current_heading,
                                  meta={'part':str(target.partname),'relationship':rel_id})
                        self._ocr_embedded(target.blob, tree, title=f'DOCX figure {target.partname}', seen=ocr_seen)
            elif child.tag == qn('w:tbl'):
                table = Table(child, doc)
                values = ['\t'.join(c.text for c in row.cells) for row in table.rows]
                self._add(tree, 'table', '\n'.join(values), title=current_heading)
        for part in doc.part.package.parts:
            if part.content_type.startswith('image/'):
                tree.assets.append({'kind':'image','part':str(part.partname),'path':str(part.partname).lstrip('/'),'size_bytes':len(part.blob)})
        if self.ocr:
            # Include floating/unanchored media too; already processed bytes are skipped.
            for part in doc.part.package.parts:
                if part.content_type.startswith('image/'):
                    self._ocr_embedded(part.blob, tree, title=f'DOCX media {part.partname}', seen=ocr_seen)
        if tree.assets:
            tree.warnings.append('DOCX embedded images preserved as assets; OCR transcripts, when available, are unverified')

    def _pptx(self, data: bytes, tree: DocumentTree) -> None:
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE
        ppt = Presentation(io.BytesIO(data))
        ocr_seen: set[str] = set()

        def visit_shape(shape, slide_idx: int) -> None:
            # Recurse through grouped shapes rather than silently dropping their text.
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                for nested in shape.shapes:
                    visit_shape(nested, slide_idx)
                return
            if shape.has_text_frame:
                text = shape.text.strip()
                if text:
                    self._add(tree, 'slide_text', text, title=f'Slide {slide_idx}', slide=slide_idx)
            if shape.has_table:
                rows = ['\t'.join(cell.text for cell in row.cells) for row in shape.table.rows]
                self._add(tree, 'table', '\n'.join(rows), title=f'Slide {slide_idx}', slide=slide_idx)
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                try:
                    part = slide_part.related_part(shape._element.blipFill.blip.rEmbed)
                    asset_path = str(part.partname).lstrip('/')
                    tree.assets.append({'kind':'image','slide':slide_idx,'shape':shape.shape_id,'path':asset_path})
                    self._add(tree, 'image_ref', '', title=f'Slide {slide_idx}', slide=slide_idx,
                              meta={'shape_id':shape.shape_id,'position':'picture_shape','part':asset_path})
                    self._ocr_embedded(part.blob, tree, title=f'Slide {slide_idx} picture', slide=slide_idx, seen=ocr_seen)
                except (AttributeError, KeyError, ValueError):
                    tree.warnings.append(f'Slide {slide_idx}: a picture reference could not be extracted')
            if getattr(shape, 'has_chart', False):
                try:
                    chart = shape.chart
                    lines = []
                    if chart.has_title and chart.chart_title.has_text_frame:
                        lines.append('Title: ' + chart.chart_title.text_frame.text)
                    for series in chart.series:
                        label = series.name or 'Series'
                        values = list(series.values)
                        lines.append(f'{label}: ' + ', '.join(str(v) for v in values))
                    if lines:
                        self._add(tree, 'slide_text', 'Chart data (visual formatting not preserved):\n' + '\n'.join(lines),
                                  title=f'Slide {slide_idx}', slide=slide_idx)
                except (AttributeError, TypeError, ValueError, NotImplementedError):
                    tree.warnings.append(f'Slide {slide_idx}: chart data could not be reliably extracted; original PPTX required')

        for slide_idx, slide in enumerate(ppt.slides, start=1):
            slide_part = slide.part
            for shape in slide.shapes:
                visit_shape(shape, slide_idx)
            if slide.has_notes_slide:
                try:
                    # notes_text_frame omits the thumbnail/number placeholders.
                    notes = slide.notes_slide.notes_text_frame
                    if notes is not None and notes.text.strip():
                        self._add(tree, 'slide_text', 'Speaker notes:\n' + notes.text.strip(),
                                  title=f'Slide {slide_idx}', slide=slide_idx)
                except (AttributeError, ValueError):
                    tree.warnings.append(f'Slide {slide_idx}: speaker notes could not be extracted')
        if tree.assets:
            tree.warnings.append('PPTX pictures packaged; layouts, backgrounds, animations, vector graphics and rich chart styles are not reproduced')

    def _xlsx(self, data: bytes, tree: DocumentTree) -> None:
        from openpyxl import load_workbook
        from openpyxl.utils import get_column_letter
        book = load_workbook(io.BytesIO(data), read_only=True, data_only=False)
        for sheet in book:
            for row in sheet.iter_rows():
                cells = [f'{get_column_letter(c.column)}{c.row}={str(c.value)}' for c in row if c.value is not None]
                if cells:
                    self._add(tree, 'table_row', '\t'.join(cells), title=sheet.title)
        book.close()

    def _notebook(self, data: bytes, tree: DocumentTree) -> None:
        """Preserve notebook's executable cells in order; original JSON in Full ZIP."""
        raw = json.loads(data.decode('utf-8-sig'))
        if not isinstance(raw,dict) or not isinstance(raw.get('cells'),list):
            raise ValueError('Invalid Jupyter notebook: missing cells')
        for i,cell in enumerate(raw['cells'], start=1):
            if not isinstance(cell,dict): continue
            kind=cell.get('cell_type','unknown')
            source=cell.get('source','')
            code=''.join(source) if isinstance(source,list) else str(source)
            if not code: continue
            if kind=='code':
                structure=CodeStructure(code,'.py')
                self._add(tree,'code',code,title=f'Notebook code cell {i}',meta={'language':'python','structural_analysis':structure.report()})
            else:
                self._add(tree,'paragraph',code,title=f'Notebook {kind} cell {i}')
        tree.warnings.append('Notebook outputs, execution history, cell metadata and attachments are not reproduced by model-ready Markdown; full original notebook retained in Full ZIP')

    def _xml(self, data: bytes, tree: DocumentTree, ext: str) -> None:
        """Parse XML only for a structure audit. Preserve complete original bytes/text."""
        from xml.etree import ElementTree as ET
        text = data.decode('utf-8-sig', errors='strict')
        if '<!DOCTYPE' in text.upper() or '<!ENTITY' in text.upper():
            tree.warnings.append('XML contains a DTD or entity declaration; only original text was preserved')
            self._add(tree, 'code', text, title='XML source', meta={'language': ext[1:], 'parsed': False})
            return
        try:
            root = ET.fromstring(data)
            meta = {'language': ext[1:], 'parsed': True, 'root_tag': str(root.tag),
                    'element_count': sum(1 for _ in root.iter())}
        except ET.ParseError:
            tree.warnings.append('XML could not be parsed; original source retained')
            meta = {'language': ext[1:], 'parsed': False}
        self._add(tree, 'code', text, title='XML source', meta=meta)

    def _image(self, data: bytes, tree: DocumentTree, ext: str) -> None:
        """Keep every image format as a binary asset; OCR is optional and unverified."""
        from .source_tree import inspect_image
        info = inspect_image(data, ext)
        tree.assets.append({'kind':'image', 'path':'image'+ext, 'size_bytes':len(data), **info})
        if ext == '.svg':
            # Native SVG text is useful without OCR; retain SVG markup separately.
            from xml.etree import ElementTree as ET
            try:
                if b'<!DOCTYPE' in data.upper() or b'<!ENTITY' in data.upper():
                    raise ValueError('unsafe DTD/entity')
                root = ET.fromstring(data)
                parts = [''.join(elem.itertext()).strip() for elem in root.iter()
                         if str(elem.tag).rsplit('}',1)[-1] == 'text']
                words = '\n'.join(x for x in parts if x)
                if words:
                    self._add(tree, 'paragraph', words, title='SVG visible text (extracted; appearance unverified)')
            except (ET.ParseError, ValueError):
                tree.warnings.append('SVG vector text could not be safely parsed; original SVG retained')
            if self.ocr:
                tree.warnings.append('SVG OCR requires a separately configured safe rasterizer; SVG markup preserved, native <text> extracted where available')
            return
        if self.ocr:
            try:
                import pytesseract
                from PIL import Image, ImageSequence
                with Image.open(io.BytesIO(data)) as im:
                    transcripts=[]
                    for i, frame in enumerate(ImageSequence.Iterator(im)):
                        if i >= 20:
                            tree.warnings.append('OCR limited to first 20 frames; original animation retained')
                            break
                        self._ocr_frame(frame, tree, f'Image frame {i+1} OCR')
                        transcripts.append(i+1)
                    if not transcripts:
                        tree.warnings.append('OCR found no frames; original image retained')
            except Exception as ex:
                tree.warnings.append(f'OCR unavailable for {ext} ({type(ex).__name__}); image preserved')
        else:
            tree.warnings.append('Image text not extracted; enable OCR or use a compatible vision-capable model')
