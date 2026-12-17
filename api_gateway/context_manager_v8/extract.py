"""Read text from accepted uploads, independently of the existing services."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

MAX_BYTES = 20 * 1024**2
MAX_CHARS = 500_000

def extract_text(filename, data):
    if len(data) > MAX_BYTES:
        raise ValueError('File exceeds V8 extraction limit')
    ext = Path(filename).suffix.lower()
    source = BytesIO(data)
    if ext in {'.docx', '.pptx', '.xlsx'}:
        with ZipFile(source) as archive:
            if sum(i.file_size for i in archive.infolist()) > 100 * 1024**2:
                raise ValueError('Expanded file exceeds extraction limit')
        source.seek(0)
    if ext == '.pdf':
        from pypdf import PdfReader
        reader = PdfReader(source)
        pages = [page.extract_text() or '' for page in reader.pages]
        if not pages or any(not page.strip() for page in pages):
            raise ValueError('PDF has a page without extractable text; OCR required')
        text = '\n'.join(pages)
    elif ext == '.docx':
        from docx import Document
        doc = Document(source)
        # Native text and tables; visual content needs separate OCR.
        if doc.inline_shapes or any('image' in rel.reltype for rel in doc.part.rels.values()):
            raise ValueError('Document includes images; OCR required')
        parts = []
        for block in doc.iter_inner_content():
            if hasattr(block, 'text'):
                parts.append(block.text)
            else:
                parts.extend('\t'.join(cell.text for cell in row.cells) for row in block.rows)
        text = '\n'.join(parts)
    elif ext == '.pptx':
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE
        parts = []
        for slide in Presentation(source).slides:
            for shape in slide.shapes:
                if shape.shape_type in {MSO_SHAPE_TYPE.PICTURE, MSO_SHAPE_TYPE.GROUP} or shape.has_chart:
                    raise ValueError('Slide has visual or grouped content; additional extraction required')
                if shape.has_text_frame:
                    parts.append(shape.text)
                elif shape.has_table:
                    parts.extend('\t'.join(c.text for c in row.cells) for row in shape.table.rows)
        text = '\n'.join(parts)
    elif ext == '.xlsx':
        from openpyxl import load_workbook
        book = load_workbook(source, read_only=True, data_only=False)
        try:
            parts = []
            for sheet in book.worksheets:
                parts.append(sheet.title)
                if sheet.max_row and sheet.max_column and sheet.max_row * sheet.max_column > 200_000:
                    raise ValueError('Spreadsheet exceeds extraction limit')
                parts.extend('\t'.join('' if c is None else str(c) for c in row)
                             for row in sheet.values)
            text = '\n'.join(parts)
        finally:
            book.close()
    elif ext in {'.txt','.md','.csv','.tsv','.json','.xml','.html','.py','.js',
                 '.java','.cpp','.c','.h','.sql','.yaml','.yml','.sh','.log'}:
        text = data.decode('utf-8-sig')
    else:
        raise ValueError('Text extraction is unavailable for this file format')
    if not text.strip() or len(text) > MAX_CHARS:
        raise ValueError('Source is empty or exceeds V8 text limit')
    return text
