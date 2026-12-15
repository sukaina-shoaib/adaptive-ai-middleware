from pathlib import Path
from zipfile import ZipFile, BadZipFile
from io import BytesIO
from config import InputConfig


class InputValidator:
    """Technical validation only; never changes the user's words."""
    def __init__(self, config=InputConfig):
        self.config = config
    TYPES = {
        'document': 'pdf docx doc odt rtf',
        'presentation': 'ppt pptx odp',
        'spreadsheet': 'xls xlsx ods',
        'code': 'py java cpp c h js ts html css sql cs go rs',
        'structured_data': 'json jsonl ndjson xml yaml yml', 'text': 'txt md log ini cfg toml', 'tabular': 'csv tsv',
        'image': 'png jpg jpeg webp gif bmp tiff',
        'audio': 'wav mp3 m4a ogg flac'
    }

    def prompt(self, text, allow_empty=False):
        if not text.strip() and not allow_empty:
            raise ValueError('Please enter a prompt or voice transcript.')
        if any(ord(c) < 32 and c not in '\r\n\t' for c in text):
            raise ValueError('Prompt contains invalid control characters.')
        if len(text) > self.config.MAX_PROMPT_LENGTH:
            raise ValueError('Prompt exceeds the character limit.')

    def classify(self, name):
        extension = Path(name).suffix.lower().lstrip('.')
        if name.lower() == '.env.example':
            return 'text', 'env.example'
        if name.lower() == '.env' or name.lower().startswith('.env.'):
            raise ValueError('Potential secret configuration file is not supported.')
        modality = next((k for k, v in self.TYPES.items() if extension in v.split()), None)
        if not modality:
            raise ValueError("Unsupported attachment: " + name)
        return modality, extension

    def size_limit(self, name):
        modality, _ = self.classify(name)
        return self.config.FILE_SIZE_LIMITS_MB[modality] * self.config.MB

    def attachment(self, name, data):
        modality, extension = self.classify(name)
        if not data or len(data) > self.size_limit(name):
            raise ValueError("Empty or oversized attachment: " + name)
        signatures = {
            'png': (b'\x89PNG\r\n\x1a\n',), 'jpg': (b'\xff\xd8\xff',),
            'jpeg': (b'\xff\xd8\xff',), 'gif': (b'GIF87a', b'GIF89a'),
            'bmp': (b'BM',), 'tiff': (b'II*\x00', b'MM\x00*'),
            'flac': (b'fLaC',), 'ogg': (b'OggS',), 'rtf': (b'{\\rtf',),
            'doc': (b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1',),
        }
        signatures['ppt'] = signatures['xls'] = signatures['doc']
        if extension in signatures and not data.startswith(signatures[extension]):
            raise ValueError('File signature does not match format: ' + name)
        if extension in ('wav', 'webp') and (data[:4] != b'RIFF' or data[8:12] != (b'WAVE' if extension == 'wav' else b'WEBP')):
            raise ValueError('Invalid RIFF file: ' + name)
        if extension == 'mp3' and not (data.startswith(b'ID3') or len(data) >= 2 and data[0] == 255 and data[1] & 224 == 224):
            raise ValueError('Invalid MP3 header.')
        if extension == 'm4a' and data[4:8] != b'ftyp':
            raise ValueError('Invalid M4A header.')
        if extension == 'pdf' and not data.startswith(b'%PDF-'):
            raise ValueError('Invalid PDF header.')
        if extension in ('docx', 'pptx', 'xlsx', 'odt', 'odp', 'ods'):
            try:
                with ZipFile(BytesIO(data)) as archive:
                    entries = archive.infolist()
                    if len(entries) > 10000 or sum(e.file_size for e in entries) > 512 * 1024 * 1024:
                        raise ValueError('Office archive exceeds safe expansion limits.')
                    if any(e.flag_bits & 1 for e in entries):
                        raise ValueError('Encrypted office files are unsupported.')
                    names = archive.namelist()
                    required = {'docx':'word/document.xml','pptx':'ppt/presentation.xml','xlsx':'xl/workbook.xml'}.get(extension, 'content.xml')
                    if required not in names:
                        raise ValueError('Invalid office document structure.')
            except BadZipFile as exc:
                raise ValueError('Invalid office document.') from exc
        if modality in ('text', 'code', 'tabular', 'structured_data'):
            try:
                decoded = data.decode('utf-16' if data.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig')
                if any(ord(c) < 32 and c not in '\r\n\t\f' for c in decoded):
                    raise ValueError('Unexpected binary content: ' + name)
            except UnicodeError as exc:
                if modality != 'text':
                    raise ValueError('Text data must use UTF-8 or BOM-marked UTF-16.') from exc
                try:
                    decoded = data.decode('cp1252')
                    if any(ord(c) < 32 and c not in '\r\n\t\f' for c in decoded):
                        raise ValueError('Unexpected binary content: ' + name)
                except UnicodeError as error:
                    raise ValueError('Unsupported text encoding: ' + name) from error
        return modality, extension
