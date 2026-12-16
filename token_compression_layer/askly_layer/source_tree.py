"""Language-neutral, lossless source structure + image format inspection.

This module never claims to parse the semantics of every programming language.
Native Python AST is separate. Generic language support retains complete source and
indexes delimiters/lines/lexical segments for exact Tree/List/Map round trips.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
from io import BytesIO
import re
from pathlib import Path

CODE_EXTENSIONS = set(['py', 'pyw', 'pyi', 'js', 'jsx', 'mjs', 'cjs', 'ts', 'tsx', 'java', 'c', 'h', 'cc', 'cpp', 'cxx', 'hpp', 'hxx', 'cs', 'go', 'rs', 'rb', 'php', 'swift', 'kt', 'kts', 'scala', 'sc', 'r', 'jl', 'lua', 'pl', 'pm', 'sh', 'bash', 'zsh', 'fish', 'ps1', 'bat', 'cmd', 'sql', 'r', 'R', 'dart', 'ex', 'exs', 'erl', 'hrl', 'hs', 'lhs', 'fs', 'fsx', 'fsproj', 'vb', 'vbs', 'asm', 's', 'zig', 'nim', 'clj', 'cljs', 'cljc', 'edn', 'groovy', 'gradle', 'vue', 'svelte', 'css', 'scss', 'less', 'html', 'htm', 'wasm', 'wat', 'dockerfile', 'ipynb', 'yaml', 'yml', 'toml', 'ini', 'conf', 'properties', 'make', 'mk', 'cmake', 'tex', 'proto', 'graphql', 'gql'])
CODE_EXTENSIONS = {'.'+x.lower() for x in CODE_EXTENSIONS} - {'.ipynb'}
NOTEBOOK_EXTENSIONS = {'.ipynb'}
XML_EXTENSIONS = {'.xml','.svg','.xhtml','.xsd','.xsl','.xslt'}
IMAGE_EXTENSIONS = {'.png','.jpg','.jpeg','.webp','.gif','.bmp','.tif','.tiff','.ico','.svg','.avif','.heic','.heif','.apng','.jfif','.pjpeg','.pjp'}

_GRAMMARS = {
    '.py':'python','.pyw':'python','.pyi':'python',
    '.js':'javascript','.jsx':'javascript','.mjs':'javascript','.cjs':'javascript',
    '.ts':'typescript','.tsx':'tsx','.java':'java','.c':'c','.h':'c',
    '.cc':'cpp','.cpp':'cpp','.cxx':'cpp','.hpp':'cpp','.hxx':'cpp',
    '.cs':'c_sharp','.go':'go','.rs':'rust','.rb':'ruby','.php':'php',
    '.swift':'swift','.kt':'kotlin','.kts':'kotlin','.scala':'scala',
    '.sh':'bash','.bash':'bash','.sql':'sql','.html':'html','.htm':'html',
    '.css':'css','.json':'json','.yaml':'yaml','.yml':'yaml','.toml':'toml',
}

@dataclass(frozen=True)
class CodeStructure:
    """Lossless source inventory, no unsafe text rewriting."""
    source: str
    extension: str

    def report(self) -> dict:
        lines = self.source.splitlines(keepends=True)
        brackets = Counter(ch for ch in self.source if ch in '(){}[]')
        identifiers = re.findall(r'(?u)[^\W\d]\w*', self.source)
        freq = Counter(identifiers)
        report = {'language': self.extension.removeprefix('.'), 'parser': 'lossless_generic_lexical_tree',
                'source_exact_reconstruction': ''.join(lines) == self.source,
                'line_nodes': len(lines), 'identifier_candidates': len(freq),
                'repeated_identifiers': sum(1 for n in freq.values() if n > 1),
                'delimiter_counts': dict(brackets),
                'semantic_ast_available': self.extension in {'.py','.pyw','.pyi'},
                'rewrite_performed': False}
        grammar = _GRAMMARS.get(self.extension)
        if grammar:
            try:
                from tree_sitter_language_pack import get_parser
                parser = get_parser(grammar)
                parsed = parser.parse(self.source.encode('utf-8'))
                report['parser'] = 'tree_sitter_' + grammar
                report['parse_has_errors'] = parsed.root_node.has_error
                report['syntax_tree_root'] = parsed.root_node.type
                # Structural analysis does not authorize rewriting code.
            except (ImportError, LookupError, ValueError, TypeError):
                pass
        return report


def inspect_image(data: bytes, extension: str) -> dict:
    if extension == '.svg':
        if b'<svg' not in data[:4096].lower():
            raise ValueError('Not recognizable SVG content')
        return {'format': 'SVG', 'vector': True, 'width': None, 'height': None,
                'frames': 1, 'vision_provider_support_unverified': True}
    from PIL import Image
    if extension in {'.heic','.heif'}:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError:
            pass
    try:
        with Image.open(BytesIO(data)) as im:
            im.verify()
        with Image.open(BytesIO(data)) as im:
            return {'format': str(im.format), 'vector': False,
                    'width': im.width, 'height': im.height,
                    'frames': getattr(im,'n_frames',1),
                    'vision_provider_support_unverified': True}
    except Exception as exc:
        if extension in {'.heic','.heif','.avif'}:
            raise ValueError('Image codec not installed or image invalid; optional pillow-heif/AVIF codec may be needed') from exc
        raise ValueError(f'Unsupported or damaged image: {extension}') from exc
