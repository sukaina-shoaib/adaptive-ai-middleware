"""MarkItDown-inspired native conversion (not the Microsoft library).
   Markdown is a *representation*, not proof of preservation of original PDF layout.
"""
from __future__ import annotations
import ast
import io
import re
import tokenize
from dataclasses import dataclass
from .extractors import DocumentExtractor
from .models import DocumentTree

@dataclass
class MarkdownResult:
    markdown: str
    tree: DocumentTree
    syntax_nodes: int
    headings: int
    list_nodes: int
    code_blocks: int
    code_ast_valid: bool | None
    code_ast_compacted: bool
    warnings: list[str]

class DocumentToMarkdown:
    def __init__(self,ocr:bool=False,ocr_workers:int=1):
        self.extractor=DocumentExtractor(ocr=ocr,ocr_workers=ocr_workers)

    @staticmethod
    def normalize(text:str,kind:str)->str:
        # Do not alter code, CSV, JSON, tables or OCR transcripts.
        if kind not in {'paragraph','heading','slide_text'}:return text.strip('\n')
        lines=[]
        for original in text.replace('\r\n','\n').split('\n'):
            line=original.strip()
            if not line:
                if lines and lines[-1]!='':lines.append('')
                continue
            # Conservative PDF text normalization: only an entire heading made
            # of >=5 single uppercase letters is joined, e.g. S U M M A R Y.
            if re.fullmatch(r'(?:[A-Z] ){4,}[A-Z]',line):
                line=line.replace(' ','')
            line=re.sub(r'[ \t]{2,}',' ',line)
            lines.append(line)
        return '\n'.join(lines).strip()

    @staticmethod
    def compact_python(code: str, warnings: list[str]) -> str:
        """Optional Python AST syntax compaction; preserve comments and semantics-relevant AST.

        This is not proof of runtime equivalence. Never modify input with comments,
        type-ignore comments, invalid Python, or without a measured token win.
        """
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
            if any(t.type == tokenize.COMMENT for t in tokens):
                warnings.append('Python AST compaction skipped: comments must be preserved')
                return code
            parsed = ast.parse(code, type_comments=True)
            candidate = ast.unparse(parsed) + '\n'
            if ast.dump(ast.parse(candidate, type_comments=True), include_attributes=False) != ast.dump(parsed, include_attributes=False):
                warnings.append('Python AST compaction skipped: AST changed')
                return code
            from .tokenizer import TokenCounter
            counter = TokenCounter()
            if (counter.count(candidate), len(candidate.encode('utf-8'))) >= (counter.count(code), len(code.encode('utf-8'))):
                warnings.append('Python AST compaction skipped: no measured token saving')
                return code
            warnings.append('Python AST code format compacted by explicit opt-in; AST verified, runtime behavior not independently proven')
            return candidate
        except (SyntaxError, tokenize.TokenError, UnicodeError, ValueError, IndentationError):
            warnings.append('Python AST compaction skipped: invalid or unrecognized source')
            return code

    def convert(self,filename:str,data:bytes,*,code_compact:bool=False)->MarkdownResult:
        tree=self.extractor.extract(filename,data)
        warnings=list(tree.warnings)
        suffix=filename.lower().rsplit('.',1)[-1]
        if suffix in {'md','markdown'}:
            # Markdown is already model-readable; parse it, but preserve all its text.
            text=data.decode('utf-8-sig',errors='strict').replace('\r\n','\n')
            markdown=text
        elif suffix in {'txt'}:
            markdown=data.decode('utf-8-sig',errors='strict').replace('\r\n','\n')
        else:
            out=[]
            current_slide=None
            current_page=None
            for node in tree.root.children:
                if suffix=='pdf' and node.page is not None and node.page != current_page:
                    out.append(f'## Page {node.page}')
                    current_page=node.page
                if node.slide is not None and node.slide!=current_slide:
                    out.append(f'\n## Slide {node.slide}\n')
                    current_slide=node.slide
                if node.kind=='heading':
                    out.append('## '+self.normalize(node.text,node.kind))
                elif node.kind in ('paragraph','slide_text','ocr_unverified','audio'):
                    content=self.normalize(node.text,node.kind)
                    if node.kind=='ocr_unverified':
                        note = 'OCR transcription (unverified; original image authoritative'
                        if node.metadata.get('possible_code'):
                            note += '; possible code: indentation/syntax not verified'
                        note += ')'
                        out.append('> ' + note + ':\n> ' + content.replace('\n','\n> '))
                    elif content:out.append(content)
                elif node.kind=='data':
                    out.append('```json\n'+node.text.strip('\n')+'\n```')
                elif node.kind in {'table','table_row'}:
                    out.append('```text\n'+node.text.strip('\n')+'\n```')
                elif node.kind=='code':
                    language=node.metadata.get('language','')
                    code=node.text
                    if code_compact and language in {'py', 'pyw', 'pyi'}:
                        code = self.compact_python(code, warnings)
                    out.append(f'```{language}\n'+code.rstrip('\n')+'\n```')
                elif node.kind=='image_ref':
                    src=node.metadata.get('part','embedded image').lstrip('/')
                    out.append(f'![Embedded image](assets/{src})')
            markdown='\n\n'.join(out).strip()+'\n' if out else ''
            from .source_tree import IMAGE_EXTENSIONS
            if '.'+suffix in IMAGE_EXTENSIONS:
                # The file itself is the image; reference bytes inside the package.
                markdown += f'![Uploaded image](assets/image.{suffix})\n'

        code_nodes=sum(1 for n in tree.ordered_nodes() if n.kind=='code')
        code_ast_valid=None
        if suffix in {'py','pyw','pyi'}:
            try:ast.parse(data.decode('utf-8-sig'));code_ast_valid=True
            except (SyntaxError,UnicodeError):code_ast_valid=False
        try:
            from markdown_it import MarkdownIt
            tokens=MarkdownIt().parse(markdown)
            heading_count=sum(t.type=='heading_open' for t in tokens)
            list_count=sum(t.type in ('bullet_list_open','ordered_list_open','list_item_open') for t in tokens)
            code_count=sum(t.type in ('fence','code_block') for t in tokens)
            syntax_count=len(tokens)
        except ImportError:
            heading_count=len(re.findall(r'^#{1,6}\s',markdown,re.M))
            list_count=len(re.findall(r'^\s*[-*+] ',markdown,re.M))
            code_count=markdown.count('```')//2
            syntax_count=len(markdown.splitlines())
            warnings.append('markdown-it-py unavailable; syntax tree statistics are estimated')
        return MarkdownResult(markdown,tree,syntax_count,heading_count,list_count,code_count,code_ast_valid,code_compact and code_ast_valid is True and suffix in {'py','pyw','pyi'} and any('code format compacted' in w for w in warnings),warnings)
