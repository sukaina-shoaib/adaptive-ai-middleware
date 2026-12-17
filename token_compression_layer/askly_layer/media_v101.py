"""V10.1: source-mapped OCR and document layout candidates."""
import re
from .tree99 import StructuralAST

# This is the application's own generated OCR wrapper, not a vocabulary rule.
OCR_HEADER = re.compile(r"^> OCR transcription \(unverified; original image authoritative(?:; possible code: indentation/syntax not verified)?\):$")

def compact_ocr(source):
    """One literal block per OCR node, retaining its warning and every line."""
    lines = source.splitlines(keepends=True)
    output = []
    i = 0
    while i < len(lines):
        header = lines[i].rstrip("\r\n")
        if not OCR_HEADER.fullmatch(header):
            output.append(lines[i])
            i += 1
            continue
        j = i + 1
        body = []
        while j < len(lines) and lines[j].startswith("> "):
            body.append(lines[j][2:])
            j += 1
        if not body or not body[-1].endswith("\n"):
            output.extend(lines[i:j])
            i = j
            continue
        literal = "".join(body)
        # The fence must be longer than every backtick run in its literal.
        fence = "`" * max(3, 1 + max((len(m.group()) for m in re.finditer(r"`+", literal)), default=0))
        packed = header[2:] + "\n" + fence + "\n" + literal + fence + "\n"
        # Verify the original OCR lines and warning are reconstructible.
        restored = "> " + header[2:] + "\n" + "".join("> " + line for line in literal.splitlines(keepends=True))
        old = "".join(lines[i:j])
        output.append(packed if restored == old else old)
        i = j
    return "".join(output)

def layout_candidates(source):
    # AST confirms complete source coverage; no arbitrary removal of words.
    tree = StructuralAST(source)
    yield source, "original"
    # Markdown render equivalence protects lists, tables, fences and code.
    try:
        from markdown_it import MarkdownIt
        parser = MarkdownIt("commonmark").enable("table")
        candidate = re.sub(r"\n(?:[ \t]*\n){2,}", "\n\n", source)
        if candidate != source and parser.render(candidate) == parser.render(source):
            yield candidate, "ast_verified_blank_layout"
    except Exception:
        pass
    if any(block.kind == "protected" for block in tree.blocks()):
        candidate = compact_ocr(source)
        if candidate != source:
            yield candidate, "ast_ocr_literal_block"

def improve_document(reducer, source, original):
    best, audit = original(source)
    count = reducer.counter.count
    for candidate, method in layout_candidates(source):
        if (count(candidate) < count(best)
                and len(candidate.encode()) <= len(best.encode())):
            best = candidate
            # Keep real candidate-search diagnostics, but do not attribute any
            # abandoned semantic edits to the selected layout-only candidate.
            audit.update(method=method, accepted=True, after=count(best),
                         ast_removed=0, adt_groups=0, adt_tokens_saved=0,
                         semantic_tokens_saved=0, adt_reference_tokens_saved=0,
                         layout_tokens_saved=count(source)-count(best))
    return best, audit
