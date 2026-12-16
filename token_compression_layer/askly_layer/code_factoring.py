"""Whitespace-only Python syntax compaction, preserving every lexical token."""
from __future__ import annotations
import ast
import io
import token
import tokenize
from markdown_it import MarkdownIt

def compact_python(code, counter):
    try:
        tokens=list(tokenize.generate_tokens(io.StringIO(code).readline))
        original=ast.dump(ast.parse(code,type_comments=True),include_attributes=False)
        lines=code.splitlines(keepends=True)
        edits={}
        for a,b in zip(tokens,tokens[1:]):
            if a.end[0]!=b.start[0] or a.end[1]>=b.start[1]:continue
            if a.type not in (token.NAME,token.NUMBER,token.STRING,token.OP):continue
            if b.type not in (token.NAME,token.NUMBER,token.STRING,token.OP):continue
            if (a.type==token.OP)==(b.type==token.OP):continue
            if a.string=='.' or b.string=='.':continue
            i=a.end[0]-1
            if lines[i][a.end[1]:b.start[1]].isspace():
                edits.setdefault(i,[]).append((a.end[1],b.start[1]))
        for i,positions in edits.items():
            for start,end in sorted(positions,reverse=True):
                lines[i]=lines[i][:start]+lines[i][end:]
        candidate=''.join(lines)
        def sig(ts):return [(t.type,t.string) for t in ts]
        if sig(tokens)!=sig(tokenize.generate_tokens(io.StringIO(candidate).readline)):return code
        if ast.dump(ast.parse(candidate,type_comments=True),include_attributes=False)!=original:return code
        return candidate if counter.count(candidate)<counter.count(code) else code
    except (SyntaxError,ValueError,tokenize.TokenError,IndexError):return code

def compact_python_markdown(markdown,counter):
    lines=markdown.splitlines(keepends=True)
    for node in reversed(MarkdownIt().parse(markdown)):
        if node.type!='fence' or not node.map or node.info.strip().lower() not in {'py','python','pyw','pyi'}:continue
        a,b=node.map
        if b-a<2 or not lines[b-1].strip().startswith(node.markup):continue
        raw=''.join(lines[a+1:b-1])
        if raw!=node.content:continue
        lines[a+1:b-1]=[compact_python(raw,counter)]
    return ''.join(lines)
