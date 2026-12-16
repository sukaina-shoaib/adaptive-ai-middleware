"""Token-aware AST layout normalization, with parsed structure verification."""
from __future__ import annotations
from markdown_it import MarkdownIt
from .tokenizer import TokenCounter
import re

def _parser():
    return MarkdownIt('commonmark').enable('table')

def _signature(tokens):
    """AST signature treating only soft line breaks as ordinary spaces."""
    def inline(children):
        parts=[]
        for c in children or []:
            if c.type in ('text','softbreak'):
                value=' ' if c.type=='softbreak' else c.content
                if parts and parts[-1][0]=='text':
                    parts[-1]=('text',parts[-1][1]+value)
                else:
                    parts.append(('text',value))
            else:
                parts.append((c.type,c.tag,c.nesting,tuple(sorted((c.attrs or {}).items())),c.markup,c.info,c.content))
        return tuple(parts)
    return tuple((t.type,t.tag,t.nesting,tuple(sorted((t.attrs or {}).items())),t.markup,t.info,
                  t.hidden,inline(t.children) if t.type=='inline' else t.content) for t in tokens)

def normalize_layout(source: str, counter: TokenCounter | None = None) -> str:
    """Keep markdown AST equivalent; do not flatten headings, tables or lists."""
    counter=counter or TokenCounter()
    parser=_parser(); tokens=parser.parse(source)
    if not tokens:return source
    sig=_signature(tokens)
    lines=source.splitlines(keepends=True)
    if len(lines)!=len(re.split(r'\r\n|\r|\n',source))-int(source.endswith(('\r','\n'))):
        return source
    replace={}; delete=set()
    # Only whitespace at block boundaries which need no blank separation.
    for t in tokens:
        if t.level==0 and t.type in {'heading_open','fence','hr'} and t.map:
            a,b=t.map
            i=a-1
            while i>=0 and not lines[i].strip():delete.add(i);i-=1
            i=b
            while i<len(lines) and not lines[i].strip():delete.add(i);i+=1
        if t.type=='inline' and t.level==1 and t.map and t.children and all(
                c.type in {'text','softbreak'} for c in t.children):
            a,b=t.map
            if 0<=a<b<=len(lines) and b-a>1:
                raw='\n'.join(x.rstrip('\r\n') for x in lines[a:b])
                if raw==t.content and not any(x.startswith((' ','\t')) for x in lines[a:b]):
                    final=lines[b-1]
                    ending=final[len(final.rstrip('\r\n')):]
                    replace[a]=' '.join(raw.split('\n'))+ending
                    delete.update(range(a+1,b))
        if t.type=='table_open' and t.map:
            a,b=t.map
            for i in range(a,min(b,len(lines))):
                original=lines[i]
                raw=original.rstrip('\r\n')
                if raw.lstrip().startswith('|') and raw.rstrip().endswith('|') and '\\' not in raw and '`' not in raw:
                    replace[i]=re.sub(r'[ \t]*\|[ \t]*','|',raw.strip())+original[len(raw):]
    candidate=''.join(replace.get(i,line) for i,line in enumerate(lines) if i not in delete)
    # All source text, markup hierarchy, inline links/images, code, table cells
    # and hard breaks must match. Only normalized softbreak/blank layout differs.
    if candidate!=source and counter.count(candidate)<counter.count(source):
        if _signature(parser.parse(candidate))==sig:
            return candidate
    return source
