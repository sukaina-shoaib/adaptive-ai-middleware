"""Exact reconstructable hierarchical Tree/List/Map factoring for Markdown.

Every candidate is compared including dictionary overhead. No wording is changed.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import json
import re
from .tokenizer import TokenCounter

@dataclass
class Compression:
    compact: str
    baseline: str
    method: str
    entries: list[str]
    bytes_before: int
    bytes_after: int
    tokens_before: int
    tokens_after: int
    token_counter: str
    token_count_exact: bool
    verified: bool

    def to_dict(self) -> dict:
        b, a = self.tokens_before, self.tokens_after
        return {
            'method': self.method, 'dictionary_entries': len(self.entries),
            'bytes_before': self.bytes_before, 'bytes_after': self.bytes_after,
            'byte_reduction_percent': round((self.bytes_before-self.bytes_after)*100/self.bytes_before,2) if self.bytes_before else 0,
            'tokens_before': b, 'tokens_after': a,
            'token_reduction_percent': round((b-a)*100/b,2) if b else 0,
            'tokenizer': self.token_counter, 'token_count_exact': self.token_count_exact,
            'exact_reconstruction_verified': self.verified,
        }

class ADTCodec:
    """Tree detects repeated blocks, List preserves order, Map interns literals."""
    _word = re.compile(r'\S+')
    _markers = ('~','@','%','§')

    def __init__(self, counter: TokenCounter | None = None):
        self.counter = counter or TokenCounter()

    @staticmethod
    def _header(dictionary: list[str], delimiter: str) -> str:
        return 'ADT1\t'+delimiter+'\t'+json.dumps(dictionary,ensure_ascii=False,separators=(',',':'))+'\n'

    @staticmethod
    def decode(payload: str) -> str:
        if not payload.startswith('ADT1\t'):
            return payload
        head, sep, body = payload.partition('\n')
        if not sep: raise ValueError('Incomplete ADT1 header')
        parts = head.split('\t',2)
        if len(parts)!=3 or parts[1] not in ADTCodec._markers: raise ValueError('Invalid ADT1 header')
        d, dictionary = parts[1],json.loads(parts[2])
        if not isinstance(dictionary,list) or any(not isinstance(x,str) for x in dictionary):
            raise ValueError('Invalid dictionary')
        pat = re.compile(re.escape(d)+r'(\d+)'+re.escape(d))
        def expand(m):
            index=int(m.group(1))
            if index>=len(dictionary):raise ValueError('Unknown ADT reference')
            return dictionary[index]
        return pat.sub(expand,body)

    @staticmethod
    def to_model_readable(payload: str) -> str:
        if not payload.startswith('ADT1\t'):return payload
        head, _, body=payload.partition('\n')
        _,d,raw=head.split('\t',2)
        dictionary=json.loads(raw)
        # Compact reference semantics as an explicit one-line explanation. This is
        # not a claim that every model can reliably follow reference substitution.
        definitions='\n'.join(f'{d}{i}{d}={json.dumps(term,ensure_ascii=False,separators=(",",":"))}' for i,term in enumerate(dictionary))
        return 'Expand references using these exact strings:\n'+definitions+'\n---\n'+body

    @staticmethod
    def _delimiter(text:str)->str|None:
        for d in ADTCodec._markers:
            if not re.search(re.escape(d)+r'\d+'+re.escape(d),text):return d
        return None

    def _candidates(self,text:str)->list[str]:
        """Dynamic repeated subtrees, ordered runs, paragraphs and token spans.

        Candidate scoring is approximate. The acceptance test measures the whole
        payload and reconstructs it byte-for-byte.
        """
        score:dict[str,int]={}
        def add(value:str, known_hits:int|None=None):
            if len(value)<14 or len(value)>900:return
            hits=known_hits if known_hits is not None else text.count(value)
            if hits<2:return
            benefit=(hits-1)*len(value)
            if benefit>score.get(value,0):score[value]=benefit
        lines=text.splitlines(keepends=True)
        counts=Counter(lines)
        for line,c in counts.items():
            if c>1:add(line,c)
        # List ADT and table ADT: factor exact repeated items/rows and groups.
        # These are actual structural candidates, never a change in content.
        list_rows = [line for line in lines if re.match(r'^\s*(?:[-*+] |\d+[.)] |\|)', line)]
        for value, count in Counter(list_rows).items():
            if count > 1: add(value,count)
        # Section and paragraph tree spans; preserves exact line bytes.
        for block, count in Counter(re.split(r'(?<=\n)\n',text)).items():
            if count > 1: add(block,count)
        # Ordered List ADT: count repeated line sequences before scoring.
        for size in (2,3,4,6,8):
            runs=Counter(''.join(lines[i:i+size]) for i in range(max(0,len(lines)-size+1)))
            for value,count in runs.items():
                if count>1:add(value,count)
        # Semantic-free repeated token subsequences, varying lengths rather than
        # an exact hardcoded phrase list. Dynamic candidate generation.
        words=list(self._word.finditer(text))
        if len(words)<=18000:
            for n in (3,4,5,7,10,14,20,28):
                spans=Counter()
                for i in range(max(0,len(words)-n+1)):
                    a,b=words[i].start(),words[i+n-1].end()
                    if b-a<=900:spans[text[a:b]]+=1
                for value,count in spans.items():
                    if count>1:add(value,count)
        return [p for p,_ in sorted(score.items(),key=lambda kv:kv[1],reverse=True)[:380]]

    def compress(self,text:str,max_entries:int=64,subtree_candidates:list[str]|None=None)->Compression:
        baseline_tokens=self.counter.count(text)
        baseline_bytes=len(text.encode('utf-8'))
        delim=self._delimiter(text)
        best=text
        entries=[]
        if delim and text:
            body=text
            pool=list(dict.fromkeys((subtree_candidates or [])+self._candidates(text)))
            # Rank by local literal token costs, not thousands of complete
            # BPE encodings. Verify a small shortlist against whole payload.
            literal_cost = {p: self.counter.count(p) for p in pool if p}
            current_cost=(baseline_tokens, baseline_bytes)
            for _ in range(max_entries):
                best_choice=None
                marker=f'{delim}{len(entries)}{delim}'
                marker_cost=self.counter.count(marker)
                ranked=[]
                for phrase in pool:
                    if not phrase or re.search(re.escape(delim)+r'\d+'+re.escape(delim),phrase):
                        continue
                    hits=body.count(phrase)
                    if hits<2:continue
                    gain=hits*(literal_cost[phrase]-marker_cost)-literal_cost[phrase]-2
                    ranked.append((gain,(hits-1)*len(phrase),phrase))
                ranked.sort(reverse=True)
                # Small documents can afford a wider search; large ones have
                # a bounded exact-check budget. Always accept only actual wins.
                limit=24 if baseline_tokens<1500 else 5
                for _, _, phrase in ranked[:limit]:
                    candidate_body=body.replace(phrase,marker)
                    candidate_entries=entries+[phrase]
                    candidate=self._header(candidate_entries,delim)+candidate_body
                    cost=(self.counter.count(candidate),len(candidate.encode('utf-8')))
                    if cost>=current_cost:continue
                    if best_choice is None or cost<best_choice[0]:
                        best_choice=(cost,candidate_body,phrase,candidate)
                if best_choice is None:break
                current_cost, proposed_body,phrase,proposed=best_choice
                if self.decode(proposed)!=text:break
                entries.append(phrase)
                body=proposed_body
                pool.remove(phrase)
            if entries:
                result=self._header(entries,delim)+body
                if (self.counter.count(result),len(result.encode('utf-8')))<(baseline_tokens,baseline_bytes) and self.decode(result)==text:
                    best=result
                else:entries=[]
        verified=self.decode(best)==text
        if not verified:raise AssertionError('ADT round trip mismatch')
        return Compression(best,text,'adt1_tree_map_list' if entries else 'plain_markdown',entries,baseline_bytes,len(best.encode('utf-8')),baseline_tokens,self.counter.count(best),self.counter.name,self.counter.exact,verified)

    def compress_fast(self,text:str,subtree_candidates:list[str]|None=None,max_entries:int=32)->Compression:
        before=self.counter.count(text)
        raw_bytes=len(text.encode('utf-8'))
        delimiter=self._delimiter(text)
        body=text
        entries=[]
        best=text
        best_cost=(before,raw_bytes)
        if delimiter and text and before>=8:
            candidates = list(dict.fromkeys((subtree_candidates or []) + self._candidates(text)))
            ranked=[]
            marker_cost=self.counter.count(delimiter+'10'+delimiter)
            for phrase in candidates:
                if not phrase or len(phrase)>900: continue
                hits=text.count(phrase)
                cost=self.counter.count(phrase)
                gain=hits*(cost-marker_cost)-cost-2
                if hits>=2 and gain>0:
                    ranked.append((gain,len(phrase),phrase,cost))
            ranked.sort(reverse=True)
            for _,_,phrase,cost in ranked:
                if len(entries)>=max_entries:break
                hits=body.count(phrase)
                if hits<2 or hits*(cost-marker_cost)<=cost+2:continue
                marker=f'{delimiter}{len(entries)}{delimiter}'
                body=body.replace(phrase,marker)
                entries.append(phrase)
                # Batch the expensive full-document encodes. Preserve the
                # best verified prefix; last greedy factors need not win.
                if len(entries)%8==0:
                    packet=self._header(entries,delimiter)+body
                    packet_cost=(self.counter.count(packet),len(packet.encode('utf-8')))
                    if packet_cost<best_cost and self.decode(packet)==text:
                        best,best_cost=packet,packet_cost
            if entries:
                packet=self._header(entries,delimiter)+body
                packet_cost=(self.counter.count(packet),len(packet.encode('utf-8')))
                if packet_cost<best_cost and self.decode(packet)==text:
                    best,best_cost=packet,packet_cost
        if best==text:
            selected=[]
        else:
            selected=json.loads(best.partition('\n')[0].split('\t',2)[2])
        verified=self.decode(best)==text
        if not verified:raise AssertionError('Fast ADT roundtrip mismatch')
        return Compression(best,text,'adt1_tree_map_list_fast' if selected else 'plain_markdown',
                           selected,raw_bytes,len(best.encode('utf-8')),before,best_cost[0],
                           self.counter.name,self.counter.exact,verified)
