"""Source-mapped AST span search; bounded List/Map candidates and neural validation."""
from collections import Counter, defaultdict
import re
from time import perf_counter
import numpy as np
from .tree99 import StructuralAST, UNSAFE, WORD
from .prompt_ast import _facts
from .neural_factoring import _within_model, _nli_batch
from .phrase_factoring import factor_phrases, decode_phrases

def candidates(source, counter, limit=48):
    tree=StructuralAST(source)
    repeats=Counter(m.group().casefold() for m in WORD.finditer(source))
    before=counter.count(source)
    facts=_facts(source)
    by_scope=defaultdict(list)

    def add(scope,a,b,old,new):
        candidate=source[:a]+source[b:]
        if _facts(candidate)!=facts or not new.strip():return
        gain=before-counter.count(candidate)
        if gain<=0 or len(candidate.encode())>=len(source.encode()):return
        by_scope[scope].append((gain,a,b,old,new,candidate))

    for block in tree.blocks():
        if block.kind!="paragraph":continue
        prev=None
        for node in block.children:
            old=source[node.start:node.end]
            protected=UNSAFE.search(old) or re.search(r'[:;"“”]',old)
            if protected:
                prev=None
                continue
            leaves=node.children
            if len(leaves)>=6:
                # Enumerate multi-word sibling intervals, plus comma boundaries.
                # No hand-written vocabulary or generated paraphrases.
                for i in range(1,len(leaves)-1):
                    for size in range(1,min(8,len(leaves)-i-1)+1):
                        a,b=leaves[i].start,leaves[i+size].start
                        span=source[a:b]
                        parts=[m.group() for m in WORD.finditer(span)]
                        if not all(p.isalpha() and p.islower() for p in parts):continue
                        if not re.fullmatch(r'[^\W\d_]+(?:[ ,]+[^\W\d_]+)*,? +',span):continue
                        if not source[leaves[i-1].end:a].isspace():continue
                        if not any(repeats[p.casefold()]>1 for p in parts):continue
                        # Keep boundaries within the same source line.
                        if "\n" in span or "\r" in span:continue
                        add(node.start,a,b,old,source[node.start:a]+source[b:node.end])
            # Also compare adjacent complete sentence siblings, within one block.
            if prev is not None and prev.kind==node.kind=="sentence":
                first=source[prev.start:prev.end]
                gap=source[prev.end:node.start]
                if gap and gap.isspace() and "\n" not in gap and len(leaves)>=3:
                    first_words={m.group().casefold() for m in WORD.finditer(first)}
                    next_words={m.group().casefold() for m in WORD.finditer(old)}
                    if len(first_words&next_words)>=2:
                        add(node.start,prev.end,node.end,source[prev.start:node.end],first)
            prev=node
    # Keep both larger reductions and small candidates within each AST scope.
    queues=[]
    for rows in by_scope.values():
        rows.sort(key=lambda r:(-r[0],r[1],r[2]))
        small=sorted(rows,key=lambda r:(abs(r[0]-2),r[1]))
        mixed=[]
        for large,little in zip(rows,small):mixed.extend((large,little))
        queues.append(mixed)
    chosen=[];seen=set()
    for i in range(max(map(len,queues),default=0)):
        for q in queues:
            if i<len(q) and q[i][5] not in seen:
                seen.add(q[i][5]);chosen.append(q[i])
                if len(chosen)>=limit:return chosen
    return chosen

def embeddings(model, values):
    matrix=np.asarray(model.encode(values,batch_size=32,normalize_embeddings=True,show_progress_bar=False),dtype=float)
    if matrix.ndim!=2 or len(matrix)!=len(values) or not np.isfinite(matrix).all():
        raise ValueError("Invalid embeddings")
    matrix/=np.maximum(np.linalg.norm(matrix,axis=1,keepdims=True),1e-12)
    return dict(zip(values,matrix))

def prune(reducer,source):
    start=perf_counter()
    count=reducer.counter.count
    rows=candidates(source,reducer.counter)
    audit=dict(subtree_candidates=len(rows),subtree_pairs_checked=0,subtree_accepted=0,
               subtree_status="no_candidates",embedded_nodes=0)
    def finish(value,status):
        audit.update(subtree_status=status,subtree_seconds=round(perf_counter()-start,3))
        return value,audit
    if not rows:return finish(source,"no_candidates")
    try:
        mini,nli=reducer.models()
        if not _within_model(mini,source):
            return finish(source,"model_length_guard")
        # Tokenize each distinct model input only once per validation stage.
        values=list(dict.fromkeys(x for r in rows for x in r[3:5]))
        allowed={x for x in values if _within_model(mini,x)}
        rows=[r for r in rows if r[3] in allowed and r[4] in allowed]
        values=list(dict.fromkeys(x for r in rows for x in r[3:5]))
        if not values:return finish(source,"model_length_guard")
        index=embeddings(mini,values)
        audit["embedded_nodes"]+=len(values)
        ranked=[]
        for row in rows:
            sim=float(index[row[3]]@index[row[4]])
            if sim>=.90:ranked.append((sim,row))
        # Rank by potential BPE gain and similarity together.
        ranked.sort(key=lambda z:(-(z[1][0]*z[0]),-z[0],z[1][1]))
        chosen=[];scopes=Counter()
        # Split the limited NLI budget between high-gain and high-similarity
        # candidates, so a large but risky deletion cannot crowd out small ones.
        high_similarity=sorted(ranked,key=lambda z:(-z[0],-z[1][0],z[1][1]))
        for ordered,budget in ((ranked,3),(high_similarity,6),(ranked,6)):
            for sim,row in ordered:
                if len(chosen)>=budget:break
                if row in chosen or scopes[row[3]]>=2:continue
                if not _within_model(nli,row[3],row[4]) or not _within_model(nli,row[4],row[3]):continue
                scopes[row[3]]+=1;chosen.append(row)
        if not chosen:return finish(source,"similarity_rejected")
        verdicts=_nli_batch(nli,[(r[3],r[4]) for r in chosen],entailment=.95,contradiction=.01)
        if len(verdicts)!=len(chosen):raise ValueError("Invalid NLI verdict count")
        audit["subtree_pairs_checked"]+=len(chosen)
        valid=[r for r,v in zip(chosen,verdicts) if v]
        if not valid:return finish(source,"local_entailment_rejected")
        # List ADT picks nonoverlapping validated subtrees, then checks the entire prompt.
        edits=[]
        for row in valid:
            # Do not combine multiple edits in the same sentence scope.
            if any(row[3]==r[3] or not(row[2]<=r[1] or row[1]>=r[2]) for r in edits):continue
            edits.append(row)
        combined=source
        for r in sorted(edits,key=lambda r:r[1],reverse=True):
            combined=combined[:r[1]]+combined[r[2]:]
        choices={combined:len(edits)}
        choices.setdefault(valid[0][5],1)
        choices={v:n for v,n in choices.items() if n and count(v)<count(source)
                 and len(v.encode())<=len(source.encode()) and _facts(v)==_facts(source)
                 and _within_model(mini,v) and _within_model(nli,source,v) and _within_model(nli,v,source)}
        if not choices:return finish(source,"full_length_or_fact_guard")
        values=[source,*choices]
        index=embeddings(mini,values)
        audit["embedded_nodes"]+=len(values)
        choices={v:n for v,n in choices.items() if float(index[source]@index[v])>=.90}
        if not choices:return finish(source,"full_similarity_rejected")
        verdicts=_nli_batch(nli,[(source,v) for v in choices],entailment=.95,contradiction=.01)
        if len(verdicts)!=len(choices):raise ValueError("Invalid NLI verdict count")
        audit["subtree_pairs_checked"]+=len(choices)
        passed=[v for v,yes in zip(choices,verdicts) if yes]
        if not passed:return finish(source,"full_entailment_rejected")
        best=min(passed,key=lambda v:(count(v),len(v.encode())))
        audit["subtree_accepted"]=choices[best]
        return finish(best,"validated")
    except Exception as exc:
        audit["subtree_error"]=type(exc).__name__
        return finish(source,"fallback_original")

def factor_exact(reducer,source):
    """Run the existing reversible ADT Map on AST spans, including dictionary cost."""
    count=reducer.counter.count
    if count(source)<35:return source,0,"too_short"
    tree=StructuralAST(source)
    spans=tree.literal_spans()
    # Avoid costly dictionary construction when there is no repeated word pair.
    pairs=Counter()
    for a,b in spans:
        words=list(WORD.finditer(source[a:b]))
        for x,y in zip(words,words[1:]):
            pairs[source[a+x.start():a+y.end()]]+=1
    if not any(n>1 for n in pairs.values()):return source,0,"no_repeated_phrase"
    try:
        result=factor_phrases(source,counter=reducer.counter,max_groups=40,
                              max_candidates=3000,spans_override=spans)
        if (result.groups and result.exact_roundtrip and decode_phrases(result.text)==source
                and count(result.text)<count(source) and len(result.text.encode())<=len(source.encode())):
            return result.text,result.groups,"exact_roundtrip"
        return source,0,result.status
    except Exception as exc:
        return source,0,type(exc).__name__
