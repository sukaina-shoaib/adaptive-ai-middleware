"""Bounded extractive AST subtree search, with List/Map candidates and neural gates."""
import re
from collections import Counter, defaultdict
from .tree99 import StructuralAST, UNSAFE, WORD
from .prompt_ast import _facts
from .neural_factoring import _within_model, _nli_batch
import numpy as np

def candidates(source, counter, limit=40):
    tree = StructuralAST(source)
    repeats = Counter(m.group().casefold() for m in WORD.finditer(source))
    proposals = defaultdict(list)
    before = counter.count(source)
    # Keep code, quoted text, identifiers, layout and punctuation untouched.
    if len(source)>3500:
        return []
    for block in tree.blocks():
        if block.kind != "paragraph": continue
        for node in block.children:
            if node.kind != "sentence" or len(node.children)<8: continue
            literal=source[node.start:node.end]
            if UNSAFE.search(literal) or re.search(r'[:;"“”]',literal): continue
            leaves=node.children
            # Enumerate internal contiguous AST leaf spans; no phrase list,
            # synonym dictionary, or generated replacements.
            for i in range(1,len(leaves)-1):
                for size in (1,2):
                    if i+size>=len(leaves): continue
                    a=leaves[i].start; b=leaves[i+size].start
                    removed=source[a:b]
                    parts=removed.split()
                    if not parts or not all(x.isalpha() and x.islower() for x in parts): continue
                    if not re.fullmatch(r'[^\W\d_]+(?: +[^\W\d_]+)* +',removed): continue
                    if not source[leaves[i-1].end:a].isspace(): continue
                    # Only look at spans sharing a repeated lexical leaf in
                    # the request; unique details remain protected by default.
                    if not any(repeats[x.casefold()]>1 for x in parts): continue
                    candidate=source[:a]+source[b:]
                    if _facts(source)!=_facts(candidate):continue
                    gain=before-counter.count(candidate)
                    if gain<=0 or len(candidate.encode())>=len(source.encode()):continue
                    shorter=source[node.start:a]+source[b:node.end]
                    score=sum(repeats[x.casefold()]-1 for x in parts)/len(parts)
                    # Prefer genuinely repeated content leaves over ubiquitous
                    # one- or two-character function tokens, using length only
                    # as a structural ranking signal (not a deletion rule).
                    score *= sum(len(x) for x in parts)/len(parts)
                    proposals[node.start].append((gain,score,a,b,literal,shorter,candidate))
    # Ordered List of per-sentence candidates; interleave so no one sentence
    # consumes the entire model budget. Map deduplicates candidate prompts.
    batches=[]
    for group in proposals.values():
        group.sort(key=lambda t:(t[0]>1,-t[1],t[2]))
        batches.append(group)
    chosen=[]; seen=set()
    for rank in range(max(map(len,batches),default=0)):
        for group in batches:
            if rank<len(group):
                row=group[rank]
                if row[6] not in seen:
                    seen.add(row[6]);chosen.append(row)
                if len(chosen)>=limit:return chosen
    return chosen

def prune(reducer, source):
    count=reducer.counter.count
    rows=candidates(source,reducer.counter)
    audit={"subtree_candidates":len(rows),"subtree_pairs_checked":0,
           "subtree_accepted":0,"subtree_status":"no_candidates"}
    if not rows:return source,audit
    try:
        mini,nli=reducer.models()
        rows=[r for r in rows if _within_model(mini,r[4]) and _within_model(mini,r[5])
              and _within_model(nli,r[4],r[5]) and _within_model(nli,r[5],r[4])
              and _within_model(nli,source,r[6]) and _within_model(nli,r[6],source)]
        if not rows:
            audit["subtree_status"]="model_length_guard";return source,audit
        values=list(dict.fromkeys(v for r in rows for v in r[4:6]))
        vec=np.asarray(mini.encode(values,batch_size=32,normalize_embeddings=True,show_progress_bar=False),dtype=float)
        if vec.ndim!=2 or len(vec)!=len(values) or not np.isfinite(vec).all():raise ValueError("Invalid embedding shape")
        vec/=np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-12)
        index=dict(zip(values,vec))
        ranked=[(float(index[r[4]]@index[r[5]]),r) for r in rows]
        ranked=[(s,r) for s,r in ranked if s>=.90]
        ranked.sort(key=lambda x:(-x[0],-x[1][0],x[1][2]))
        # Diversify shortlist across sentence scopes.
        chosen=[]; counts=Counter()
        for sim,row in ranked:
            if counts[row[4]]>=2:continue
            counts[row[4]]+=1;chosen.append(row)
            if len(chosen)>=8:break
        if not chosen:
            audit["subtree_status"]="similarity_rejected";return source,audit
        verdicts=_nli_batch(nli,[(r[4],r[5]) for r in chosen],entailment=.95,contradiction=.01)
        audit["subtree_pairs_checked"]+=len(chosen)
        accepted=[r for r,v in zip(chosen,verdicts) if v]
        if not accepted:
            audit["subtree_status"]="sentence_entailment_rejected";return source,audit
        # Combine at most one edit per sentence, then verify whole prompt.
        selected=[]; scopes=set()
        for row in accepted:
            scope=row[4]
            if scope not in scopes:
                scopes.add(scope);selected.append(row)
        combined=source
        for row in sorted(selected,key=lambda r:r[2],reverse=True):
            combined=combined[:row[2]]+combined[row[3]:]
        tries=[(combined,len(selected))]+[(r[6],1) for r in selected[:3]]
        unique={}
        for val,n in tries:
            if val!=source and count(val)<count(source) and _facts(val)==_facts(source) and _within_model(nli,source,val) and _within_model(nli,val,source):
                unique.setdefault(val,n)
        tries=list(unique.items())
        if not tries:
            audit["subtree_status"]="final_guard";return source,audit
        # Also validate full-prompt MiniLM similarity, not just local leaves.
        full_values=[source]+[val for val,_ in tries]
        if not all(_within_model(mini,val) for val in full_values):
            audit["subtree_status"]="full_embedding_length_guard";return source,audit
        full=np.asarray(mini.encode(full_values,batch_size=8,normalize_embeddings=True,show_progress_bar=False),dtype=float)
        if full.ndim!=2 or len(full)!=len(full_values) or not np.isfinite(full).all():raise ValueError("Invalid full embedding shape")
        full/=np.maximum(np.linalg.norm(full,axis=1,keepdims=True),1e-12)
        tries=[r for i,r in enumerate(tries,1) if float(full[0]@full[i])>=.90]
        if not tries:
            audit["subtree_status"]="whole_prompt_similarity_rejected";return source,audit
        verdicts=_nli_batch(nli,[(source,val) for val,_ in tries],entailment=.95,contradiction=.01)
        audit["subtree_pairs_checked"]+=len(tries)
        validated=[(val,n) for (val,n),yes in zip(tries,verdicts) if yes]
        if validated:
            best,n=min(validated,key=lambda x:(count(x[0]),len(x[0].encode())))
            audit.update(subtree_status="validated",subtree_accepted=n)
            return best,audit
        audit["subtree_status"]="whole_prompt_entailment_rejected"
    except Exception as exc:
        audit.update(subtree_status="fallback_original",subtree_error=type(exc).__name__)
    return source,audit
