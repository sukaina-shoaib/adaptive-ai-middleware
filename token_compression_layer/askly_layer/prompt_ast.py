"""Prompt AST sentence nodes, ordered ADT spans and directly validated pruning.

Sentence boundaries are syntax boundaries only. No phrase dictionary, synonyms,
keyword deletion, paraphrase generation or learned model beyond MiniLM/DeBERTa.
A semantic reduction is probabilistic; original prompt always remains available.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from time import perf_counter
import re

from .markdown_ast import prose_blocks
from .neural_factoring import NeuralResult, _models, _nli_batch, _within_model, _signature
from .tokenizer import TokenCounter


@dataclass(frozen=True)
class InstructionNode:
    paragraph: int
    start: int
    end: int
    literal: str

    @property
    def text(self):
        return ' '.join(self.literal.split())


@dataclass(frozen=True)
class ParagraphNode:
    start: int
    end: int
    context: tuple[str, ...]
    children: tuple[InstructionNode, ...]


class PromptAST:
    """CommonMark paragraph AST refined into source-mapped instruction leaves."""

    def __init__(self, source: str):
        self.source = source
        self.paragraphs = []
        for block in prose_blocks(source):
            # Keep lists, headings, quotes, code, links and rich inline syntax intact.
            if block.kind not in {'paragraph', 'list_item'}:
                continue
            literal = block.literal
            boundaries = [0]
            # Sentence punctuation + whitespace + a capitalized new sentence.
            # Protect dotted technical identifiers and short abbreviations.
            for m in re.finditer(r'[.!?](?=\s+[^\W\d_])', literal):
                tail = literal[m.end():].lstrip()
                before = re.search(r'[^\W\d_]+$', literal[:m.start()])
                if not tail or not tail[0].isupper():
                    continue
                if m.group() == '.' and before and len(before.group()) <= 2:
                    continue
                # A period embedded in a URL or dotted identifier is not split.
                boundaries.append(m.end())
            boundaries.append(len(literal))
            children = []
            idx = len(self.paragraphs)
            for a,b in zip(boundaries,boundaries[1:]):
                part = literal[a:b]
                clean = part.strip()
                if not clean:
                    continue
                start = block.start+a+len(part)-len(part.lstrip())
                children.append(InstructionNode(idx,start,start+len(clean),clean))
            if children:
                self.paragraphs.append(ParagraphNode(block.start,block.end,block.context,tuple(children)))

    @property
    def nodes(self):
        return [node for para in self.paragraphs for node in para.children]

    def render_paragraph(self, paragraph: ParagraphNode, deleted: set[int]):
        keep = [n for n in paragraph.children if n.start not in deleted]
        if len(keep) == len(paragraph.children):
            return self.source[paragraph.start:paragraph.end]
        if not keep:
            raise ValueError('A prompt paragraph cannot be removed entirely')
        # Preserve unchanged instruction spans, using original whitespace
        # between consecutive retained instructions where it exists.
        parts = [keep[0].literal]
        for a,b in zip(keep,keep[1:]):
            gap = self.source[a.end:b.start]
            parts.extend((gap if gap.isspace() else ' ',b.literal))
        return ''.join(parts)

    def render(self, deleted: set[int]):
        parts = []
        cursor = 0
        for para in self.paragraphs:
            parts.append(self.source[cursor:para.start])
            parts.append(self.render_paragraph(para, deleted))
            cursor = para.end
        parts.append(self.source[cursor:])
        return ''.join(parts)


def _facts(value: str):
    # Structural fact guards: numeric values, identifiers, paths, quoted literals.
    # These are not linguistic synonym/negation or replacement dictionaries.
    return (_signature(value),
            tuple(re.findall(r'\S*[\\/@=]\S*|["“][^"”\n]+["”]', value)))


def _eligible(node):
    # Only complete, standalone sentence-shaped spans are considered for
    # removal. Labelled fields, quoted text and syntax-rich spans stay intact.
    return (node.literal[-1:] in '.!?'
            and len(node.text.split()) >= 3
            and not re.search(r'[:;\x00`\[\]{}"“”]',node.literal))


def factor_prompt(source: str, *, counter=None, model_pair=None,
                  max_nodes=384, max_pairs=48, similarity=0.72) -> NeuralResult:
    start = perf_counter()
    counter = counter or TokenCounter()
    tree = PromptAST(source)
    all_nodes = tree.nodes
    before = counter.count(source)
    # Ordered Map ADT: compare only siblings in the same paragraph scope;
    # identical wording in different scopes may carry distinct requirements.
    by_scope = defaultdict(list)
    for node in all_nodes:
        if _eligible(node):
            by_scope[(node.paragraph,_facts(node.text))].append(node)
    candidates = [n for group in by_scope.values() for n in group]
    sampled = len(candidates)>max_nodes
    candidates = candidates[:max_nodes]
    embedded = retrieved = checked = validated = context_checks = skipped = 0
    highest = None
    status = 'prompt_no_comparable_instruction_nodes'
    deleted = set()
    exact_removed = semantic_removed = 0
    rejection_counts = defaultdict(int)

    def result(text, status):
        return NeuralResult(text=text, pairs_checked=checked+context_checks,
                            groups=exact_removed+semantic_removed, lines_factored=len(deleted),
                            status=status, eligible_blocks=len(all_nodes),unique_blocks_embedded=embedded,
                            retrieved_pairs=retrieved,exact_groups=exact_removed,semantic_groups=semantic_removed,
                            tokens_before=before,tokens_after=counter.count(text),
                            exact_reference_roundtrip=not deleted,elapsed_ms=round((perf_counter()-start)*1000,2),
                            max_similarity=highest,nli_directions=2*(checked+context_checks),
                            skipped_model_length=skipped,neural_sampling=sampled,
                            validated_pairs=validated,prompt_context_pairs_checked=context_checks,
                            prompt_pruned_instructions=len(deleted), rejection_counts=dict(rejection_counts))

    # Structural common-subtree lift: when every plain paragraph ends in the
    # very same complete instruction, evaluate that shared original sentence
    # once before all paragraphs. No generated wording or glossary labels.
    # Require every paragraph to be covered and validate both scoped contexts
    # and the full untruncated prompt. Roll back on any failed check.
    paras=tree.paragraphs
    if 2<=len(paras)<=12 and all(len(p.children)>=2 and not p.context for p in paras):
        gaps=[source[:paras[0].start],source[paras[-1].end:]]
        gaps.extend(source[a.end:b.start] for a,b in zip(paras,paras[1:]))
        tails=[p.children[-1] for p in paras]
        if (all(not g.strip() for g in gaps) and all(_eligible(n) for n in tails)
                and len({n.text for n in tails})==1):
            trial={n.start for n in tails}
            shared=tails[0].text
            candidate=shared+'\n\n'+tree.render(trial).lstrip()
            if counter.count(candidate)<before:
                try:
                    import numpy as np
                    mini,nli=model_pair if model_pair is not None else _models()
                    if not _within_model(mini,shared):
                        return result(source,'prompt_shared_instruction_embedding_length_rollback')
                    vector=np.asarray(mini.encode([shared],batch_size=32,normalize_embeddings=True,show_progress_bar=False))
                    if vector.ndim!=2 or vector.shape[0]!=1 or not np.isfinite(vector).all():
                        raise ValueError('Invalid MiniLM shared subtree embedding')
                    embedded=1
                    retrieved=len(tails)-1
                    pairs=[(source[p.start:p.end],shared+'\n\n'+tree.render_paragraph(p,trial)) for p in paras]
                    pairs.append((source,candidate))
                    if not all(_within_model(nli,a,b) and _within_model(nli,b,a) for a,b in pairs):
                        skipped+=1
                        return result(source,'prompt_shared_instruction_length_rollback')
                    context_checks=len(pairs)
                    decisions=_nli_batch(nli,pairs)
                    if not all(decisions):
                        return result(source,'prompt_shared_instruction_validation_rejected')
                    deleted=trial
                    exact_removed=len(tails)-1
                    # Count only net removed occurrences; one remains as the
                    # explicit common subtree at the front of the prompt.
                    deleted.remove(tails[0].start)
                    return result(candidate,'prompt_shared_instruction_lift_validated_semantics_not_proven')
                except Exception as exc:
                    deleted.clear();exact_removed=semantic_removed=0
                    return result(source,'prompt_neural_unavailable:'+type(exc).__name__+': '+str(exc)[:140])
    if not candidates:
        return result(source,status)
    try:
        import numpy as np
        mini,nli = model_pair if model_pair is not None else _models()
        unique = list(dict.fromkeys(n.text for n in candidates))
        usable = [t for t in unique if _within_model(mini,t)]
        skipped += len(unique)-len(usable)
        if not usable:
            return result(source,'prompt_no_untruncated_embeddings')
        embs = np.asarray(mini.encode(usable,batch_size=32,normalize_embeddings=True,show_progress_bar=False),dtype=np.float32)
        if embs.ndim!=2 or len(embs)!=len(usable) or not np.isfinite(embs).all():
            raise ValueError('Invalid MiniLM embeddings')
        embs /= np.maximum(np.linalg.norm(embs,axis=1,keepdims=True),1e-12)
        embedded=len(usable)
        index={t:i for i,t in enumerate(usable)}
        edges=[]
        scopes=defaultdict(list)
        for n in candidates:
            if n.text in index:
                scopes[(n.paragraph,_facts(n.text))].append(n)
        for group in scopes.values():
            for i,a in enumerate(group):
                for b in group[i+1:]:
                    score=float(embs[index[a.text]] @ embs[index[b.text]])
                    highest=score if highest is None else max(highest,score)
                    if score>=similarity:
                        edges.append((score,a,b))
        edges.sort(key=lambda e:(-e[0],e[1].start,e[2].start))
        retrieved=len(edges)
        selected=[]
        for score,a,b in edges:
            if len(selected)>=max_pairs:
                break
            if not (_within_model(nli,a.text,b.text) and _within_model(nli,b.text,a.text)):
                skipped+=1
                continue
            selected.append((a,b))
        # Exact adjacent sibling duplicates have a structural witness; NLI
        # over a long repeated paragraph is not a reliable multiplicity test.
        for para in tree.paragraphs:
            for a,b in zip(para.children,para.children[1:]):
                if _eligible(a) and _eligible(b) and a.literal == b.literal:
                    trial = deleted | {b.start}
                    if counter.count(tree.render(trial)) < counter.count(tree.render(deleted)):
                        deleted=trial
                        exact_removed+=1
        if deleted:
            return result(tree.render(deleted),'prompt_exact_adjacent_ast_duplicates')
        if not selected:
            return result(source,'prompt_no_similarity_candidates')
        checked=len(selected)
        decisions=_nli_batch(nli,[(a.text,b.text) for a,b in selected])
        validated=sum(bool(x) for x in decisions)
        # Require a directly validated retained representative. Never chain
        # a -> b -> c. Only remove the later instruction to retain ordering.
        direct=[(a,b) for (a,b),yes in zip(selected,decisions) if yes]
        protected=set()
        for a,b in direct:
            if a.start in deleted or b.start in deleted or b.start in protected:
                continue
            para=tree.paragraphs[a.paragraph]
            original='\n'.join((*para.context,tree.render_paragraph(para,set())))
            # Explore both source-preserving subtree deletions, cheapest first.
            alternatives=[]
            for keep,drop in ((a,b),(b,a)):
                if drop.start in protected:
                    continue
                trial=deleted | {drop.start}
                cost=counter.count(tree.render(trial))
                if cost < counter.count(tree.render(deleted)):
                    alternatives.append((cost,drop.start,keep,drop,trial))
                else:
                    rejection_counts['no_token_gain']+=1
            for _,__,keep,drop,trial in sorted(alternatives,key=lambda x:(x[0],-x[1])):
                changed='\n'.join((*para.context,tree.render_paragraph(para,trial)))
                if not (_within_model(nli,original,changed) and _within_model(nli,changed,original)):
                    skipped+=1
                    rejection_counts['scope_length']+=1
                    continue
                if context_checks>=12:
                    rejection_counts['budget']+=1
                    break
                context_checks+=1
                if not _nli_batch(nli,[(original,changed)], entailment=0.90, contradiction=0.01)[0]:
                    rejection_counts['scope_nli']+=1
                    continue
                deleted=trial
                protected.add(keep.start)
                if a.text==b.text: exact_removed+=1
                else: semantic_removed+=1
                break
        if not deleted:
            return result(source,'prompt_no_validated_net_reduction')
        candidate=tree.render(deleted)
        # Final whole-prompt bidirectional NLI when it fits. For oversized
        # prompts, every affected paragraph was fully checked, not truncated.
        if _within_model(nli,source,candidate) and _within_model(nli,candidate,source):
            context_checks+=1
            if not _nli_batch(nli,[(source,candidate)], entailment=0.90, contradiction=0.01)[0]:
                deleted.clear(); exact_removed=semantic_removed=0
                return result(source,'prompt_whole_validation_rejected')
            status='prompt_validated_whole_and_scope_semantics_not_proven'
        else:
            # Strict policy: if global instruction equivalence cannot be
            # evaluated untruncated, preserve the entire original prompt.
            skipped+=1
            deleted.clear(); exact_removed=semantic_removed=0
            return result(source,'prompt_whole_validation_length_rollback')
        return result(candidate,status)
    except Exception as exc:
        deleted.clear(); exact_removed=semantic_removed=0
        return result(source,'prompt_neural_unavailable:'+type(exc).__name__+': '+str(exc)[:140])


def validate_optimized_prompt(original: str, optimized: str, *, model_pair=None):
    """Validate an upstream optimizer's entire output against the original.
    Return the original on uncertainty; the result is not a semantic proof.
    """
    info={'accepted':False,'minilm_similarity':None,'nli_pairs_checked':0}
    if original==optimized:
        return original,{**info,'accepted':True,'status':'identical'}
    if not original.strip() or not optimized.strip() or _facts(original)!=_facts(optimized):
        return original,{**info,'status':'empty_or_protected_facts_changed'}
    try:
        import numpy as np
        mini,nli=model_pair if model_pair is not None else _models()
        if not (_within_model(mini,original) and _within_model(mini,optimized)
                and _within_model(nli,original,optimized) and _within_model(nli,optimized,original)):
            return original,{**info,'status':'model_length_rollback'}
        vec=np.asarray(mini.encode([original,optimized],batch_size=2,normalize_embeddings=True,show_progress_bar=False),dtype=np.float32)
        if vec.ndim!=2 or len(vec)!=2 or not np.isfinite(vec).all():
            raise ValueError('Invalid MiniLM embeddings')
        vec/=np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-12)
        info['minilm_similarity']=float(vec[0]@vec[1])
        if info['minilm_similarity']<0.80:
            return original,{**info,'status':'low_similarity_rollback'}
        info['nli_pairs_checked']=1
        if not _nli_batch(nli,[(original,optimized)])[0]:
            return original,{**info,'status':'entailment_rejected'}
        return optimized,{**info,'accepted':True,'status':'validated_semantics_not_proven'}
    except Exception as exc:
        return original,{**info,'status':'neural_unavailable:'+type(exc).__name__}


def reduce_subtrees(source, *, counter=None, model_pair=None, include_ocr=False, max_candidates=64):
    """Extractive span-tree search; no vocabulary or replacement dictionary.

    List of word leaves, interval tree of contiguous subtrees, Map of unique
    candidates. Validate both directions on the complete affected context.
    """
    from dataclasses import replace
    counter = counter or TokenCounter()
    started = perf_counter()
    before = counter.count(source)
    base = NeuralResult(source, tokens_before=before, tokens_after=before)
    candidates = {}
    protected_rejections = 0
    blocks = prose_blocks(source, include_ocr=include_ocr)
    for block in blocks:
        if include_ocr and block.kind != 'ocr_line':
            continue
        if not include_ocr and block.kind not in {'paragraph','list_item'}:
            continue
        # Preserve syntax-rich blocks, numbers, quoted strings and identifiers.
        for match in re.finditer(r'[^.!?\n]+[.!?]?', block.literal):
            raw = match.group(); text = raw.strip()
            if len(text.split()) < 6 or re.search(r'[:;`\[\]{}<>"“”\\/@=]', text):
                continue
            words = list(re.finditer(r'\S+', text))
            offset = block.start + match.start() + len(raw)-len(raw.lstrip())
            # Enumerate contiguous leaf subtrees, preserving first and last
            # leaves and punctuation. No linguistic deletion rules.
            for width in (1,2,3,4):
                for i in range(1,len(words)-width):
                    a,b=words[i].start(),words[i+width].start()
                    removed=text[a:b]
                    if not re.fullmatch(r'[^\W\d_]+(?:\s+[^\W\d_]+)*\s+',removed):
                        continue
                    short=text[:a]+text[b:]
                    # Preserve every distinct lexical leaf in the same sentence.
                    # No stopword list or linguistic replacement dictionary.
                    leaves = lambda value: set(re.findall(r"[^\W_]+", value))
                    removed_words = removed.split()
                    previous = [w.group() for w in words[max(0,i-width):i]]
                    following = [w.group() for w in words[i+width:i+2*width]]
                    if leaves(text) != leaves(short) or removed_words not in (previous, following):
                        protected_rejections += 1
                        continue
                    if _facts(text)!=_facts(short) or counter.count(short)>=counter.count(text):
                        continue
                    candidate=source[:offset]+short+source[offset+len(text):]
                    if counter.count(candidate)<before:
                        candidates[candidate]=(text,short)
                    if len(candidates)>=max_candidates: break
                if len(candidates)>=max_candidates: break
            if len(candidates)>=max_candidates: break
        if len(candidates)>=max_candidates: break
    base=replace(base,eligible_blocks=len(blocks),retrieved_pairs=len(candidates),
                 rejection_counts={"unique_leaf_protected":protected_rejections})
    if not candidates: return replace(base,status='subtree_no_candidates')
    try:
        import numpy as np
        mini,nli=model_pair if model_pair is not None else _models()
        values=list(dict.fromkeys(t for pair in candidates.values() for t in pair))
        values=[t for t in values if _within_model(mini,t)]
        vec=np.asarray(mini.encode(values,batch_size=32,normalize_embeddings=True,show_progress_bar=False),dtype=float)
        if vec.ndim!=2 or len(vec)!=len(values) or not np.isfinite(vec).all(): raise ValueError('embedding shape')
        vec/=np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-12)
        index=dict(zip(values,vec)); ranked=[]
        for candidate,(a,b) in candidates.items():
            if a not in index or b not in index: continue
            sim=float(index[a]@index[b])
            if sim>=.85 and _within_model(nli,a,b) and _within_model(nli,b,a):
                ranked.append((before-counter.count(candidate),sim,candidate,a,b))
        ranked.sort(key=lambda x:(-x[0],-x[1],x[2])); ranked=ranked[:8]
        base=replace(base,unique_blocks_embedded=len(values),max_similarity=max((r[1] for r in ranked),default=None))
        if not ranked: return replace(base,status='subtree_no_ranked_candidates')
        decisions=_nli_batch(nli,[(r[3],r[4]) for r in ranked], entailment=0.90, contradiction=0.01); checks=len(ranked)
        for r,yes in zip(ranked,decisions):
            if not yes: continue
            candidate=r[2]
            if not include_ocr and not (_within_model(nli,source,candidate) and _within_model(nli,candidate,source)): continue
            if not include_ocr: checks+=1
            if include_ocr or _nli_batch(nli,[(source,candidate)], entailment=0.90, contradiction=0.01)[0]:
                return replace(base,elapsed_ms=(perf_counter()-started)*1000,text=candidate,status='subtree_validated_semantics_not_proven',groups=1,semantic_groups=1,lines_factored=1,pairs_checked=checks,nli_directions=2*checks,validated_pairs=sum(decisions),tokens_after=counter.count(candidate),exact_reference_roundtrip=False,prompt_pruned_instructions=0)
        return replace(base,elapsed_ms=(perf_counter()-started)*1000,status='subtree_validation_rejected',pairs_checked=checks,nli_directions=2*checks,validated_pairs=sum(decisions))
    except Exception as exc:
        return replace(base,status='subtree_unavailable:'+type(exc).__name__)
