"""Block AST + List/Map factoring, assisted by MiniLM / DeBERTa when needed.

Exact repeats need no inference. Near-repeat candidates use bounded retrieval
and direct bidirectional NLI against the chosen representative. No text is
generated, summarized or dropped silently; each reference stays at its original
source position. Neural equivalence is probabilistic, not a proof.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from time import perf_counter
import re

from .markdown_ast import ProseBlock, prose_blocks
from .tokenizer import TokenCounter

PAGE = re.compile(r"^(?:## )?(Page|Slide) ([1-9][0-9]*):?\s*$")
NUMBER = re.compile(r"(?<!\w)[+-]?(?:\d+(?:[.,]\d+)*)%?(?!\w)")


@dataclass(frozen=True)
class NeuralResult:
    text: str
    pairs_checked: int = 0
    groups: int = 0
    lines_factored: int = 0
    status: str = "not_applicable"
    eligible_blocks: int = 0
    unique_blocks_embedded: int = 0
    retrieved_pairs: int = 0
    exact_groups: int = 0
    semantic_groups: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    exact_reference_roundtrip: bool = True
    elapsed_ms: float = 0.0
    max_similarity: float | None = None
    nli_directions: int = 0
    skipped_model_length: int = 0
    neural_sampling: bool = False
    token_delta_exact: int = 0
    exact_line_groups: int = 0
    validated_pairs: int = 0
    prompt_context_pairs_checked: int = 0
    prompt_pruned_instructions: int = 0
    rejection_counts: dict = field(default_factory=dict)


from threading import RLock
_MODEL_LOCK=RLock()

class _LockedModel:
    def __init__(self, model):
        self._model=model
    def __getattr__(self, name):
        return getattr(self._model,name)
    def encode(self,*args,**kwargs):
        with _MODEL_LOCK:
            return self._model.encode(*args,**kwargs)
    def predict(self,*args,**kwargs):
        with _MODEL_LOCK:
            return self._model.predict(*args,**kwargs)

def _models():
    with _MODEL_LOCK:
        return _load_models()

@lru_cache(maxsize=1)
def _load_models():
    from sentence_transformers import SentenceTransformer, CrossEncoder
    embedding = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    nli = CrossEncoder('cross-encoder/nli-deberta-v3-small')
    return _LockedModel(embedding), _LockedModel(nli)


def neural_status():
    try:
        import sentence_transformers  # noqa: F401
    except Exception as exc:
        return {'installed': False, 'reason': str(exc), 'default': True}
    return {'installed': True, 'reason': 'Models load lazily for eligible non-identical AST blocks', 'default': True}


def _candidates(text: str):
    """Compatibility diagnostic: line offsets and complete AST block values."""
    lines = text.splitlines(keepends=True)
    offsets = {0: 0}
    pos = 0
    for i, line in enumerate(lines):
        pos += len(line)
        offsets[pos] = i + 1
    from bisect import bisect_right
    starts = sorted(offsets)
    return lines, [(offsets[starts[bisect_right(starts, b.start)-1]], b.place, b.text)
                   for b in prose_blocks(text)]


def _signature(text: str):
    # Retain numerical values in order and explicit identifier-shaped words.
    identifiers = re.findall(r'\b\w*[A-Z0-9_]\w*\b', text)
    return (tuple(NUMBER.findall(text)), tuple(w for w in identifiers
             if any(c.isdigit() or c == '_' for c in w) or
             sum(c.isupper() for c in w) >= 2))


def _same_facts(a: str, b: str) -> bool:
    return _signature(a) == _signature(b)


def _labels(nli):
    config = getattr(getattr(nli, 'model', None), 'config', None) or getattr(nli, 'config', None)
    labels = getattr(config, 'id2label', {}) or {}
    mapped = {str(v).lower().strip(): int(k) for k, v in labels.items()}
    if not {'entailment', 'contradiction', 'neutral'} <= mapped.keys():
        raise ValueError('NLI label mapping is unavailable or not recognizable')
    if len(labels) != 3:
        raise ValueError('Expected a three-class NLI model')
    return mapped['entailment'], mapped['contradiction']


def _nli_batch(nli, pairs, entailment=0.95, contradiction=0.02):
    import numpy as np
    try:
        from torch.nn import Identity
        activation = Identity()
    except ImportError:
        # Lightweight test doubles do not need torch; real CrossEncoder does.
        activation = lambda value: value
    ent, con = _labels(nli)
    directed = [(a, b) for a, b in pairs] + [(b, a) for a, b in pairs]
    raw = nli.predict(directed, batch_size=16, show_progress_bar=False,
                      activation_fn=activation, apply_softmax=False)
    logits = np.asarray(raw, dtype=np.float64)
    if logits.shape != (len(directed), 3) or not np.isfinite(logits).all():
        raise ValueError('Invalid NLI score shape or non-finite scores')
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    good = (probs[:, ent] >= entailment) & (probs[:, con] <= contradiction)
    n = len(pairs)
    return (good[:n] & good[n:]).tolist()


def _equivalent(nli, a: str, b: str) -> bool:
    return bool(_nli_batch(nli, [(a,b)])[0])


def _within_model(model, text, pair=None):
    """Do not validate truncated content. Test doubles can omit a tokenizer."""
    tokenizer = getattr(model, 'tokenizer', None)
    if tokenizer is None:
        return True
    limit = getattr(model, 'max_seq_length', None) or getattr(model, 'max_length', None)
    tok_limit = getattr(tokenizer, 'model_max_length', None)
    limits = [v for v in (limit, tok_limit) if isinstance(v, int) and 0 < v < 1000000]
    if not limits:
        limit = 256
    else:
        limit = min(limits)
    encoded = tokenizer(text, text_pair=pair, truncation=False, add_special_tokens=True)
    return len(encoded['input_ids']) <= limit


def _context_text(block):
    return '\n'.join((*block.context, block.text))


def _render(markdown, blocks, groups, counter):
    """Tree span edit with exact reverse verification for literal references."""
    prefix = 'S'
    while re.search(r'\[' + prefix + r'\d+\]', markdown, re.I):
        prefix += 'S'
    intro = (f'Repeated document statements: a label [{prefix}1] followed by text defines '
             f'a shared text span; each standalone [{prefix}1] (and other numbered labels) '
             'repeats its corresponding statement at that position.\n\n')
    # Count local gains before materializing a complete candidate. Full input
    # cost is always checked afterwards, including the explanatory header.
    edits = []
    accepted = []
    for group_index, members in enumerate(sorted(groups, key=lambda g: g[0]), 1):
        members = sorted(members)
        first = blocks[members[0]]
        label = f'[{prefix}{group_index}]'
        replacements = [f'{label} — {first.literal}'] + [label for _ in members[1:]]
        before = sum(counter.count(blocks[k].literal) for k in members)
        after = sum(counter.count(v) for v in replacements)
        if before <= after:
            continue
        accepted.append(members)
        for k, replacement in zip(members, replacements):
            b = blocks[k]
            edits.append((b.start, b.end, replacement, b.literal))
    if not accepted:
        return markdown, [], True
    all_exact = all(all(blocks[k].literal == blocks[g[0]].literal for k in g) for g in accepted)
    if not all_exact:
        intro += 'NLI paraphrases may differ; canonical Markdown retains exact wording.\n\n'
    parts = [intro]
    reverse = []
    pos = 0
    output_pos = len(intro)
    for start, end, value, original in sorted(edits):
        if start < pos:
            raise AssertionError('Overlapping AST spans')
        chunk = markdown[pos:start]
        parts.extend((chunk, value))
        output_pos += len(chunk)
        reverse.append((output_pos, output_pos + len(value), original))
        output_pos += len(value)
        pos = end
    parts.append(markdown[pos:])
    candidate = ''.join(parts)
    # Reverse application is done in linear time, using original span literals.
    restored_parts = []
    pos = len(intro)
    for a, b, source in reverse:
        restored_parts.extend((candidate[pos:a], source))
        pos = b
    restored_parts.append(candidate[pos:])
    if ''.join(restored_parts) != markdown:
        raise AssertionError('AST span edit did not reconstruct source')
    if counter.count(candidate) >= counter.count(markdown):
        return markdown, [], True
    return candidate, accepted, all_exact


def factor_semantic_pages(markdown: str, *, counter: TokenCounter | None = None,
                          model_pair=None, max_nodes: int = 8192,
                          max_comparisons: int = 256, similarity: float = 0.80,
                          exact_only: bool = False, min_occurrences: int = 2,
                          page_only: bool = False, allow_semantic: bool = True,
                          allow_line_factors: bool = True, include_ocr: bool = False, ocr_paragraphs: bool = False) -> NeuralResult:
    if max_nodes < 1 or max_comparisons < 0 or not 0 <= similarity <= 1:
        raise ValueError('Invalid neural inference budget or similarity threshold')
    start = perf_counter()
    counter = counter or TokenCounter()
    before = counter.count(markdown)
    blocks = prose_blocks(markdown, include_ocr=include_ocr, ocr_paragraphs=ocr_paragraphs)
    if page_only:
        blocks = [b for b in blocks if b.place is not None]
    literal_map = defaultdict(list)
    for k, b in enumerate(blocks):
        literal_map[(b.kind, b.literal)].append(k)
    exact = [v for v in literal_map.values() if len(v) >= min_occurrences and
             (not page_only or len({blocks[k].place for k in v}) >= min_occurrences)]
    exact_text, exact_groups, _ = _render(markdown, blocks, exact, counter)
    count_exact = counter.count(exact_text)
    line_groups = []
    # Alternative exact List-ADT pass: intern repeated literal soft-wrapped
    # source lines *inside* eligible paragraphs. It does not treat fragments
    # as semantic statements or move them out of context.
    line_blocks = []
    if allow_line_factors:
        for block in blocks:
            if block.kind != 'paragraph':
                line_blocks.append(block)
                continue
            pos = block.start
            for line in block.literal.splitlines(keepends=True):
                literal = line.rstrip('\r\n')
                if literal and not literal[0].isspace() and any(c.isalpha() for c in literal):
                    line_blocks.append(ProseBlock(pos, pos + len(literal), literal, literal,
                                                  block.kind, block.context, block.place))
                pos += len(line)
        line_map = defaultdict(list)
        for k, block in enumerate(line_blocks):
            line_map[(block.kind, block.literal)].append(k)
        candidates = [v for v in line_map.values() if len(v) >= min_occurrences and
                      (not page_only or len({line_blocks[k].place for k in v}) >= min_occurrences)]
        line_text, line_groups, _ = _render(markdown, line_blocks, candidates, counter)
        if counter.count(line_text) < count_exact:
            exact_text, count_exact = line_text, counter.count(line_text)
        else:
            line_groups = []
    status = 'exact_only' if exact_only else 'no_eligible_semantic_pairs'
    embedded = retrieved = checked = directions = skipped = 0
    sampled = False
    best_similarity = None
    # One representative per literal; occurrence lists remain AST Map entries.
    # Neural retrieval only for plain blocks large enough to pay reference cost.
    reps = [v[0] for v in literal_map.values() if counter.count(blocks[v[0]].text) >= 8]
    # Pre-group by structural context and protected fact signature.
    buckets = defaultdict(list)
    for k in reps:
        b = blocks[k]
        buckets[(b.kind, b.context, _signature(b.text))].append(k)
    reps = sorted(k for v in buckets.values() if len(v) >= 2 for k in v)
    adjacency = defaultdict(set)

    if not exact_only and len(reps) >= 2:
        try:
            import numpy as np
            mini, nli = model_pair if model_pair is not None else _models()
            eligible = []
            for k in reps:
                if _within_model(mini, _context_text(blocks[k])):
                    eligible.append(k)
                else:
                    skipped += 1
            if len(eligible) > max_nodes:
                # Spread an explicit bounded inference budget over the document;
                # exact Map processing above still covers every AST block.
                indices = np.linspace(0, len(eligible) - 1, max_nodes, dtype=int)
                eligible = [eligible[i] for i in indices]
                sampled = True
            if len(eligible) >= 2:
                texts = [_context_text(blocks[k]) for k in eligible]
                embs = np.asarray(mini.encode(texts, batch_size=32, normalize_embeddings=True,
                                             show_progress_bar=False), dtype=np.float32)
                if embs.ndim != 2 or len(embs) != len(texts) or not np.isfinite(embs).all():
                    raise ValueError('Invalid MiniLM embeddings')
                norms = np.linalg.norm(embs, axis=1, keepdims=True)
                embs /= np.maximum(norms, 1e-12)
                embedded = len(eligible)
                # Mask by context/facts BEFORE top-k, not after. Store only
                # bounded nearest-neighbor edges and a 128-row score matrix.
                local_buckets = defaultdict(list)
                for i, k in enumerate(eligible):
                    b = blocks[k]
                    local_buckets[(b.kind, b.context, _signature(b.text))].append(i)
                edges = {}
                for indices in local_buckets.values():
                    if len(indices) < 2:
                        continue
                    matrix = embs[indices]
                    for begin in range(0, len(indices), 128):
                        scores = matrix[begin:begin+128] @ matrix.T
                        for row, vector in enumerate(scores):
                            i = begin + row
                            vector[i] = -2
                            local_max = float(vector.max())
                            best_similarity = local_max if best_similarity is None else max(best_similarity, local_max)
                            top = min(8, len(indices) - 1)
                            for j in np.argpartition(vector, -top)[-top:]:
                                if vector[j] < similarity:
                                    continue
                                a, b = sorted((eligible[indices[i]], eligible[indices[int(j)]]))
                                if blocks[a].text == blocks[b].text:
                                    continue
                                edges[(a, b)] = max(edges.get((a,b), -1), float(vector[j]))
                retrieved = len(edges)
                pairs = sorted(edges, key=lambda p: (-edges[p], p))
                # Validate selected direct edges only, never transitive clusters.
                batch = []
                for a, b in pairs:
                    if len(batch) >= max_comparisons:
                        break
                    x, y = _context_text(blocks[a]), _context_text(blocks[b])
                    if not (_within_model(nli, x, y) and _within_model(nli, y, x)):
                        skipped += 1
                        continue
                    batch.append((a, b, x, y))
                if batch:
                    _labels(nli)
                for i in range(0, len(batch), 16):
                    group = batch[i:i+16]
                    decisions = _nli_batch(nli, [(x,y) for _,_,x,y in group])
                    checked += len(group)
                    directions += 2 * len(group)
                    for (a, b, _, _), good in zip(group, decisions):
                        if good:
                            adjacency[a].add(b)
                            adjacency[b].add(a)
                status = 'no_validated_groups' if checked else 'no_similarity_candidates'
            else:
                status = 'no_untruncated_model_candidates'
        except Exception as exc:
            # A broken checkpoint, missing native dependency or offline download
            # never destroys document content; exact AST path is still available.
            adjacency.clear()
            status = 'neural_unavailable:' + type(exc).__name__ + ': ' + str(exc)[:160]

    validated_pairs = sum(map(len, adjacency.values())) // 2
    # A representative may only absorb direct validated neighbors. The earliest
    # occurrence is always the displayed representative; no union-find chaining.
    by_rep = {v[0]: v for v in literal_map.values()}
    merged = []
    used = set()
    if not allow_semantic:
        if adjacency:
            status = 'validated_pairs_not_applied_to_user_authored_text'
        adjacency.clear()
    for k in sorted(adjacency):
        if k in used:
            continue
        neighbors = sorted(j for j in adjacency[k] if j > k and j not in used)
        if neighbors:
            members = sorted(m for r in [k, *neighbors] for m in by_rep[r])
            merged.append(members)
            used.update([k, *neighbors])
    final, groups, exact_roundtrip = exact_text, (line_groups or exact_groups), True
    selected_line_groups = len(line_groups)
    semantic_groups = 0
    if merged:
        semantic_candidates = merged + [v for v in exact if v[0] not in used]
        proposed, proposed_groups, proposed_exact = _render(markdown, blocks, semantic_candidates, counter)
        proposed_semantic = sum(any(blocks[k].literal != blocks[g[0]].literal for k in g)
                                for g in proposed_groups)
        if proposed_semantic and counter.count(proposed) < count_exact:
            final, groups, exact_roundtrip = proposed, proposed_groups, proposed_exact
            semantic_groups = proposed_semantic
            selected_line_groups = 0
    exact_group_count = len(groups) - semantic_groups
    if validated_pairs and not semantic_groups and allow_semantic:
        status = 'validated_pairs_no_additional_net_saving'
    if semantic_groups:
        status = 'validated_candidate_semantics_not_proven'
    elif groups and status != 'exact_only':
        status = 'exact_repeats_selected; ' + status
    elif adjacency and not groups:
        status = 'no_net_token_saving'
    return NeuralResult(final, checked, len(groups), sum(len(g) for g in groups), status,
                        len(blocks), embedded, retrieved, exact_group_count, semantic_groups,
                        before, counter.count(final), exact_roundtrip,
                        round((perf_counter()-start)*1000, 2), best_similarity, directions,
                        skipped, sampled, before - count_exact, selected_line_groups, validated_pairs)
