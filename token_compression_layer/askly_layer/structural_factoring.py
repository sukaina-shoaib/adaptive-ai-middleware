"""AST-guided shared structure factoring."""
from collections import defaultdict
from .tree99 import StructuralAST, WORD
from .neural_factoring import _within_model, _nli_batch
from .subtree_v106 import embeddings

class StructuralFactorer:

    def __init__(self, reducer):
        self.reducer = reducer
        self.count = reducer.counter.count

    def build_groups(self, source):
        tree = StructuralAST(source)
        groups = defaultdict(list)
        for block in tree.blocks():
            if block.kind != 'paragraph':
                continue
            for node in block.children:
                if node.kind != 'sentence':
                    continue
                text = source[node.start:node.end]
                words = list(WORD.finditer(text))
                for index in range(1, len(words) - 3):
                    boundary = words[index].start()
                    prefix = text[:boundary].strip()
                    suffix = text[boundary:].strip()
                    if not prefix or not suffix:
                        continue
                    groups[block.start, suffix].append((node.start, node.end, prefix))
        return groups

    def generate(self, source):
        import spacy
        from collections import defaultdict
        from functools import lru_cache
        if not hasattr(StructuralFactorer, '_parser'):
            StructuralFactorer._parser = spacy.load('en_core_web_sm')
        nlp = StructuralFactorer._parser
        tree = StructuralAST(source)
        candidates = []
        for block in tree.blocks():
            if block.kind != 'paragraph':
                continue
            groups = defaultdict(list)
            for node in block.children:
                if node.kind != 'sentence':
                    continue
                text = source[node.start:node.end]
                doc = nlp(text)
                roots = [token for token in doc if token.dep_ == 'ROOT']
                if len(roots) != 1:
                    continue
                root = roots[0]
                subjects = [token for token in root.children if token.dep_ == 'nsubj']
                if len(subjects) != 1:
                    continue
                subject = subjects[0]
                if subject.tag_ not in {'NN', 'NNP'}:
                    continue
                members = sorted(subject.subtree, key=lambda token: token.i)
                if any((token.dep_ in {'conj', 'cc', 'relcl', 'neg', 'poss'} for token in members)):
                    continue
                indices = [token.i for token in members]
                if indices != list(range(indices[0], indices[-1] + 1)):
                    continue
                start = members[0].idx
                end = members[-1].idx + len(members[-1].text)
                if text[:start].strip():
                    continue
                subject_text = text[start:end]
                predicate = text[end:].strip()
                modals = [token for token in root.children if token.dep_ == 'aux' and token.tag_ == 'MD']
                if not modals:
                    continue
                if not predicate.startswith(modals[0].text):
                    continue
                if any((token.dep_ == 'neg' for token in doc)):
                    continue
                if any((token.pos_ == 'PRON' for token in doc)):
                    continue
                groups[predicate].append((node.start, node.end, subject_text))
            for predicate, members in groups.items():
                members.sort()
                if len(members) < 2:
                    continue
                if any((source[a[1]:b[0]].strip() for a, b in zip(members, members[1:]))):
                    continue
                subjects = [member[2] for member in members]
                if len(set(subjects)) != len(subjects):
                    continue
                normalized = [subjects[0]]
                for subject in subjects[1:]:
                    parsed = nlp(subject)
                    if len(parsed) and parsed[0].pos_ == 'DET':
                        subject = subject[0].lower() + subject[1:]
                    normalized.append(subject)
                coordinated = ', '.join(normalized[:-1]) + ' and ' + normalized[-1]
                merged = coordinated + ' ' + predicate.split(' ', 1)[0] + ' each ' + predicate.split(' ', 1)[1]
                candidate = source[:members[0][0]] + merged + source[members[-1][1]:]
                gain = self.count(source) - self.count(candidate)
                if gain > 0 and len(candidate.encode()) < len(source.encode()):
                    candidates.append((gain, candidate))
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[:12]

    def compress(self, source):
        from collections import Counter
        import re
        from torch.nn import Identity
        import numpy as np
        from .neural_factoring import _labels
        candidates = self.generate(source)
        audit = {'structural_candidates': len(candidates), 'structural_accepted': 0, 'propositions_checked': 0, 'status': 'no_candidates'}
        if not candidates:
            return (source, audit)

        def normalize(text):
            return ' '.join(text.split()).casefold()

        def propositions(text):
            result = []
            for block in StructuralAST(text).blocks():
                if block.kind != 'paragraph':
                    result.append(normalize(text[block.start:block.end]))
                    continue
                for node in block.children:
                    sentence = text[node.start:node.end]
                    doc = self._parser(sentence)
                    roots = [t for t in doc if t.dep_ == 'ROOT']
                    if len(roots) != 1:
                        result.append(normalize(sentence))
                        continue
                    root = roots[0]
                    modals = [t for t in root.children if t.dep_ == 'aux' and t.tag_ == 'MD']
                    if len(modals) != 1:
                        result.append(normalize(sentence))
                        continue
                    modal = modals[0]
                    tail = sentence[modal.idx + len(modal.text):].strip()
                    if not tail.startswith('each '):
                        result.append(normalize(sentence))
                        continue
                    prefix = sentence[:modal.idx].strip()
                    predicate = tail[len('each '):]
                    subjects = re.split(',\\s*|\\s+and\\s+', prefix)
                    if len(subjects) < 2:
                        result.append(normalize(sentence))
                        continue
                    for subject in subjects:
                        subject = subject.strip()
                        if not subject:
                            raise ValueError('Empty subject')
                        result.append(normalize(subject + ' ' + modal.text + ' ' + predicate))
            return result
        try:
            mini, nli = self.reducer.models()
            ent, con = _labels(nli)
            original_props = propositions(source)
            for gain, candidate in candidates:
                candidate_props = propositions(candidate)
                if Counter(original_props) != Counter(candidate_props):
                    audit['status'] = 'structure_rejected'
                    continue
                if original_props != candidate_props:
                    audit['status'] = 'order_rejected'
                    continue
                if not (_within_model(mini, source) and _within_model(mini, candidate)):
                    continue
                vectors = embeddings(mini, [source, candidate])
                similarity = float(vectors[source] @ vectors[candidate])
                if similarity < 0.9:
                    audit['status'] = 'similarity_rejected'
                    continue
                original_nodes = [source[node.start:node.end] for block in StructuralAST(source).blocks() for node in block.children]
                compressed_nodes = [candidate[node.start:node.end] for block in StructuralAST(candidate).blocks() for node in block.children]
                pairs = []
                for sentence in compressed_nodes:
                    if normalize(sentence) in original_props:
                        continue
                    expanded = propositions(sentence)
                    if len(expanded) < 2:
                        pairs = []
                        break
                    for original_sentence in original_nodes:
                        if normalize(original_sentence) in expanded:
                            pairs.append((sentence, original_sentence))
                if not pairs:
                    audit['status'] = 'coverage_rejected'
                    continue
                if not all((_within_model(nli, a, b) for a, b in pairs)):
                    continue
                logits = np.asarray(nli.predict(pairs, activation_fn=Identity(), apply_softmax=False, show_progress_bar=False), dtype=float)
                probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
                probabilities /= probabilities.sum(axis=1, keepdims=True)
                audit['propositions_checked'] = len(pairs)
                if not np.isfinite(probabilities).all():
                    continue
                if not all((row[ent] >= 0.95 and row[con] <= 0.01 for row in probabilities)):
                    audit['status'] = 'entailment_rejected'
                    continue
                if self.count(candidate) >= self.count(source):
                    continue
                if len(candidate.encode()) >= len(source.encode()):
                    continue
                audit.update(structural_accepted=1, tokens_saved=gain, similarity=similarity, minimum_entailment=float(probabilities[:, ent].min()), maximum_contradiction=float(probabilities[:, con].max()), exact_proposition_coverage=True, status='structurally_validated')
                return (candidate, audit)
            if audit['status'] == 'no_candidates':
                audit['status'] = 'validation_rejected'
        except Exception as error:
            audit['status'] = 'fallback_original'
            audit['error'] = repr(error)
        return (source, audit)