"""Shared logical rules; no modality-specific vocabulary or fitted parameters."""
import math

# Fixed experimental thresholds. Do not tune on the reused holdout.
ACTION = .95
JOINT_ACTION = .80
JOINT_OBJECT = .90
NEGATIVE = .95
MARGIN = .08
SCOPE_BASE = .50

def scores(values):
    v = [float(x) for x in values]
    if len(v) != 5 or not all(math.isfinite(x) and 0 <= x <= 1 for x in v):
        raise ValueError('Invalid five-label scores')
    return v

def dominant(v, i, threshold):
    return v[i] >= threshold and v[i] - max(v[j] for j in range(5) if j != i) >= MARGIN

def supports(e, i, negative=False):
    a = scores(e['marginals'])
    obj = e.get('object_prediction')
    o = scores(obj['marginals']) if obj else [0.0] * 5
    structure = e['structure']
    # A noun-only cancellation/negation is one signal, not two independent votes.
    if structure in {'nominal', 'withdrawal'}:
        return negative and dominant(a, i, NEGATIVE)
    if structure == 'scope':
        return negative and dominant(a, i, NEGATIVE) and dominant(o, i, JOINT_OBJECT)
    if structure not in {'action', 'object', 'question'}:
        return False
    # Use marginal evidence rather than requiring a single-label vector.
    # Strong object support may resolve a mixed action prediction.
    joint = (e.get('object') and e.get('text') != e.get('object')
             and dominant(a, i, JOINT_ACTION) and dominant(o, i, JOINT_OBJECT))
    return bool(dominant(a, i, NEGATIVE if negative else ACTION) or joint)

def _reconcile_original(row):
    original = [int(x) for x in row['v42']]
    if len(original) != 5 or any(x not in (0, 1) for x in original):
        raise ValueError('Invalid V42 vector')
    if row.get('error'):
        return {'vector': original, 'changes': [], 'abstentions': ['Evidence processing failed']}
    evidence = row.get('evidence', [])
    positive, direct, scope = {}, {}, {}
    for e in evidence:
        role = e['role']
        if role not in {'requested', 'prohibited'}:
            continue
        dest = positive if role == 'requested' else scope if e['structure'] == 'scope' else direct
        for i in range(5):
            if supports(e, i, role == 'prohibited'):
                dest.setdefault(i, []).append(e)
    # Subordinate negative evidence can describe a method restriction.
    # Never allow it to cancel a supported requested output.
    neg = dict(direct)
    for i, items in scope.items():
        if i not in positive and float(row['base']['state_probabilities'][i][2]) >= SCOPE_BASE:
            neg.setdefault(i, items)
    conflicts = set(positive) & set(neg)
    abstentions = [f'Conflicting evidence for label {i}' for i in sorted(conflicts)]
    allowed = set(positive) - conflicts
    blocked = set(neg) - conflicts
    # Distinct action/object units support compositional additions. Repeated
    # phrases from a single action are not counted as separate deliverables.
    units = {(e['sentence'], e['action_id']) for i in allowed for e in positive[i]}
    multi = len(units) >= 2 or len(allowed) >= 2
    replacement = any(original[i] and i in direct for i in blocked)
    final = original.copy()
    if multi or not any(original) or replacement:
        for i in allowed:
            final[i] = 1
    for i in blocked:
        final[i] = 0
    # Preserve the nonempty baseline if evidence cannot support a replacement.
    if any(original) and not any(final):
        return {'vector': original, 'changes': [], 'abstentions': abstentions + ['All-output removal withheld']}
    changes = []
    for i, (a, b) in enumerate(zip(original, final)):
        if a != b:
            items = (positive if b else neg)[i]
            e = max(items, key=lambda x: x['marginals'][i])
            changes.append({'label_index': i, 'operation': 'add' if b else 'remove',
                            'phrase': e['text'], 'structure': e['structure'],
                            'score': float(e['marginals'][i])})
    return {'vector': final, 'changes': changes, 'abstentions': abstentions}

# Preserve strong full-prompt prohibition evidence when a rule adds a label.
PROHIBITION_GUARD = .95

def reconcile(row):
    result = _reconcile_original(row)
    if row.get('error'):
        return result
    base = row['base']
    initial = base['vector']
    states = base['state_probabilities']
    if len(initial) != 5 or any(x not in (0, 1) for x in initial) or len(states) != 5:
        raise ValueError('Invalid baseline evidence')
    for state in states:
        if len(state) != 3 or not all(math.isfinite(float(x)) and 0 <= float(x) <= 1 for x in state):
            raise ValueError('Invalid state probabilities')
    final = result['vector'].copy()
    changes = list(result['changes'])
    abstentions = list(result['abstentions'])
    for i in range(5):
        score = float(states[i][2])
        if initial[i] == 0 and final[i] == 1 and score >= PROHIBITION_GUARD:
            final[i] = 0
            changes = [c for c in changes if c['label_index'] != i]
            if row['v42'][i] == 1:
                changes.append({'label_index': i, 'operation': 'remove',
                                'phrase': row.get('prompt', ''),
                                'structure': 'prohibition_guard', 'score': score})
            abstentions.append(f'Prohibition guard blocked label {i}: {score:.6f}')
    return {'vector': final, 'changes': changes, 'abstentions': abstentions}
