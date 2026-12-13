"""Conservative correction policies; selected on calibration only."""
from intelligence_layer.config import LABELS

# Predeclared small search grid, shared by all labels.
POLICIES = [{'name':'v42_retained'}] + [
    {'name':f'a{a}_n{n}_s{s}_r{r}', 'action':a, 'negative':n,
     'scope':s, 'replace':r}
    for a in (.90,.95,.98) for n in (.90,.95,.98)
    for s in (False,True) for r in (False,True)]

def accepted(e, policy):
    i = e.get('intent_index')
    if i is None:
        return False
    score = e['action_score']
    agreement = e['object_agreement'] and e['object_score'] >= .80
    if e['role']=='requested':
        return score >= policy['action'] and (e['structure'] in {'action','question'} or agreement)
    if e['role']=='prohibited':
        if e['structure']=='scope':
            return policy['scope'] and agreement and score >= max(.95,policy['negative'])
        if e['structure'] in {'nominal','withdrawal'}:
            return score >= max(.95,policy['negative'])
        return e['structure']=='object' and agreement and score >= policy['negative']
    return False

def reconcile(base, v42, evidence, policy):
    original = list(v42)
    if policy['name']=='v42_retained':
        return original, []
    pos, neg = {}, {}
    for e in evidence:
        if not accepted(e,policy):
            continue
        dest = pos if e['role']=='requested' else neg
        i = e['intent_index']
        if i not in dest or dest[i]['action_score'] < e['action_score']:
            dest[i]=e
    conflicts = pos.keys() & neg.keys()
    final = original.copy()
    # Require strong evidence of multiple actions/objects, or recovery from
    # empty output, or a supported replacement of a prohibited output.
    units = {(e['sentence'],e['action_id']) for e in pos.values()}
    compositional = len(units)>=2 or len(pos)>=2
    blocked = {i for i in neg if i not in conflicts and original[i]}
    replacement = bool(blocked) and policy['replace']
    for i in pos:
        if i not in conflicts and (compositional or not any(original) or replacement):
            final[i]=1
    for i in blocked:
        # Scope restrictions additionally need learned full-prompt corroboration.
        if neg[i]['structure']=='scope' and base['state_probabilities'][i][2]<.20:
            continue
        final[i]=0
    if any(original) and not any(final):
        return original, []
    changes=[]
    for i,(a,b) in enumerate(zip(original,final)):
        if a!=b:
            e=(pos if b else neg)[i]
            changes.append({'intent':LABELS[i],'operation':'add' if b else 'remove','evidence':e['text'],'structure':e['structure'],'score':e['action_score']})
    return final,changes
