"""UD-based evidence extraction. No modality vocabulary is used."""
from .semantic_roles import SemanticRoleExtractor

# General speech-act operators, not output labels.
PREFERENCE = {'want', 'need', 'prefer', 'require', 'wish'}
MODALS = {'can', 'could', 'would', 'will', 'may'}
WITHDRAWAL = {'cancel', 'omit', 'skip', 'exclude', 'avoid'}
FOCUS = {'only', 'just', 'merely'}

class ContextualRoleExtractor(SemanticRoleExtractor):
    def first_person(self, tree, head):
        return any(tree.lemma(i) in {'i', 'we'}
                   for i in tree.children(head, {'nsubj'}))

    def polite(self, tree, head):
        return (any(tree.lemma(i) == 'you' for i in tree.children(head, {'nsubj'}))
                and any(tree.lemma(i) in MODALS for i in tree.children(head, {'aux'})))

    def request(self, tree, head):
        return (tree.is_imperative(head) or self.polite(tree, head)
                or (tree.lemma(head) in PREFERENCE and
                    (self.first_person(tree, head) or not tree.has_subject(head))))

    def negative(self, tree, head):
        return self.has_direct_negation(tree, head) or any(
            tree.lemma(i) in {'nt', "n't"} for i in tree.children(head, {'advmod'}))

    def actions(self, tree):
        # Only promote nested base-form conjuncts if their immediate parent
        # is a finite, explicitly subject-bearing clause. Do not promote
        # coordinated infinitives or participles inside a requested object.
        chosen = set()
        for root in tree.roots:
            for i in [root] + tree.children(root, {'parataxis'}):
                if self.request(tree, i):
                    chosen.add(i)
            for i in tree.subtree(root):
                if tree.base_relation(i) != 'conj' or not self.request(tree, i):
                    continue
                parent = tree.parent(i)
                if parent is None:
                    continue
                if tree.is_imperative(i) and tree.base_relation(parent) == 'ccomp' and tree.has_subject(parent) and tree.tag(parent) in {'VBZ','VBP','VBD'} and any(self.request(tree, a) for a in tree.roots):
                    chosen.add(i)
        changed = True
        while changed:
            old = set(chosen)
            for i in old:
                chosen.update(j for j in tree.children(i, {'conj','parataxis'}) if self.request(tree,j))
            changed = old != chosen
        return chosen

    def extract(self, trees):
        # Retain original evidence for reproducible V42; new extraction is
        # separate, so rejected original heuristics cannot silently change V42.
        result = []
        for tree in trees:
            actions = self.actions(tree)
            for head in sorted(actions):
                neg = self.negative(tree, head)
                withdrawal = tree.lemma(head) in WITHDRAWAL
                if neg and (withdrawal or self.has_additive_focus(tree,head)):
                    continue
                if not neg and self.is_alternative(tree, tree.coordinated_members(head)):
                    continue
                role = 'prohibited' if neg or withdrawal else 'requested'
                excluded = set(actions) - {head}
                for child in tree.children(head):
                    if (tree.base_relation(child) in {'cc','advcl','parataxis'} or self.is_negative_scope(tree,child)):
                        excluded.update(tree.subtree(child))
                    if neg and (self.is_negative_particle(tree,child) or tree.lemma(child) in {'nt',"n't"} or (tree.base_relation(child)=='aux' and tree.lemma(child)=='do')):
                        excluded.add(child)
                ids = tree.subtree(head, excluded_ids=excluded, excluded_relations={'acl','punct'})
                text = tree.phrase(ids)
                if text and not withdrawal:
                    result.append(self.evidence(tree,head,text,None,role,'action',head))
                objects = tree.direct_objects(head)
                if withdrawal:
                    # An oblique complement may identify the withdrawn item.
                    objects = tree.children(head,{'obl'}) or objects
                for obj in objects:
                    members = tree.coordinated_members(obj)
                    if role == 'requested' and self.is_alternative(tree,members):
                        continue
                    for member in members:
                        if tree.pos(member) not in {'NOUN','PROPN'}:
                            continue
                        phrase = self.object_phrase(tree,member)
                        if not phrase:
                            continue
                        member_role = 'prohibited' if self.has_negative_determiner(tree,member) else role
                        action_text = tree.lemma(head)+' '+phrase if not withdrawal else phrase
                        result.append(self.evidence(tree,member,action_text,phrase,member_role,'withdrawal' if withdrawal else 'object',head))
                if role == 'requested':
                    for child in tree.children(head):
                        if not self.is_negative_scope(tree,child):
                            continue
                        for scope in tree.coordinated_members(child):
                            phrase = self.scope_phrase(tree,scope)
                            objs = tree.direct_objects(scope)
                            obj = self.object_phrase(tree,objs[0]) if len(objs)==1 else phrase
                            if phrase:
                                result.append(self.evidence(tree,scope,phrase,obj,'prohibited','scope',head))
            # Independent nominal prohibitions and interrogatives.
            for root in tree.roots:
                candidates = [root]+tree.children(root,{'parataxis'})
                for i in candidates:
                    if tree.pos(i) in {'NOUN','PROPN'} and self.has_negative_determiner(tree,i):
                        for j in tree.coordinated_members(i):
                            phrase = self.object_phrase(tree,j)
                            if phrase:
                                result.append(self.evidence(tree,j,phrase,phrase,'prohibited','nominal',i))
                    elif i not in actions and any(tree.tag(j) in {'WP','WP$','WRB','WDT'} for j in tree.children(i)):
                        phrase = tree.phrase(tree.subtree(i,excluded_ids=actions,excluded_relations={'punct','cc','parataxis'}))
                        if phrase:
                            result.append(self.evidence(tree,i,phrase,None,'requested','question',i))
        unique = {}
        for e in result:
            unique[(e['sentence'],e['head_id'],e['role'],e['structure'],e['text'])] = e
        return list(unique.values())
