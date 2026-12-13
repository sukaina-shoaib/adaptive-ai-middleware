# General linguistic operators.
# No modality-specific keywords.

NEGATIVE_PARTICLES = {
    "not",
    "never"
}

NEGATIVE_MARKERS = {
    "without"
}

NEGATIVE_DETERMINERS = {
    "no",
    "neither"
}

ALTERNATIVE_COORDINATORS = {
    "or",
    "nor"
}

# Limited lexical operators expressing
# omission or cancellation of an action.

WITHDRAWAL_OPERATORS = {
    "cancel",
    "omit",
    "skip",
    "exclude",
    "avoid"
}

ADDITIVE_FOCUS = {
    "only",
    "just",
    "merely"
}

OBJECT_EXCLUSIONS = {
    "conj",
    "cc",
    "punct",
    "acl",
    "advcl",
    "appos"
}

class SemanticRoleExtractor:

    def is_negative_particle(
        self,
        tree,
        word_id
    ):

        word = tree.get(word_id)

        features = str(
            getattr(word, "feats", "") or ""
        )

        return (

            tree.lemma(word_id)
            in NEGATIVE_PARTICLES

            or "Polarity=Neg" in features

        )

    def has_direct_negation(
        self,
        tree,
        action
    ):

        for child in tree.children(
            action,
            {"advmod", "aux"}
        ):

            if self.is_negative_particle(
                tree,
                child
            ):

                return True

            for nested in tree.children(child):

                if self.is_negative_particle(
                    tree,
                    nested
                ):

                    return True

        return False

    def has_additive_focus(
        self,
        tree,
        action
    ):

        for child in tree.children(action):

            if tree.lemma(child) in ADDITIVE_FOCUS:

                return True

            for nested in tree.children(child):

                if (
                    tree.lemma(nested)
                    in ADDITIVE_FOCUS
                ):

                    return True

        return False

    def has_negative_determiner(
        self,
        tree,
        object_id
    ):

        return any(

            tree.lemma(child)
            in NEGATIVE_DETERMINERS

            for child in tree.children(
                object_id,
                {"det"}
            )

        )

    def is_alternative(
        self,
        tree,
        word_ids
    ):

        return any(

            tree.lemma(child)
            in ALTERNATIVE_COORDINATORS

            for member in word_ids

            for child in tree.children(
                member,
                {"cc"}
            )

        )

    def independent_actions(self, tree):

        actions = []

        for root in tree.roots:

            if not tree.is_imperative(root):

                continue

            members = tree.coordinated_members(
                root
            )

            for member in members:

                if tree.is_imperative(member):

                    actions.append(member)

            for child in tree.children(
                root,
                {"parataxis"}
            ):

                if tree.is_imperative(child):

                    actions.append(child)

        return sorted(set(actions))

    def object_ids(
        self,
        tree,
        object_id
    ):

        return tree.subtree(

            object_id,

            excluded_relations=OBJECT_EXCLUSIONS

        )

    def object_phrase(
        self,
        tree,
        object_id
    ):

        ids = self.object_ids(
            tree,
            object_id
        )

        ids = [

            word_id

            for word_id in ids

            if not (

                tree.base_relation(word_id) == "det"

                and tree.lemma(word_id)

                in NEGATIVE_DETERMINERS

            )

        ]

        return tree.phrase(ids)

    def clean_action(
        self,
        tree,
        action
    ):

        excluded = set()

        for child in tree.children(action):

            relation = tree.base_relation(child)

            if relation in {

                "conj",

                "cc",

                "parataxis",

                "advcl",

                "punct"

            }:

                excluded.update(
                    tree.subtree(child)
                )

            elif self.is_negative_particle(
                tree, child
            ):

                excluded.add(child)

            elif (

                relation == "aux"

                and tree.lemma(child) == "do"

            ):

                excluded.update(
                    tree.subtree(child)
                )

            elif self.is_negative_scope(
                tree, child
            ):

                excluded.update(
                    tree.subtree(child)
                )

        ids = tree.subtree(

            action,

            excluded_ids=excluded,

            excluded_relations={

                "acl",

                "punct"

            }

        )

        return tree.phrase(ids)

    def is_negative_scope(
        self,
        tree,
        word_id
    ):

        relation = tree.base_relation(
            word_id
        )

        if relation not in {
            "obl",
            "advcl",
            "nmod"
        }:

            return False

        return any(

            tree.lemma(child)
            in NEGATIVE_MARKERS

            for child in tree.children(
                word_id,
                {"case", "mark"}
            )

        )

    def scope_phrase(
        self,
        tree,
        scope_id
    ):

        excluded = set()

        for child in tree.children(
            scope_id,
            {"case", "mark"}
        ):

            if (
                tree.lemma(child)
                in NEGATIVE_MARKERS
            ):

                excluded.update(
                    tree.subtree(child)
                )

        ids = tree.subtree(

            scope_id,

            excluded_ids=excluded,

            excluded_relations={

                "conj",

                "cc",

                "punct"

            }

        )

        return tree.phrase(ids)

    def evidence(
        self,
        tree,
        head,
        text,
        object_text,
        role,
        structure,
        action=None
    ):

        return {

            "sentence": tree.sentence_id,

            "head_id": int(head),

            "action_id": (

                int(action)

                if action is not None

                else None

            ),

            "text": text.strip(),

            "object": object_text,

            "role": role,

            "structure": structure,

            "head_word": str(

                tree.get(head).text

            ),

            "relation": tree.relation(head)

        }

    def extract_action_objects(
        self,
        tree,
        action,
        role
    ):

        result = []

        objects = tree.direct_objects(action)

        for object_id in objects:

            members = tree.coordinated_members(
                object_id
            )

            if self.is_alternative(tree, members):

                continue

            for member in members:

                if tree.pos(member) not in {

                    "NOUN",

                    "PROPN",

                    "PRON"

                }:

                    continue

                object_text = self.object_phrase(
                    tree, member
                )

                if not object_text:

                    continue

                member_role = role

                if self.has_negative_determiner(
                    tree, member
                ):

                    member_role = "prohibited"

                if tree.lemma(action) in (
                    WITHDRAWAL_OPERATORS
                ):

                    # Classify the withdrawn object,
                    # not the withdrawal command.

                    text = object_text

                else:

                    text = (

                        tree.lemma(action)

                        + " "

                        + object_text

                    )

                result.append(

                    self.evidence(

                        tree,

                        member,

                        text,

                        object_text,

                        member_role,

                        (

                            "coordinated_object"

                            if len(members) > 1

                            else "direct_object"

                        ),

                        action=action

                    )

                )

        return result

    def extract_scopes(
        self,
        tree,
        action
    ):

        result = []

        for child in tree.children(action):

            if not self.is_negative_scope(
                tree,
                child
            ):

                continue

            scope = self.scope_phrase(
                tree, child
            )

            if not scope:

                continue

            objects = tree.direct_objects(child)

            if len(objects) == 1:

                object_text = self.object_phrase(

                    tree,

                    objects[0]

                )

            else:

                object_text = scope

            result.append(

                self.evidence(

                    tree,

                    child,

                    scope,

                    object_text,

                    "prohibited",

                    "negative_scope",

                    action=action

                )

            )

        return result

    def extract_embedded_content(
        self,
        tree,
        action
    ):

        result = []

        descendants = tree.subtree(

            action,

            excluded_relations={

                "conj",

                "parataxis"

            }

        )

        for child in descendants:

            if child == action:

                continue

            relation = tree.base_relation(child)

            if relation not in {
                "acl",
                "advcl"
            }:

                continue

            if tree.pos(child) != "VERB":

                continue

            if self.is_negative_scope(
                tree, child
            ):

                continue

            # Subordinate clauses are not necessarily
            # separate requested outputs.

            text = tree.phrase(

                tree.subtree(

                    child,

                    excluded_relations={

                        "conj",

                        "punct"

                    }

                )

            )

            objects = tree.direct_objects(child)

            object_text = (

                self.object_phrase(
                    tree, objects[0]
                )

                if len(objects) == 1

                else None

            )

            if text:

                result.append(

                    self.evidence(

                        tree,

                        child,

                        text,

                        object_text,

                        "referenced",

                        "embedded_action",

                        action=action

                    )

                )

        return result

    def extract_completed_actions(
        self,
        tree
    ):

        result = []

        for root in tree.roots:

            if tree.pos(root) != "VERB":

                continue

            if tree.tag(root) not in {
                "VBD", "VBN"
            }:

                continue

            if not tree.has_subject(root):

                continue

            # Restrict to first-person declarative
            # statements about past/completed work.

            subjects = tree.children(
                root,
                {"nsubj"}
            )

            first_person = any(

                tree.lemma(subject) in {
                    "i", "we"
                }

                for subject in subjects

            )

            if not first_person:

                continue

            if self.has_direct_negation(
                tree, root
            ):

                continue

            for object_id in tree.direct_objects(
                root
            ):

                object_text = self.object_phrase(
                    tree,
                    object_id
                )

                if not object_text:

                    continue

                result.append(

                    self.evidence(

                        tree,

                        object_id,

                        tree.lemma(root)

                        + " "

                        + object_text,

                        object_text,

                        "referenced",

                        "completed_action",

                        action=root

                    )

                )

        return result

    def extract(self, trees):

        evidence = []

        for tree in trees:

            evidence.extend(

                self.extract_completed_actions(
                    tree
                )

            )

            actions = self.independent_actions(
                tree
            )

            if self.is_alternative(tree, actions):

                continue

            for action in actions:

                negated = self.has_direct_negation(

                    tree,

                    action

                )

                withdrawal = (

                    tree.lemma(action)

                    in WITHDRAWAL_OPERATORS

                )

                if (

                    negated

                    and (

                        withdrawal

                        or self.has_additive_focus(
                            tree, action
                        )

                    )

                ):

                    # Avoid double-negation and
                    # additive-focus ambiguity.

                    continue

                role = (

                    "prohibited"

                    if negated or withdrawal

                    else "requested"

                )

                text = self.clean_action(
                    tree, action
                )

                if text and not withdrawal:

                    evidence.append(

                        self.evidence(

                            tree,

                            action,

                            text,

                            None,

                            role,

                            "independent_action",

                            action=action

                        )

                    )

                object_evidence = (

                    self.extract_action_objects(

                        tree,

                        action,

                        role

                    )

                )

                evidence.extend(object_evidence)

                if role == "requested":

                    evidence.extend(

                        self.extract_scopes(

                            tree,

                            action

                        )

                    )

                    evidence.extend(

                        self.extract_embedded_content(

                            tree,

                            action

                        )

                    )

        unique = {}

        for item in evidence:

            key = (

                item["sentence"],

                item["head_id"],

                item["role"],

                item["structure"],

                item["text"]

            )

            unique[key] = item

        return list(unique.values())
