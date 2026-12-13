from pathlib import Path

from .stanza_ort import Pipeline

ROOT = Path(__file__).resolve().parent

MODEL_DIR = (
    ROOT
    / "parser_models"
    / "sourcedrecall-parser-en-ewt"
)

class DependencyTree:

    def __init__(self, sentence, sentence_id):

        self.sentence_id = sentence_id

        self.words = {
            int(word.id): word
            for word in sentence.words
        }

        self.children_map = {
            word_id: []
            for word_id in self.words
        }

        self.roots = []

        for word_id, word in self.words.items():

            head = int(word.head)

            if head == 0:

                self.roots.append(word_id)

            elif head in self.children_map:

                self.children_map[head].append(
                    word_id
                )

        for children in self.children_map.values():

            children.sort()

    def get(self, word_id):

        return self.words[word_id]

    def relation(self, word_id):

        return str(
            self.get(word_id).deprel
        )

    def base_relation(self, word_id):

        return self.relation(word_id).split(":")[0]

    def lemma(self, word_id):

        word = self.get(word_id)

        return str(
            word.lemma or word.text
        ).lower()

    def pos(self, word_id):

        return str(self.get(word_id).upos)

    def tag(self, word_id):

        return str(self.get(word_id).xpos)

    def children(self, word_id, relations=None):

        children = self.children_map.get(
            word_id, []
        )

        if relations is None:

            return list(children)

        return [
            child
            for child in children
            if self.base_relation(child) in relations
        ]

    def parent(self, word_id):

        head = int(self.get(word_id).head)

        return head if head in self.words else None

    def subtree(
        self,
        word_id,
        excluded_relations=None,
        excluded_ids=None
    ):

        excluded_relations = set(
            excluded_relations or []
        )

        excluded_ids = set(
            excluded_ids or []
        )

        collected = set()

        def visit(current):

            if (
                current in collected
                or current in excluded_ids
            ):

                return

            collected.add(current)

            for child in self.children(current):

                if (
                    self.base_relation(child)
                    in excluded_relations
                ):

                    continue

                visit(child)

        visit(word_id)

        return sorted(collected)

    def phrase(self, word_ids):

        result = []

        for word_id in sorted(set(word_ids)):

            word = self.get(word_id)

            if word.upos == "PUNCT":

                continue

            result.append(str(word.text))

        return " ".join(result).strip()

    def direct_objects(self, word_id):

        return self.children(
            word_id,
            {"obj"}
        )

    def coordinated_members(self, word_id):

        members = [word_id]

        for child in self.children(
            word_id, {"conj"}
        ):

            members.extend(
                self.coordinated_members(child)
            )

        return sorted(set(members))

    def has_subject(self, word_id):

        return bool(
            self.children(
                word_id,
                {"nsubj", "csubj"}
            )
        )

    def is_imperative(self, word_id):

        return (
            self.pos(word_id) == "VERB"
            and self.tag(word_id) == "VB"
            and not self.has_subject(word_id)
        )

    def dependency_rows(self):

        result = []

        for word_id, word in self.words.items():

            parent = self.parent(word_id)

            result.append({

                "sentence": self.sentence_id,

                "id": word_id,

                "text": str(word.text),

                "lemma": self.lemma(word_id),

                "pos": self.pos(word_id),

                "tag": self.tag(word_id),

                "dependency": self.relation(word_id),

                "head": (

                    self.get(parent).text

                    if parent is not None

                    else "ROOT"

                )

            })

        return result

class DependencyAnalyzer:

    def __init__(self):

        if not MODEL_DIR.is_dir():

            raise FileNotFoundError(
                f"Parser models missing: {MODEL_DIR}"
            )

        self.parser = Pipeline(

            MODEL_DIR,

            threads=1,

            resolve_head_constraints=False

        )

        print(
            "ONNX dependency parser loaded."
        )

    def analyze(self, prompt):

        if not isinstance(prompt, str):

            raise TypeError(
                "Prompt must be a string."
            )

        document = self.parser(prompt)

        trees = [

            DependencyTree(sentence, index)

            for index, sentence in enumerate(

                document.sentences,

                start=1

            )

        ]

        dependencies = []

        for tree in trees:

            dependencies.extend(
                tree.dependency_rows()
            )

        return {

            "trees": trees,

            "dependencies": dependencies

        }
