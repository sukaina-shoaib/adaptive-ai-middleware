
import re
import os
import json
import urllib.request

from functools import lru_cache


EXTERNAL_REFERENCE = re.compile(
    r"\b(?:previous|earlier|above|aforementioned|attached)\b"
    r"|\b(?:i|we|you)\s+(?:uploaded|attached|sent|shared|provided)\b"
    r"|\b(?:this|that|the|my|your)\s+"
    r"(?:uploaded\s+|attached\s+)?"
    r"(?:pdf|document|file|report|presentation|image|answer|response)\b"
    r"|\b\w+\.(?:pdf|docx?|pptx?|xlsx?|txt|png|jpe?g)\b",
    re.IGNORECASE
)


@lru_cache(maxsize=256)
def semantic_scores(query, candidates):

    url = os.environ.get(
        "ASKLY_SEMANTIC_URL",
        "http://127.0.0.1:8002/v1/internal/semantic-similarity"
    )

    request = urllib.request.Request(
        url,
        data=json.dumps({
            "query": query,
            "candidates": list(candidates)
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(
        request, timeout=120
    ) as response:

        result = json.loads(response.read())

    scores = result["scores"]

    if len(scores) != len(candidates):
        raise ValueError("Invalid semantic response")

    return tuple(float(score) for score in scores)


class ReferenceResolver:

    def __init__(self, models):
        self.models = models

    def noun_candidates(self, doc, position):

        return [
            token for token in doc
            if token.i < position
            and token.pos_ in {"NOUN", "PROPN"}
            and token.dep_ not in {"compound", "amod"}
        ]

    def resolve_pronoun(self, token, doc):

        candidates = self.noun_candidates(doc, token.i)

        if not candidates:
            return False

        number = token.morph.get("Number")

        if not number:
            return False

        for candidate in reversed(candidates):

            candidate_number = candidate.morph.get("Number")

            if set(number).intersection(candidate_number):
                return True

            coordinated = [
                child for child in candidate.children
                if child.dep_ == "conj"
                and child.pos_ in {"NOUN", "PROPN"}
            ]

            if coordinated and "Plur" in number:
                return True

        return False

    def resolve_demonstrative(self, token, doc):

        target = token.head

        candidates = self.noun_candidates(
            doc, token.sent.start
        )

        if not candidates:
            return False

        for candidate in candidates:

            if candidate.lemma_.lower() == target.lemma_.lower():
                return True

        earlier_sentences = [
            sentence for sentence in doc.sents
            if sentence.end <= token.sent.start
        ][-3:]

        phrases = []

        for sentence in reversed(earlier_sentences):

            phrases.append(sentence.text.strip())

            for chunk in doc.noun_chunks:

                if (
                    chunk.start >= sentence.start
                    and chunk.end <= sentence.end
                ):
                    phrases.append(chunk.text.strip())

        phrases = tuple(dict.fromkeys(
            phrase for phrase in phrases if phrase
        ))[:32]

        if not phrases:
            return False

        try:

            noun_scores = semantic_scores(
                target.text, phrases
            )

            sentence_scores = semantic_scores(
                token.sent.text, phrases
            )

        except Exception as error:

            print("SEMANTIC SERVICE UNAVAILABLE:", error)
            return False

        ranked = sorted(
            [
                (
                    phrase,
                    0.7 * noun + 0.3 * context,
                    noun,
                    context
                )
                for phrase, noun, context in zip(
                    phrases,
                    noun_scores,
                    sentence_scores
                )
            ],
            key=lambda item: item[1],
            reverse=True
        )

        best_phrase, score, noun, context = ranked[0]

        accepted = (
            score >= 0.30
            and noun >= 0.25
            and context >= 0.20
        )

        print(
            "REFERENCE:", target.text,
            "| Antecedent:", best_phrase,
            "| Score:", round(score, 4),
            "| Accepted:", accepted
        )

        return accepted

    def introductory_statement(self, sentence):

        root = sentence.root

        subject = next(
            (
                child for child in root.children
                if child.dep_ in {"nsubj", "nsubjpass"}
            ),
            None
        )

        if subject is None:
            return False

        if not (
            subject.pos_ == "PRON"
            and "1" in subject.morph.get("Person")
            and root.pos_ in {"VERB", "AUX"}
        ):
            return False

        if EXTERNAL_REFERENCE.search(sentence.text):
            return False

        content = [
            token for token in sentence
            if token.pos_ in {"NOUN", "PROPN"}
        ]

        if not content:
            return False

        for token in sentence:

            if (
                token.tag_ in {"PRP", "PRP$"}
                and "3" in token.morph.get("Person")
            ):

                if not self.resolve_pronoun(
                    token, sentence.doc
                ):
                    return False

        return True

    def generic_document_description(self, doc):

        artifacts = [
            token for token in doc
            if token.lemma_.lower() in {
                "document", "file", "image",
                "pdf", "presentation", "report"
            }
        ]

        if not artifacts:
            return False

        for artifact in artifacts:

            if any(
                child.dep_ in {"det", "poss"}
                and (
                    child.tag_ == "PRP$"
                    or child.lemma_.lower() in {
                        "the", "this", "that",
                        "these", "those"
                    }
                )
                for child in artifact.children
            ):
                return False

            governing_verb = next(
                (
                    ancestor
                    for ancestor in artifact.ancestors
                    if ancestor.pos_ == "VERB"
                ),
                None
            )

            if governing_verb is None:
                return False

            if not any(
                child.dep_ in {"nsubj", "nsubjpass"}
                for child in governing_verb.children
            ):
                return False

        return True

    def resolve(self, doc):

        for token in doc:

            if (
                token.dep_ == "det"
                and token.lemma_.lower() in {
                    "this", "that", "these", "those"
                }
                and token.head.pos_ in {"NOUN", "PROPN"}
            ):

                if not self.resolve_demonstrative(token, doc):
                    return False

            elif (
                token.tag_ in {"PRP", "PRP$"}
                and "3" in token.morph.get("Person")
            ):

                if not self.resolve_pronoun(token, doc):
                    return False

        return True


class StandaloneContextV107:

    def __init__(self, selector, models):

        self.selector = selector
        self.models = models
        self.resolver = ReferenceResolver(models)

    def select(self, memory, prompt, reference_ids=None):

        decision = self.selector.select(
            memory, prompt, reference_ids
        )

        if reference_ids is not None:
            return decision

        if decision.get("status") != "clarify":
            return decision

        if not isinstance(prompt, str):
            return decision

        if EXTERNAL_REFERENCE.search(prompt):
            return decision

        try:

            doc = self.models.library.parse(prompt)

            sentences = list(doc.sents)

            if not sentences:
                return decision

            from context_manager_v8 import ConversationMemory

            empty = ConversationMemory(
                self.models,
                "candidate-e-analysis"
            )

            has_independent_task = False

            for sentence in sentences:

                local = self.selector.select(
                    empty, sentence.text
                )

                if local.get("status") == "independent":

                    has_independent_task = True
                    continue

                if self.resolver.generic_document_description(
                    sentence
                ):

                    has_independent_task = True
                    continue

                if self.resolver.introductory_statement(
                    sentence
                ):
                    continue

                analysis = local.get("analysis", {})

                if (
                    analysis.get("retrospective")
                    or analysis.get("doc_ref")
                ):
                    return decision

                if local.get("reason") != (
                    "No earlier reference available"
                ):
                    return decision

                references = [
                    token for token in sentence
                    if (
                        token.tag_ in {"PRP", "PRP$"}
                        and "3" in token.morph.get("Person")
                    )
                    or (
                        token.dep_ == "det"
                        and token.lemma_.lower() in {
                            "this", "that", "these", "those"
                        }
                    )
                ]

                if not references:
                    return decision

                for token in references:

                    if token.dep_ == "det":

                        if not self.resolver.resolve_demonstrative(
                            token, doc
                        ):
                            return decision

                    else:

                        if not self.resolver.resolve_pronoun(
                            token, doc
                        ):
                            return decision

            if not has_independent_task:
                return decision

            return dict(
                decision,
                status="independent",
                selected=[],
                payload=[],
                context_tokens=0,
                reason="Self-contained request with resolved internal references",
                hybrid_rule="candidate_e"
            )

        except Exception as error:

            print("CANDIDATE E FALLBACK:", repr(error))

            return decision


def install_standalone_context_v107(coordinator):

    if not isinstance(
        coordinator.selector,
        StandaloneContextV107
    ):

        coordinator.selector = StandaloneContextV107(
            coordinator.selector,
            coordinator.models
        )

    return coordinator
