
class TopicGuard:

    def __init__(self, selector, models):
        self.selector = selector
        self.library = models.library

    def select(self, memory, prompt, reference_ids=None):

        decision = self.selector.select(
            memory, prompt, reference_ids
        )

        # A direct reference to the preceding answer must not jump to an older topic.
        if reference_ids is None:
            from context_manager_v8.v6_core import RESET_FULL, EXCLUDE_MSG, EXCLUDE_DOC
            parsed = self.library.parse(prompt)
            analysis = decision.get("library_decision", {}).get("analysis", {})
            messages = [i for i in memory.order if memory.items[i].kind == "message"]
            if (messages and any(t.lemma_.lower() == "above" for t in parsed)
                    and not analysis.get("doc_refs") and not analysis.get("temporal")
                    and not RESET_FULL.search(prompt) and not EXCLUDE_MSG.search(prompt)
                    and not EXCLUDE_DOC.search(prompt)):
                return self.selector.select(memory, prompt, [messages[-1]])

        # When the existing NLP selector detects
        # a document reference but cannot resolve its file type.
        if reference_ids is None and decision.get("status") == "clarify":
            from pathlib import Path
            from context_manager_v8.v6_core import RESET_FULL, EXCLUDE_DOC
            a = decision.get("v6_decision", {}).get("analysis", {})
            b = decision.get("library_decision", {}).get("analysis", {})
            reason = decision.get("reason", "")
            docs = list(memory.uploads)
            if (len(docs) == 1 and not RESET_FULL.search(prompt)
                    and not EXCLUDE_DOC.search(prompt)
                    and (a.get("doc_ref") or b.get("doc_refs") or
                         reason == "No uploaded source of that type" or
                         (a.get("elliptical") and b.get("elliptical")
                          and not b.get("anchors") and not b.get("msg_refs")
                          and not any(memory.items[i].kind == "message" for i in memory.order)))
                    and reason in {"No uploaded source of that type",
                                   "No earlier reference available",
                                   "Specify the topic or choose an uploaded source",
                                   "Ambiguous antecedent"}):
                item = memory.items[docs[0]]
                # Pasted content has no reliable original file extension.
                if (Path(item.filename).name.startswith("pasted-text-")
                        or reason != "No uploaded source of that type"):
                    return self.selector.select(memory, prompt, docs)

        # Resolve an incomplete follow-up against the latest successful turn.
        if reference_ids is None and decision.get("status") == "clarify":
            from context_manager_v8.v6_core import RESET_FULL, EXCLUDE_MSG, EXCLUDE_DOC
            a = decision.get("v6_decision", {}).get("analysis", {})
            b = decision.get("library_decision", {}).get("analysis", {})
            messages = [i for i in memory.order if memory.items[i].kind == "message"]
            if (messages and a.get("elliptical") and b.get("elliptical")
                    and not b.get("anchors") and not a.get("doc_ref")
                    and not b.get("doc_refs") and not a.get("multiple")
                    and not RESET_FULL.search(prompt) and not EXCLUDE_MSG.search(prompt)
                    and not EXCLUDE_DOC.search(prompt)
                    and decision.get("reason") in {"Specify the topic or choose an uploaded source", "No matching prior answer", "No earlier reference available"}):
                return self.selector.select(memory, prompt, [messages[-1]])

        # Preserve explicit source selections.
        if reference_ids is not None:
            return decision

        if decision.get("hybrid_rule") != "conservative_v6_policy":
            return decision

        v6 = decision.get("v6_decision", {})
        v7 = decision.get("library_decision", {})

        a = v6.get("analysis", {})
        b = v7.get("analysis", {})

        # Only correct incomplete-request fallback decisions.
        if v6.get("reason") not in {
            "Specify the topic or choose an uploaded source",
            "Elliptical follow-up to recent turn"
        }:
            return decision

        # Preserve genuine historical references.
        reference_flags = (
            "doc_ref", "pronoun", "demonstrative",
            "temporal", "retrospective",
            "possessive_artifact", "definite_artifact",
            "multiple"
        )

        if any(a.get(flag) for flag in reference_flags):
            return decision

        if v7.get("status") != "independent":
            return decision

        if any(b.get(flag) for flag in (
            "doc_refs", "msg_refs", "pronouns",
            "temporal", "revision"
        )):
            return decision

        # Detect an explicitly introduced topic using spaCy.
        doc = self.library.parse(prompt)
        anchors = set(b.get("anchors", []))

        for token in doc:

            if (
                token.pos_ in {"NOUN", "PROPN"}
                and token.dep_ in {"pobj", "obj", "obl"}
                and token.head.pos_ == "ADP"
                and token.head.lemma_.lower() in {
                    "about", "on", "regarding", "concerning"
                }
                and self.library.lemma(token) in anchors
            ):
                return {
                    **v7,
                    "status": "independent",
                    "selected": [],
                    "payload": [],
                    "context_tokens": 0,
                    "reason": "Self-contained grammatical topic",
                    "hybrid_rule": "grammar_topic_guard",
                    "v6_decision": v6,
                    "library_decision": v7
                }

        return decision


def install_topic_guard(coordinator):
    if not isinstance(coordinator.selector, TopicGuard):
        coordinator.selector = TopicGuard(
            coordinator.selector,
            coordinator.models
        )

    return coordinator
