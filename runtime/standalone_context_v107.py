# ASKLY_V107_STANDALONE_CONTEXT
# Narrow gateway-only correction. Frozen V8 and attachment ingestion stay intact.
import re

_EXTERNAL_SOURCE_V107 = re.compile(
    r"\b(?:above|below|earlier|previous|prior|last|original|same|attached|uploaded|provided|aforementioned)\s+"
    r"(?:(?:\w+)\s+){0,2}(?:answer|response|message|chat|conversation|prompt|document|file|pdf|image|slide|presentation|attachment|source|text|notes|code|example|report)\b"
    r"|\b(?:this|that|these|those|the)\s+(?:uploaded\s+|attached\s+)?"
    r"(?:pdf|document|attachment|file|image|slide|presentation|report|notes|answer|response|previous answer|earlier answer)\b"
    r"|\b(?:i|we|you)\s+(?:uploaded|attached|provided|sent|shared|mentioned|discussed|said|wrote)\b"
    r"|\b(?:as before|as above|from above|from earlier|continue where|same as before|what did i ask|what did you say)\b"
    r"|\b(?:\w[\w.-]*)\.(?:pdf|docx?|pptx?|xlsx?|txt|png|jpe?g|webp|csv)\b",
    re.IGNORECASE
)

def standalone_opening_v107(doc, first):
    """An explicitly introduced action/object with a lexical topic complement."""
    roots=[t for t in doc if t.dep_=="ROOT" and t.i>=first.start and t.i<first.end]
    if len(roots)!=1 or roots[0].pos_!="VERB":return False
    root=roots[0]
    for obj in root.children:
        if obj.dep_ not in {"obj","dobj","attr","oprd"} or obj.pos_ not in {"NOUN","PROPN"}:continue
        # A pronoun or demonstrative object is not a newly introduced topic.
        if any(t.dep_ in {"det","poss"} and (t.tag_ in {"PRP$","DT"} and t.lemma_.lower() in {"this","that","these","those","it","my","your","our","their"})
               for t in obj.children):continue
        # A noun complement or compound provides concrete topic evidence.
        nouns=[t for t in obj.subtree if t.pos_ in {"NOUN","PROPN"} and first.start<=t.i<first.end]
        if len(nouns)>=2:return True
    return False

class StandaloneContextV107:
    def __init__(self,selector,models):
        self.selector=selector
        self.models=models

    def select(self,memory,prompt,reference_ids=None):
        decision=self.selector.select(memory,prompt,reference_ids)
        if reference_ids is not None or decision.get("status")!="clarify":
            return decision
        if decision.get("reason")!="No earlier reference available":
            return decision
        if not isinstance(prompt,str) or _EXTERNAL_SOURCE_V107.search(prompt):
            return decision
        try:
            doc=self.models.library.parse(prompt)
            sentences=list(doc.sents)
            if len(sentences)<2:return decision
            first=sentences[0]
            from context_manager_v8 import ConversationMemory
            # Reuse V8 to test the opening sentence without retrieving history.
            empty=ConversationMemory(self.models,"standalone-opening-v107")
            opening=self.selector.select(empty,first.text)
            if opening.get("status")!="independent" and not standalone_opening_v107(doc,first):
                return decision
            # The first sentence introduces a task, and present references are
            # not external source pointers. No history or document is injected.
            return dict(decision,status="independent",selected=[],payload=[],context_tokens=0,
                        reason="Self-contained task with internal references",
                        hybrid_rule="standalone_context_v107")
        except Exception:
            return decision

def install_standalone_context_v107(coordinator):
    if not isinstance(coordinator.selector,StandaloneContextV107):
        coordinator.selector=StandaloneContextV107(coordinator.selector,coordinator.models)
    return coordinator
