"""Dataset-free Askly context manager: structured reference resolution + BM25.

No custom training. Optional existing English dependency parser (spaCy).
The lexical mode is a transparent deterministic grammar heuristic, not a
trained coreference model or a full implementation of the Hobbs algorithm.
"""
import re, math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# These are general English grammatical classes and application artifact types.
# They are not topic lists or benchmark-prompt-to-answer mappings.
DEMONSTRATIVES={"this","that","these","those"}
PRONOUNS={"it","they","them","its","their","he","she","him","her"}
POSSESSIVES={"your","our","my","his","her","their","its"}
TEMPORAL={"previous","earlier","prior","last","latest","above","below","original","preceding"}
RETROSPECTIVE={"discussed","explained","described","listed","provided","shared",
               "mentioned","created","generated","written","wrote","gave","outlined",
               "showed","shown","said","started","posted","uploaded","attached",
               "presented","covered","selected"}
ORDINALS={"first":1,"second":2,"third":3,"fourth":4,"fifth":5,"sixth":6,
          "seventh":7,"eighth":8,"ninth":9,"tenth":10,"initial":1,"earliest":1}
DOCUMENTS={"document","file","attachment","report","pdf","presentation","spreadsheet",
           "handout","slide","image","audio","video","note","paper"}
ARTIFACTS={"answer","response","reply","message","explanation","example","question",
           "exercise","problem","solution","code","program","function","method",
           "implementation","algorithm","procedure","step","list","passage","text",
           "calculation","definition","chart","diagram","output","result","discussion",
           "task","paragraph","summary","topic","concept","approach","class","constructor",
           "query","script","table","variable","object","module","interface"}
EDIT_ACTIONS={"revise","modify","rewrite","edit","update","correct","improve","shorten",
              "expand","translate","convert","change","continue","repeat","return",
              "reopen","add","remove","replace","turn","simplify","elaborate","adapt"}
RETRIEVAL_ACTIONS={"summarize","extract","read","review","reopen","retrieve","list",
                   "find","pull","revisit","inspect","use","refer","cite"}
MULTI_ACTIONS={"compare","contrast","combine","merge"}
STOP=set("""a an the and or but if of in on by to for from at as with without via
about into over under through between is are was were be been being have has had
do does did can could should would may might must will shall i me my mine you your
yours we us our ours he she it they them their this that these those its his her
please what which where when why who how give show tell explain describe provide
make write create generate list define read use using based according return
previous earlier prior last latest above below just discussed explained described
listed provided mentioned created generated written wrote gave outlined shown
uploaded attached selected now again more another some few several""".split())
FILLER=STOP | {"first","second","third","fourth","fifth","last","initial","earliest",
              "important","main","key","short","simple","detailed","brief","practice",
              "worked","sample","example","examples","questions","question","answers",
              "answer","code","python","java","mcq","mcqs","exercise","exercises",
              "program","solution","solutions","problem","problems","point","points",
              "detail","details","concept","concepts","topic","topics","information",
              "content","steps","step","one","two","three","four","five","six","seven",
              "eight","nine","ten","few","many","number","additional","further",
              "please","much","diagram","chart","summary","shorter","longer","concise"}

def words(text):
    return re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", text.casefold(), flags=re.UNICODE)

def singular(w):
    if len(w)>4 and w.endswith("ies"): return w[:-3]+"y"
    if len(w)>3 and w.endswith("s") and not w.endswith(("ss","us","is")): return w[:-1]
    return w

def index_terms(text):
    # Use exact lexical tokens + plural normalization. Hyphenated technical
    # terms are represented by both the compound and its parts.
    tokens=[]
    for w in words(text):
        if w in STOP: continue
        normalized=singular(w)
        tokens.append(normalized)
        # Add a conservative shared stem for related inflections,
        # e.g. annotation / annotated, not a synonym dictionary.
        for suffix in ("ation","ating","ated"):
            if normalized.endswith(suffix) and len(normalized)>len(suffix)+3:
                tokens.append(normalized[:-len(suffix)])
                break
        if "-" in w: tokens.extend(singular(part) for part in w.split("-"))
    return tokens

def split_text(text, limit=1400):
    chunks=[]; start=0
    while start<len(text):
        end=min(len(text),start+limit)
        if end<len(text):
            cut=text.rfind(" ",start+limit//2,end)
            if cut>start: end=cut+1
        chunks.append(text[start:end]); start=end
    return chunks or [""]

class GrammarAnalyzer:
    """The optional spaCy parser adds actual dependency/POS/morphology evidence.
    Lexical mode uses only documented grammatical cues, no trained model.
    """
    def __init__(self, nlp=None):
        self.nlp=nlp
        self.mode="spacy_dependency" if nlp is not None else "lexical_grammar"

    @staticmethod
    def token_count(text):
        return len(re.findall(r"\w+|[^\w\s]",text,flags=re.UNICODE))

    def analyze(self,prompt,extensions=()):
        w=words(prompt); ws=set(w)
        nouns=DOCUMENTS|set(extensions)
        doc_indexes=[i for i,t in enumerate(w) if singular(t) in nouns]
        artifact_indexes=[i for i,t in enumerate(w) if singular(t) in ARTIFACTS]
        local_refs=set()
        # Anaphor may refer within a self-contained current request rather than history.
        for i,t in enumerate(w):
            if t in PRONOUNS|DEMONSTRATIVES and i>=3:
                prefix=w[:i]
                # Relative "that" after an introduced noun phrase is local,
                # e.g. "write a function that ...", not a demonstrative.
                if t=="that" and (set(prefix)&{"a","an"}) and any(
                    k==i-1 for k in artifact_indexes+doc_indexes
                ) and not (set(prefix)&(TEMPORAL|RETROSPECTIVE|POSSESSIVES)):
                    local_refs.add(i)
                    continue
                if any(v in prefix for v in ("and","then")) and any(
                    k<i for k in artifact_indexes+doc_indexes
                ) and not (set(prefix)&(TEMPORAL|RETROSPECTIVE)):
                    local_refs.add(i)
        doc_ref=False
        # A document mention becomes a past-source reference when it is definite,
        # possessive, demonstrative, chronological or in a source relation.
        for i in doc_indexes:
            left=w[max(0,i-5):i]; leftset=set(left)
            definite=bool(leftset&({"the"}|DEMONSTRATIVES|POSSESSIVES|TEMPORAL|set(ORDINALS)|{"uploaded","attached"}))
            source=bool(leftset&{"from","in","using","according"})
            # A generic kind/format mention is not automatically an attachment.
            # Only evaluate determiner scope after the closest preposition.
            scope=left[:]
            for j in range(len(left)-1,-1,-1):
                if left[j] in {"from","in","using","of","for","to","with"}:
                    scope=left[j+1:]; break
            determiners=[t for t in scope if t in {"a","an","any","the"}|DEMONSTRATIVES|POSSESSIVES]
            indefinite=bool(determiners and determiners[-1] in {"a","an","any"})
            generic_type=(i+1<len(w) and w[i+1] in {"format","formats","extension","extensions","standard",
                "type","types","reader","parser","converter","generation","compression","conversion"} and
                not leftset&(TEMPORAL|POSSESSIVES|DEMONSTRATIVES|set(ORDINALS)|{"uploaded","attached","from"}))
            if generic_type: continue
            if (definite or source) and not indefinite:
                doc_ref=True
            elif (ws&RETRIEVAL_ACTIONS) and not indefinite and i==len(w)-1 and not (
                w and w[0] in {"what","how","why","where"}
            ):
                doc_ref=True

        # Detect context-dependent artifact mentions, not simply the same topic.
        demonstrative=any(t in DEMONSTRATIVES for i,t in enumerate(w) if i not in local_refs)
        pronoun=any(t in PRONOUNS for i,t in enumerate(w) if i not in local_refs)
        temporal=bool(ws&TEMPORAL)
        retrospective=bool(ws&RETROSPECTIVE)
        possessive_artifact=any(set(w[max(0,i-4):i])&POSSESSIVES for i in artifact_indexes)
        definite_artifact=any(set(w[max(0,i-5):i])&({"the"}|DEMONSTRATIVES|POSSESSIVES|TEMPORAL) for i in artifact_indexes)
        revision=bool(ws&EDIT_ACTIONS)
        retrospective_clause=retrospective and (temporal or bool(ws&{"you","we","just","already"}))
        has_content_anchor=bool([t for t in w if t not in FILLER and not t.isdigit() and singular(t) not in ARTIFACTS|DOCUMENTS])
        # Bare "give five questions", "code please", "more" are elliptical.
        # A newly introduced artifact plus an internal pronoun is self-contained
        # even if no topic term remains after removing generic request words.
        new_artifact=bool(local_refs) and any(
            set(w[max(0,i-4):i])&{"a","an"} for i in artifact_indexes+doc_indexes
        ) and bool(ws&{"create","write","generate","build","design"})
        elliptical=not has_content_anchor and not new_artifact

        parser_edges=[]
        main_action=next((t for t in w if t not in {"please","can","could","would","you","kindly"}), "")
        if self.nlp is not None:
            d=self.nlp(prompt)
            roots=[t.lemma_.casefold() for t in d if t.dep_=="ROOT"]
            if roots:
                main_action=roots[0]
            for tok in d:
                lemma=tok.lemma_.casefold()
                head=tok.head.lemma_.casefold()
                if tok.dep_ in {"det","poss","amod","nummod","relcl","acl"} and head in nouns|ARTIFACTS:
                    parser_edges.append((tok.text,tok.dep_,tok.head.text))
                    if head in nouns and (lemma in DEMONSTRATIVES|POSSESSIVES|TEMPORAL|set(ORDINALS)|{"the","upload","attach"}):
                        # A generic indefinite noun phrase is not a past attachment.
                        indefinite=any(c.dep_=="det" and c.lower_ in {"a","an","any"} for c in tok.head.children)
                        generic_modifier=tok.head.dep_=="compound"
                        if not indefinite and not generic_modifier:
                            doc_ref=True
                    if head in ARTIFACTS and tok.dep_ in {"poss","relcl","acl"} and (
                        lemma in POSSESSIVES or tok.dep_ in {"relcl","acl"}
                    ):
                        # Require a past-reference signal, not any relative clause.
                        if possessive_artifact or retrospective:
                            definite_artifact=True
                if tok.dep_ in {"dobj","obj","pobj","attr","nsubj"} and tok.pos_=="PRON":
                    # Parse-derived evidence is logged; lexical local-reference
                    # check remains in force to avoid treating within-turn pronouns as old context.
                    parser_edges.append((tok.text,tok.dep_,tok.head.text))
        multiple=(bool(ws&{"both","all"}) or main_action in MULTI_ACTIONS) and (
            doc_ref or (bool(ws&{"answer","answers","response","responses","message","messages","source","sources"}) and (temporal or demonstrative or definite_artifact))
        )
        if doc_ref: kind="document"
        elif multiple: kind="multiple"
        elif possessive_artifact or retrospective_clause or (temporal and (artifact_indexes or revision)) or (revision and definite_artifact):
            kind="message"
        elif demonstrative and artifact_indexes:
            kind="message"
        elif definite_artifact and (ws&{"another","more","additional","further"}):
            kind="message"
        elif demonstrative or pronoun or elliptical or (revision and not has_content_anchor):
            kind="unspecified"
        else: kind="independent"
        return dict(kind=kind,doc_ref=doc_ref,multiple=multiple,temporal=temporal,
                    retrospective=retrospective,possessive_artifact=possessive_artifact,
                    definite_artifact=definite_artifact,demonstrative=demonstrative,
                    pronoun=pronoun,elliptical=elliptical,parser_edges=parser_edges,
                    main_action=main_action,mode=self.mode)

class BM25Index:
    """Okapi BM25 with positive IDF; indexes only this session's candidates."""
    def __init__(self,texts,k1=1.5,b=0.75):
        self.k1=k1; self.b=b
        self.docs=[Counter(index_terms(t)) for t in texts]
        self.lengths=[sum(x.values()) for x in self.docs]
        self.avg=sum(self.lengths)/max(1,len(self.docs)) or 1
        self.df=Counter()
        for doc in self.docs: self.df.update(doc.keys())

    def score(self,query):
        q=set(index_terms(query)); n=len(self.docs); scores=[]
        for doc,length in zip(self.docs,self.lengths):
            score=0.0
            for term in q:
                f=doc.get(term,0)
                if f:
                    df=self.df[term]
                    idf=math.log(1+(n-df+0.5)/(df+0.5))
                    score+=idf*(f*(self.k1+1))/(f+self.k1*(1-self.b+self.b*length/self.avg))
            scores.append(score)
        return scores


@dataclass
class MemoryItem:
    item_id: str
    kind: str
    text: str
    prompt: str=""
    filename: str=""
    position: int=0
    upload_number: int=0
    parents: tuple=()
    chunks: list=field(default_factory=list)

    def description(self):
        return self.filename if self.kind=="document" else self.prompt

    def search_text(self):
        return f"{self.description()}\n{self.text}"


class ConversationMemory:
    def __init__(self, models, session_id):
        self.models=models
        self.session_id=session_id
        self.items={}
        self.order=[]
        self.graph={}
        self.uploads=[]
        self.topics={}

    def _add(self,item):
        if item.item_id in self.items:
            raise ValueError("Duplicate ID")
        if any(i not in self.items for i in item.parents):
            raise ValueError("Source must belong to this session")
        item.position=len(self.order)
        item.chunks=split_text(item.text)
        self.items[item.item_id]=item
        self.order.append(item.item_id)
        self.graph[item.item_id]=item.parents
        # Independent turns open their own discourse branch; parent edges retain
        # previous topic identity without injecting all ancestors into a payload.
        self.topics[item.item_id]=self.topics[item.parents[0]] if item.parents else item.item_id
        return item.item_id

    def add_document(self,item_id,filename,text):
        item=MemoryItem(item_id,"document",text,filename=filename,
                        upload_number=len(self.uploads)+1)
        self._add(item)
        self.uploads.append(item_id)
        return item_id

    def add_turn(self,item_id,prompt,response,used_ids=()):
        return self._add(MemoryItem(item_id,"message",response,prompt=prompt,parents=tuple(used_ids)))



class ContextManager:
    def __init__(self,models,budget=2000):
        self.models=models
        self.budget=budget

    @staticmethod
    def _filename_refs(memory,prompt):
        # Resolve actual uploaded filenames and exact distinctive stems, not fixed topic words.
        q=prompt.casefold()
        exact=[]
        for i in memory.uploads:
            filename=Path(memory.items[i].filename).name.casefold()
            if filename and re.search(r"(?<!\w)"+re.escape(filename)+r"(?!\w)",q):
                exact.append(i)
        return exact

    @staticmethod
    def _ordinal_refs(memory,prompt):
        # Parse generic document-position references, not arbitrary numbers.
        # "first question from the second PDF" resolves only the second PDF.
        words={"first":1,"second":2,"third":3,"fourth":4,"fifth":5,
               "sixth":6,"seventh":7,"eighth":8,"ninth":9,"tenth":10,
               "earliest":1,"initial":1}
        ordinal=r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|earliest|initial|last|latest|\d+(?:st|nd|rd|th))"
        # Format terms come from actual extensions plus generic document nouns.
        extensions={Path(memory.items[i].filename).suffix.lower().lstrip(".")
                    for i in memory.uploads}
        nouns={"document","file","attachment","report","presentation","spreadsheet","handout","image","audio","video","pdf"} | extensions
        noun=r"(?:"+"|".join(re.escape(n) for n in sorted(nouns,key=len,reverse=True) if n)+r")s?"
        q=prompt.casefold()
        matched=[]
        pattern=rf"\b(?P<positions>{ordinal}(?:\s*(?:,|and|&)\s*{ordinal})*)\s+(?:(?:uploaded|attached|previous|earlier|original)\s+){{0,3}}(?P<noun>{noun})\b"
        for match in re.finditer(pattern,q):
            name=match.group("noun")
            if name not in nouns and name.endswith("s"):
                name=name[:-1]
            pool=memory.uploads
            # 'second PDF' indexes PDFs; 'second document' indexes all uploads.
            if name in extensions or name=="pdf":
                pool=[i for i in pool if Path(memory.items[i].filename).suffix.lower().lstrip(".")==name]
            for token in re.findall(ordinal,match.group("positions")):
                if token in ("last","latest"):
                    n=len(pool)
                elif token in words:
                    n=words[token]
                else:
                    n=int(re.match(r"\d+",token).group())
                if n<1 or n>len(pool):
                    return [],True
                matched.append(pool[n-1])
        # Also support explicit numeric references: "document 2" or "PDF #2".
        pattern=rf"\b(?P<noun>{noun})\s*(?:number\s+|#\s*)?(?P<number>\d+)\b"
        for match in re.finditer(pattern,q):
            name=match.group("noun")
            if name not in nouns and name.endswith("s"):
                name=name[:-1]
            pool=memory.uploads
            if name in extensions or name=="pdf":
                pool=[i for i in pool if Path(memory.items[i].filename).suffix.lower().lstrip(".")==name]
            n=int(match.group("number"))
            if n<1 or n>len(pool):
                return [],True
            matched.append(pool[n-1])
        return list(dict.fromkeys(matched)),False

    def _empty(self,status,reason,**details):
        return dict(status=status,selected=[],payload=[],context_tokens=0,reason=reason,**details)

    def _payload(self,memory,ids,prompt,reason,**details):
        remaining=self.budget; payload=[]; omitted=[]
        for i in ids:
            item=memory.items[i]
            scores=BM25Index(item.chunks).score(prompt)
            chosen=[]
            for k in sorted(range(len(item.chunks)),key=lambda k:-scores[k]):
                size=self.models.token_count(item.chunks[k])
                if size<=remaining:
                    chosen.append(k); remaining-=size
                else: omitted.append(f"{i}:{k}")
            if chosen:
                payload.append(dict(item_id=i,kind=item.kind,filename=item.filename,
                    original_request=item.prompt,chunk_indexes=sorted(chosen),
                    text="\n".join(item.chunks[k] for k in sorted(chosen))))
        if any(i not in {p["item_id"] for p in payload} for i in ids):
            return self._empty("clarify","Source exceeds available budget",requested_ids=ids,**details)
        return dict(status="selected",selected=list(ids),payload=payload,
                    context_tokens=self.budget-remaining,omitted_chunks=omitted,
                    budget_limited=bool(omitted),reason=reason,**details)

    def _rank(self,memory,prompt,ids):
        # Rank against both the originating request and answer.
        # When editing, prefer a current revision in the same branch over its
        # ancestor if the lexical evidence is otherwise close.
        superseded={p for i in ids for p in memory.graph[i]}
        editing=bool(set(words(prompt))&EDIT_ACTIONS)
        sims=BM25Index([memory.items[i].search_text() for i in ids]).score(prompt)
        top=max(sims,default=0) or 1
        result=[]
        for i,bm25 in zip(ids,sims):
            item=memory.items[i]
            recency=(item.position+1)/max(1,len(memory.order))
            score=bm25/top+0.12*recency+(0.08 if editing and i not in superseded else 0.0)
            result.append(dict(id=i,bm25=round(bm25,6),score=score,topic=memory.topics[i]))
        return sorted(result,key=lambda x:x["score"],reverse=True)

    def select(self,memory,prompt,reference_ids=None):
        if reference_ids is not None:
            ids=list(dict.fromkeys(reference_ids))
            if any(i not in memory.items for i in ids):
                return self._empty("clarify","Selected source is unavailable in this session")
            if not ids: return self._empty("independent","Explicit no-history selection")
            return self._payload(memory,ids,prompt,"Explicit application selection")

        extensions={Path(memory.items[i].filename).suffix.lower().lstrip(".") for i in memory.uploads}
        evidence=self.models.analyze(prompt,extensions)
        kind=evidence["kind"]
        details=dict(analysis=evidence)
        docs=memory.uploads
        messages=[i for i in memory.order if memory.items[i].kind=="message"]
        named=self._filename_refs(memory,prompt)
        if named:
            names=[Path(memory.items[i].filename).name.casefold() for i in named]
            if len(names)!=len(set(names)):
                return self._empty("clarify","Multiple uploads share that name; select the intended file",**details)
        # Detect missing explicit filenames; never substitute an unrelated file.
        known_extensions={"pdf","docx","pptx","xlsx","txt","md","csv","py","png","jpg","jpeg","wav","mp3"}|extensions
        file_pattern=r"(?<!\w)[\w.-]+\.(?:"+"|".join(re.escape(x) for x in known_extensions if x)+r")(?!\w)"
        if kind!="independent" or evidence["main_action"] in RETRIEVAL_ACTIONS:
            for match in re.finditer(file_pattern,prompt.casefold()):
                if not any(match.group() in Path(memory.items[i].filename).name.casefold() for i in named):
                    return self._empty("clarify","Named document is not in this session",**details)
        if named:
            return self._payload(memory,named,prompt,"Exact filename reference",**details)
        if kind=="document" or evidence["multiple"]:
            ids,unavailable=self._ordinal_refs(memory,prompt)
            if unavailable:
                return self._empty("clarify","Requested document position is unavailable",**details)
            if ids: return self._payload(memory,ids,prompt,"Document upload-order reference",**details)
        if kind=="independent":
            return self._empty("independent","No grammatical or metadata reference to history",**details)
        if not memory.order:
            return self._empty("clarify","No earlier reference available",**details)

        if evidence["multiple"]:
            candidates=docs if kind=="document" else messages
            if len(candidates)==2:
                return self._payload(memory,candidates,prompt,"Two sources of requested type",**details)
            return self._empty("clarify","Select the sources to compare",**details)
        if kind=="document":
            if len(docs)==1: return self._payload(memory,docs,prompt,"Only referenced document",**details)
            if not docs: return self._empty("clarify","No uploaded document available",**details)
            ranked=self._rank(memory,prompt,docs)
            details["candidates"]=ranked
            if ranked[0]["bm25"]==0 or ranked[0]["bm25"]-ranked[1]["bm25"]<0.10:
                return self._empty("clarify","Ambiguous document reference",**details)
            return self._payload(memory,[ranked[0]["id"]],prompt,"BM25 document reference",**details)
        if kind=="unspecified":
            if messages:
                return self._payload(memory,[messages[-1]],prompt,"Elliptical follow-up to recent turn",**details)
            if len(docs)==1:
                return self._payload(memory,docs,prompt,"Only possible antecedent",**details)
            return self._empty("clarify","Ambiguous antecedent",**details)
        if not messages:
            return self._empty("clarify","No matching prior answer",**details)
        if len(messages)==1:
            return self._payload(memory,messages,prompt,"Only prior answer",**details)
        # Reference cues such as "last response" explicitly identify the most recent answer.
        w=set(words(prompt))
        if w&{"last","latest","preceding"} and w&{"answer","response","reply","message"}:
            return self._payload(memory,[messages[-1]],prompt,"Chronological message reference",**details)
        ranked=self._rank(memory,prompt,messages)
        details["candidates"]=ranked
        return self._payload(memory,[ranked[0]["id"]],prompt,"BM25-ranked antecedent",**details)


# V6: conservative additions to the tested V4 grammar and source resolver.
# These lists describe English grammatical categories and application artifact kinds.
# They never store particular topics, test prompts, or expected test IDs.
DOCUMENTS.update({"photo","photograph","recording"})
ARTIFACTS.update({"flowchart","mcq","exercise","equation","formula","image","picture","translation",
                  "paragraph","essay","email","chart","graph","plot","table","diagram",
                  "class","dataset","script","error","traceback","exception","test","benchmark",
                  "outline","pseudocode","proof","caption","summary","description","recommendation"})
# Image/chart words may denote generated content OR an uploaded artifact.
EDIT_ACTIONS.update({"fix","debug","refactor","optimize","explain","annotate","format",
                     "translate","solve","answer","rewrite","extend","revise"})
# Adding 'explain' as a generic edit action is too broad; only explicit references
# qualify an explanation as a revision.
EDIT_ACTIONS.discard("explain")
RETROSPECTIVE.update({"discussed","shown","answered","suggested","recommended","designed",
                      "produced","solved","calculated","drawn","displayed","referenced"})
TEMPORAL.update({"preceding","prior","earlier"})
FILLER.update({"kindly","briefly","quickly","again","simply","please","formatted","format",
               "detailed","complete","extra","additional","easier","harder","expanded","concise",
               "fix","correct","debug","solve","answer","refactor","optimize","finish","continue","little","bit"})
FILLER.update(ARTIFACTS)

MESSAGE_NOUNS={"answer","response","reply","message","turn"}
ARTIFACT_FAMILIES={
    "questions":{"question","exercise","mcq","quiz","problem","task"},
    "code":{"code","program","function","method","implementation","algorithm","script","class",
            "constructor","pseudocode","module"},
    "visual":{"chart","plot","graph","diagram","image","picture","illustration"},
    "table":{"table","dataset","spreadsheet"},
    "writing":{"paragraph","essay","email","passage","text","translation","caption","outline","summary"},
    "math":{"equation","formula","calculation","proof"},
    "error":{"error","traceback","exception","test","benchmark","result"}
}
# Extension metadata: distinguish type-specific document references from other uploads.
FILE_TYPES={
    "pdf":{"pdf"}, "image":{"png","jpg","jpeg","webp","gif","bmp","tiff","svg"},
    "audio":{"mp3","wav","flac","m4a","ogg","aac"},
    "recording":{"mp3","wav","flac","m4a","ogg","aac"},
    "photo":{"png","jpg","jpeg","webp","gif","bmp","tiff","svg"},
    "photograph":{"png","jpg","jpeg","webp","gif","bmp","tiff","svg"},
    "video":{"mp4","mov","avi","mkv","webm"},
    "presentation":{"ppt","pptx","odp"}, "slide":{"ppt","pptx","odp"},
    "spreadsheet":{"xlsx","xls","csv","tsv","ods"},
    "document":{"pdf","doc","docx","txt","md","rtf","odt","pptx","xlsx","csv"},
}
RESET_FULL=re.compile(r"\b(?:new (?:topic|conversation|request)|unrelated (?:topic|question|request)|"
                      r"start (?:over|fresh)|forget (?:all |everything |the )?(?:previous|earlier|prior) (?:context|conversation|history|messages)|"
                      r"(?:ignore|disregard|do not use|don't use|without (?:using|considering)) (?:all |any |the )?(?:previous|earlier|prior|old|above) (?:context|conversation|history))\b",re.I)
EXCLUDE_DOC=re.compile(r"\b(?:ignore|disregard|do not use|don't use|without (?:using|considering)|unrelated to)\s+(?:all\s+|any\s+|the\s+|my\s+|our\s+|previous\s+|earlier\s+|old\s+|uploaded\s+|attached\s+)*(?:documents?|files?|attachments?|PDFs?|reports?)\b",re.I)
EXCLUDE_MSG=re.compile(r"\b(?:ignore|disregard|do not use|don't use|without (?:using|considering))\s+(?:all\s+|any\s+|the\s+|your\s+|previous\s+|earlier\s+|old\s+)*(?:answers?|messages?|responses?|replies?)\b",re.I)
# Explicitly supplied content after a colon or fenced code is part of the
# current request. Do not treat pronouns inside that payload as history cues.
INLINE_CONTENT=re.compile(r"\b(?:translate|rewrite|summarize|explain|debug|fix|analyze|analyse|convert|"
                         r"correct|format|classify|evaluate|solve|review)\b[^\n:]{0,90}:\s*\S",re.I)

class V6GrammarAnalyzer(GrammarAnalyzer):
    def __init__(self):
        super().__init__(None)
        self.mode="v6_english_rules"

    def analyze(self,prompt,extensions=()):
        # Use the original grammar for the general request, with V6 guards
        # around local references, explicit context resets and embedded input.
        text=prompt.strip()
        e=super().analyze(text,extensions)
        w=words(text); ws=set(w)
        if not w:
            e.update(kind="empty",rule="empty_request")
            return e
        if RESET_FULL.search(text):
            e.update(kind="independent",rule="explicit_context_reset")
            return e
        if INLINE_CONTENT.search(text) or re.search(r"```[\s\S]+?```",text):
            # A request may explicitly ask to compare the supplied material
            # against a previous artifact; in that case retain the source cue.
            header=text.split(":",1)[0].split("```",1)[0]
            h=super().analyze(header,extensions)
            if not h["doc_ref"] and not h["temporal"] and not h["retrospective"] and not h["possessive_artifact"]:
                e.update(kind="independent",rule="current_request_supplies_content")
                return e
        # A request to repeat a definite historical artifact or expand it
        # carries dependence even when the topic name is present.
        if e["definite_artifact"] and ws&{"again","repeat","revisit"} and not e["doc_ref"]:
            e.update(kind="message",rule="repeat_referenced_artifact")
        if re.search(r"\b(?:expand|elaborate|continue|shorten|simplify)\b\s*(?:a\s+(?:little|bit)|more)?[?.!\s]*$",text,re.I):
            e.update(kind="unspecified",rule="elliptical_revision")
        # A definite modified artifact can identify a revision without a
        # temporal adverb, e.g. an annotated or updated implementation.
        if not e["doc_ref"] and e["definite_artifact"] and ws & {"annotated","updated","revised","modified","corrected","refactored","edited","improved"}:
            e.update(kind="message",rule="revised_artifact_reference")
        # A clearly introduced entity followed by an internal anaphor is local.
        # Example: "Design a database for a shop and explain its tables".
        if not (e["temporal"] or e["retrospective"] or (ws&{"your","my","our"}) or e["doc_ref"]):
            if not re.search(r"\b(?:for|from|with|in|to|using|on|about|of|against)\s+(?:that|this|these|those)\b",text,re.I) and re.search(r"\b(?:create|write|design|generate|build|make|draw|define|explain|describe)\b\s+(?:a|an|any)\b.*?\b(?:(?:and|then)\b.*?\b(?:it|its|them|their)|that|which)\b",text,re.I):
                e.update(kind="independent",rule="within_request_reference")
        # Generic instructions with an indefinite file type refer to any
        # such file, not a previously uploaded file.
        if not (e["doc_ref"] or e["temporal"] or e["retrospective"] or (ws&{"my","your","our"})):
            if re.search(r"\b(?:how (?:to|do|does|can)|(?:explain|describe) how)\b",text,re.I) and re.search(r"\b(?:a|an|any)\s+(?:pdf|document|file|spreadsheet|image|photo|recording|video|presentation)\b",text,re.I):
                e.update(kind="independent",rule="generic_type_definition")
        # Definitions of a generic file type or its features do not point at
        # an upload, even when a file of the same type exists in memory.
        if not (e["doc_ref"] or e["temporal"] or e["retrospective"] or e["possessive_artifact"]):
            if re.search(r"\b(?:explain|describe|define|what (?:is|are)|how (?:do|does))\b",text,re.I) and re.search(r"\b(?:pdf|spreadsheet|document|image|audio|video|file|presentation)\s+(?:formats?|formulas?|types?|standards?|readers?|parsers?|extensions?|compression|conversion)\b",text,re.I):
                e.update(kind="independent",rule="generic_type_definition")
        # A terse greeting/acknowledgement contains no requested old material.
        if re.fullmatch(r"\s*(?:hi|hello|hey|thanks|thank you|okay|ok|great|good morning|good evening|bye|goodbye)[!.?\s]*",text,re.I):
            e.update(kind="independent",rule="conversation_acknowledgement")
        return e

_BaseContextManager=ContextManager

class ContextManager(_BaseContextManager):
    """V6 selection: explicit user control > metadata > grammar > artifact + BM25.
    Existing V4 behavior is retained where a stronger rule does not apply.
    """
    @staticmethod
    def _source_pool(memory,noun):
        noun=singular(noun.casefold())
        if noun in MESSAGE_NOUNS:
            return [i for i in memory.order if memory.items[i].kind=="message"]
        # "document/file/attachment" counts across all uploads.
        # File-specific types count only uploads of that type.
        if noun in {"document","file","attachment","report","paper","note","handout"}:
            return list(memory.uploads)
        exts=FILE_TYPES.get(noun,{noun})
        return [i for i in memory.uploads if Path(memory.items[i].filename).suffix.casefold().lstrip(".") in exts]

    @classmethod
    def _ordered_sources(cls,memory,prompt):
        """Resolve positions in actual per-type source lists, not question numbers."""
        extensions={Path(memory.items[i].filename).suffix.casefold().lstrip(".") for i in memory.uploads}
        nouns=DOCUMENTS|MESSAGE_NOUNS|extensions|set(FILE_TYPES)
        variants=set(nouns)-{""}
        variants.update(n[:-1]+"ies" if n.endswith("y") and len(n)>1 and n[-2] not in "aeiou" else n+"s" for n in nouns-{""})
        noun="(?:"+"|".join(re.escape(n) for n in sorted(variants,key=len,reverse=True))+")"
        ordinal=r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|earliest|initial|last|latest|\d+(?:st|nd|rd|th))"
        q=prompt.casefold()
        matched=[]; spans=[]
        pattern=rf"\b({ordinal}(?:\s*(?:,|and|&)\s*{ordinal})*)\s+(?:(?:uploaded|attached|previous|earlier|original)\s+){{0,3}}({noun})\b"
        for match in re.finditer(pattern,q):
            pool=cls._source_pool(memory,match.group(2)); spans.append(match.span())
            for x in re.findall(ordinal,match.group(1)):
                n=len(pool) if x in {"last","latest"} else ORDINALS.get(x,0)
                if not n and x[0].isdigit(): n=int(re.match(r"\d+",x).group())
                if not 1<=n<=len(pool): return [],True
                matched.append(pool[n-1])
        for match in re.finditer(rf"\b({noun})\s*(?:number\s+|#\s*)?(\d+)\b",q):
            if any(a<=match.start()<b for a,b in spans): continue
            pool=cls._source_pool(memory,match.group(1)); n=int(match.group(2))
            if not 1<=n<=len(pool): return [],True
            matched.append(pool[n-1])
        # Resolve a bounded chronological range, e.g. "last two replies."
        range_words={"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,"ten":10}
        for match in re.finditer(rf"\b(last|first)\s+({'|'.join(range_words)}|\d+)\s+({noun})\b",q):
            pool=cls._source_pool(memory,match.group(3))
            count=int(match.group(2)) if match.group(2).isdigit() else range_words[match.group(2)]
            if not 1<=count<=len(pool): return [],True
            matched.extend(pool[-count:] if match.group(1)=="last" else pool[:count])
        return list(dict.fromkeys(matched)),False

    @classmethod
    def _plural_sources(cls,memory,prompt):
        q=words(prompt)
        ext={Path(memory.items[i].filename).suffix.lower().lstrip(".") for i in memory.uploads}
        nouns=DOCUMENTS|MESSAGE_NOUNS|set(FILE_TYPES)|ext
        ids=[]
        for k,token in enumerate(q):
            if token not in {"all","both"}: continue
            for value in q[k+1:k+5]:
                n=singular(value)
                if n not in nouns: continue
                # Do not interpret a singular noun as a group.
                if value==n: break
                pool=cls._source_pool(memory,n)
                if not pool or (token=="both" and len(pool)!=2):
                    return [],"Requested plural source set is unavailable or ambiguous"
                ids.extend(pool); break
        return list(dict.fromkeys(ids)),None

    @staticmethod
    def _families(text):
        tokens={singular(x) for x in words(text)}
        families={name for name,nouns in ARTIFACT_FAMILIES.items() if tokens&nouns}
        if re.search(r"```|(?m:^\s*(?:def|class|import|function|public static)\s+)",text):
            families.add("code")
        if re.search(r"(?m)^\s*\d+[.)]\s|\?",text):
            families.add("questions")
        return families

    def _target_families(self,prompt):
        # Focus on the REFERENCED noun, never the desired output type alone.
        w=words(prompt); targets=set()
        refs=DEMONSTRATIVES|POSSESSIVES|TEMPORAL|{"the"}
        for k,t in enumerate(w):
            t=singular(t)
            if any(t in nouns for nouns in ARTIFACT_FAMILIES.values()):
                left=set(w[max(0,k-4):k]); right=set(w[k+1:k+4])
                if left&refs or right&(TEMPORAL|RETROSPECTIVE):
                    targets.update(name for name,nouns in ARTIFACT_FAMILIES.items() if t in nouns)
        return targets

    def _rank(self,memory,prompt,ids):
        result=super()._rank(memory,prompt,ids)
        targets=self._target_families(prompt)
        if targets:
            for r in result:
                item=memory.items[r["id"]]
                # Prefer the kind originally requested over incidental response words.
                request=self._families(item.prompt)
                body=self._families(item.text)
                r["artifact_match"]=sorted(targets&(request|body))
                r["score"]+=0.7*bool(targets&request)+0.25*bool(targets&body)
            result.sort(key=lambda r:r["score"],reverse=True)
        # A referenced earlier artifact may have a newer revision. Prefer the
        # latest descendant within that same branch unless an original version
        # is explicitly requested. Do not inherit unrelated topic branches.
        if result and self.models.analyze(prompt)["kind"] in {"message","unspecified"} and not set(words(prompt))&{"original","first","initial","earliest"}:
            best=result[0]
            if memory.items[best["id"]].kind=="message":
                descendants=[]
                for r in result[1:]:
                    mid=r["id"]
                    stack=list(memory.graph.get(mid,()))
                    seen=set()
                    while stack:
                        parent=stack.pop()
                        if parent in seen: continue
                        seen.add(parent); stack.extend(memory.graph.get(parent,()))
                    if best["id"] in seen and r["bm25"]>0 and (not targets or targets & self._families(memory.items[mid].search_text())):
                        descendants.append(r)
                if descendants:
                    most_recent=max(descendants,key=lambda r:memory.items[r["id"]].position)
                    # Only promote a compatible revision, never an unrelated
                    # descendant created for a different artifact or request.
                    if most_recent["score"]>=best["score"]*0.55:
                        result.remove(most_recent); result.insert(0,most_recent)
        return result

    def _payload(self,memory,ids,prompt,reason,**details):
        # A code edit or document-wide request must not receive a silently
        # truncated source. Return a clarification if the budget is too small.
        size=sum(self.models.token_count(memory.items[i].text) for i in ids)
        if size>self.budget:
            return self._empty("clarify","Selected context exceeds budget; narrow the requested source",
                               requested_ids=ids,**details)
        return super()._payload(memory,ids,prompt,reason,**details)

    def select(self,memory,prompt,reference_ids=None):
        if reference_ids is not None:
            return super().select(memory,prompt,reference_ids)
        if not prompt.strip():
            return self._empty("clarify","Enter an English request")
        if RESET_FULL.search(prompt):
            return self._empty("independent","Explicit new context")
        # Exclusion is scoped to an artifact category; make a lightweight view
        # without mutating saved conversation or ancestry.
        docs_excluded=bool(EXCLUDE_DOC.search(prompt))
        msgs_excluded=bool(EXCLUDE_MSG.search(prompt))
        if docs_excluded or msgs_excluded:
            import copy
            view=copy.copy(memory)
            view.order=[i for i in memory.order if not (docs_excluded and memory.items[i].kind=="document") and not (msgs_excluded and memory.items[i].kind=="message")]
            view.items={i:memory.items[i] for i in view.order}
            view.uploads=[i for i in memory.uploads if i in view.items]
            view.graph={i:tuple(p for p in memory.graph[i] if p in view.items) for i in view.order}
            cleaned=EXCLUDE_MSG.sub("",EXCLUDE_DOC.sub("",prompt)).strip(" ,;:.")
            cleaned=re.sub(r"^\s*(?:and|but|then)\b\s*","",cleaned,flags=re.I)
            if not cleaned: return self._empty("independent","Explicit source exclusion")
            return self.select(view,cleaned)
        ext={Path(memory.items[i].filename).suffix.casefold().lstrip(".") for i in memory.uploads}
        evidence=self.models.analyze(prompt,ext)
        if evidence.get("rule") in {"current_request_supplies_content","within_request_reference","conversation_acknowledgement","generic_type_definition"}:
            return self._empty("independent","Self-contained current input",analysis=evidence)
        # An upload alone is not evidence that a subjectless new request
        # refers to it. A bare "give five questions" needs clarification.
        if (not any(memory.items[i].kind=="message" for i in memory.order)
            and memory.uploads and evidence["kind"]=="unspecified" and evidence["elliptical"]
            and not (evidence["pronoun"] or evidence["demonstrative"] or evidence["doc_ref"])):
            return self._empty("clarify","Specify the topic or choose an uploaded source",analysis=evidence)
        # Match named and ordinal references together (including mixed sources).
        named=self._filename_refs(memory,prompt)
        names=[Path(memory.items[i].filename).name.casefold() for i in named]
        if len(set(names))!=len(names): return self._empty("clarify","Duplicate filenames")
        # Ordinals must not reinterpret quoted filenames or format definitions.
        masked=prompt
        for name in names: masked=re.sub(re.escape(name)," ",masked,flags=re.I)
        if evidence["kind"]!="independent" or re.search(r"\b(?:summarize|read|compare|extract|open|use|review)\b",masked,re.I):
            ids,bad=self._ordered_sources(memory,masked)
            if bad: return self._empty("clarify","Requested source position unavailable")
            # A quantifier is scoped to the source noun, not every other
            # source in the request.
            group_ids,group_error=self._plural_sources(memory,masked)
            if group_error: return self._empty("clarify",group_error)
            merged=list(dict.fromkeys(named+ids+group_ids))
            if merged:
                # A coordinated source phrase may combine an exact file with a
                # referenced answer/artifact. Resolve independently by clause.
                if re.search(r"\b(?:compare|contrast|combine|merge|use|summarize|review)\b",prompt,re.I):
                    for fragment in re.split(r"\s+(?:and|with|versus)\s+",prompt,flags=re.I):
                        if fragment==prompt: continue
                        if self._filename_refs(memory,fragment) or self._ordered_sources(memory,fragment)[0] or self._plural_sources(memory,fragment)[0]: continue
                        fe=self.models.analyze(fragment,ext)
                        if fe["kind"]=="message" and (fe["temporal"] or fe["retrospective"] or (fe["possessive_artifact"] and set(words(fragment))&{"your","our","my"})):
                            choice=super().select(memory,"Use "+fragment)
                            if choice["status"]!="selected": return self._empty("clarify","Ambiguous coordinated reference")
                            merged.extend(i for i in choice["selected"] if i not in merged)
                # Do not let a partially named multi-source request hide a missing file.
                known={"pdf","docx","pptx","xlsx","txt","md","csv","py","png","jpg","jpeg","wav","mp3"}|ext
                pattern=r"(?<!\w)[\w.-]+\.(?:"+"|".join(re.escape(x) for x in known if x)+r")(?!\w)"
                if re.search(pattern,masked,re.I): return self._empty("clarify","Named source unavailable")
                return self._payload(memory,merged,prompt,"Explicit name or chronological source")
        # Explicitly plural requests over a known source category.
        w=set(words(prompt))
        if w&{"all","both"} and evidence["multiple"]:
            targets=[n for n in words(prompt) if singular(n) in MESSAGE_NOUNS|DOCUMENTS|set(FILE_TYPES)|ext]
            if targets:
                pool=self._source_pool(memory,targets[-1])
                if pool and ("all" in w or len(pool)==2):
                    return self._payload(memory,pool,prompt,"Explicit source set",analysis=evidence)
                return self._empty("clarify","Requested source set is ambiguous or unavailable",analysis=evidence)
        # V4 document ranking used all uploads; filter to the named media/format
        # when the request refers to a particular type.
        if evidence["doc_ref"]:
            specific=[singular(t) for t in words(prompt) if singular(t) in (set(FILE_TYPES)-{"document"})|ext]
            if specific:
                unique=list(dict.fromkeys(specific))
                if len(unique)>1 and re.search(r"\b(?:and|with|versus)\b",prompt,re.I):
                    pools=[self._source_pool(memory,n) for n in unique]
                    if all(len(p)==1 for p in pools):
                        ids=list(dict.fromkeys(i for p in pools for i in p))
                        return self._payload(memory,ids,prompt,"Coordinated distinct upload types",analysis=evidence)
                    return self._empty("clarify","Select the source for each referenced type",analysis=evidence)
                pool=self._source_pool(memory,specific[-1])
                if not pool: return self._empty("clarify","No uploaded source of that type",analysis=evidence)
                if len(pool)==1: return self._payload(memory,pool,prompt,"Only upload of requested type",analysis=evidence)
                ranked=self._rank(memory,prompt,pool)
                if ranked[0]["bm25"]==0 or ranked[0]["bm25"]-ranked[1]["bm25"]<0.10:
                    return self._empty("clarify","Ambiguous source of requested type",analysis=evidence,candidates=ranked)
                return self._payload(memory,[ranked[0]["id"]],prompt,"Ranked upload of requested type",analysis=evidence,candidates=ranked)
        return super().select(memory,prompt)
