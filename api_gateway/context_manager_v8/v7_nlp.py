"""Askly V7: library-driven English conversation context selection.

spaCy analyses grammar and dependency relations; WordNet supplies lexical
relationships; num2words generates ordinal/cardinal addresses; BM25L ranks
referenced items. No custom training, LLM, or V6 fallback.
"""
import re, math
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import mimetypes

# These are Askly's source/output categories and a small set of policy concepts,
# not English pronoun, stopword, inflection or synonym dictionaries.
SOURCE_LABELS={
    "message":{"message","answer","reply","response","turn"},
    "document":{"document","file","attachment","report","paper","handout","note"},
    "pdf":{"pdf"},
    "image":{"image","photo","photograph"},
    "audio":{"audio","recording"},
    "video":{"video"},
    "presentation":{"presentation","slide"},
    "spreadsheet":{"spreadsheet","workbook"},
}
MEDIA_EXTENSIONS={
    "pdf":{"pdf"}, "image":{"png","jpg","jpeg","webp","gif","bmp","svg","heic","tiff"},
    "audio":{"wav","mp3","flac","m4a","aac","ogg"}, "video":{"mp4","mov","avi","mkv","webm"},
    "presentation":{"ppt","pptx","odp"}, "spreadsheet":{"xlsx","xls","csv","tsv","ods"},
}
ARTIFACTS={
    "message":{"answer","response","reply","message","explanation"},
    "question":{"question","exercise","problem","quiz","mcq","task"},
    "code":{"code","program","function","method","implementation","algorithm","script","class","module","query"},
    "diagram":{"diagram","flowchart","graph"},
    "chart":{"chart","plot","graph"},
    "image":{"image","picture","illustration","photograph"},
    "table":{"table","dataset","spreadsheet"},
    "writing":{"text","paragraph","essay","email","summary","translation","passage","caption"},
    "math":{"formula","equation","calculation","proof"},
    "result":{"result","error","traceback","exception","test","benchmark"},
    "generic":{"example","concept","topic","information","detail","step","point","output","solution","definition"},
}
# WordNet extends these policy concepts using senses, not a handwritten synonym list.
CONCEPTS={
    "revision":{"modify","revise","edit","correct","fix","rewrite","refactor","optimize","shorten","expand","translate","convert","add","remove","repeat","continue","simplify","elaborate","adapt","answer","solve"},
    "retrieval":{"summarize","extract","read","review","retrieve","transcribe","inspect","use","cite"},
    "creation":{"create","write","generate","make","draw","design","build","give","provide","explain","describe","define","show","tell","list","find","search"},
    "time":{"previous","earlier","prior","last","latest","above","preceding","original","again","recent"},
    "past_artifact":{"annotate","update","revise","edit","modify","correct","create","write","generate","discuss","explain","list","provide","upload","attach","select","produce","recommend","give","show"},
    "multi":{"compare","contrast","combine","merge"},
}
# These are user control instructions (application policy, not grammar).
RESET=re.compile(r"\b(?:new (?:topic|request|conversation)|start (?:over|fresh)|unrelated (?:topic|request|question)|(?:forget|ignore|disregard|do not use|don't use) (?:all |any |the )?(?:previous|earlier|prior|old) (?:history|conversation|context))\b",re.I)
EXCLUDE=re.compile(r"\b(?:ignore|disregard|do not use|don't use|without (?:using|considering)|unrelated to)\s+((?:(?:all|any|the|my|your|our|previous|earlier|old|uploaded|attached)\s+)*)(documents?|files?|attachments?|pdfs?|reports?|answers?|messages?|replies|responses?)\b",re.I)

def split_text(text,limit=1400):
    return [text[i:i+limit] for i in range(0,len(text),limit)] or [""]


class LibraryAnalyzer:
    """Statistical dependency parse, library morphology, and lexical senses."""
    mode="v7_spacy_wordnet"
    def __init__(self,nlp,wordnet,num2words,BM25L):
        from spacy.matcher import DependencyMatcher
        self.nlp=nlp
        self.wn=wordnet
        self.num2words=num2words
        self.BM25L=BM25L
        self.matcher=DependencyMatcher(nlp.vocab)
        # Structural rules refer to universal POS/dependency labels rather
        # than hardcoded sequences of English words.
        self.matcher.add("NOUN_REFERENCE_MODIFIER", [[
            {"RIGHT_ID":"noun","RIGHT_ATTRS":{"POS":{"IN":["NOUN","PROPN","PRON"]}}},
            {"LEFT_ID":"noun","REL_OP":">","RIGHT_ID":"modifier",
             "RIGHT_ATTRS":{"DEP":{"IN":["det","poss","amod","nummod","acl","relcl","advmod"]}}}
        ]])
        self.matcher.add("RELATIVE_CLAUSE", [[
            {"RIGHT_ID":"noun","RIGHT_ATTRS":{"POS":{"IN":["NOUN","PROPN"]}}},
            {"LEFT_ID":"noun","REL_OP":">","RIGHT_ID":"clause",
             "RIGHT_ATTRS":{"DEP":{"IN":["relcl","acl"]}}}
        ]])

    @staticmethod
    def token_count(text):
        # Keep the same approximate units as the earlier V6 results.
        return len(re.findall(r"\w+|[^\w\s]",text,flags=re.UNICODE))

    @lru_cache(maxsize=2048)
    def parse(self,text):
        return self.nlp(text)

    @staticmethod
    def lemma(token):
        return (token.lemma_ or token.text).casefold()

    @lru_cache(maxsize=4096)
    def senses(self,lemma,pos=None):
        # Only common senses, to avoid unrestricted semantic expansion.
        return frozenset(s.name() for s in self.wn.synsets(lemma,pos=pos)[:2])

    @lru_cache(maxsize=4096)
    def similar(self,word,seed,pos=None):
        if word==seed: return True
        return bool(self.senses(word,pos)&self.senses(seed,pos))

    def matches(self,word,seeds,pos=None):
        return word in seeds or any(self.similar(word,s,pos) for s in seeds)

    def concept(self,t,kind):
        pos={"NOUN":"n","PROPN":"n","VERB":"v","ADJ":"a","ADV":"r"}.get(t.pos_)
        return self.matches(self.lemma(t),CONCEPTS[kind],pos)

    def family(self,word):
        # Exact application labels take precedence over WordNet relations.
        exact={k for k,labels in ARTIFACTS.items() if word in labels}
        if exact:return exact
        return {k for k,labels in ARTIFACTS.items() if self.matches(word,labels,"n")}

    def source_kind(self,word,extensions=()):
        for kind,labels in SOURCE_LABELS.items():
            if word in labels:return kind
        if word in extensions:return word
        # Use WordNet conservatively for aliases, not topic words.
        for kind in ("message","document","image","audio","presentation","spreadsheet"):
            if self.matches(word,SOURCE_LABELS[kind],"n"):return kind
        return None

    @lru_cache(maxsize=2048)
    def terms(self,text):
        # Lemmatize and remove library stopwords for retrieval, not for
        # dependency analysis. Tokenize only a bounded preview for ranking.
        d=self.parse(text[:6000])
        return tuple(self.lemma(t) for t in d if not t.is_stop and not t.is_punct
                     and not t.is_space and not t.like_num and t.is_alpha)

    def families(self,text):
        d=self.parse(text[:3000])
        result=set()
        for t in d:
            if t.pos_ in {"NOUN","PROPN"}:
                result.update(self.family(self.lemma(t)))
        if re.search(r"```|(?m:^\s*(?:def|class|import|function|public static)\s+)",text):
            result.add("code")
        if re.search(r"(?m)^\s*\d+[.)]\s|\?",text):
            result.add("question")
        return result

    @staticmethod
    def is_definite(t):
        return "Def" in t.morph.get("Definite") or t.lower_=="the"

    @staticmethod
    def is_indefinite(t):
        return "Ind" in t.morph.get("Definite") or t.lower_ in {"a","an","any"}

    @staticmethod
    def is_demo(t):
        return "Dem" in t.morph.get("PronType") or (t.tag_=="DT" and t.lower_ in {"this","that","these","those"})

    @staticmethod
    def is_external_possessive(t):
        # POS/morphology determine possession and speaker/addressee.
        return (t.dep_=="poss" or "Yes" in t.morph.get("Poss") or t.tag_=="PRP$") and (
            bool(set(t.morph.get("Person"))&{"1","2"}) or t.lower_ in {"my","our","your"})

    def analyze(self,prompt,extensions=()):
        d=self.parse(prompt)
        dependencies=[]
        modifiers={}
        relative=set()
        for match_id,indices in self.matcher(d):
            label=self.nlp.vocab.strings[match_id]
            head,child=indices
            if label=="NOUN_REFERENCE_MODIFIER":
                modifiers.setdefault(head,set()).add(child)
                dependencies.append([d[head].text,d[child].dep_,d[child].text])
            else: relative.add(head)
        # Library dependency/morphology are the primary evidence. Phrase scope
        # matters: "a function that..." introduces a new local antecedent.
        roots=[t for t in d if t.dep_=="ROOT"]
        verbs=[t for t in d if t.pos_=="VERB"]
        action=roots[0] if roots else (verbs[0] if verbs else None)
        revision=any(self.concept(t,"revision") for t in verbs)
        retrieval=any(self.concept(t,"retrieval") for t in verbs)
        multi=any(self.concept(t,"multi") for t in verbs)
        temporal=any(self.concept(t,"time") for t in d if t.pos_ in {"ADV","ADJ"} or t.tag_=="RB")
        doc_refs=[]; msg_refs=[]; introductions=set(); local_pronouns=set()
        for t in d:
            if t.pos_ not in {"NOUN","PROPN"}:continue
            ch=[d[i] for i in modifiers.get(t.i,set())]
            # Adjectives, determiners, and possessor attach to this noun.
            indefinite=any(self.is_indefinite(x) for x in ch)
            definite=any(self.is_definite(x) for x in ch)
            demo=any(self.is_demo(x) for x in ch)
            possessive=any(self.is_external_possessive(x) for x in ch)
            past_modifier=any(self.concept(x,"time") or (x.tag_ in {"VBN","VBD"} and self.concept(x,"past_artifact")) for x in ch)
            past_clause=False
            for x in ch:
                if x.dep_ in {"acl","relcl"}:
                    subtree=list(x.subtree)
                    past_clause=(any(y.tag_ in {"VBD","VBN"} or "Past" in y.morph.get("Tense") for y in subtree)
                                  and any(y.pos_=="PRON" or self.concept(y,"past_artifact") for y in subtree)) or past_clause
                    if indefinite:
                        local_pronouns.update(y.i for y in subtree if y.pos_=="PRON" or y.tag_.startswith("W"))
            if indefinite: introductions.add(t.i)
            nearby=list(d[max(0,t.i-3):min(len(d),t.i+4)])
            history_adj=past_modifier or past_clause or any(self.concept(x,"time") for x in nearby if x.pos_ in {"ADJ","ADV"})
            # A past relative clause may follow a definite or bare artifact noun.
            strong=(demo or possessive or history_adj) and not indefinite
            sk=self.source_kind(self.lemma(t),extensions)
            fam=self.family(self.lemma(t))
            # Compound modifiers denote a generic type, e.g. PDF format,
            # unless explicitly attached/uploaded/owned.
            compound=t.dep_=="compound"
            mention={"word":t.text,"lemma":self.lemma(t),"kind":sk,"families":sorted(fam),
                     "strong":strong,"definite":definite,"pos":t.i,"past_clause":past_clause}
            if sk and sk!="message" and not indefinite and not (compound and not strong):
                if (strong or definite or (retrieval and t.dep_ in {"dobj","obj","pobj"} and len(d)<8)) and not (past_clause and sk in {"image","spreadsheet"}):
                    doc_refs.append(mention)
                    continue
            if (fam or sk=="message") and not indefinite and (
                    strong or (definite and (revision or temporal or sk=="message"))):
                msg_refs.append(mention)
        # Anaphora inside a newly introduced noun's relative clause or within
        # a compound command is not a reason to attach the old conversation.
        external_pronouns=[]
        for t in d:
            if t.i in local_pronouns: continue
            if t.tag_ in {"PRP","PRP$"} or t.pos_=="PRON" or self.is_demo(t):
                if self.is_external_possessive(t) or set(t.morph.get("Person"))&{"1","2"}:continue
                if t.tag_.startswith("W") or "Int" in t.morph.get("PronType") or "Rel" in t.morph.get("PronType"):continue
                if not self.is_demo(t) and t.lower_ in {"i","you","we"}:continue
                if any(i<t.i for i in introductions) and not temporal and not (doc_refs or msg_refs):
                    continue
                external_pronouns.append(t.text)
        anchors=[]
        for t in d:
            if t.is_stop or t.is_punct or t.is_space or t.like_num:continue
            if t.pos_ not in {"NOUN","PROPN","ADJ","VERB","NUM","X"}:continue
            if t.pos_=="VERB" and any(self.concept(t,k) for k in ("creation","revision","retrieval","multi")):continue
            if self.concept(t,"time"):continue
            if self.source_kind(self.lemma(t),extensions) or self.family(self.lemma(t)):
                # A topical modifier (e.g. "binary" in "binary search") is
                # still an anchor, but the generic artifact noun alone isn't.
                continue
            anchors.append(self.lemma(t))
        ack=bool(d) and all(t.is_punct or t.is_space or t.pos_=="INTJ" or t.lower_ in {"hi","hello","thanks","thank","you","ok","okay","bye","great"} for t in d)
        kind="independent"
        if doc_refs:kind="document"
        elif msg_refs:kind="message"
        elif external_pronouns or (not anchors and not ack) or (revision and not anchors):kind="unspecified"
        return dict(kind=kind,doc_refs=doc_refs,msg_refs=msg_refs,pronouns=external_pronouns,
                    anchors=anchors,elliptical=not anchors,revision=revision,retrieval=retrieval,
                    multi=multi,temporal=temporal,dependencies=dependencies,
                    action=self.lemma(action) if action is not None else "",mode=self.mode)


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
    """Explicit source IDs and metadata precede linguistic inference."""
    def __init__(self,models,budget=2000):
        self.models=models
        self.budget=budget

    def _empty(self,status,reason,**details):
        return dict(status=status,selected=[],payload=[],context_tokens=0,reason=reason,**details)

    def _payload(self,memory,ids,reason,**details):
        ids=list(dict.fromkeys(ids))
        count=sum(self.models.token_count(memory.items[i].text) for i in ids)
        if count>self.budget:
            return self._empty("clarify","Selected source exceeds context budget",requested_ids=ids,**details)
        payload=[dict(item_id=i,kind=memory.items[i].kind,filename=memory.items[i].filename,
                      original_request=memory.items[i].prompt,text=memory.items[i].text,
                      chunk_indexes=list(range(len(memory.items[i].chunks)))) for i in ids]
        return dict(status="selected",selected=ids,payload=payload,context_tokens=count,reason=reason,**details)

    @staticmethod
    def _extensions(memory):
        return {Path(memory.items[i].filename).suffix.casefold().lstrip(".") for i in memory.uploads}-{""}

    @staticmethod
    def _pool(memory,kind):
        if kind=="message":return [i for i in memory.order if memory.items[i].kind=="message"]
        if kind=="document":return list(memory.uploads)
        exts=MEDIA_EXTENSIONS.get(kind,{kind})
        return [i for i in memory.uploads if Path(memory.items[i].filename).suffix.casefold().lstrip(".") in exts]

    def _names(self,memory,prompt):
        q=prompt.casefold()
        named=[]; rest=q
        for i in memory.uploads:
            name=Path(memory.items[i].filename).name.casefold()
            if name and re.search(r"(?<!\w)"+re.escape(name)+r"(?!\w)",q):
                named.append(i)
                rest=re.sub(r"(?<!\w)"+re.escape(name)+r"(?!\w)"," ",rest)
        if len({Path(memory.items[i].filename).name.casefold() for i in named})<len(named):
            return [],rest,"Duplicate filename"
        ext=self._extensions(memory)|{x for es in MEDIA_EXTENSIONS.values() for x in es}|{"doc","docx","txt","py","md"}
        pat=r"(?<!\w)[\w.-]+\.(?:"+"|".join(re.escape(e) for e in sorted(ext))+r")(?!\w)"
        if re.search(pat,rest):
            return [],rest,"Named file not available in this session"
        return named,rest,None

    def _addresses(self,memory,text):
        """Generate numbers with num2words; source labels use actual nouns."""
        nmax=max(25,len(memory.order)+2)
        numbers={}; ordinals={}
        for i in range(1,nmax+1):
            numbers[self.models.num2words(i,lang="en").casefold()]=i
            numbers[str(i)]=i
            ordinals[self.models.num2words(i,to="ordinal",lang="en").casefold()]=i
            ordinals[self.models.num2words(i,to="ordinal_num",lang="en").casefold()]=i
        e=self._extensions(memory); d=self.models.parse(text)
        matched=[]
        # Exact addressing relies on nouns in the prompt rather than an English
        # plural dictionary; spaCy supplies their lemmas.
        for t in d:
            kind=self.models.source_kind(self.models.lemma(t),e)
            if kind is None:continue
            pool=self._pool(memory,kind)
            left=text[max(0,t.idx-100):t.idx].casefold()
            right=text[t.idx+len(t.text):].casefold()
            # Scope quantifier/ordinal to the source noun (not question numbers).
            modifier=r"\s+(?:(?:uploaded|attached|previous|earlier|original)\s+){0,3}$"
            ordinal=r"(?:"+"|".join(re.escape(x) for x in sorted(ordinals,key=len,reverse=True))+r"|last|latest|\d+(?:st|nd|rd|th))"
            cardinal=r"(?:"+"|".join(re.escape(x) for x in sorted(numbers,key=len,reverse=True))+r"|\d+)"
            # "last two answers", "first three documents".
            range_match=re.search(rf"\b(first|last)\s+({cardinal}){modifier}",left)
            if range_match:
                value=range_match.group(2); n=numbers.get(value,int(value) if value.isdigit() else 0)
                if not 1<=n<=len(pool):return [],"Requested source count unavailable"
                matched.extend(pool[:n] if range_match.group(1)=="first" else pool[-n:])
                continue
            pos=re.search(rf"\b({ordinal}(?:\s*(?:,|and|&)\s*{ordinal})*){modifier}",left)
            if pos:
                for x in re.findall(ordinal,pos.group(1)):
                    i=len(pool) if x in {"last","latest"} else ordinals.get(x,0)
                    if not i and x[0].isdigit():i=int(re.match(r"\d+",x).group())
                    if not 1<=i<=len(pool):return [],"Requested source position unavailable"
                    matched.append(pool[i-1])
                continue
            after=re.match(r"\s*(?:#\s*|number\s+)?(\d+)\b",right)
            if after:
                i=int(after.group(1))
                if not 1<=i<=len(pool):return [],"Requested source position unavailable"
                matched.append(pool[i-1]); continue
            quant=re.search(r"\b(all|both)"+modifier,left)
            if quant:
                if not pool or (quant.group(1)=="both" and len(pool)!=2):
                    return [],"Requested source set ambiguous or unavailable"
                matched.extend(pool)
                continue
            count=re.search(rf"\b(?:my|our|your|the)\s+({cardinal}){modifier}",left)
            if count and ("Plur" in t.morph.get("Number") or t.tag_=="NNS"):
                value=count.group(1); n=numbers.get(value,int(value) if value.isdigit() else 0)
                if not n or n!=len(pool):return [],"Select the requested sources"
                matched.extend(pool)
        return list(dict.fromkeys(matched)),None

    def _rank(self,memory,prompt,ids,families=()):
        # BM25L library uses positive IDFs, including in tiny session histories.
        docs=[list(self.models.terms(memory.items[i].search_text())) for i in ids]
        query=list(self.models.terms(prompt))
        vocab=set(x for row in docs for x in row)
        # Expand only into words present among actual candidates, only when
        # WordNet identifies a shared common sense. No unlabeled embeddings.
        expansion=[word for word in vocab-set(query) if any(self.models.similar(word,q,"n") or self.models.similar(word,q,"v") for q in query)]
        expanded=query+expansion
        if not any(docs): scores=[0.0]*len(ids)
        else:scores=self.models.BM25L(docs).get_scores(expanded)
        overlap=[len(set(query)&set(doc)) for doc in docs]
        maximum=max(scores,default=0) or 1
        rows=[]
        targets=set(families)-{"generic","message"}
        for i,score,shared in zip(ids,scores,overlap):
            item=memory.items[i]
            fs=self.models.families(item.prompt)
            body=self.models.families(item.text)
            match=bool(targets&fs)
            value=float(score)/maximum+0.2*shared+0.65*match+0.15*bool(targets&body)+0.10*(item.position+1)/max(1,len(memory.order))
            rows.append(dict(id=i,bm25=float(score),overlap=shared,score=value,
                             target_match=sorted(targets&fs),families=sorted(fs),topic=memory.topics[i]))
        rows.sort(key=lambda r:r["score"],reverse=True)
        return rows

    def _message(self,memory,prompt,ids,evidence):
        if not ids:return self._empty("clarify","No previous message available",analysis=evidence)
        families=[f for ref in evidence["msg_refs"] for f in ref["families"]]
        if not families or set(families)<={"message","generic"} and not evidence["anchors"]:
            return self._payload(memory,[ids[-1]],"Recent conversational antecedent",analysis=evidence)
        ranked=self._rank(memory,prompt,ids,families)
        # Prefer a compatible revision in the same branch. A later explanation
        # is not automatically a revised code artifact.
        best=ranked[0]
        original=bool(re.search(r"\b(?:original|initial|first)\b",prompt,re.I))
        if not original:
            for r in ranked[1:]:
                if best["id"] in memory.graph.get(r["id"],()) and r["target_match"] and r["score"]>=best["score"]*0.65:
                    best=r
        if len(ranked)>1 and ranked[0]["overlap"]==0 and not ranked[0]["target_match"]:
            return self._empty("clarify","Referenced prior artifact uncertain",analysis=evidence,candidates=ranked)
        return self._payload(memory,[best["id"]],"Ranked message reference",analysis=evidence,candidates=ranked)

    def select(self,memory,prompt,reference_ids=None):
        if reference_ids is not None:
            ids=list(dict.fromkeys(reference_ids))
            if any(i not in memory.items for i in ids):return self._empty("clarify","Source not available in session")
            if not ids:return self._empty("independent","Explicit no history")
            return self._payload(memory,ids,"Explicit user selection")
        if not prompt.strip():return self._empty("clarify","Enter a request")
        if RESET.search(prompt):return self._empty("independent","Explicit new context")
        excludes=list(EXCLUDE.finditer(prompt))
        if excludes:
            import copy
            kinds={self.models.source_kind(m.group(2).casefold().rstrip("s")) or ("message" if m.group(2).casefold()=="replies" else "document") for m in excludes}
            view=copy.copy(memory)
            view.order=[i for i in memory.order if not ("message" in kinds and memory.items[i].kind=="message") and not (kinds-{"message"} and memory.items[i].kind=="document")]
            view.items={i:memory.items[i] for i in view.order}
            view.uploads=[i for i in memory.uploads if i in view.items]
            view.graph={i:tuple(p for p in memory.graph[i] if p in view.items) for i in view.order}
            cleaned=EXCLUDE.sub("",prompt).strip(" ,:;.")
            cleaned=re.sub(r"^(?:and|but|then)\b\s*","",cleaned,flags=re.I)
            return self.select(view,cleaned) if cleaned else self._empty("independent","Explicit source exclusion")
        extensions=self._extensions(memory)
        # Current embedded payload: analyze the instruction, not this content.
        header,sep,body=prompt.partition(":")
        if not sep and "```" in prompt:header,sep,body=prompt.partition("```")
        if sep and body.strip():
            he=self.models.analyze(header,extensions)
            # A demonstrative referring to the supplied text is local;
            # explicit past/source possessives still demand history.
            explicit_past=he["temporal"] or any(m["past_clause"] for m in he["doc_refs"]+he["msg_refs"]) or bool(re.search(r"\b(?:uploaded|attached|previous|earlier|your|my|our)\b",header,re.I))
            if not explicit_past:
                named,_,err=self._names(memory,header)
                if not named and not err:return self._empty("independent","Current prompt supplies its own content",analysis=he)
            prompt_for_refs=header
        else:prompt_for_refs=prompt
        evidence=self.models.analyze(prompt_for_refs,extensions)
        named,masked,error=self._names(memory,prompt_for_refs)
        if error:
            # A file being created is not necessarily a past source.
            if evidence["kind"]!="independent" or evidence["retrieval"] or evidence["multi"]:
                return self._empty("clarify",error,analysis=evidence)
        ordered,missing=self._addresses(memory,masked)
        if missing:return self._empty("clarify",missing,analysis=evidence)
        ids=list(dict.fromkeys(named+ordered))
        if ids:
            # Explicit file + a separate implicit earlier answer may both be referenced.
            if evidence["msg_refs"] and all(memory.items[i].kind=="document" for i in ids):
                if evidence["multi"] or re.search(r"\band\b",prompt_for_refs,re.I):
                    msg=self._message(memory,prompt_for_refs,self._pool(memory,"message"),evidence)
                    if msg["status"]!="selected":return msg
                    ids.extend(msg["selected"])
            return self._payload(memory,ids,"Explicit filename or library-generated source address",analysis=evidence)
        if evidence["kind"]=="independent":
            return self._empty("independent","No historical dependency in grammatical analysis",analysis=evidence)
        if evidence["kind"]=="document":
            chosen=[]
            kinds=list(dict.fromkeys(x["kind"] for x in evidence["doc_refs"]))
            if len(kinds)>1 and "document" in kinds:kinds.remove("document")
            for k in kinds:
                pool=self._pool(memory,k)
                if not pool:return self._empty("clarify","No source of the requested type",analysis=evidence)
                if len(pool)==1:chosen.extend(pool);continue
                if evidence["multi"] and len(pool)==2:chosen.extend(pool);continue
                ranked=self._rank(memory,prompt_for_refs,pool)
                # Source type/boilerplate word overlap is not sufficient.
                source_words={self.models.lemma(t) for t in self.models.parse(prompt_for_refs) if self.models.source_kind(self.models.lemma(t),extensions)}
                query=set(self.models.terms(prompt_for_refs))-source_words
                matches=[len(query&set(self.models.terms(memory.items[i].search_text()))) for i in pool]
                if max(matches,default=0)==0 or matches.count(max(matches))>1:
                    return self._empty("clarify","Multiple possible uploaded sources",analysis=evidence,candidates=ranked)
                chosen.append(pool[matches.index(max(matches))])
            if evidence["msg_refs"] and evidence["multi"]:
                msg=self._message(memory,prompt_for_refs,self._pool(memory,"message"),evidence)
                if msg["status"]!="selected":return msg
                chosen.extend(msg["selected"])
            return self._payload(memory,chosen,"Dependency-linked upload reference",analysis=evidence)
        if evidence["kind"]=="message":
            return self._message(memory,prompt_for_refs,self._pool(memory,"message"),evidence)
        messages=self._pool(memory,"message")
        if messages:return self._payload(memory,[messages[-1]],"Elliptical follow-up to recent turn",analysis=evidence)
        if len(memory.uploads)==1 and evidence["pronouns"]:
            return self._payload(memory,memory.uploads,"Only possible referenced antecedent",analysis=evidence)
        return self._empty("clarify","Specify topic or intended source",analysis=evidence)
