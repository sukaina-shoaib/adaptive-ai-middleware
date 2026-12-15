"""Askly V39 V_composed inference. Load only trusted local model exports."""
from pathlib import Path
import hashlib, json, threading
import numpy as np
import scipy.sparse as sp
from scipy.special import softmax
from sklearn.preprocessing import normalize
import joblib

LABELS=['Text','Code','Image','Diagram','Chart']
PAT=((np.arange(32)[:,None]>>np.arange(5))&1).astype(int)
CARD=PAT.sum(1)
PATTERNS=PAT
PAIRS=[(i,j) for i in range(5) for j in range(i+1,5)]
PAIR_BITS=np.stack([PAT[:,i]*PAT[:,j] for i,j in PAIRS],axis=1)
MAX_LEN=128
OVERLAP=32
BATCH=4


def norm(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)

def span_summary(r):
    h=np.asarray(r['states'],dtype=np.float32)
    blocks=[]
    for width in (4,8,16):
        if len(h)==0: v=np.asarray(r['pool'])[None,:]
        else:
            starts=list(range(0,max(1,len(h)-width+1),max(1,width//2)))
            starts=sorted(set(starts+[max(0,len(h)-width)]))
            v=norm(np.stack([h[s:s+width].mean(0) for s in starts]))
        blocks.extend([v.max(0),v.min(0),v.std(0)])
    return np.concatenate(blocks).astype(np.float32)

def margin(m,x):
    if isinstance(m,tuple):return np.full(x.shape[0],8 if m[1] else -8,dtype=float)
    return m.decision_function(x)

def aligned_prob(model,x,nclasses):
    if hasattr(model,'predict_proba'): q=model.predict_proba(x)
    else:
        z=model.decision_function(x)
        if z.ndim==1:z=np.column_stack([-z,z])
        q=softmax(z,axis=1)
    out=np.zeros((x.shape[0],nclasses),dtype=float)
    out[:,model.classes_.astype(int)]=q
    return out

def structured_features(local,weighted,prohibit,prob,card):
    # Each row has one feature vector per possible target vector.
    count=len(local); bits=np.broadcast_to(PATTERNS,(count,32,5)); pair=np.broadcast_to(PAIR_BITS,(count,32,10))
    logp=np.log(np.maximum(prob,1e-5))[:,:,None]; logc=np.log(np.maximum(card[:,CARD],1e-5))[:,:,None]
    pair_evidence=np.stack([np.minimum(local[:,i],local[:,j]) for i,j in PAIRS],axis=1)
    return np.concatenate([bits, bits*local[:,None,:],bits*weighted[:,None,:],bits*prohibit[:,None,:],pair,pair*pair_evidence[:,None,:],logp,logc],axis=2).astype(np.float64)

def structured_logits(x,model):
    return ((x-x.mean(1,keepdims=True))/model['scale'])@model['weight']

def logp(p): return np.log(np.maximum(p,1e-10))

def features(p,kind):
    # Shared coefficients across all 32 candidate combinations, not 32 separate models.
    avg=p.mean(1); lp=logp(p); center=logp(avg)
    residual=(lp-center[:,None,:]).transpose(0,2,1)
    shape=(len(p),32)
    card=np.broadcast_to(CARD,shape)
    if kind=='calibrated': return residual
    agreement=np.stack([p.max(1)-avg,p.min(1)-avg,p.std(1),np.broadcast_to((CARD>1).astype(float),shape)],axis=-1)
    if kind=='agreement': return np.concatenate([residual,agreement],axis=-1)
    # Learn small corrections for cardinality and label inclusion; no hardcoded intent rules.
    labels=np.broadcast_to(PAT,(len(p),32,5))
    return np.concatenate([residual,agreement,labels,(card/5)[...,None],(card**2/25)[...,None]],axis=-1)

def segments(s):
    words=s.split(); return [' '.join(words[i:i+12]) for i in range(0,max(1,len(words)),6)]

def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

class Encoder:
    def __init__(self,model_path,tokenizer_path):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tok=Tokenizer.from_file(str(tokenizer_path))
        self.tok.no_truncation();self.tok.no_padding()
        tok=self.tok
        special_sets=[('[CLS]','[SEP]','[PAD]'),('<s>','</s>','<pad>')]
        resolved=next(([tok.token_to_id(x) for x in names] for names in special_sets if all(tok.token_to_id(x) is not None for x in names)),None)
        if resolved is None: raise ValueError('Tokenizer special tokens missing')
        self.cls,self.sep,self.pad=resolved
        probe=tok.encode('Tokenizer verification',add_special_tokens=False).ids
        if tok.encode('Tokenizer verification',add_special_tokens=True).ids != [self.cls]+probe+[self.sep]: raise ValueError('Tokenizer postprocessing mismatch')
        options=ort.SessionOptions(); options.intra_op_num_threads=1; options.inter_op_num_threads=1
        options.enable_cpu_mem_arena=False;options.enable_mem_pattern=False;options.enable_mem_reuse=True
        options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        self.sess=ort.InferenceSession(str(model_path),sess_options=options,providers=['CPUExecutionProvider'])
        self.input_names={x.name for x in self.sess.get_inputs()}
        if not {'input_ids','attention_mask'}<=self.input_names or not self.input_names<={'input_ids','attention_mask','token_type_ids','position_ids'}: raise ValueError('Unexpected ONNX inputs')
        self.state_name=next((o.name for o in self.sess.get_outputs() if len(o.shape)==3),None)
        if self.state_name is None: raise ValueError('ONNX token states missing')

    def encode_many(self,strings):
        tok,cls,sep,pad=self.tok,self.cls,self.sep,self.pad
        sess,input_names,state_name=self.sess,self.input_names,self.state_name
        enc=tok.encode_batch(strings,add_special_tokens=False)
        accum=[None]*len(enc);count=[np.zeros(len(e.ids),dtype=np.float32) for e in enc];wins=[[] for e in enc]
        tasks=[]; cap=MAX_LEN-2; step=cap-OVERLAP; assert step>0
        for i,e in enumerate(enc):
            ids=e.ids
            for s in range(0,max(len(ids),1),step):
                t=min(s+cap,len(ids));tasks.append((i,s,t,ids[s:t]))
                if t==len(ids):break
        for z in range(0,len(tasks),BATCH):
            batch=tasks[z:z+BATCH];width=max(len(t[3])+2 for t in batch)
            ids=np.full((len(batch),width),pad,np.int64); mask=np.zeros_like(ids)
            for j,(_,s,t,seq) in enumerate(batch):
                ids[j,:len(seq)+2]=[cls]+seq+[sep];mask[j,:len(seq)+2]=1
            feed={'input_ids':ids,'attention_mask':mask}
            if 'token_type_ids' in input_names:feed['token_type_ids']=np.zeros_like(ids)
            if 'position_ids' in input_names:feed['position_ids']=np.tile(np.arange(width,dtype=np.int64),(len(batch),1))
            states=sess.run([state_name],feed)[0].astype(np.float32)
            for j,(i,s,t,seq) in enumerate(batch):
                v=states[j,1:1+len(seq)]
                if accum[i] is None:accum[i]=np.zeros((len(enc[i].ids),states.shape[-1]),np.float32)
                if len(v):accum[i][s:t]+=v;count[i][s:t]+=1;wins[i].append(norm(v.mean(0)))
                else:wins[i].append(norm(states[j,0]))
        output=[]
        for i,e in enumerate(enc):
            hidden=accum[i]/np.maximum(count[i][:,None],1)
            w=np.asarray(wins[i],dtype=np.float32)
            pooled=norm(hidden.mean(0)) if len(hidden) else w[0]
            output.append({'offsets':np.asarray(e.offsets,dtype=np.int32).reshape(-1,2),'states':hidden.astype(np.float16),'pool':pooled.astype(np.float32),'windows':w})
        return output

def base_features(texts,reps,bundle):
    whole=np.stack([r['pool'] for r in reps]); winmean=np.stack([r['windows'].mean(0) for r in reps]); winmax=np.stack([r['windows'].max(0) for r in reps])
    anchors=bundle['anchors']; wa=np.stack([(r['windows']@anchors.T).max(0) for r in reps]); sim=whole@anchors.T
    tf=bundle['vectorizer'].transform(texts)
    base=sp.hstack([tf,sp.csr_matrix(np.column_stack([whole,winmean,winmax]),dtype=np.float32)],format='csr')
    # Original V30/V32 local anchor pooling, not V39's separate 3456-dimensional branch.
    local=[]
    for i,r in enumerate(reps):
        h=r['states'].astype(np.float32); vectors=[]
        for width in (4,8,16):
            if len(h)==0: z=whole[i][None,:]
            else:
                step=max(1,width//2); starts=list(range(0,max(1,len(h)-width+1),step)); last=max(0,len(h)-width)
                if starts[-1]!=last: starts.append(last)
                z=norm(np.stack([h[t:t+width].mean(0) for t in starts]))
            si=z@anchors.T; vectors.append(np.concatenate([si.max(0),si.mean(0),si.min(0),si.std(0)]))
        local.append(np.concatenate(vectors).astype(np.float32))
    local=sp.csr_matrix(np.stack(local),dtype=np.float32)
    loc=[]; weighted=[]; prohibit=[]
    for j in range(5):
        d=sp.hstack([base,sp.csr_matrix(np.column_stack([whole*anchors[j],whole@anchors[j],wa[:,j],sim,wa]),dtype=np.float32)],format='csr')
        lx=sp.hstack([d,local],format='csr')
        loc.append(margin(bundle['local_model'][j],lx)); weighted.append(margin(bundle['weighted_heads'][j],d)); prohibit.append(margin(bundle['prohibition'][j],d))
    x=sp.hstack([base,local],format='csr')
    pp=aligned_prob(bundle['powerset_lr'],x,32); cc=aligned_prob(bundle['cardinality_model'],x,6)
    return np.column_stack(loc),np.column_stack(weighted),np.column_stack(prohibit),pp,cc

def expert_probability(texts,reps,bundle):
    local,weighted,p,pp,cc=base_features(texts,reps,bundle)
    a,b=bundle['decoder_weights']['J_binary_powerset']
    base=(local-bundle['thresholds']['D_local_context'])@PAT.T+a*np.log(np.maximum(pp,1e-5))+b*np.log(np.maximum(cc[:,CARD],1e-5))
    x=structured_features(local,weighted,p,pp,cc)
    rx=np.column_stack([local,weighted,pp,cc,local.max(1),np.sort(local,axis=1)[:,-2],(local>0).sum(1),np.log1p([len(s.split()) for s in texts])])
    g=bundle['gate'].predict_proba(rx)[:,1]; c=cc[:,2:].sum(1)
    if bundle['mode']=='BASELINE':
        method,t,w=bundle['route']; assert method=='L_adaptive_fusion'
        general=structured_logits(x,bundle['structured_model']); a=np.clip((g-t)*w,0,1)[:,None]
        return softmax((1-a)*base+a*general,axis=1)
    method,t,w=bundle['route']; assert method=='L_joint'
    special=structured_logits(x,bundle['structured_model']); special[:,CARD<2]=-1e6
    a=np.clip((g+c)/2*w,0,1)[:,None]
    return (1-a)*softmax(base,axis=1)+a*softmax(special,axis=1)

def composed_probability(texts,reps,model):
    whole=np.stack([r['pool'] for r in reps]); winmax=np.stack([r['windows'].max(0) for r in reps]);winmean=np.stack([r['windows'].mean(0) for r in reps])
    local=np.stack([span_summary(r) for r in reps]); blocks=np.split(local,9,axis=1)
    s=sp.csr_matrix(np.hstack([normalize(b)/3 for b in blocks]))
    g=sp.csr_matrix(np.column_stack([normalize(whole.astype(np.float32)),normalize(winmax),normalize(winmean)])/np.sqrt(3))
    v=model['vectorizer']; x=v.transform(texts).tocsr()
    l=normalize(sp.vstack([sp.csr_matrix(v.transform(segments(t)).max(axis=0)) for t in texts],format='csr'))
    x=sp.hstack([x,g,s,l],format='csr')
    heads,cal=model['heads'],model['calibrators']
    pr=np.clip(np.column_stack([c.predict_proba(h.decision_function(x)[:,None])[:,1] for h,c in zip(heads,cal)]),1e-7,1-1e-7)
    return softmax(np.log(pr)@PAT.T+np.log1p(-pr)@(1-PAT).T,axis=1)

def final_probabilities(texts,reps,bundle):
    p=np.stack([expert_probability(texts,reps,b) for b in bundle['experts']],axis=1)
    q=softmax(logp(p.mean(1))+features(p,bundle['joint_kind'])@bundle['joint_beta'],axis=1)
    a=bundle['blend']; r=composed_probability(texts,reps,bundle['composed'])
    return (1-a)*q+a*r,p,q,r

class IntentDetector:
    def __init__(self,folder=None,verify=True):
        self.folder=Path(folder) if folder else Path(__file__).resolve().parent
        manifest=json.loads((self.folder/'manifest.json').read_text(encoding='utf-8'))
        if manifest['candidate']!='V_composed' or not manifest.get('verified'): raise ValueError('Not a verified V39 export')
        if verify:
            for name,h in manifest['files_sha256'].items():
                if sha256_file(self.folder/name)!=h: raise ValueError('File hash mismatch: '+name)
        self.bundle=joblib.load(self.folder/'model.joblib')
        self.encoder=Encoder(self.folder/'encoder'/'model.onnx',self.folder/'encoder'/'tokenizer.json')
        self.lock=threading.RLock()
    def predict_batch(self,prompts):
        prompts=list(prompts)
        if not prompts or any(not isinstance(p,str) or not p.strip() for p in prompts): raise ValueError('Provide nonempty strings')
        out=[]
        with self.lock:
            for i in range(0,len(prompts),16):
                texts=prompts[i:i+16]; reps=self.encoder.encode_many(texts)
                q,*_=final_probabilities(texts,reps,self.bundle)
                for probs in q:
                    code=int(probs.argmax()); vector=PAT[code].tolist()
                    out.append(dict(intents=[k for k,v in zip(LABELS,vector) if v],target_vector=vector,combination_probability=float(probs[code]),intent_probabilities=dict(zip(LABELS,map(float,probs@PAT))),model='V39_V_composed'))
        return out
    def predict(self,prompt): return self.predict_batch([prompt])[0]
