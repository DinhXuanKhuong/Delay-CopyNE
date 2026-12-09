"""No-training, incremental CopyNE evaluation helpers. Embedded in the Kaggle notebook."""
import math
import types
import contextlib
import itertools
import time
import hashlib
from functools import lru_cache
import numpy as np
import torch
from pypinyin import pinyin, Style


def logsum(*xs):
    m = max(xs)
    return m if m == -math.inf else m + math.log(sum(math.exp(x-m) for x in xs))


def ctc_prefixes(log_probs, blank_id=0, beam_size=5, frame_topk=8):
    """CTC prefix beam search, keeping blank/nonblank masses separately.
    Include each prefix's last label even if absent from frame top-k.
    """
    lp = log_probs.detach().float().cpu().numpy() if torch.is_tensor(log_probs) else np.asarray(log_probs)
    beam = {(): (0., -math.inf)}
    for frame in lp:
        k = min(frame_topk, len(frame))
        labels = set(np.argpartition(frame, -k)[-k:].tolist()) | {blank_id}
        labels |= {p[-1] for p in beam if p}
        nxt = {}
        def add(prefix, b=-math.inf, nb=-math.inf):
            if b == -math.inf and nb == -math.inf: return
            ob, on = nxt.get(prefix, (-math.inf, -math.inf))
            nxt[prefix] = logsum(ob,b), logsum(on,nb)
        for prefix,(pb,pnb) in beam.items():
            total = logsum(pb,pnb)
            add(prefix, b=total+float(frame[blank_id]))
            for c in labels:
                if c == blank_id: continue
                v = float(frame[c])
                if prefix and c == prefix[-1]:
                    add(prefix, nb=pnb+v)
                    add(prefix+(c,), nb=pb+v)
                else:
                    add(prefix+(c,), nb=total+v)
        beam = dict(sorted(nxt.items(), key=lambda x: logsum(*x[1]), reverse=True)[:beam_size])
    return [(p,logsum(*v)) for p,v in sorted(beam.items(),key=lambda x:logsum(*x[1]),reverse=True)]


@lru_cache(maxsize=50000)
def phones(text):
    """Tone-free syllables. Heteronyms retained, without exponential expansion."""
    return tuple(frozenset(x) for x in pinyin(text, style=Style.NORMAL,
                   heteronym=True, errors=lambda s:list(s), strict=False))


def prefix_alignment_positions(decoded, ctc_text, slack=1):
    """Align complete decoded prefix to a prefix of CTC text; free CTC suffix.
    Returns several plausible NEXT-token positions, not an oracle boundary.
    """
    if not decoded: return [0]
    prev = list(range(len(ctc_text)+1))
    for i,a in enumerate(decoded,1):
        cur=[i]
        for j,b in enumerate(ctc_text,1):
            cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(a!=b)))
        prev=cur
    costs=np.asarray(prev,dtype=float)+0.03*np.abs(np.arange(len(prev))-len(decoded))
    best=int(costs.argmin())
    return list(range(max(0,best-slack),min(len(ctc_text),best+slack)+1))


class PhoneticSelector:
    """CTC phonetic prefix shortlist + learned CopyNE attention rescue.
    Does not use references/NE labels. Entity IDs remain global and stable.
    """
    def __init__(self, pool, ctc_evidence, top_k=200, rescue_k=16,
                 max_prefix=3, slack=1, min_phone_match=1, score_margin=1.25, lexicon=None):
        self.pool=pool; self.evidence=ctc_evidence; self.top_k=top_k
        self.rescue_k=rescue_k; self.max_prefix=max_prefix; self.slack=slack
        self.min_phone_match=min_phone_match; self.score_margin=score_margin
        self.entity_phones=lexicon.entity_phones if lexicon is not None else [phones(w) for w in pool]
        # Inverted index: (position, syllable) -> entity IDs. Each NE's heteronyms survive.
        self.postings=lexicon.postings if lexicon is not None else {}
        if lexicon is None:
            for idx,ph in enumerate(self.entity_phones):
                for j,opts in enumerate(ph[:max_prefix]):
                    for syllable in opts: self.postings.setdefault((j,syllable),set()).add(idx)
        self.cache={}; self.used=set(); self.calls=0; self.active_sum=0
        self.fallbacks=0; self.reentries=0; self.previous=set(); self.ever=set()

    def phonetic_scores(self, decoded):
        if decoded in self.cache: return self.cache[decoded]
        scores=np.full(len(self.pool),-np.inf,dtype=np.float32)
        if not self.evidence:
            self.cache[decoded]=scores; return scores
        best_lp=self.evidence[0][1]
        for ctc_text,lp in self.evidence:
            ph=phones(ctc_text)
            for start in prefix_alignment_positions(decoded,ctc_text,self.slack):
                if start>=len(ph): continue
                active=None
                for j in range(min(self.max_prefix,len(ph)-start)):
                    matches=set()
                    for syllable in ph[start+j]: matches |= self.postings.get((j,syllable),set())
                    active=matches if active is None else active & matches
                    if not active: break
                    m=j+1
                    if m<self.min_phone_match: continue
                    ids=np.fromiter(active,dtype=np.int64)
                    # Stronger evidence with longer prefix, mild preference for best CTC path.
                    val=2.*m+0.05*max(-20.,lp-best_lp)
                    scores[ids]=np.maximum(scores[ids],val)
                    # Preserve a complete short NE alongside a longer shared-prefix NE.
                    complete=np.array([idx for idx in ids if len(self.entity_phones[idx])==m],dtype=np.int64)
                    if len(complete):
                        full_val=2.*self.max_prefix+0.05*max(-20.,lp-best_lp)
                        scores[complete]=np.maximum(scores[complete],full_val)
        self.cache[decoded]=scores
        return scores

    def choose(self, decoded, learned_scores):
        scores=self.phonetic_scores(decoded)
        finite=np.isfinite(scores)
        if not finite.any():
            chosen=np.arange(len(self.pool),dtype=np.int64); fallback=True
        else:
            candidates=np.flatnonzero(finite & (scores >= scores[finite].max()-self.score_margin))
            # Native attention only breaks phonetic ties; it is not a new trained retriever.
            order=np.lexsort((candidates,-learned_scores[candidates],-scores[candidates]))
            chosen=candidates[order[:self.top_k]]
            n=min(self.rescue_k,len(self.pool))
            if n:
                rescue=np.argsort(-learned_scores,kind='stable')[:n]
                chosen=np.union1d(chosen,rescue)
            fallback=False
        return chosen,fallback



class BudgetSelector(PhoneticSelector):
    """phonetic: legacy top-K + rescue; exact: reserve rescue, fill to exactly min(K,N)."""
    def __init__(self,*args,budget_mode='phonetic',fallback='full',**kwargs):
        super().__init__(*args,**kwargs)
        self.budget_mode=budget_mode;self.fallback_policy=fallback;self.last_selection={}

    def choose(self,decoded,learned_scores):
        scores=self.phonetic_scores(decoded);finite=np.isfinite(scores)
        raw_order=np.argsort(-learned_scores,kind='stable')
        n=len(self.pool);k=min(self.top_k,n)
        fallback_kind=None
        if finite.any():
            candidates=np.flatnonzero(finite & (scores>=scores[finite].max()-self.score_margin))
            order=np.lexsort((candidates,-learned_scores[candidates],-scores[candidates]))
            phonetic=candidates[order].tolist()
        else:
            candidates=[];phonetic=[];fallback_kind=self.fallback_policy
        if fallback_kind=='full':
            chosen=np.arange(n,dtype=np.int64);fallback_full=True
        elif self.budget_mode=='exact':
            # Rescue occupies part of the K budget; completion uses raw attention, never GT.
            chosen=[];seen=set()
            for idx in itertools.chain(raw_order[:min(self.rescue_k,k)],phonetic,raw_order):
                idx=int(idx)
                if idx not in seen:chosen.append(idx);seen.add(idx)
                if len(chosen)==k:break
            chosen=np.asarray(chosen,dtype=np.int64);fallback_full=False
        elif fallback_kind=='attention':
            chosen=raw_order[:k];fallback_full=False
        else:
            chosen=np.union1d(np.asarray(phonetic[:k],dtype=np.int64),raw_order[:min(self.rescue_k,n)])
            fallback_full=False
        self.last_selection={'phonetic_eligible':len(candidates),'fallback_kind':fallback_kind,
                             'budget_mode':self.budget_mode,'requested_k':self.top_k}
        return chosen,fallback_full

CONTEXT_KEY_CACHE={}

@contextlib.contextmanager
def patched_decode(model, encoder_out, encoder_mask, ctx_emb, ctx_ids,
                   committed_ids, selector, id_to_token, pool, collector, audit_events=None):
    """Use the author's beam/copy implementation with reversible runtime hooks.
    Apply mask BEFORE normalization and Dict representation; preserve null at last row.
    Recompute from SOS whenever encoder memory changes. No source or weight edits.
    """
    dec=model.decoder; att=dec.conatt
    originals=(model._forward_encoder,dec.forward_one_step,att.forward,model.batch_build_hyps)
    old_encoder,old_step,old_att,old_build=originals
    n=len(pool); mask=None; forced=False; pending=None
    histories=None; final_real=None; score_hist=None; step_logp=None
    n_vocab=model.vocab_size
    context_lengths=ctx_ids.ne(-1).sum(-1).detach().cpu().tolist()
    cached_context_keys=None
    if selector is not None or ACTIVE_VERIFIER is not None:
        key=(id(att),ctx_emb.data_ptr(),str(ctx_emb.device),str(ctx_emb.dtype))
        if key not in CONTEXT_KEY_CACHE:CONTEXT_KEY_CACHE[key]=att.cocoder_w(ctx_emb)
        cached_context_keys=CONTEXT_KEY_CACHE[key]
    current_lengths=None

    def tokens_text(ids):
        return ''.join(id_to_token.get(int(x),'') for x in ids
                       if int(x) not in (model.sos,model.eos,-1))

    def cached_encoder(self,*args,**kwargs): return encoder_out,encoder_mask

    def masked_attention(self,d_h,c_h,need_att_mask,preatt=None):
        # Only SimpleAttention is supported; checked before experiment.
        # FULL is an exact call to the author's attention.
        if (selector is None and ACTIVE_VERIFIER is None) or forced:
            return old_att(d_h,c_h,need_att_mask,preatt)
        assert d_h.shape[1]==1 and c_h.shape[0]==n+1
        q=self.decoder_w(d_h[:,0]); keys=cached_context_keys
        raw=q @ keys.T / math.sqrt(self.att_dim)
        keep_cpu=np.zeros(tuple(raw.shape),dtype=bool)
        raw_cpu=raw[:,:n].detach().float().cpu().numpy()
        selections=[]
        for b,txt in enumerate(collector['_prefixes']):
            if collector['_pending_rows'][b] or collector['_finished_rows'][b]:
                keep_cpu[b,:]=True
                selections.append({'active_ids':None,'fallback_full':False})
                continue
            ids,fallback=selector.choose(txt,raw_cpu[b]) if selector is not None else (np.arange(n),False)
            keep_cpu[b,ids]=True
            info={'active_ids':None if fallback else ids.tolist(),'fallback_full':bool(fallback)}
            if selector is not None and audit_events is not None:
                event_id=len(audit_events)
                info['audit_event_id']=event_id
                audit_events.append({'event_id':event_id,'beam_row':b,
                    'decoder_step':collector['_step'],'prefix':txt,
                    'active_ids':None if fallback else ids.tolist(),
                    'active_count':len(ids),'dictionary_size':n,
                    'fallback_full':bool(fallback),'on_best_path':False,
                    **getattr(selector,'last_selection',{})})
            selections.append(info)
        keep_cpu[:,-1]=True
        keep=torch.as_tensor(keep_cpu,device=raw.device)
        raw=raw.masked_fill(~keep,-float('inf'))
        p=raw.softmax(-1)
        if ACTIVE_VERIFIER is not None:
            p=ACTIVE_VERIFIER.apply(p,collector['_prefixes'],[a or b for a,b in zip(collector['_pending_rows'],collector['_finished_rows'])])
            raw=p.log()
        collector['_selections']=selections
        return (p @ c_h).unsqueeze(1),p.unsqueeze(1),raw.unsqueeze(1)

    def step(self,memory,memory_mask,tgt,tgt_mask,cache=None,context=None,**kwargs):
        nonlocal forced,step_logp
        i=tgt.shape[1]-1
        forced=i<len(committed_ids)
        if (selector is not None or ACTIVE_VERIFIER is not None) and not forced:
            batch_ids=tgt[:,1:].detach().cpu().tolist()
            collector['_prefixes']=[tokens_text(x) for x in batch_ids]
            collector['_finished_rows']=[model.eos in x for x in batch_ids]
            collector['_step']=i
            collector['_pending_rows']=[False]*len(batch_ids) if current_lengths is None else [n>tgt.shape[1] for n in current_lengths]
        else:collector['_prefixes']=[]
        collector['_selections']=None
        logp,new_cache=old_step(memory,memory_mask,tgt,tgt_mask,cache,context,**kwargs)
        if forced:
            logp=torch.full_like(logp,-float('inf'));logp[:,committed_ids[i]]=0.
        step_logp=logp
        return logp,new_cache

    def build(self,best_k_pred,best_hyps_index,real_hyps,real_len,step,context_tensor,n_c):
        nonlocal histories,final_real,score_hist,current_lengths
        count=real_hyps.shape[0]
        if histories is None: histories=[[] for _ in range(count)]
        if score_hist is None: score_hist=[0.]+[-math.inf]*(count-1)
        last_tokens=real_hyps.gather(1,(real_len-1).unsqueeze(1)).squeeze(1)
        ancestors,choices,lens,lasts=torch.stack((best_hyps_index,best_k_pred,real_len,last_tokens)).detach().cpu().tolist()
        chosen_costs=step_logp[best_hyps_index,best_k_pred].detach().float().cpu().tolist()
        new_hist=[]; new_scores=[]
        for parent,choice,chosen_cost in zip(ancestors,choices,chosen_costs):
            hist=histories[parent]
            # Original beam emits an already-selected entity over later token steps at zero cost.
            expand=(lens[parent]==step)
            finished=(lasts[parent]==model.eos and lens[parent]>1)
            cost=0. if not expand or finished else chosen_cost
            new_scores.append(score_hist[parent]+cost)
            if expand and not finished and step-1>=len(committed_ids):
                sel=collector.get('_selections')
                active=(sel[parent] if sel is not None else {'active_ids':None,'fallback_full':False})
                copied=choice-n_c if choice>=n_c else None
                end=step if copied is None else step-1+context_lengths[copied]
                entry={'start':step-1,'end':end,'copy_id':copied,
                       'token_id':None if copied is not None else choice,**active}
                hist=hist+[entry]
            new_hist.append(hist)
        histories=new_hist;score_hist=new_scores
        result=old_build(best_k_pred,best_hyps_index,real_hyps,real_len,step,context_tensor,n_c)
        final_real=result[0]
        current_lengths=result[1].detach().cpu().tolist()
        collector['_histories']=histories;collector['_scores']=score_hist
        collector['_real']=final_real
        return result
    try:
        model._forward_encoder=types.MethodType(cached_encoder,model)
        dec.forward_one_step=types.MethodType(step,dec)
        att.forward=types.MethodType(masked_attention,att)
        model.batch_build_hyps=types.MethodType(build,model)
        yield
    finally:
        model._forward_encoder,dec.forward_one_step,att.forward,model.batch_build_hyps=originals


def trim_ids(xs,eos):
    out=[]
    for x in xs:
        x=int(x)
        if x==eos or x==-1: break
        out.append(x)
    return out


@torch.inference_mode()
def decode_cached(model,enc,encmask,ctx_ids,ctx_emb,pool,id_to_token,beam_size,
                  copy_threshold,committed=(),selector=None,audit_events=None):
    collector={}
    with patched_decode(model,enc,encmask,ctx_emb,ctx_ids,list(committed),selector,
                        id_to_token,pool,collector,audit_events):
        # _forward_encoder is cached; placeholder speech never reaches the acoustic encoder.
        hyp,score=model.copy_recognize(enc.new_zeros((1,1,1)),
            torch.ones(1,dtype=torch.int32,device=enc.device),beam_size=beam_size,
            context=ctx_emb,context_tensor=ctx_ids,copy_threshold=copy_threshold)
    out=trim_ids(hyp[0].tolist(),model.eos)
    assert out[:len(committed)]==list(committed),'Decoder violated committed prefix'
    scores=collector.get('_scores',[])
    if scores:
        b=max(range(len(scores)),key=scores.__getitem__)
        assert math.isclose(scores[b],float(score[0]),rel_tol=2e-4,abs_tol=2e-3), 'Beam score trace mismatch'
        assert trim_ids(collector['_real'][b,1:].tolist(),model.eos)==out
        path=collector['_histories'][b]
    else: path=[]
    if audit_events is not None:
        selected={x['audit_event_id'] for x in path if 'audit_event_id' in x}
        for ev in audit_events:ev['on_best_path']=ev['event_id'] in selected
    return out,path


def commit_cut(current,previous,ages,path,hold_tokens,stable_updates,eos,final=False):
    """Longest stable common prefix, minus holdback; never split a copy action."""
    newages=[];equal=True
    for i,tok in enumerate(current):
        equal=equal and i<len(previous) and tok==previous[i]
        newages.append((ages[i]+1) if equal and i<len(ages) else 1)
    if final:return len(current),newages
    cut=0
    for age in newages:
        if age<stable_updates:break
        cut+=1
    cut=min(cut,max(0,len(current)-hold_tokens))
    for item in path:
        if item['copy_id'] is not None and item['start']<cut<item['end']:
            cut=item['start']
    return cut,newages


def feature_endpoints(n_frames,frame_shift_ms,frame_length_ms,chunk_seconds,min_frames=40):
    duration=((n_frames-1)*frame_shift_ms+frame_length_ms)/1000.
    points=[]
    for t in np.arange(chunk_seconds,duration,chunk_seconds):
        n=int(math.floor((t*1000-frame_length_ms)/frame_shift_ms))+1
        if n>=min_frames and (not points or n>points[-1]):points.append(min(n,n_frames))
    if not points or points[-1]!=n_frames:points.append(n_frames)
    return points


def protect_open_entity_prefix(ids,cut,already_committed,render_symbols,lexicon):
    """Do not commit through a tentative suffix that could still grow into a longer NE.
    Same dictionary-derived guard for FULL and DYNAMIC; uses no reference labels.
    A heuristic, since tentative tokens themselves may contain recognition errors.
    """
    max_len=max(map(len,lexicon.entity_phones),default=0)
    for start in range(max(already_committed,len(ids)-max_len),cut):
        text=''.join(render_symbols.get(int(x),'') for x in ids[start:])
        ph=phones(text)
        if not ph:continue
        candidate=None
        for j,opts in enumerate(ph[:lexicon.max_prefix]):
            hits=set()
            for v in opts:hits |= lexicon.postings.get((j,v),set())
            candidate=hits if candidate is None else candidate & hits
            if not candidate:break
        for idx in candidate or ():
            target=lexicon.entity_phones[idx]
            if len(ph)<len(target) and all(a & b for a,b in zip(ph,target)):
                return start
    return cut
