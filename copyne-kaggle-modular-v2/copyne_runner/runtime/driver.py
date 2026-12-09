"""Inference reads features/config only. GT audit runs separately after predictions."""
LEXICON_CACHE={}

def cuda_sync():
    if DEVICE.type=='cuda':torch.cuda.synchronize(DEVICE)

def ids_text(ids):
    return ''.join(render_symbols.get(int(i),'淦') for i in ids)

def char_token_map(ids):
    return [j for j,tok in enumerate(ids) for _ in render_symbols.get(int(tok),'淦')]

@torch.inference_mode()
def encode_received(feat):
    if DEVICE.type=='cuda' and not feat.is_pinned():feat=feat.pin_memory()
    speech=feat.unsqueeze(0).to(DEVICE,non_blocking=True)
    lengths=torch.tensor([len(feat)],dtype=torch.int32,device=DEVICE)
    return model._forward_encoder(speech,lengths,decoding_chunk_size=-1,
        num_decoding_left_chunks=-1,simulate_streaming=False)

def avoid_split(cut,path,committed):
    # Recheck AFTER all guards, including open-entity-prefix protection.
    while True:
        new=cut
        for action in path:
            if action['copy_id'] is not None and action['start']<new<action['end']:
                new=action['start']
        new=max(new,committed)
        if new==cut:return cut
        cut=new

@torch.inference_mode()
def evaluate_audio(features,experiment):
    global ACTIVE_VERIFIER
    ACTIVE_VERIFIER=None
    mode=experiment['mode'];pr=experiment['pruning'];vr=experiment['verifier'];dl=experiment['delay']
    nframes=len(features);duration=((nframes-1)*FRAME_SHIFT+FRAME_LENGTH)/1000.
    endpoints=([nframes] if mode=='offline' else feature_endpoints(nframes,FRAME_SHIFT,FRAME_LENGTH,CHUNK_SECONDS))
    committed=[];previous=[];ages=[];commits=[];copies=[];chunks=[];all_events=[];trace=[]
    elapsed=0.;active_sum=decisions=fallbacks=revisions=0;used=set();ever=set();previous_active=set();reentries=0
    verification={'checked':0,'penalized':0,'unknown':0}
    lexicon=None
    if pr['enabled'] or dl['enabled'] and dl['protect_open_prefix']:
        key=pr['max_prefix']
        if key not in LEXICON_CACHE:LEXICON_CACHE[key]=PhoneticSelector(full_pool,[],max_prefix=key)
        lexicon=LEXICON_CACHE[key]
    for chunk_index,end in enumerate(endpoints):
        final=end==nframes;received=((end-1)*FRAME_SHIFT+FRAME_LENGTH)/1000.
        cuda_sync();started=time.perf_counter()
        enc,mask=encode_received(features[:end])
        need_ctc=pr['enabled'] or vr['enabled'] and vr['weight']>0 or mode=='stream' and dl['enabled'] and dl['acoustic_guard'] and not final
        lp=None;evidence=[];guard_count=None
        if need_ctc:
            lp=model.ctc.log_softmax(enc)[0].clone();lp[:,model.eos]=-float('inf')
            if mode=='stream' and dl['enabled'] and dl['acoustic_guard'] and not final:
                greedy=lp.argmax(-1).cpu().tolist()
                guard_count=sum(x!=model.blank_id for x,_ in itertools.groupby(greedy))
            if pr['enabled']:
                evidence=[(ids_text(ids),score) for ids,score in ctc_prefixes(lp,model.blank_id,CTC_BEAM_SIZE,CTC_FRAME_TOPK)]
        selector=(BudgetSelector(full_pool,evidence,top_k=pr['top_k'],rescue_k=pr['rescue_k'],
            max_prefix=pr['max_prefix'],slack=pr['alignment_slack'],min_phone_match=pr['min_phone_match'],
            score_margin=pr['phone_margin'],lexicon=lexicon,budget_mode=pr['budget_mode'],fallback=pr['fallback']) if pr['enabled'] else None)
        ACTIVE_VERIFIER=(LocalCTCVerifier(lp,model.blank_id,symbols,full_pool,vr['weight'],vr['margin'],experiment['copy_threshold'])
            if vr['enabled'] and vr['weight']>0 else None)
        events=[] if AUDIT_CONFIG['enabled'] and pr['enabled'] else None
        try:
            ids,path=decode_cached(model,enc,mask,full_ctx_ids,full_ctx_emb,full_pool,render_symbols,
                BEAM_SIZE,experiment['copy_threshold'],committed,selector,audit_events=events)
            if ACTIVE_VERIFIER is not None:
                for k in verification:verification[k]+=getattr(ACTIVE_VERIFIER,k)
        finally:ACTIVE_VERIFIER=None
        assert ids[:len(committed)]==committed
        if final or not dl['enabled']:
            cut=len(ids);newages=[1]*len(ids)
        else:
            cut,newages=commit_cut(ids,previous,ages,path,dl['hold_tokens'],dl['stable_updates'],model.eos)
            if dl['acoustic_guard']:cut=min(cut,max(0,guard_count-dl['acoustic_guard_tokens']))
            if dl['protect_open_prefix']:cut=protect_open_entity_prefix(ids,cut,len(committed),render_symbols,lexicon)
            cut=avoid_split(cut,path,len(committed))
        cut=max(cut,len(committed))
        common=0
        for a,b in zip(ids,previous):
            if a!=b:break
            common+=1
        revisions+=max(0,len(previous)-common)
        old=len(committed)
        if cut>old:
            commits.append({'received_s':received,'start':old,'end':cut})
            copies.extend({'start':a['start'],'end':a['end'],'copy_id':a['copy_id']} for a in path
                if a['copy_id'] is not None and old<=a['start'] and a['end']<=cut)
        committed=ids[:cut];previous=ids;ages=newages
        now=set();counts=[]
        for a in path:
            if a['token_id']==model.eos:continue
            active=set(range(len(full_pool))) if a['active_ids'] is None else set(a['active_ids'])
            counts.append(len(active));now|=active;active_sum+=len(active);decisions+=1;fallbacks+=int(a['fallback_full'])
        reentries+=len((now&ever)-previous_active);ever|=now;previous_active=now;used|=now
        if events is not None:
            for ev in events:
                if AUDIT_CONFIG['scope']=='best_path' and not ev['on_best_path']:continue
                ev.update(chunk_index=chunk_index,received_s=received,final_chunk=final)
                all_events.append(ev)
        if SAVE_DECISION_TRACE:
            trace.extend({**a,'received_s':received,'chunk_index':chunk_index} for a in path)
        cuda_sync();cost=time.perf_counter()-started;elapsed+=cost
        chunks.append({'received_s':received,'frames_received':end,'committed':ids_text(committed),
            'tentative':ids_text(ids[cut:]),'active_mean':float(np.mean(counts)) if counts else None,'compute_s':cost})
        del enc,mask,lp
    assert committed==ids
    result={'prediction':ids_text(ids),'elapsed_s':elapsed,'duration_s':duration,'copy_events':copies,
        'char_token_map':char_token_map(ids),'n_chunks':len(endpoints),'commits':commits,
        'active_ne_sum':active_sum,'decision_count':decisions,'mean_active_ne':active_sum/max(1,decisions),
        'used_ne_ids':None if len(used)==len(full_pool) else sorted(used),'fallback_count':fallbacks,
        'reentries':reentries,'revised_tokens':revisions,'cache_enabled':False,
        **{'ctc_verifier_'+k:v for k,v in verification.items()}}
    return result,{'chunks':chunks,'decisions':trace},all_events
