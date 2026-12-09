class LocalCTCVerifier:
    """Compare an NE with greedy CTC text on the SAME observed local frames.
    Heuristic boundaries from prefix alignment; no reference or future audio.
    Only penalize copy mass; transfer removed probability to null.
    """
    def __init__(self, lp, blank, token_map, pool, weight, margin, threshold):
        self.lp=lp.detach().float().contiguous(); self.blank=blank
        self.weight=weight; self.margin=margin; self.threshold=threshold
        self.pool=pool; self.token_map=token_map; self.cache={}
        path=self.lp.argmax(-1).cpu().tolist()
        self.spans=[]; self.ids=[]
        start=0
        for token,group in itertools.groupby(path):
            length=sum(1 for _ in group)
            if token!=blank:
                self.ids.append(token); self.spans.append((start,start+length))
            start+=length
        self.text=''.join(render_symbols.get(i,'') for i in self.ids)
        # Character alignment requires one visible character per nonblank token.
        self.char_ok=all(len(render_symbols.get(i,''))==1 for i in self.ids)
        self.checked=0;self.penalized=0;self.unknown=0

    def make_pair(self, prefix, entity_id):
        if not self.char_ok: return None
        entity=self.pool[entity_id]
        target=[self.token_map.get(ch,-1) for ch in entity]
        if not target or any(i<0 or i==self.blank for i in target): return None
        pos=prefix_alignment_positions(prefix,self.text,slack=0)[0]
        m=len(target)
        if pos+m>len(self.ids):return None  # insufficient evidence: neutral, retain recall
        # Boundaries halfway through surrounding blank gaps. Both candidates use identical frames.
        left=0 if pos==0 else (self.spans[pos-1][1]+self.spans[pos][0])//2
        stop=pos+m
        right=len(self.lp) if stop==len(self.ids) else (self.spans[stop-1][1]+self.spans[stop][0])//2
        if right<=left:return None
        return left,right,target,self.ids[pos:stop]

    def ratios(self, keys):
        todo=[]
        for key in dict.fromkeys(keys):
            if key in self.cache:continue
            pair=self.make_pair(*key)
            if pair is None:
                self.cache[key]=None;self.unknown+=1
            else:todo.append((key,pair))
        if todo:
            # One CTC call across beam rows / entities; no per-entity GPU synchronization.
            slices=[]; targets=[]; lengths=[]; target_lengths=[]
            for key,(a,b,target,baseline) in todo:
                for seq in (target,baseline):
                    slices.append(self.lp[a:b]);targets.extend(seq)
                    lengths.append(b-a);target_lengths.append(len(seq))
            batch=torch.nn.utils.rnn.pad_sequence(slices,batch_first=False,padding_value=-float('inf'))
            # Padded frames are ignored using input_lengths by CTC.
            costs=torch.nn.functional.ctc_loss(batch,
                torch.tensor(targets,device=self.lp.device,dtype=torch.long),
                torch.tensor(lengths,dtype=torch.long),
                torch.tensor(target_lengths,dtype=torch.long),blank=self.blank,
                reduction='none',zero_infinity=False).detach().cpu().tolist()
            for j,(key,pair) in enumerate(todo):
                ne,base=costs[2*j:2*j+2]
                # -inf if a target is impossible, neutral if BOTH are nonfinite.
                value=(base-ne)/len(pair[2]) if math.isfinite(base) else None
                self.cache[key]=value
        return [self.cache[k] for k in keys]

    def apply(self,p,prefixes,pending):
        if self.weight<=0:return p
        top,ids=p[:,:-1].max(-1)
        valid=top.gt(self.threshold)
        valid &= torch.tensor([not x for x in pending],device=p.device)
        rows=valid.nonzero().flatten().cpu().tolist()
        if not rows:return p
        chosen=ids[rows].cpu().tolist()
        ratios=self.ratios([(prefixes[b],i) for b,i in zip(rows,chosen)])
        multipliers=[]
        for ratio in ratios:
            self.checked+=int(ratio is not None)
            penalty=0. if ratio is None else max(0.,self.margin-ratio)
            self.penalized+=int(penalty>0)
            multipliers.append(math.exp(-min(80.,self.weight*penalty)))
        b=torch.tensor(rows,device=p.device); c=torch.tensor(chosen,device=p.device)
        out=p.clone();old=out[b,c].clone()
        out[b,c]=old*torch.tensor(multipliers,device=p.device,dtype=p.dtype)
        out[b,-1]+=old-out[b,c]
        return out

ACTIVE_VERIFIER=None
VERIFY_WEIGHT=0.
VERIFY_MARGIN=-2.
PRUNING_ENABLED=True
