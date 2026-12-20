#!/usr/bin/env python3
"""ART/SELECT — causal binary forecast tournament; Python 3.10+, no dependencies."""
import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

SEED = 20261221
ART = [([1,10,46,57],65024),([22,53,88,119],32768),([42,65,96,127],61440),([2,22,88,119],49152),([53,56,84,115],61440),([6,9,10,106],61440),([17,22,114,119],64512),([68,87,92,97],64512),([19,52,85,116],57344),([77,108,117,118],65408),([4,27,52,83],65280),([31,48,79,85],65024),([1,33,52,98],63488),([2,15,46,77],61440),([13,44,76,101],49152)]

@dataclass(frozen=True)
class Rule:
    family: str
    name: str
    yes: int  # bit i = prediction 1 at index i
    mask: int # bit i = an answer is available (otherwise abstain)


def bits(s):
    return int(s[::-1], 2) if s else 0


def interval(a, b):
    return ((1 << (b-a))-1) << a


def net(r, x, mask):
    m = r.mask & mask
    return m.bit_count() - 2*((r.yes ^ x) & m).bit_count()


def stats(r, x, mask, majority):
    m = r.mask & mask
    k = m.bit_count()
    count = mask.bit_count()
    hit = k - ((r.yes ^ x) & m).bit_count()
    base = k - ((majority ^ x) & m).bit_count()
    return {'correct':hit,'answered':k,'total':count,'accuracy':hit/k if k else None,
            'coverage':k/count,'majority_same_mask':base/k if k else None,
            'utility':.5+(hit-(k-hit))/(2*count)}


def truth(x, lags, table, full):
    shifted = [(x << j) & full for j in lags]
    result = 0
    for k in range(1 << len(lags)):
        if (table >> k) & 1:
            m = full
            for j, v in enumerate(shifted):
                m &= v if (k >> (len(lags)-1-j)) & 1 else full ^ v
            result |= m
    return result


def mirrored(s, L):
    # Each block is predicted from the PREVIOUS, fully observed block.
    return bits(('0'*L + ''.join(s[j:j+L][::-1] for j in range(0,len(s),L)))[:len(s)+1])


def ensemble(family, name, rs, full, threshold):
    # Bit-sliced exact addition of votes. Each member must answer.
    planes = [0]*len(rs).bit_length()
    mask = full
    for r in rs:
        mask &= r.mask
        carry = r.yes & r.mask
        for i in range(len(planes)):
            carry, planes[i] = carry & planes[i], carry ^ planes[i]
    yes = no = 0
    for k in range(len(rs)+1):
        m = mask
        for j, p in enumerate(planes):
            m &= p if (k >> j) & 1 else full ^ p
        if k >= threshold: yes |= m
        elif k <= len(rs)-threshold: no |= m
    return Rule(family,name,yes,yes|no)


def invert(r, family=None):
    return Rule(family or r.family, r.name+' inverse', r.mask ^ (r.yes & r.mask), r.mask)


def rolling(rs, x, n, warm, window, step, abstain):
    # At block start t, use only observed indices < t. Hold choice for step bits.
    yes = mask = 0
    for t in range(warm+window,n+1,step):
        hist = interval(t-window,t)
        scored = [(net(r,x,hist),-j,r) for j,r in enumerate(rs)]
        gain, _, best = max(scored,key=lambda v:v[:2])
        if abstain and gain <= 0: continue
        m = interval(t,min(n+1,t+step)) & best.mask
        yes |= best.yes & m
        mask |= m
    return yes,mask


def markov(s, k, end, default, full):
    count = {}
    for i in range(k,end):
        c = s[i-k:i]
        count[c] = count.get(c,0) + (1 if s[i]=='1' else -1)
    out = ''.join(str(default if not count.get(s[i-k:i],0) else int(count[s[i-k:i]]>0)) for i in range(k,len(s)+1))
    return Rule('markov',f'order={k}',bits('0'*k+out),full)


def tournament(s, max_lag=2048, random_rules=4096, seed=SEED):
    if len(s)<512 or set(s)-set('01'): raise ValueError('Need at least 512 known bits 0/1')
    n=len(s); a=n*3//5; b=n*4//5
    Lmax=min(max_lag,n//8); warm=max(128,Lmax*2); start=warm+min(512,(a-warm)//4)
    if Lmax<1 or start>=a: raise ValueError('Invalid max lag or short sequence')
    full=(1<<(n+1))-1; x=bits(s); tr=interval(start,a); va=interval(a,b); te=interval(b,n)
    default=int(s[:a].count('1')*2>=a); base=full if default else 0
    baseline=Rule('baseline',f'always {default}',base,full)
    pools={}; generated={}; rng=random.Random(seed)
    def add(r):
        generated[r.family]=generated.get(r.family,0)+1
        pools.setdefault(r.family,[]).append(r)
    def top(rs,k=24):
        return sorted(rs,key=lambda r:net(r,x,tr),reverse=True)[:k]
    add(baseline)
    for L in range(1,Lmax+1):
        p=Rule('repeat',f'lag={L}',(x<<L)&full,full);add(p);add(invert(p,'inverse'))
        if L>1:
            m=Rule('mirror',f'block={L}',mirrored(s,L),full);add(m);add(invert(m,'mirror_inverse'))
    for L in range(2,min(256,Lmax)+1):
        acc=[0]*L
        for i in range(a): acc[i%L]+=1 if s[i]=='1' else -1
        pattern=''.join(str(int(v>0) if v else default) for v in acc)
        add(Rule('periodic_phase',f'period={L}',bits((pattern*((n+L)//L))[:n+1]),full))
    for k in range(1,9): add(markov(s,k,a,default,full))
    # Fixed published ART/1 rules (palette-derived), and ART/2 complement.
    art=[]
    for l,t in ART:
        r=Rule('ART1',f'lags={l},table={t}',truth(x,l,t,full),full);art.append(r);add(r);add(invert(r,'ART2'))
    for q in (8,10,12,15):
        r=ensemble('ART1_ensemble',f'15 rules, threshold={q}',art,full,q);add(r);add(invert(r,'ART2_ensemble'))
    # Monte Carlo generates deterministic mechanisms, not future labels.
    seen=set()
    for _ in range(random_rules):
        k=rng.randint(1,4); l=tuple(sorted(rng.sample(range(1,129),k)));t=rng.randrange(1<<(1<<k))
        if (l,t) in seen: continue
        seen.add((l,t));add(Rule('random_boolean',f'lags={l},table={t}',truth(x,l,t,full),full))
    mc=top(pools.get('random_boolean',[]),15)
    if len(mc)>=3:
        for q in sorted({len(mc)//2+1,(2*len(mc)+2)//3,len(mc)}): add(ensemble('random_ensemble',f'{len(mc)} rules threshold={q}',mc,full,q))
    # Independent random bit stream, a negative control (not eligible to win).
    control=Rule('control','seeded random bits',rng.getrandbits(n+1),full)
    # Adaptive reflection: choose lag, orientation, or inversion using prior-window scores.
    adaptive_pool=[baseline]
    for f in ('repeat','inverse','mirror','mirror_inverse','periodic_phase','markov','random_boolean'):
        adaptive_pool+=top(pools.get(f,[]),3)
    art_pool=art[:1]+[invert(art[0])]+[pools['ART1_ensemble'][0],pools['ART2_ensemble'][0],baseline]
    for window in (32,128,512):
        if warm+window>start: continue
        for step in (1,16,64):
            for family,rs in [('adaptive_mirror',adaptive_pool),('ART3',art_pool)]:
                for abstain in (False,True):
                    y,m=rolling(rs,x,n,warm,window,step,abstain)
                    add(Rule(family,f'window={window},step={step},abstain={abstain}',y,m))
    # Training shortlist -> validation choice. Test is never a selection criterion.
    winners=[]; short=[]
    for family,rs in pools.items():
        shortlist=top(rs); short.extend(shortlist)
        winner=max(shortlist,key=lambda r:net(r,x,va)); winners.append(winner)
    selected=max(winners,key=lambda r:net(r,x,va)) # baseline first; stable ties
    rows=[]
    for r in sorted(winners+[control],key=lambda r:net(r,x,va),reverse=True):
        rows.append({'family':r.family,'rule':r.name,'validation':stats(r,x,va,base),'test':stats(r,x,te,base)})
    sel_test=stats(selected,x,te,base);base_test=stats(baseline,x,te,base)
    raw='?' if not (selected.mask>>n)&1 else str((selected.yes>>n)&1)
    # Conservative screening: no claim of statistical significance; withhold if not beating baseline.
    passed=net(selected,x,va)>net(baseline,x,va) and net(selected,x,te)>net(baseline,x,te)
    return {'version':'ART/SELECT-1','n':n,'sha256':hashlib.sha256(s.encode()).hexdigest(),'split':[a,b-a,n-b],
      'warmup':start,'max_lag':Lmax,'seed':seed,'generated_by_family':generated,'candidate_count':sum(generated.values()),
      'selection':'Top 24 per family on train, then best validation net correct-minus-wrong; test not used for ranking. Abstention utility 0.5.','selected':{'family':selected.family,'rule':selected.name,'validation':stats(selected,x,va,base),'test':sel_test},
      'baseline_test':base_test,'passed_screen':passed,'next_raw':raw,'next_answer':{'0':'НЕТ','1':'ДА','?':'НЕ ЗНАЮ'}[raw if passed else '?'],
      'family_winners':rows,'limitations':'Previously studied data are not an independent prospective test. Pass is a descriptive gate, not statistical proof. No future inputs. ART/M1 only in separate reconstruction mode; full palette extraction and Z3 key recovery not run.'}


def reconstruct(s):
    # No imputed feedback. Bidirectional restoration is deliberately NOT a causal forecast.
    if not s or set(s)-set('01?'): raise ValueError('Use 0, 1, ? only')
    from bisect import bisect_left
    known=[i for i,v in enumerate(s) if v!='?']; majority=max('01',key=s.count) if known else '?'
    def choices(seq):
        indices=[i for i,v in enumerate(seq) if v!='?']; maj=max('01',key=seq.count) if indices else '?'
        out={'ART_M1':list(seq),'nearest':list(seq),'majority':list(seq)}
        for i,v in enumerate(seq):
            if v!='?':continue
            j=bisect_left(indices,i); near=indices[max(0,j-1):j+1]
            out['nearest'][i]=seq[min(near,key=lambda k:abs(k-i))] if near else '?';out['majority'][i]=maj
            votes=[]
            for d in (-1,1):
                for ls,t in ART:
                    p=[i+d*l for l in ls]
                    if all(0<=k<len(seq) and seq[k]!='?' for k in p):
                        votes.append((t>>int(''.join(seq[k] for k in p),2))&1)
            if len(votes)>=10:
                c=sum(votes);out['ART_M1'][i]='1' if c*3>=len(votes)*2 else '0' if (len(votes)-c)*3>=len(votes)*2 else '?'
        return {k:''.join(v) for k,v in out.items()}
    # Select with simulated missingness on observed positions; don't reveal actual hidden values.
    rng=random.Random(SEED); hold=rng.sample(known,max(1,len(known)//10)) if len(known)>=20 else []
    temp=list(s)
    for i in hold:temp[i]='?'
    val=choices(''.join(temp)); scores={k:sum(0 if v[i]=='?' else 1 if v[i]==s[i] else -1 for i in hold) for k,v in val.items()}
    selected=max(('nearest','majority','ART_M1'),key=scores.get) if hold else 'ART_M1'
    return {'mode':'reconstruct','selected':selected,'simulated_holdout':len(hold),'net_scores':scores,'result':choices(s)[selected],'note':'Both sides allowed; actual hidden bits remain unknown. Synthetic validation is exploratory; no proven accuracy on actual gaps.'}


def selftest():
    assert bits('1001')==9
    assert mirrored('011100',3)==bits('000110001'[:7])
    f=255; r=Rule('x','x',0b10101010,f);assert invert(r).yes==0b01010101
    for table in (0,1,6,9,15):
        s='01011011'; p=truth(bits(s),[1,2],table,(1<<9)-1)
        for i in range(2,9):assert (p>>i)&1==(table>>int(s[i-1]+s[i-2],2))&1
    assert ensemble('x','x',[r,r,invert(r)],f,2).yes==r.yes
    assert reconstruct('0?1')['result']=='0?1'
    for s in ('001'*400,'01'*600):
        rep=tournament(s,max_lag=32,random_rules=64)
        assert rep['selected']['test']['accuracy']==1.0,rep
    print('self-test OK')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('file',nargs='?',default='nba_results_01.txt');p.add_argument('--max-lag',type=int,default=2048);p.add_argument('--random-rules',type=int,default=4096);p.add_argument('--seed',type=int,default=SEED);p.add_argument('--out',default='selector_report.json');p.add_argument('--reconstruct',metavar='BITS');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:selftest();return
    if a.reconstruct is not None: report=reconstruct(''.join(a.reconstruct.split()))
    else:
        if a.max_lag<1 or a.random_rules<0: p.error('max-lag >= 1 and random-rules >= 0')
        report=tournament(''.join(Path(a.file).read_text().split()),a.max_lag,a.random_rules,a.seed)
    Path(a.out).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False,indent=2));print('Saved:',a.out)

if __name__=='__main__':main()
