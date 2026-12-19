#!/usr/bin/env python3
"""Historical binary forecasting: Monte Carlo, exact Bayesian control, ternary LCG fallback."""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
from scipy.special import betainc


def metrics(pred, y, majority):
    mask=pred!=-1; n=int(mask.sum()); correct=int(((pred==y)&mask).sum()); base=int(((y==majority)&mask).sum())
    return {'events':len(y),'predictions':n,'correct':correct,'coverage_pct':100*n/len(y),
            'accuracy_pct':100*correct/n if n else None,'majority_correct_same_mask':base,
            'majority_pct_same_mask':100*base/n if n else None,'extra_correct_vs_majority':correct-base}


def contexts(y,k):
    ctx=np.zeros(len(y),dtype=np.int32)
    code=0; mask=(1<<k)-1
    for i,b in enumerate(y):
        ctx[i]=code; code=((code<<1)|int(b))&mask
    return ctx


def ternary_lcg(n,seed=48376):
    out=np.empty(n,dtype=np.int8);x=seed
    for i in range(n):
        x=16807*x%2147483647; z=3*(x-1)//2147483646
        out[i]=-1 if z==1 else int(z==2)
    return out


def run(raw, draws=1000, seed=20261220, threshold=.95):
    if len(raw)<100 or set(raw)-{'0','1'}: raise ValueError('Need at least 100 binary labels')
    y=np.frombuffer(raw.encode(),dtype=np.uint8)-48; n=len(y)//4; test=y[n:]; majority=int(y[:n].mean()>=.5)
    rng=np.random.default_rng(seed); pred=rng.binomial(draws+1 if draws%2==0 else draws,.5,size=len(test)); fair=(pred>(draws+1 if draws%2==0 else draws)/2).astype(np.int8)
    lcg=ternary_lcg(len(y))[n:]
    result={'input_sha256':hashlib.sha256(raw.encode()).hexdigest(),'events':len(y),'fit_events':n,'test_events':len(test),'draws_per_context':draws,'seed':seed,'confidence_threshold':threshold,'training_majority':majority,'models':{},'context_models':{},'note':'Historical replay; test data used in earlier experiments. Conditional models frozen on first 25%; context uses only previous observed labels. No future, odds or profit claims.'}
    result['models']['majority']=metrics(np.full(len(test),majority),test,majority)
    result['models']['fair_monte_carlo']=metrics(fair,test,majority)
    result['models']['ternary_lcg_previous']=metrics(lcg,test,majority)
    for k in (0,2,4,8):
        context=contexts(y,k); c=context[n:]; p=np.bincount(context[k:n],weights=y[k:n],minlength=1<<k); total=np.bincount(context[k:n],minlength=1<<k); a=p+1; b=total-p+1
        samples=rng.beta(a[:,None],b[:,None],size=(len(a),draws))
        mc_conf=(samples>.5).mean(axis=1); exact_conf=1-betainc(a,b,.5)
        mc_binary=(mc_conf[c]>=.5).astype(np.int8); exact_binary=(a[c]>=b[c]).astype(np.int8)
        mc_sel=np.where(mc_conf[c]>=threshold,1,np.where(mc_conf[c]<=1-threshold,0,-1)).astype(np.int8)
        exact_sel=np.where(exact_conf[c]>=threshold,1,np.where(exact_conf[c]<=1-threshold,0,-1)).astype(np.int8)
        hybrid=np.where(lcg==-1,mc_sel,lcg); fallback=np.where(lcg==-1,mc_sel,-1)
        result['context_models'][str(k)]={
            'mc_binary':metrics(mc_binary,test,majority),'exact_binary':metrics(exact_binary,test,majority),
            'mc_ternary':metrics(mc_sel,test,majority),'exact_ternary':metrics(exact_sel,test,majority),
            'hybrid_lcg_mc':metrics(hybrid,test,majority),'mc_fallback_only':metrics(fallback,test,majority),
            'mc_vs_exact_selective_disagreements':int((mc_sel!=exact_sel).sum()),'confidence_accepted_contexts':int(((mc_conf>=threshold)|(mc_conf<=1-threshold)).sum())}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',nargs='?',default='nba_results_01.txt');p.add_argument('--draws',type=int,default=1000);p.add_argument('--seed',type=int,default=20261220);p.add_argument('--confidence',type=float,default=.95);p.add_argument('--output',default='monte_carlo_report.json');a=p.parse_args()
    if a.draws<1 or not .5<a.confidence<1:p.error('Invalid draws or confidence')
    raw=''.join(Path(a.input).read_text().split()); r=run(raw,a.draws,a.seed,a.confidence); Path(a.output).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
