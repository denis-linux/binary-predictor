"""V3: rolling frozen scenario forecasts, prefix survival and matched controls."""
import argparse,csv,hashlib
from pathlib import Path
import torch
from binary_gpt_bench import GPT

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='nba_results_01.txt')
    p.add_argument('--models',default='bench_mac')
    p.add_argument('--device',default='auto')
    p.add_argument('--horizon',type=int,default=20)
    p.add_argument('--scenarios',type=int,default=32)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--prefixes',default='0,1,2,3,5,10')
    p.add_argument('--split',choices=['validation','test'],default='validation')
    p.add_argument('--out',default='sync_v3.csv')
    a=p.parse_args()
    d=torch.device(('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if a.device=='auto' else a.device)
    raw=''.join(Path(a.data).read_text().split()); assert set(raw)=={'0','1'}
    x=torch.tensor(list(map(int,raw))); n=len(x); tr=int(.6*n); va=int(.8*n)
    lo,hi=(tr,va) if a.split=='validation' else (va,n)
    h=a.horizon; s=a.scenarios; ks=sorted(set(map(int,a.prefixes.split(','))))
    assert h>0 and s>0 and a.batch>0 and all(0<=k<h for k in ks)
    origins=torch.arange(lo,hi-h+1); assert len(origins)>0
    truth=x[origins[:,None]+torch.arange(h)]
    paths=sorted(Path(a.models).glob('ctx*_seed*.pt'))
    assert paths,'Train models first'
    rng=torch.Generator().manual_seed(42)
    rows=[]
    def report(name,pred):
        ok=pred.eq(truth[:,None,:])
        for k in ks:
            alive=ok[:,:,:k].all(-1); votes=alive.sum(1); covered=votes>0
            # One decision per origin, ties resolved by training majority.
            ones=(pred[:,:,k]*alive).sum(1)
            maj=int(x[:tr].float().mean()>=.5)
            decision=torch.where(2*ones==votes,maj,(2*ones>votes).long())
            count=int(covered.sum())
            hits=int((decision.eq(truth[:,k])&covered).sum())
            base=int((truth[:,k].eq(maj)&covered).sum())
            row=dict(model=name,split=a.split,prefix=k,origins=len(origins),scenarios=pred.shape[1],surviving_paths=int(alive.sum()),covered=count,coverage_pct=100*count/len(origins),correct=hits,next_pct=100*hits/count if count else None,majority_same_cases_pct=100*base/count if count else None,tail_path_pct=100*ok[alive][:,k:].float().mean().item() if count else None)
            rows.append(row); print(row,flush=True)
        with open(a.out,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report('random',torch.randint(0,2,(len(origins),s,h),generator=rng))
    report('majority',torch.full((len(origins),s,h),int(x[:tr].float().mean()>=.5)))
    allpred=[]
    for path in paths:
        ck=torch.load(path,map_location='cpu',weights_only=True)
        sig,c,seed,*_=ck['meta']; assert sig==hashlib.sha256(raw.encode()).hexdigest()
        assert c<=lo
        m=GPT(c).to(d);m.load_state_dict(ck['beststate']);m.eval()
        forecasts=[]
        with torch.no_grad():
            for i,idx in enumerate(origins.split(a.batch)):
                z=x[idx[:,None]+torch.arange(-c,0)].to(d).repeat_interleave(s,0)
                bits=[]
                for _ in range(h):
                    prob=m(z).softmax(-1)[:,1].cpu()
                    b=(torch.rand(prob.shape,generator=rng)<prob).long()
                    bits.append(b.reshape(len(idx),s))
                    z=torch.cat((z[:,1:],b.to(d)[:,None]),1)
                forecasts.append(torch.stack(bits,-1))
                if i%50==0: print(path.stem,'blocks',min((i+1)*a.batch,len(origins)),'/',len(origins),flush=True)
        pred=torch.cat(forecasts);report(path.stem,pred);allpred.append(pred)
    pool=torch.cat(allpred,1)
    report('ensemble',pool)
    report('random_ensemble_matched',torch.randint(0,2,pool.shape,generator=rng))
    print('Saved',a.out,'; overlapping windows are dependent; exploratory results only.')
if __name__=='__main__':main()
