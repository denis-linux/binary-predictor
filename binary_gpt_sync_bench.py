"""Frozen autoregressive forecasts and prefix-conditioned accuracy."""
import argparse, csv, hashlib
from pathlib import Path
import torch
from binary_gpt_bench import GPT

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='nba_results_01.txt')
    p.add_argument('--models',default='bench_mac')
    p.add_argument('--device',default='auto')
    p.add_argument('--horizon',type=int,default=20)
    p.add_argument('--prefixes',default='0,1,2,3,5,10')
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--split',choices=['validation','test'],default='validation')
    p.add_argument('--out',default='sync_results.csv')
    a=p.parse_args()
    dev=torch.device(('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if a.device=='auto' else a.device)
    raw=''.join(Path(a.data).read_text().split())
    assert set(raw)=={'0','1'}
    h=a.horizon; ks=sorted(set(map(int,a.prefixes.split(','))))
    assert h>0 and a.batch>0 and all(0<=k<h for k in ks)
    n=len(raw); tr=int(n*.6); va=int(n*.8)
    start,end=(tr,va) if a.split=='validation' else (va,n)
    data=torch.tensor(list(map(int,raw)),dtype=torch.long)
    # Disjoint target blocks, same positions for every model.
    origins=torch.arange(start,end-h+1,h)
    assert len(origins)>0
    truth=data[origins[:,None]+torch.arange(h)]
    majority=int(data[:tr].float().mean()>=.5)
    rng=torch.Generator().manual_seed(12345)
    rows=[]
    def report(name,pred):
        ok=pred.eq(truth)
        for k in ks:
            selected=ok[:,:k].all(dim=1)
            tail=ok[selected,k:]
            count=int(selected.sum())
            acc=100*tail.float().mean().item() if count else None
            next_acc=100*tail[:,0].float().mean().item() if count else None
            exact=100*tail.all(dim=1).float().mean().item() if count else None
            row=dict(model=name,split=a.split,horizon=h,prefix=k,blocks=len(origins),survivors=count,coverage_pct=100*count/len(origins),tail_accuracy_pct=acc,next_bit_pct=next_acc,exact_tail_pct=exact,random_expected_survivors=len(origins)*2.0**(-k))
            rows.append(row)
            print(name,'prefix=',k,'survivors=',count,'/',len(origins),'tail=',f'{acc:.3f}%' if acc is not None else 'N/A','next=',next_acc,'exact=',exact,flush=True)
        with open(a.out,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report('random',torch.randint(0,2,truth.shape,generator=rng))
    report('majority',torch.full_like(truth,majority))
    paths=sorted(Path(a.models).glob('ctx*_seed*.pt'))
    if not paths: raise SystemExit('No checkpoints found; train BinaryGPT first.')
    for path in paths:
        ck=torch.load(path,map_location='cpu',weights_only=True)
        signature,c,seed,*_=ck['meta']
        assert signature==hashlib.sha256(raw.encode()).hexdigest(),'Dataset mismatch'
        assert c<=start
        m=GPT(c).to(dev); m.load_state_dict(ck['beststate']); m.eval()
        forecasts=[]
        with torch.no_grad():
            for idx in origins.split(a.batch):
                x=data[idx[:,None]+torch.arange(-c,0)].to(dev)
                bits=[]
                for _ in range(h):
                    bit=m(x).argmax(dim=1)
                    bits.append(bit.cpu())
                    x=torch.cat((x[:,1:],bit[:,None]),dim=1)
                forecasts.append(torch.stack(bits,dim=1))
        report(path.stem,torch.cat(forecasts))
    print('Saved',a.out)
    print('Small survivor counts are unreliable. Validation is exploratory; freeze choices before test.')
if __name__=='__main__': main()
