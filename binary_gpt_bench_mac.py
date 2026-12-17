import argparse, csv, time, math, hashlib
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

class GPT(nn.Module):
    def __init__(self, context):
        super().__init__(); self.emb=nn.Embedding(2,64); self.pos=nn.Parameter(torch.zeros(1,context,64))
        self.blocks=nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,256,dropout=0.0,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,2))
    def forward(self,x):
        h=self.emb(x)+self.pos[:,:x.size(1)]; mask=torch.ones(x.size(1),x.size(1),device=x.device,dtype=torch.bool).triu(1)
        return self.head(self.blocks(h,mask=mask,is_causal=True)[:,-1])

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='nba_results_01.txt'); p.add_argument('--contexts',default='8,16,32,64,128,256,512,1024'); p.add_argument('--steps',type=int,default=2000); p.add_argument('--eval-every',type=int,default=250); p.add_argument('--batch',type=int,default=32); p.add_argument('--seeds',default='42'); p.add_argument('--out',default='bench_mac'); p.add_argument('--device',default='auto'); p.add_argument('--test',action='store_true'); p.add_argument('--resume',action='store_true'); a=p.parse_args()
    cs=sorted(set(map(int,a.contexts.split(',')))); seeds=list(map(int,a.seeds.split(','))); raw=''.join(Path(a.data).read_text().split()); assert set(raw)=={'0','1'}; n=len(raw); tr=int(n*.6); va=int(n*.8); assert 0<max(cs)<tr and min(cs)>0 and a.steps>0 and a.eval_every>0 and a.batch>0
    dev=torch.device(('mps' if torch.backends.mps.is_available() else 'cpu') if a.device=='auto' else a.device); data=torch.tensor(list(map(int,raw)),device=dev); out=Path(a.out); out.mkdir(exist_ok=True,parents=True); signature=hashlib.sha256(raw.encode()).hexdigest(); majority=int(data[:tr].float().mean()>=.5); rows=[]
    def batch(idx,c): return data[idx[:,None]+torch.arange(-c,0,device=dev)],data[idx]
    @torch.no_grad()
    def evaluate(m,c,start,end):
        m.eval(); hits=0; loss=0.; base=0
        for idx in torch.arange(start,end,device=dev).split(a.batch):
            x,y=batch(idx,c); z=m(x); hits+=int((z.argmax(1)==y).sum()); base+=int((y==majority).sum()); loss+=F.cross_entropy(z,y,reduction='sum').item()
        return 100*hits/(end-start),loss/(end-start),100*base/(end-start)
    def write(name,items):
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0])); w.writeheader(); w.writerows(items)
    print(f'Device={dev} train={tr} validation={va-tr} test={n-va}',flush=True)
    for c in cs:
        for seed in seeds:
            torch.manual_seed(seed); m=GPT(c).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=3e-4); path=out/f'ctx{c}_seed{seed}.pt'; best=-1.; bestloss=math.inf; step=0; beststate=None; elapsed=0.; meta=(signature,c,seed,max(cs),a.batch)
            if path.exists() and (a.resume or a.test):
                ck=torch.load(path,map_location=dev,weights_only=True); assert ck['meta']==meta,'Checkpoint configuration mismatch'; m.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); step=ck['step']; best=ck['best']; bestloss=ck['bestloss']; beststate=ck['beststate']; elapsed=ck['elapsed']; torch.set_rng_state(ck['rng'].cpu());
                if dev.type=='cuda' and ck['cuda_rng'] is not None: torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
            elif a.test: raise FileNotFoundError(path)
            start=time.monotonic()
            if not a.test:
                while step<a.steps:
                    m.train(); idx=torch.randint(max(cs),tr,(a.batch,),device=dev); x,y=batch(idx,c); opt.zero_grad(set_to_none=True); z=m(x); loss=F.cross_entropy(z,y); loss.backward(); opt.step(); step+=1
                    if step%a.eval_every==0 or step==a.steps:
                        acc,vl,base=evaluate(m,c,tr,va)
                        if acc>best or (acc==best and vl<bestloss): best,bestloss=acc,vl; beststate={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
                        seconds=elapsed+time.monotonic()-start; tmp=path.with_suffix('.tmp'); torch.save(dict(meta=meta,model=m.state_dict(),opt=opt.state_dict(),step=step,best=best,bestloss=bestloss,beststate=beststate,elapsed=seconds,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if dev.type=='cuda' else None),tmp); tmp.replace(path)
                        print(f'ctx={c:4} seed={seed} step={step:6} val={acc:.3f}% best={best:.3f}% baseline={base:.3f}% loss={vl:.5f} time={seconds:.1f}s',flush=True)
            m.load_state_dict(beststate); acc,vl,base=evaluate(m,c,va if a.test else tr,n if a.test else va); rows.append(dict(context=c,seed=seed,steps=step,accuracy=round(acc,5),majority=round(base,5),gain_pp=round(acc-base,5),gain_vs_50_pp=round(acc-50,5),loss=round(vl,6),parameters=sum(x.numel() for x in m.parameters()),seconds=round(elapsed+time.monotonic()-start,2))); write('test.csv' if a.test else 'validation.csv',rows)
    for r in sorted(rows,key=lambda x:-x['accuracy']): print(r)
if __name__=='__main__': main()
