import argparse, json, random, pathlib, hashlib, os
import torch
from torch import nn
p=argparse.ArgumentParser(); p.add_argument('file'); p.add_argument('--trials',type=int,default=200); p.add_argument('--target',type=float,default=51.3); p.add_argument('--out',default='neural_runs'); p.add_argument('--device',default='auto'); a=p.parse_args()
raw=''.join(pathlib.Path(a.file).read_text().split()); assert set(raw)=={'0','1'} and len(raw)>=2000,'Need >=2000 binary digits'
assert a.trials>0
out=pathlib.Path(a.out); out.mkdir(exist_ok=True,parents=True)
dev=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device); torch.set_num_threads(4)
x=torch.tensor([int(b) for b in raw],dtype=torch.float32,device=dev); N=len(x); cut=int(N*.5); val=int(N*.8)
contract={'sha256':hashlib.sha256(raw.encode()).hexdigest(),'train_end':cut,'validation_end':val,'target':a.target,'version':1}
state=out/'state.json'; final=out/'final.json'
def save_json(path,obj):
 tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); os.replace(tmp,path)
if final.exists(): raise SystemExit('Holdout already evaluated. Use fresh data for confirmation; see final.json.')
if state.exists():
 s=json.loads(state.read_text()); assert s['contract']==contract,'Data or protocol changed'; start=s['next']; best=s['best']
else: start=0; best=None
class Model(nn.Module):
 def __init__(self,kind,w,h):
  super().__init__(); self.kind=kind
  if kind=='mlp': self.net=nn.Sequential(nn.Linear(w,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,1))
  elif kind=='cnn': self.net=nn.Sequential(nn.Conv1d(1,h,5,padding=2),nn.ReLU(),nn.Conv1d(h,h,3,padding=1),nn.ReLU(),nn.Flatten(),nn.Linear(h*w,1))
  else: self.net=nn.GRU(1,h,batch_first=True); self.head=nn.Linear(h,1)
 def forward(self,z):
  if self.kind=='gru': return self.head(self.net(z.unsqueeze(-1))[0][:,-1]).squeeze(-1)
  return self.net(z.unsqueeze(1) if self.kind=='cnn' else z).squeeze(-1)
def windows(w): return x.unfold(0,w+1,1)[:,:w],x[w:]
def score(m,X,Y,lo,hi,w):
 m.eval(); hits=0; loss=0
 with torch.no_grad():
  for i in range(lo-w,hi-w,512):
   j=min(i+512,hi-w); z=m(X[i:j]); y=Y[i:j]; hits+=int(((z>=0)==(y>=.5)).sum()); loss+=float(nn.functional.binary_cross_entropy_with_logits(z,y,reduction='sum'))
 return 100*hits/(hi-lo),loss/(hi-lo)
base=100*float(x[cut:val].mean()); print('Device',dev,'split',cut,val,N,'validation always-1',base,flush=True)
for t in range(start,a.trials):
 if best and best['accuracy']>max(a.target,base): break
 rng=random.Random(12345+t); torch.manual_seed(12345+t)
 kind=rng.choice(['mlp','cnn','gru']); w=rng.choice([4,8,16,32,64,128]); h=rng.choice([8,16,32]); lr=rng.choice([.0003,.001,.003]); epochs=rng.choice([3,5,10]); X,Y=windows(w); m=Model(kind,w,h).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01)
 for ep in range(epochs):
  m.train()
  for idx in torch.randperm(cut-w,device=dev).split(256):
   opt.zero_grad(); loss=nn.functional.binary_cross_entropy_with_logits(m(X[idx]),Y[idx]); loss.backward(); opt.step()
 acc,ll=score(m,X,Y,cut,val,w); r=dict(trial=t,kind=kind,w=w,h=h,lr=lr,epochs=epochs,accuracy=acc,loss=ll)
 if best is None or (acc,-ll)>(best['accuracy'],-best['loss']):
  best=r; tmp=out/'best.tmp'; torch.save(m.state_dict(),tmp); os.replace(tmp,out/'best.pt')
 with (out/'trials.jsonl').open('a') as f: f.write(json.dumps(r)+'\n')
 save_json(state,dict(contract=contract,next=t+1,best=best)); print(r,'best',best['accuracy'],flush=True)
if not best or best['accuracy']<=max(a.target,base):
 print('Target not reached on validation. Resume with larger --trials. Holdout untouched.'); raise SystemExit(0)
w=best['w']; X,Y=windows(w); m=Model(best['kind'],w,best['h']).to(dev); m.load_state_dict(torch.load(out/'best.pt',map_location=dev,weights_only=True)); acc,ll=score(m,X,Y,val,N,w); baseline=100*float(x[val:].mean()); result=dict(contract=contract,best=best,holdout_accuracy=acc,holdout_loss=ll,holdout_always_one=baseline,passed=acc>max(a.target,baseline)); save_json(final,result); print(json.dumps(result,indent=2)); print('Holdout consumed. Further confirmation requires fresh data.')
