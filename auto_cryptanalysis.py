#!/usr/bin/env python3
"""Automatic exact binary-source recovery; no statistical model selection."""
import argparse, hashlib, json, pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'archive'))
from cryptanalysis_binary import solve


def bm(bits, w):
    c=b=1; L=0; last=-1; h=0
    for i,y in enumerate(bits[:2*w]):
        h=(h<<1)|y
        if (c&h).bit_count()&1:
            old=c; c^=b<<(i-last)
            if 2*L<=i: L=i+1-L; b=old; last=i
    if L>w: return None
    taps=[j for j in range(1,L+1) if c>>j&1]
    return {'family':'linear','taps':taps,'seed':bits[:L]}


def sequence(model,n):
    f=model['family']; out=[]
    if f in ('linear','fcsr'):
        out=list(model['seed']); taps=model['taps']; carry=model.get('carry',0)
        while len(out)<n:
            s=sum(out[-j] for j in taps)+carry
            out.append(s&1)
            if f=='fcsr': carry=s>>1
        return out[:n]
    w=model['w']; mask=(1<<w)-1; x=model['s0']; p=model['o']
    for i in range(n):
        if f in ('lcg','switch'):
            r=(i//model['period'])%model['modes'] if f=='switch' else 0
            x=(x*model[f'a{r}']+model[f'c{r}'])&mask
        else:
            for j in range(model['depth']):
                k=model[f'k{j}']; op=model[f'op{j}']; left=(x<<k)&mask if k<w else 0; right=x>>k if k<w else 0
                x=([x+k,x*k,x^k,x^left,x^right,x&k,x|k,x-k][op])&mask
        out.append((x>>p)&1)
    return out


def smt(bits,job,count,timeout):
    f,w,d,p,m=job; lines=['(set-logic QF_BV)']; variables=[]
    def bv(x,k=w): return f'(_ bv{x} {k})'
    def var(name,k=w):
        lines.append(f'(declare-const {name} (_ BitVec {k}))'); variables.append(name)
    def eq(a,b): lines.append(f'(assert (= {a} {b}))')
    if f=='fcsr':
        width=max(4,(2*w+1).bit_length()); var('carry',width)
        lines.append(f'(assert (bvule carry {bv(w,width)}))')
        for j in range(1,w+1):var(f't{j}',1)
        carry='carry'
        for i in range(w,min(len(bits),w+count)):
            expr=carry
            for j in range(1,w+1):
                if bits[i-j]:expr=f'(bvadd {expr} ((_ zero_extend {width-1}) t{j}))'
            name=f'v{i}';lines.append(f'(declare-const {name} (_ BitVec {width}))');eq(name,expr);eq(f'((_ extract 0 0) {name})',f'#b{bits[i]}');carry=f'(bvlshr {name} {bv(1,width)})'
    else:
        var('s0');var('o');lines.append(f'(assert (bvult o {bv(w)}))')
        if f in ('lcg','switch'):
            for j in range(m):var(f'a{j}');var(f'c{j}')
        else:
            for j in range(d):var(f'op{j}',3);var(f'k{j}')
        x='s0'
        for i in range(min(count,len(bits))):
            if f in ('lcg','switch'):
                r=(i//p)%m;expr=f'(bvadd (bvmul {x} a{r}) c{r})'
            else:
                expr=x
                for j in range(d):
                    k=f'k{j}';v=expr
                    # Named intermediate variables keep expression size linear in depth.
                    opts=[f'(bvadd {v} {k})',f'(bvmul {v} {k})',f'(bvxor {v} {k})',f'(bvxor {v} (bvshl {v} {k}))',f'(bvxor {v} (bvlshr {v} {k}))',f'(bvand {v} {k})',f'(bvor {v} {k})',f'(bvsub {v} {k})']
                    expr=opts[-1]
                    for op in range(6,-1,-1):expr=f'(ite (= op{j} {bv(op,3)}) {opts[op]} {expr})'
                    v=f'u{i}_{j}';lines.append(f'(declare-const {v} (_ BitVec {w}))');eq(v,expr);expr=v
            x=f's{i+1}';lines.append(f'(declare-const {x} (_ BitVec {w}))');eq(x,expr);eq(f'((_ extract 0 0) (bvlshr {x} o))',f'#b{bits[i]}')
    result=solve(lines,variables,timeout)
    if result['status']!='sat':return result['status'],None
    values={k:int(v[2:],16 if v[1]=='x' else 2) for k,v in re.findall(r'\((\w+)\s+(#x[0-9a-fA-F]+|#b[01]+)\)',result['model'])}
    if set(values)!=set(variables):raise RuntimeError('Cannot parse SMT model: '+str(result))
    if f=='fcsr':model={'family':f,'taps':[j for j in range(1,w+1) if values[f't{j}']],'seed':bits[:w],'carry':values['carry']}
    else:model={'family':f,'w':w,'depth':d,'period':p,'modes':m,**values}
    return 'sat',model


def jobs(round_no,train_n):
    # Diagonal expansion: widen state, increase program depth and cover switch periods.
    widths=[4,8,12,16,24,32,48,64]+list(range(72,73+8*round_no,8))
    for j,w in enumerate(widths[:round_no+1]):
        if 2*w>=train_n:break
        yield ('linear',w,0,1,1);yield ('lcg',w,0,1,1);yield ('fcsr',w,0,1,1)
        for d in range(1,round_no-j+2):yield ('program',w,d,1,1)
        for p in range(2,round_no-j+3):
            for m in (2,3):yield ('switch',w,0,p,m)


def first_error(a,b):return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
def save(path,state):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(path)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('input',nargs='?',default=str(pathlib.Path(__file__).with_name('nba_results_01.txt')));ap.add_argument('--steps',type=int,default=0,help='0 = continuous');ap.add_argument('--timeout-ms',type=int,default=1000);ap.add_argument('--selftest',action='store_true');args=ap.parse_args()
    if args.selftest:
        original={'family':'linear','taps':[3,7,11],'seed':[1,0,0,1,0,1,1,0,1,0,1]};a=sequence(original,2048);r=bm(a,16);assert r is not None and sequence(r,len(a))==a
        for original,job in [({'family':'lcg','w':4,'s0':5,'o':3,'a0':5,'c0':3,'modes':1,'period':1},('lcg',4,0,1,1)),({'family':'fcsr','taps':[1,3],'seed':[1,0,1],'carry':1},('fcsr',3,0,1,1)),({'family':'program','w':4,'s0':5,'o':3,'depth':2,'op0':3,'k0':1,'op1':4,'k1':2},('program',4,2,1,1)),({'family':'switch','w':4,'s0':5,'o':3,'a0':5,'c0':3,'a1':7,'c1':1,'modes':2,'period':3},('switch',4,0,3,2))]:
            a=sequence(original,128);status,r=smt(a[:64],job,64,10000);assert status=='sat' and sequence(r,64)==a[:64],(job,status,r);print('selftest',job[0],'fit',64,'continuation',sum(x==y for x,y in zip(sequence(r,128)[64:],a[64:])))
        print('selftest OK');return
    if args.steps<0 or args.timeout_ms<1:ap.error('invalid budget')
    path=pathlib.Path(args.input);raw=''.join(path.read_text().split());assert re.fullmatch('[01]+',raw) and len(raw)>=100
    bits=list(map(int,raw));cut=len(bits)*4//5;known=bits[:cut];digest=hashlib.sha256(raw.encode()).hexdigest();checkpoint=path.with_suffix('.crypto-state.json')
    state={'version':1,'hash':digest,'round':0,'cursor':0,'jobs':{},'attempts':0,'outcome':None}
    if checkpoint.exists():state=json.loads(checkpoint.read_text())
    else:
        bootstrap=pathlib.Path(__file__).with_name('archive')/'initial_auto_crypto_state.json'
        if bootstrap.exists():
            initial=json.loads(bootstrap.read_text())
            if initial.get('hash')==digest and initial.get('version')==1:state=initial
    if state['hash']!=digest or state['version']!=1:raise SystemExit('Checkpoint does not match data/version')
    if state['outcome'] is not None:print(json.dumps(state['outcome']));return
    if state.get('audit_consumed'):cut=len(bits);known=bits
    done=0
    while args.steps==0 or done<args.steps:
        r=state['round'];batch=list(jobs(r,cut))
        if state['cursor']>=len(batch):state['round']+=1;state['cursor']=0;save(checkpoint,state);continue
        job=batch[state['cursor']];key=','.join(map(str,job));prev=state['jobs'].get(key,{})
        if prev.get('status')=='unsat':state['cursor']+=1;continue
        f,w,d,p,m=job;initial=max(32,3*w,2*p*m);limit=min(cut-w if f=='fcsr' else cut,max(initial,prev.get('count',initial)))
        timeout=min(60000,args.timeout_ms*(1+r));state['attempts']+=1;done+=1
        if f=='linear':model=bm(known,w);status='sat' if model is not None else 'unsat'
        else:status,model=smt(known,job,limit,timeout)
        record={'status':status,'count':limit,'timeout_ms':timeout}
        if model is not None:
            err=first_error(sequence(model,cut),known)
            if err is None:
                if state.get('audit_consumed'):
                    state['outcome']={'status':'fits_all_observed_requires_new_data','model':model,'known_bits':cut}
                else:
                    # Audit once. If it fails, reveal those bits as constraints and continue.
                    pred=sequence(model,len(bits));hits=sum(x==y for x,y in zip(pred[cut:],bits[cut:]));state['first_audit']={'hits':hits,'n':len(bits)-cut}
                    if hits==len(bits)-cut:
                        state['outcome']={'status':'exact_candidate','model':model,'known_bits':cut,'audit_hits':hits,'audit_bits':len(bits)-cut,'warning':'Equivalent fit is not unique source recovery; verify on newly collected data.'}
                    else:
                        state['audit_consumed']=True;cut=len(bits);known=bits;err=first_error(pred,known)
                        if f=='linear':record.update(status='unsat',first_error=err)
                        else:record.update(status='refine',first_error=err,count=min(cut-w if f=='fcsr' else cut,max(limit+1,2*limit,err+1-(w if f=='fcsr' else 0))))
                        state['cursor']=-1
            elif f=='linear':record.update(status='unsat',first_error=err)
            else:record.update(status='refine',first_error=err,count=min(cut-w if f=='fcsr' else cut,max(limit+1,2*limit,err+1-(w if f=='fcsr' else 0))))
        state['jobs'][key]=record;state['cursor']+=1;save(checkpoint,state)
        print(json.dumps({'attempt':state['attempts'],'round':r,'job':job,**record,'outcome':state['outcome']}),flush=True)
        if state['outcome'] is not None:return

if __name__=='__main__':main()
