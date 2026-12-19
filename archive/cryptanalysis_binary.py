#!/usr/bin/env python3
import ctypes as C, ctypes.util, pathlib, sys, json, time, re
lib=C.CDLL(ctypes.util.find_library('z3') or 'libz3.so.4')
for name,types,result in [('Z3_mk_config',[],C.c_void_p),('Z3_mk_context',[C.c_void_p],C.c_void_p),('Z3_del_config',[C.c_void_p],None),('Z3_del_context',[C.c_void_p],None),('Z3_eval_smtlib2_string',[C.c_void_p,C.c_char_p],C.c_char_p)]:
 f=getattr(lib,name);f.argtypes=types;f.restype=result

def solve(lines,variables,timeout=3000):
 cfg=lib.Z3_mk_config();ctx=lib.Z3_mk_context(cfg);lib.Z3_del_config(cfg);t=time.monotonic()
 try:
  script=f'(set-option :timeout {timeout})\n(set-option :produce-models true)\n'+'\n'.join(lines)+'\n(check-sat)'
  out=lib.Z3_eval_smtlib2_string(ctx,script.encode()).decode().strip()
  # eval calls share the parser context in Z3; retrieve only on SAT.
  model=lib.Z3_eval_smtlib2_string(ctx,('(get-value ('+' '.join(variables)+'))').encode()).decode().strip() if out=='sat' else None
  return dict(status=out,model=model,seconds=round(time.monotonic()-t,3))
 finally:lib.Z3_del_context(ctx)

def recurrence(kind,w,a=0,c=0):
 if kind=='lcg':return f'(bvadd (bvmul x (_ bv{a} {w})) (_ bv{c} {w}))'
 return f'(let ((u (bvxor x (bvshl x (_ bv13 {w}))))) (let ((v (bvxor u (bvlshr u (_ bv17 {w}))))) (bvxor v (bvshl v (_ bv5 {w})))))'

def generate(kind,w,seed,a,c,n):
 mask=(1<<w)-1; out=[];x=seed
 for _ in range(n):
  if kind=='lcg':x=(a*x+c)&mask
  else:x^=(x<<13)&mask;x^=x>>17;x^=(x<<5)&mask
  out.append(x>>(w-1))
 return out

def state_search(bits,kind,w,a=0,c=0,count=64):
 lines=['(set-logic QF_BV)',f'(define-fun step ((x (_ BitVec {w}))) (_ BitVec {w}) {recurrence(kind,w,a,c)})',f'(declare-const s0 (_ BitVec {w}))']
 for i,b in enumerate(bits[:count],1):
  lines += [f'(declare-const s{i} (_ BitVec {w}))',f'(assert (= s{i} (step s{i-1})))',f'(assert (= ((_ extract {w-1} {w-1}) s{i}) #b{b}))']
 r=solve(lines,['s0']);r.update(kind=kind,width=w,a=a,c=c,observed=count)
 if r['status']=='sat':
  match=re.search(r'#x([0-9a-f]+)|#b([01]+)',r['model']); seed=int(match[1],16) if match[1] else int(match[2],2)
  pred=generate(kind,w,seed,a,c,len(bits));r.update(seed=seed,test_n=len(bits)-count,test_hits=sum(x==y for x,y in zip(pred[count:],bits[count:])))
 return r

def linear_xorshift(bits,count=64):
 # Recover seed using GF(2) Gaussian elimination of exact output constraints.
 cols=[generate('xorshift',32,1<<j,0,0,count) for j in range(32)]
 basis={}; t=time.monotonic()
 for i in range(count):
  row=sum(cols[j][i]<<j for j in range(32)); y=bits[i]
  while row:
   k=row.bit_length()-1
   if k not in basis: basis[k]=(row,y);break
   r,b=basis[k];row^=r;y^=b
  if not row and y:return dict(kind='xorshift GF2',status='unsat',observed=i+1,rank=len(basis),seconds=time.monotonic()-t)
 seed=0
 for k,(row,y) in sorted(basis.items()):seed|=(y^((row&seed).bit_count()&1))<<k
 pred=generate('xorshift',32,seed,0,0,len(bits))
 return dict(kind='xorshift GF2',status='sat',rank=len(basis),seed=seed,observed=count,test_n=len(bits)-count,test_hits=sum(x==y for x,y in zip(pred[count:],bits[count:])),seconds=time.monotonic()-t)

def table_search(bits,k,history=16,count=512):
 # arbitrary Boolean truth table of k selected past positions; chosen positions shared across observations
 lines=['(set-logic QF_BV)']; vars=[f'l{j}' for j in range(k)]; width=4
 for j,l in enumerate(vars):
  lines.append(f'(declare-const {l} (_ BitVec {width}))')
  if j:lines.append(f'(assert (bvult {vars[j-1]} {l}))')
 lines.append(f'(declare-const tt (_ BitVec {1<<k}))')
 for i in range(history,history+count):
  # each bit of 16-bit history corresponds to selected lag 1..16
  hist=sum(bits[i-1-j]<<j for j in range(history));terms=[f'((_ extract 0 0) (bvlshr (_ bv{hist} 16) ((_ zero_extend 12) {l})))' for l in vars];idx=terms[0]
  for term in terms[1:]:idx=f'(concat {idx} {term})'
  extended=f'((_ zero_extend {(1<<k)-k}) {idx})'
  lines.append(f'(assert (= ((_ extract 0 0) (bvlshr tt {extended})) #b{bits[i]}))')
 r=solve(lines,vars+['tt'],5000);r.update(lags=k,history=history,observed=count)
 if r['status']=='sat':
  vals=re.findall(r'\((l\d+|tt)\s+(#x[0-9a-f]+|#b[01]+)\)',r['model']);d={key:int(value[2:],16 if value[1]=='x' else 2) for key,value in vals};lags=[d[l]+1 for l in vars];tt=d['tt'];hits=0
  for i in range(history+count,len(bits)):
   idx=0
   for lag in lags:idx=(idx<<1)|bits[i-lag]
   hits+=((tt>>idx)&1)==bits[i]
  r.update(recovered_lags=lags,truth_table=tt,test_n=len(bits)-history-count,test_hits=hits)
 return r

def unknown_lcg(bits,w,count=64):
 lines=['(set-logic QF_BV)']+[f'(declare-const {v} (_ BitVec {w}))' for v in ('a','c','s0')]
 for i,b in enumerate(bits[:count],1):
  lines += [f'(declare-const s{i} (_ BitVec {w}))',f'(assert (= s{i} (bvadd (bvmul a s{i-1}) c)))',f'(assert (= ((_ extract {w-1} {w-1}) s{i}) #b{b}))']
 r=solve(lines,['a','c','s0'],5000);r.update(kind='unknown LCG',width=w,observed=count)
 if r['status']=='sat':
  vals=re.findall(r'\((a|c|s0)\s+(#x[0-9a-f]+|#b[01]+)\)',r['model']);d={key:int(value[2:],16 if value[1]=='x' else 2) for key,value in vals};pred=generate('lcg',w,d['s0'],d['a'],d['c'],len(bits));r.update(parameters=d,test_n=len(bits)-count,test_hits=sum(x==y for x,y in zip(pred[count:],bits[count:])))
 return r

def context_conflicts(bits):
 out=[]
 for k in range(1,33):
  mask=(1<<k)-1;key=0;seen={};conflicts=0
  for i,b in enumerate(bits):
   if i>=k:
    if key in seen and seen[key]!=b:conflicts+=1
    else:seen[key]=b
   key=((key<<1)|b)&mask
  out.append(dict(history=k,conflicts=conflicts,contexts=len(seen)))
 return out

def main(path):
 raw=pathlib.Path(path).read_text().strip();assert re.fullmatch('[01]+',raw) and len(raw)>1024;bits=list(map(int,raw));cases=[('xorshift',32,0,0),('lcg',16,25173,13849),('lcg',32,1664525,1013904223),('lcg',32,1103515245,12345)]
 result={'n':len(bits),'controls':[],'actual':[]}
 for label,seq in [('controls',generate('xorshift',32,12345,0,0,2048)),('actual',bits)]:
  r=linear_xorshift(seq);result[label].append(r);print(label,r,flush=True)
 for kind,w,a,c in cases[1:]:
  for label,seq in [('controls',generate(kind,w,12345,a,c,2048)),('actual',bits)]:
   r=state_search(seq,kind,w,a,c);result[label].append(r);print(label,r,flush=True)
 b=generate('xorshift',32,4242,0,0,16)
 for i in range(16,2048):b.append(b[i-3]^b[i-7]^b[i-11])
 for label,seq in [('controls',b),('actual',bits)]:
  for k in ([3] if label=='controls' else [2,3,4,5]):
   r=table_search(seq,k);result[label].append(r);print(label,r,flush=True)
 for w in [8,12]:
  for label,seq in [('controls',generate('lcg',w,12345%(1<<w),109,57,2048)),('actual',bits)]:
   r=unknown_lcg(seq,w);result[label].append(r);print(label,r,flush=True)
 result['context_conflicts']=context_conflicts(bits);print('context conflicts',result['context_conflicts'],flush=True)
 pathlib.Path(path).with_name('cryptanalysis_report.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'nba_results_01.txt')
