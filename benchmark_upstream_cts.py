#!/usr/bin/env python3
"""Benchmark the original CTS Python reference from SkipCTS; standard library only."""
import hashlib, json, math, pathlib, random, sys, urllib.request, tempfile
UPSTREAM="ff142fa87bc16b1e2e381cf4f9e4959e754b9028"
FILES={"model.py":"f0803186e23bbf3afe39cb7507ca062d170e7906","fastmath.py":"a9e597e4e6ced0085cbe3a468a6e83bccd011cf5"}
def load():
    temp=tempfile.TemporaryDirectory()
    root=pathlib.Path(temp.name); package=root/"cts"; package.mkdir()
    (package/"__init__.py").write_text("")
    for name,expected in FILES.items():
        url=f"https://raw.githubusercontent.com/mgbellemare/SkipCTS/{UPSTREAM}/python/cts/{name}"
        data=urllib.request.urlopen(url,timeout=30).read()
        digest=hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
        if digest!=expected: raise ValueError(f"Upstream hash mismatch: {name}")
        (package/name).write_bytes(data)
    sys.path.insert(0,str(root))
    from cts.model import CTS
    return temp,CTS
def evaluate(a,CTS):
    n=len(a); start=1024; split=int(n*.8); out={}
    for d in [0,2,4,8,12,16]:
        m=CTS(d,alphabet={0,1}); ll=hits=ll2=hits2=0
        for i,y in enumerate(a):
            ctx=[0]*max(0,d-i)+a[max(0,i-d):i] if d else []
            p=math.exp(m.log_prob(ctx,1)); q=math.exp(m.log_prob(ctx,0))
            assert abs(p+q-1)<1e-8
            if i>=start:
                h=int((p>=.5)==y); l=-math.log(p if y else q)
                hits+=h; ll+=l
                if i>=split: hits2+=h; ll2+=l
            m.update(ctx,y)
        out[str(d)]={"accuracy":hits/(n-start),"logloss":ll/(n-start),"last20_accuracy":hits2/(n-split),"last20_logloss":ll2/(n-split)}
    return out
def synthetic(n,kind):
    r=random.Random(921); a=[]
    for i in range(n):
        if kind=="iid" or i<64: b=int(r.random()<.51)
        else:
            mode=(i//400)%3
            b=(a[i-3]^a[i-7] if mode==0 else (1-a[i-5] if mode==1 else a[i-11]))^int(r.random()<.15)
        a.append(b)
    return a
if __name__=="__main__":
    path=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path(__file__).with_name("nba_results_01.txt")
    raw=path.read_text().strip()
    if len(raw)<2048 or set(raw)-set("01"): raise ValueError("Expected plain binary sequence >=2048 bits")
    tmp,CTS=load()
    try:
        report={"upstream_commit":UPSTREAM,"actual":evaluate(list(map(int,raw)),CTS),"iid":evaluate(synthetic(12000,"iid"),CTS),"switch":evaluate(synthetic(12000,"switch"),CTS)}
        print(json.dumps(report,indent=2))
    finally: tmp.cleanup()
