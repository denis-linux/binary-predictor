// Node.js, no dependencies. Reproduce historical replay.
const fs=require("node:fs");
function experiment(raw) {
 if(!/^[01]+$/.test(raw)||raw.length<1000)throw Error("invalid sequence");
 const x=Uint8Array.from(raw,c=>Number(c)), n=x.length, a=Math.floor(n*.5), b=Math.floor(n*.75), start=128;
 let state=20261221;
 const rng=()=>{state^=state<<13;state^=state>>>17;state^=state<<5;return state>>>0};
 const rand=m=>rng()%m;
 const score=(fn,l,h)=>{let k=0;for(let i=l;i<h;i++) k+=+(fn(i)===x[i]);return k};
 const stat=(k,m)=>({correct:k,n:m,accuracy_pct:100*k/m});
 const majority=(l,h)=>{let s=0;for(let i=l;i<h;i++)s+=x[i];return +(s*2>=h-l)};
 const constant=majority(0,a);
 const pack=(fn)=>({train:stat(score(fn,start,a),a-start),validation:stat(score(fn,a,b),b-a),test:stat(score(fn,b,n),n-b)});
 const baseline={majority:pack(()=>constant),last_bit:pack(i=>x[i-1])};
 for(const k of [1,2,3,4,6,8]){
   let z=0, mask=(1<<k)-1, counts=new Int32Array(1<<k),ctx=new Uint16Array(n);
   for(let i=0;i<n;i++){ctx[i]=z;z=((z<<1)|x[i])&mask;if(i>=k&&i<a)counts[ctx[i]]+=2*x[i]-1}
   baseline["markov_"+k]=pack(i=>counts[ctx[i]]===0?constant:+(counts[ctx[i]]>0));
 }
 const N=4096, rules=[], seen=new Set();
 const evalRule=r=> i=>{let v=0;for(const lag of r.lags)v=(v<<1)|x[i-lag];return (r.table>>>v)&1};
 while(rules.length<N){
   let k=1+rand(4),lags=[];while(lags.length<k){let l=1+rand(128);if(!lags.includes(l))lags.push(l)}
   lags.sort((a,b)=>a-b);let table=rand(2**(2**k));let key=lags.join(",")+":"+table;
   if(seen.has(key))continue;seen.add(key);
   let r={lags,table};r.train_correct=score(evalRule(r),start,a);rules.push(r);
 }
 rules.sort((r,s)=>s.train_correct-r.train_correct);
 const finalists=rules.slice(0,64);
 for(const r of finalists)r.validation_correct=score(evalRule(r),a,b);
 finalists.sort((r,s)=>s.validation_correct-r.validation_correct||s.train_correct-r.train_correct);
 const best=finalists[0];
 const bestTrain=rules[0];
 const votes=finalists.slice(0,15).map(evalRule);
 const ensemble=i=> +(votes.reduce((z,fn)=>z+fn(i),0)>=8);
 // Independent random bit candidate: train only selection, seeded separate streams.
 let randomBest={seed:0,correct:-1};
 const gen=(seed)=>{let z=seed>>>0;return ()=>{z^=z<<13;z^=z>>>17;z^=z<<5;return z>>>31}};
 for(let j=0;j<N;j++){let seed=rng()||1,next=gen(seed),c=0;for(let i=start;i<a;i++)c+=+(next()===x[i]);if(c>randomBest.correct)randomBest={seed,correct:c}}
 let next=gen(randomBest.seed),p=new Uint8Array(n);for(let i=start;i<n;i++)p[i]=next();
 const randomSelected=pack(i=>p[i]);
 const res={events:n,ones:x.reduce((s,v)=>s+v,0),split:{warmup:start,train_end:a,validation_end:b,test_end:n},seed:20261221,candidates:N,finalists:64,baseline,random_bits:{seed:randomBest.seed,...randomSelected},random_rule:{rule:best,...pack(evalRule(best))},train_only_rule:{rule:bestTrain,...pack(evalRule(bestTrain))},ensemble_top15:pack(ensemble),note:"Historical replay on previously studied series, not fresh prospective evidence. Final test not used by this run's selection. Candidate pool and split chosen for exploratory pilot."};
 return res;
}
const raw=fs.readFileSync(process.argv[2]||"nba_results_01.txt","utf8").replace(/\s/g,"");
console.log(JSON.stringify(experiment(raw),null,2));
