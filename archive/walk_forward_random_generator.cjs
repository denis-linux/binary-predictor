// Node.js 18+: node walk_forward_random_generator.cjs [input.txt]
function run(raw){
const s=raw.trim(); if(!/^[01]+$/.test(s)||s.length<1280)throw Error("Expected plain 0/1 data");
const a=Uint8Array.from(s,Number),n=a.length,start=64, rules=[{type:"constant",lags:[]}];
for(let k=1;k<=64;k++)rules.push({type:"table",lags:[k]});
for(let i=1;i<=16;i++)for(let j=i+1;j<=32;j++){rules.push({type:"table",lags:[i,j]},{type:"xor",lags:[i,j]});}
for(let i=1;i<=8;i++)for(let j=i+1;j<=12;j++)for(let k=j+1;k<=16;k++)rules.push({type:"xor",lags:[i,j,k]});
for(let k=2;k<=10;k++)rules.push({type:"table",lags:Array.from({length:k},(_,i)=>i+1)});
const key=(a,i,r)=>{let z=0;for(let l of r.lags)z=r.type==="xor"?z^a[i-l]:(z<<1)|a[i-l];return z};
function fit(r,lo,hi){let size=r.type==="xor"?2:1<<r.lags.length,c=new Uint32Array(size),o=new Uint32Array(size);for(let i=Math.max(start,lo);i<hi;i++){let k=key(a,i,r);c[k]++;o[k]+=a[i];}return Array.from(c,(x,k)=>(o[k]+4)/(x+8));}
function score(r,p,lo,hi){let hits=0,loss=0;for(let i=lo;i<hi;i++){let q=p[key(a,i,r)];hits+=+(a[i]===(q>=.5?1:0));loss-=Math.log(a[i]?q:1-q);}return {hits,n:hi-lo,accuracy:hits/(hi-lo),loss:loss/(hi-lo)};}
function select(end,blocks,step){const prev=Math.floor(n*(step-1)/blocks),split=Math.max(start+1,Math.floor((prev+end)/2));let best=null;
for(let r of rules){for(let w of [1,3,0]){let lo=w===0?start:Math.max(start,Math.floor(n*Math.max(0,step-w)/blocks));const p=fit(r,lo,split);if(lo>=split)continue;const val=score(r,p,split,end);if(!best||val.loss<best.val.loss)best={r,w,lo,val};}}
return {...best,p:fit(best.r,best.lo,end)};}
let rng=123456789;function uniform(){rng^=rng<<13;rng^=rng>>>17;rng^=rng<<5;return (rng>>>0)/4294967296;}
function free(r,p,lo,hi){let h=Array.from(a.slice(lo-start,lo));let hits=0,ones=0;for(let i=lo;i<hi;i++){let b=+(uniform()<p[key(h,h.length,r)]);h.push(b);hits+=+(b===a[i]);ones+=b;}return {hits,ones,n:hi-lo};}
function walk(blocks){let rows=[],tot={n:0,hits:0,base:0,fixed:0,free:0,loss:0,baseLoss:0},fixed=null;for(let step=1;step<blocks;step++){let end=Math.floor(n*step/blocks),hi=Math.floor(n*(step+1)/blocks),m=select(end,blocks,step);if(!fixed)fixed=m;let sc=score(m.r,m.p,end,hi),b=score(rules[0],fit(rules[0],start,end),end,hi),f=score(fixed.r,fixed.p,end,hi),g=free(m.r,m.p,end,hi);rows.push({step,trainPercent:100*step/blocks,testPercent:100*(step+1)/blocks,rule:m.r,window:m.w,probabilities:m.p,validation:m.val,actual:sc,baseline:b,fixed:f,autonomous:g});tot.n+=sc.n;tot.hits+=sc.hits;tot.base+=b.hits;tot.fixed+=f.hits;tot.free+=g.hits;tot.loss+=sc.loss*sc.n;tot.baseLoss+=b.loss*b.n;}
let final=select(n,blocks,blocks);return {blocks,rows,tot,final};}
return {n,rules:rules.length,windowOptions:[1,3,0],five:walk(20),quarter:walk(4)};
}
const fs=require('node:fs');const path=require('node:path');console.log(JSON.stringify(run(fs.readFileSync(process.argv[2]||path.join(__dirname,'nba_results_01.txt'),'utf8')),null,2));
