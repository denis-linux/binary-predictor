// Node.js 18+; run: node adaptive_random_generator.cjs [nba_results_01.txt]
function experiment(raw){
 const s=raw.trim(); if(!/^[01]+$/.test(s)||s.length<1000)throw Error("Expected plain 0/1 data");
 const a=Uint8Array.from(s,Number), n=a.length, t=Math.floor(n*.6), v=Math.floor(n*.8), start=64;
 const rules=[{type:"constant",lags:[]}];
 for(let k=1;k<=64;k++)rules.push({type:"table",lags:[k]});
 for(let i=1;i<=16;i++)for(let j=i+1;j<=32;j++){rules.push({type:"table",lags:[i,j]});rules.push({type:"xor",lags:[i,j]});}
 for(let i=1;i<=8;i++)for(let j=i+1;j<=12;j++)for(let k=j+1;k<=16;k++)rules.push({type:"xor",lags:[i,j,k]});
 for(let k=2;k<=10;k++)rules.push({type:"table",lags:Array.from({length:k},(_,i)=>i+1)});
 function key(a,i,r){let z=0; for(let l of r.lags)z=r.type==="xor"?z^a[i-l]:(z<<1)|a[i-l];return z;}
 function fit(r,end){let size=r.type==="xor"?2:1<<r.lags.length, counts=new Uint32Array(size),ones=new Uint32Array(size);for(let i=start;i<end;i++){let k=key(a,i,r);counts[k]++;ones[k]+=a[i];}return Array.from(counts,(c,k)=>(ones[k]+4)/(c+8));}
 function score(r,p,lo,hi){let hits=0,loss=0;for(let i=lo;i<hi;i++){let q=p[key(a,i,r)];hits+=+(a[i]===(q>=.5?1:0));loss-=Math.log(a[i]?q:1-q);}return {accuracy:hits/(hi-lo),logloss:loss/(hi-lo),hits,n:hi-lo};}
 const ranked=rules.map(r=>{let p=fit(r,t);return {r,p,val:score(r,p,t,v)}}).sort((a,b)=>a.val.logloss-b.val.logloss);
 const best=ranked[0], base=ranked.find(x=>x.r.type==="constant"), bestNon=ranked.find(x=>x.r.type!=="constant");
 function report(x){const p=fit(x.r,v);return {rule:x.r,probabilities:p,validation:x.val,test:score(x.r,p,v,n)};}
 const winner=report(best), baseline=report(base), nonconstant=report(bestNon);
 let rng=123456789;function uniform(){rng^=rng<<13;rng^=rng>>>17;rng^=rng<<5;return (rng>>>0)/4294967296;}
 function generate(r,p,history,count){let b=Array.from(history);for(let i=b.length;i<history.length+count;i++)b.push(+(uniform()<p[key(b,i,r)]));return b.slice(history.length);}
 function stats(b){let ones=0,changes=0;for(let i=0;i<b.length;i++){ones+=b[i];if(i)changes+=+(b[i]!==b[i-1]);}return {ones:ones/b.length,changes:changes/(b.length-1)};}
 const gen=generate(best.r,winner.probabilities,a.slice(v-start,v),n-v);
 let match=gen.reduce((sum,b,i)=>sum+(b===a[v+i]),0)/(n-v);
 const finalP=fit(best.r,n), future=generate(best.r,finalP,a.slice(-start),100).join("");
 return {n,split:[t,v-t,n-v],rules:rules.length,winner,baseline,nonconstant,observed:stats(a.slice(v)),generated:stats(gen),freeRunMatch:match,finalProbabilities:finalP,sample100:future};
}
const fs=require('node:fs');const path=require('node:path');const report=experiment(fs.readFileSync(process.argv[2]||path.join(__dirname,'nba_results_01.txt'),'utf8'));console.log(JSON.stringify(report,null,2));
