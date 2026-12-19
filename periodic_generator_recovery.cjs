// node periodic_generator_recovery.cjs [input.txt]
function clockExperiment(raw){
const s=raw.trim(); if(!/^[01]+$/.test(s)||s.length<2000)throw Error("Expected plain bits");
const lagRules=[[]];for(let i=1;i<=64;i++)lagRules.push([i]);for(let i=1;i<=12;i++)for(let j=i+1;j<=16;j++)lagRules.push([i,j]);lagRules.push([242],[694],[3,11,15]);
const lengths=[8,16,24,32,40,47,48,64,80,96,100,120,128,160,192,200,242,256,300,320,384,400,480,512,600,694,768,800,1024,1217,1536,2048];
function evaluate(a){
const n=a.length,start=694,t=Math.floor(n*.6),v=Math.floor(n*.8),m=lagRules.length;
const keys=lagRules.map(l=>Uint8Array.from(a,(_,i)=>i<start?0:l.reduce((x,k)=>x^a[i-k],0)));
const pool=[];for(let L of lengths)for(let k of [2,3,4,5])pool.push({L,k});pool.push({L:1,k:1});
function fit(c,end){
const {L,k}=c, models=[];const counts=new Int32Array(k*2*m),ones=new Int32Array(k*2*m);
for(let i=start;i<end;i++){let r=Math.floor(i/L)%k,offset=r*m*2;for(let j=0;j<m;j++){let h=offset+2*j+keys[j][i];counts[h]++;ones[h]+=a[i];}}
for(let r=0;r<k;r++){let best=null;for(let j=0;j<m;j++){let h=(r*m+j)*2,p0=(ones[h]+8)/(counts[h]+16),p1=(ones[h+1]+8)/(counts[h+1]+16);if(j===0)p1=p0;
let loss=0;for(let z=0;z<2;z++){let p=z?p1:p0,o=ones[h+z],c=counts[h+z];loss-=o*Math.log(p)+(c-o)*Math.log(1-p);}
loss+=j===0?0:Math.log(m)+.5*Math.log(Math.max(2,counts[h]+counts[h+1]));
if(!best||loss<best.loss)best={j,lags:lagRules[j],p:[p0,p1],loss};}models.push(best);}return {L,k,models};}
function score(model,lo,hi){let hits=0,loss=0;for(let i=lo;i<hi;i++){let r=model.models[Math.floor(i/model.L)%model.k],p=r.p[keys[r.j][i]];hits+=+(a[i]===+(p>=.5));loss-=Math.log(a[i]?p:1-p);}return {n:hi-lo,hits,accuracy:hits/(hi-lo),logloss:loss/(hi-lo)};}
const ranked=pool.map(c=>{let model=fit(c,t);return {c,model,val:score(model,t,v)}}).sort((a,b)=>a.val.logloss-b.val.logloss);
const winner=ranked[0],refit=fit(winner.c,v),test=score(refit,v,n);
let p=(a.slice(start,v).reduce((s,x)=>s+x,0)+8)/(v-start+16),base={L:1,k:1,models:[{j:0,p:[p,p]}]};
return {n,split:[t,v-t,n-v],candidateClocks:pool.length,rules:m,winner:winner.c,validation:winner.val,test,baseline:score(base,v,n),model:refit,topFive:ranked.slice(0,5).map(x=>({clock:x.c,val:x.val}))};
}
function bm(a,count){let C=new Uint8Array(count+1),B=new Uint8Array(count+1);C[0]=B[0]=1;let L=0,m=-1;for(let i=0;i<count;i++){let d=a[i];for(let j=1;j<=L;j++)d^=C[j]&a[i-j];if(!d)continue;let T=C.slice(),shift=i-m;for(let j=0;j+shift<=count;j++)C[j+shift]^=B[j];if(2*L<=i){L=i+1-L;m=i;B=T;}}let hits=0;let taps=[];for(let j=1;j<=L;j++)if(C[j])taps.push(j);for(let i=count;i<Math.min(a.length,count+2048);i++){let p=0;for(let j of taps)p^=a[i-j];hits+=+(p===a[i]);}return {train:count,complexity:L,taps:taps.length,test:Math.min(a.length-count,2048),hits};}
let a=Uint8Array.from(s,Number),x=12345678;function u(){x^=x<<13;x^=x>>>17;x^=x<<5;return(x>>>0)/4294967296;}let b=[];for(let i=0;i<12000;i++){let r=Math.floor(i/400)%3;b.push(i<64?+(u()<.5):(r===0?b[i-3]^b[i-7]:r===1?1-b[i-5]:b[i-11])^+(u()<.15));}
return {actual:evaluate(a),positiveControl:evaluate(Uint8Array.from(b)),linearRecovery:[512,1024,2048,4096].map(k=>bm(a,k)),limitations:"Retrospective exploration; fixed block sizes anchored at first bit, not arbitrary phase offsets. Control rules included in candidates. Linear recurrence evaluated with true prior bits, not autonomous generation."};
}
const fs=require('node:fs');const path=require('node:path');console.log(JSON.stringify(clockExperiment(fs.readFileSync(process.argv[2]||path.join(__dirname,'nba_results_01.txt'),'utf8')),null,2));
