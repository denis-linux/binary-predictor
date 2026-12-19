// node switching_generator.cjs [input.txt]
function experiment(raw){
const s=raw.trim(); if(!/^[01]+$/.test(s)||s.length<2048)throw Error("Expected binary sequence");
function prng(seed){let x=seed|0;return ()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296}}
function synthetic(n,kind,seed){const u=prng(seed),a=[];for(let i=0;i<n;i++){let b;if(i<64||kind==="iid")b=+(u()<.51);else {let r=Math.floor(i/400)%3;b=r===0?a[i-3]^a[i-7]:r===1?1-a[i-5]:a[i-11];b^=+(u()<.15)}a.push(b)}return Uint8Array.from(a)}
function evaluate(a){
const n=a.length,start=1024,split=Math.floor(n*.8),experts=[];
function add(group,name,kind,args){experts.push({group,name,kind,args,c:kind==="learn"?new Float64Array(args.size):null,o:kind==="learn"?new Float64Array(args.size):null});}
add("base","frequency","learn",{key:"const",size:1});
for(let d=1;d<=10;d++)add("context","context "+d,"learn",{key:"context",d,size:1<<d});
for(let d=1;d<=64;d++)add("learnlag","learned lag "+d,"learn",{key:"lag",lags:[d],size:2});
for(let d of [242,694])add("learnlag","exploratory lag "+d,"learn",{key:"lag",lags:[d],size:2});
for(let p=2;p<=128;p++)add("phase","period "+p,"learn",{key:"phase",p,size:p});
for(let d of [...Array.from({length:64},(_,i)=>i+1),242,694])for(let sign of [0,1])for(let q of [.55,.85])add("lag","lag "+d+" xor "+sign+" q "+q,"fixed",{lags:[d],sign,q});
for(let i=1;i<=12;i++)for(let j=i+1;j<=16;j++)for(let sign of [0,1])add("xor","xor "+i+","+j+" sign "+sign,"fixed",{lags:[i,j],sign,q:.85});
for(let sign of [0,1])add("xor","xor 3,11,15 sign "+sign,"fixed",{lags:[3,11,15],sign,q:.85});
let groups={};for(const e of experts)groups[e.group]=(groups[e.group]||0)+1;
const E=experts.length,prior=Float64Array.from(experts,e=>e.group==="base"?.5:.5/(Object.keys(groups).length-1)/groups[e.group]),alphas=[0,.0001,.001,.005,.02,.1],W=alphas.map(()=>Float64Array.from(prior)),meta=new Float64Array(alphas.length).fill(1/alphas.length),P=new Float64Array(E),K=new Int32Array(E),scores={};
function updateScore(name,p,i,y){let z=scores[name]??=( {all:{n:0,hits:0,loss:0},last20:{n:0,hits:0,loss:0},blocks:Array.from({length:20},()=>({n:0,hits:0,loss:0}))});for(let t of [z.all,z.blocks[Math.min(19,Math.floor(i*20/n))],...(i>=split?[z.last20]:[])]){t.n++;t.hits+=+(y===+(p>=.5));t.loss-=Math.log(y?p:1-p)}}
let context=0,ones=0,tracked=[];
for(let i=0;i<n;i++){const y=a[i];if(i<start){ones+=y;context=((context<<1)|y)&1023;continue;}
for(let k=0;k<E;k++){const e=experts[k],g=e.args;let key=0;if(e.kind==="fixed"){for(const l of g.lags)key^=a[i-l];P[k]=(key^g.sign)?g.q:1-g.q;}else{if(g.key==="context")key=context&((1<<g.d)-1);else if(g.key==="lag")key=a[i-g.lags[0]];else if(g.key==="phase")key=i%g.p;K[k]=key;P[k]=(e.o[key]+2)/(e.c[key]+4);}}
const baseline=(ones+2)/(i+4);updateScore("frequency",baseline,i,y);updateScore("fair",.5,i,y);
let mixtures=alphas.map((al,j)=>{let p=0;for(let k=0;k<E;k++)p+=W[j][k]*P[k];return Math.max(1e-12,Math.min(1-1e-12,p))});let mp=0;for(let j=0;j<meta.length;j++)mp+=meta[j]*mixtures[j];updateScore("adaptive meta",mp,i,y);
for(let j=0;j<alphas.length;j++){let p=mixtures[j];updateScore("share "+alphas[j],p,i,y);let den=y?p:1-p;for(let k=0;k<E;k++)W[j][k]=(1-alphas[j])*W[j][k]*(y?P[k]:1-P[k])/den+alphas[j]*prior[k];meta[j]*=den/(y?mp:1-mp);}
if(i%400===399){let best=0;for(let k=1;k<E;k++)if(W[3][k]>W[3][best])best=k;tracked.push({end:i+1,expert:experts[best].name,weight:W[3][best]});}
for(let k=0;k<E;k++)if(experts[k].kind==="learn"){experts[k].c[K[k]]++;experts[k].o[K[k]]+=y;}ones+=y;context=((context<<1)|y)&1023;
}
for(const v of Object.values(scores))for(const z of [v.all,v.last20,...v.blocks]){z.accuracy=z.n?z.hits/z.n:null;z.logloss=z.n?z.loss/z.n:null;}
return {n,start,experts:E,alphas,scores,tracked,metaWeights:Array.from(meta)};
}
const data=Uint8Array.from(s,Number);return {actual:evaluate(data),controls:[101,202,303].map(seed=>({seed,switching:evaluate(synthetic(12000,"switch",seed)),iid:evaluate(synthetic(12000,"iid",seed))})),limitations:"Every scored prediction uses only previous bits. Dataset has been explored previously and lag 242/694 were selected retrospectively; actual results are exploratory. First 1024 bits warm up lag history and baseline, experts begin learning thereafter. Fixed-share adapts expert mixture; it does not identify a unique source."};
}
const fs=require('node:fs');const path=require('node:path');console.log(JSON.stringify(experiment(fs.readFileSync(process.argv[2]||path.join(__dirname,'nba_results_01.txt'),'utf8')),null,2));
