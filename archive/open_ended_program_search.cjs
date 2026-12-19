// Node.js 18+, no dependencies. Search constrained Boolean programs; not universal Turing-machine enumeration.
function engine(raw,options={},checkpoint=null){
 const s=raw.trim(), n=s.length, warm=1024, cut=Math.floor(n*.6), val=Math.floor(n*.8);
 if(!/^[01]+$/.test(s)||cut<=warm+100)throw Error("Need at least 1900 plain bits");
 const data=Uint8Array.from(s,Number), length=cut-warm, words=Math.ceil(length/32);
 const tail=length%32?(2**(length%32)-1)>>>0:0xffffffff;
 const pack=f=>{let a=new Uint32Array(words);for(let i=0;i<length;i++)if(f(i+warm))a[i>>>5]|=1<<(i&31);return a;};
 const target=pack(i=>data[i]);const cache=new Map();
 function leaf(t){let k=JSON.stringify(t);if(cache.has(k))return cache.get(k);let a=pack(i=>t[0]==="lag"?data[i-t[1]]:t[0]==="phase"?+(i%t[1]<t[2]):t[1]);if(cache.size>=2048)cache.delete(cache.keys().next().value);cache.set(k,a);return a;}
 function vector(t){let op=t[0];if(["lag","phase","const"].includes(op))return leaf(t);let a=vector(t[1]),b=t[2]?vector(t[2]):null,c=t[3]?vector(t[3]):null,out=new Uint32Array(words);for(let j=0;j<words;j++)out[j]=op==="not"?~a[j]:op==="xor"?a[j]^b[j]:op==="and"?a[j]&b[j]:op==="or"?a[j]|b[j]:(a[j]&b[j])|(~a[j]&c[j]);out[words-1]&=tail;return out;}
 function pop(x){x-= (x>>>1)&0x55555555;x=(x&0x33333333)+((x>>>2)&0x33333333);return (((x+(x>>>4))&0x0f0f0f0f)*0x01010101)>>>24;}
 function cost(t){if(t[0]==="const")return 1;if(t[0]==="lag")return 2+Math.log2(t[1]+1);if(t[0]==="phase")return 4+2*Math.log2(t[1]);return 2+t.slice(1).reduce((a,c)=>a+cost(c),0);}
 function fitness(t){let v=vector(t),errors=0;for(let i=0;i<words;i++)errors+=pop(v[i]^target[i]);let hits=length-errors;return {t,hits,cost:cost(t),score:hits-2*cost(t)};}
 function random(seed){let x=seed|0||1;return max=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)%max;};}
 const pairs=[];for(let i=1;i<=64;i++)for(let j=i+1;j<=64;j++)pairs.push([i,j]);
 function candidate(i,best){
   if(i<2)return ["const",i];i-=2;if(i<2048)return i%2?["not",["lag",1+(i>>1)]]:["lag",1+(i>>1)];i-=2048;
   if(i<pairs.length*4){let [a,b]=pairs[i>>2],op=["xor","and","or","xor"][i%4],t=[op,["lag",a],["lag",b]];return i%4===3?["not",t]:t;}
   i-=pairs.length*4;const r=random((Math.imul(i+1,0x9e3779b1)^0x85ebca6b)>>>0);
   let depth=Math.min(8,2+Math.floor(Math.log2(1+i/10000)));
   function tree(d){if(!d||r(4)===0){let k=r(6);if(k===0)return ["const",r(2)];if(k===1){let p=2+r(2047);return ["phase",p,1+r(p-1)];}return ["lag",1+r(r(4)?64:1024)];}let op=["xor","and","or","not","if"][r(5)];let t=[op,tree(d-1)];if(op!=="not")t.push(tree(d-1));if(op==="if")t.push(tree(d-1));return t;}
   if(best&&r(4)===0&&cost(best)<80){let op=["xor","and","or"][r(3)];return [op,best,tree(1+r(3))];}
   return tree(depth);
 }
 let state=checkpoint||{version:1,next:0,best:null};
 if(state.version!==1)throw Error("Bad checkpoint");
 const end=state.next+(options.steps??10000);
 for(let i=state.next;i<end;i++){let f=fitness(candidate(i,state.best?.t));if(!state.best||f.score>state.best.score)state.best=f;state.next=i+1;}
 function evalBit(t,a,i){let op=t[0];if(op==="lag")return a[i-t[1]];if(op==="const")return t[1];if(op==="phase")return +(i%t[1]<t[2]);let x=evalBit(t[1],a,i);if(op==="not")return 1^x;let y=evalBit(t[2],a,i);if(op==="xor")return x^y;if(op==="and")return x&y;if(op==="or")return x|y;return x?y:evalBit(t[3],a,i);}
 function score(t,lo,hi,free){let a=free?Array.from(data.slice(0,lo)):data,hits=0;for(let i=lo;i<hi;i++){let b=evalBit(t,a,i);hits+=+(b===data[i]);if(free)a.push(b);}return {hits,n:hi-lo,accuracy:hits/(hi-lo)};}
 const report={searched:state.next,train:{n:length,hits:state.best.hits,accuracy:state.best.hits/length},program:state.best.t,complexity:state.best.cost,split:[cut,val-cut,n-val]};
 if(options.audit){report.validation=score(state.best.t,cut,val,false);report.test=score(state.best.t,val,n,false);report.autonomous=score(state.best.t,val,n,true);let base=Array.from(data.slice(warm,cut)).reduce((a,b)=>a+b,0)>=length/2?1:0;report.baseline=score(["const",base],val,n,false);report.auditWarning="Previously explored dataset; do not tune using audit results. Future independent data required.";}
 return {state,report};
}

const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const args=process.argv.slice(2), input=args.find(x=>!x.startsWith('--'))||path.join(__dirname,'nba_results_01.txt'),raw=fs.readFileSync(input,'utf8').trim();
const hash=crypto.createHash('sha256').update(raw).digest('hex'),file=input+'.program-search.json';
let state=null,audited=false;
if(fs.existsSync(file)){const saved=JSON.parse(fs.readFileSync(file,'utf8'));if(saved.hash!==hash)throw Error('Input changed: use a new checkpoint');state=saved.state;audited=saved.audited;}
const opt=args.find(x=>x.startsWith('--steps=')),steps=opt?Number(opt.split('=')[1]):10000,forever=args.includes('--forever'),audit=args.includes('--audit');
if(!Number.isSafeInteger(steps)||steps<1)throw Error('Positive --steps required');
if(audit&&forever)throw Error('Audit separately from ongoing search');
if(audit&&!state)throw Error('Run search before audit');
if(audit&&audited)throw Error('Audit already disclosed for this checkpoint; use new independent data');
if(forever&&audited)throw Error('Checkpoint audited; freeze it and use new data');
if(audited)throw Error('Checkpoint frozen after audit');
do {const r=engine(raw,{steps:audit?0:steps,audit},state);state=r.state;audited=audit;fs.writeFileSync(file+'.tmp',JSON.stringify({hash,state,audited},null,2));fs.renameSync(file+'.tmp',file);console.log(JSON.stringify(r.report));}while(forever);
