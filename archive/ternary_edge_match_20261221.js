// Node >=18, deterministic replay; 0=abstain is skipped, never counted as match.
function experiment(s,N=200000){
 const rules=[[[1,10,46,57],65024],[[22,53,88,119],32768],[[42,65,96,127],61440],[[2,22,88,119],49152],[[53,56,84,115],61440],[[6,9,10,106],61440],[[17,22,114,119],64512],[[68,87,92,97],64512],[[19,52,85,116],57344],[[77,108,117,118],65408],[[4,27,52,83],65280],[[31,48,79,85],65024],[[1,33,52,98],63488],[[2,15,46,77],61440],[[13,44,76,101],49152]];
 const targets=[s,s.split("").reverse().join("")];
 const fixed=11,maxRaw=512;
 function seedFor(i){let z=(i+20261221)|0;z^=z>>>16;z=Math.imul(z,0x7feb352d);z^=z>>>15;z=Math.imul(z,0x846ca68b);z^=z>>>16;return z>>>0}
 function stream(seed,mode){
  let st=seed>>>0,h=new Uint8Array(128),p=0;
  function u(){st^=st<<13;st^=st>>>17;st^=st<<5;return st>>>0}
  if(mode==="art")for(let j=0;j<128;j+=32){let z=u();for(let k=0;k<32;k++)h[j+k]=(z>>>k)&1}
  return ()=>{if(mode==="uniform"){let z;do{z=u()}while(z===4294967295);return (z%3)-1}let v=0;for(let [ls,t] of rules){let k=(h[(p-ls[0])&127]<<3)|(h[(p-ls[1])&127]<<2)|(h[(p-ls[2])&127]<<1)|h[(p-ls[3])&127];v+=(t>>>k)&1}h[p]=u()>>>31;p=(p+1)&127;return v>=10?1:v<=5?-1:0};
 }
 const result={attempts_per_generator:N,max_raw:maxRaw,fixed_fit:fixed,targets:targets.map(t=>t.slice(0,40)),modes:{}};
 for(let mode of ["art","uniform"]){
  const ds=targets.map(t=>({best:0,seed:null,matched:"",skipped:0,first_fit:null,hit11:0,histogram:Array(41).fill(0)}));
  for(let i=0;i<N;i++){const seed=seedFor(i);if(!seed)continue;const next=stream(seed,mode);let alive=[true,true],k=0,skip=0,str="";
   for(let j=0;j<maxRaw&&alive.some(Boolean)&&k<40;j++){const v=next();if(!v){skip++;continue}const bit=v===1?"1":"0";str+=bit;
    for(let d=0;d<2;d++){if(!alive[d])continue;const z=ds[d];if(targets[d][k]!==bit){alive[d]=false;z.histogram[k]++;continue}if(k+1>z.best){Object.assign(z,{best:k+1,seed,attempt:i+1,matched:str,skipped:skip,raw:j+1})}if(k+1===fixed){z.hit11++;if(!z.first_fit)z.first_fit={seed,attempt:i+1,raw:j+1,skipped:skip}}}
    k++;
   }
   for(let d=0;d<2;d++)if(alive[d])ds[d].histogram[k]++;
  }
  for(let d=0;d<2;d++){const z=ds[d];if(z.first_fit){let next=stream(z.first_fit.seed,mode),v="",skip=0,raw=0;while(v.length<22&&raw<maxRaw){let b=next();raw++;if(b===0)skip++;else v+=b===1?"1":"0"}let follow=v.slice(11),truth=targets[d].slice(11,11+follow.length);z.first_fit.follow={pred:follow,truth,correct:[...follow].filter((b,j)=>b===truth[j]).length,n:follow.length,raw,skipped:skip}}z.histogram=z.histogram.map((n,k)=>({k,n})).filter(o=>o.n); }
  result.modes[mode]={forward:ds[0],backward:ds[1]};
 }
 return result;
}
const fs=require('node:fs');const s=fs.readFileSync(process.argv[2]||'nba_results_01.txt','utf8').trim();if(!/^[01]+$/.test(s)||s.length<40)throw Error('Expected binary sequence of at least 40 bits');console.log(JSON.stringify(experiment(s,Number(process.argv[3]||200000)),null,2));
