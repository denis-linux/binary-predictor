// EDGE/2: same generator in both traversal directions, no future bits used for selection.
function quarterExperiment(s,N=200000){
 const rules=[[[1,10,46,57],65024],[[22,53,88,119],32768],[[42,65,96,127],61440],[[2,22,88,119],49152],[[53,56,84,115],61440],[[6,9,10,106],61440],[[17,22,114,119],64512],[[68,87,92,97],64512],[[19,52,85,116],57344],[[77,108,117,118],65408],[[4,27,52,83],65280],[[31,48,79,85],65024],[[1,33,52,98],63488],[[2,15,46,77],61440],[[13,44,76,101],49152]];
 const rev=s=>s.split("").reverse().join("");
 const q=Array.from({length:4},(_,i)=>s.slice(Math.floor(s.length*i/4),Math.floor(s.length*(i+1)/4)));
 const tasks=[];for(let dir of [1,-1])for(let i=0;i<4;i++){let j=i+dir;if(j<0||j>3)continue;let fit=dir===1?q[i]:rev(q[i]),test=dir===1?q[j]:rev(q[j]);tasks.push({dir,from:i+1,to:j+1,fit,test,head:fit.slice(0,11),tail:fit.slice(-11)})}
 function seedFor(i){let z=(i+20261221)|0;z^=z>>>16;z=Math.imul(z,0x7feb352d);z^=z>>>15;z=Math.imul(z,0x846ca68b);z^=z>>>16;return z>>>0}
 function stream(seed,mode){let st=seed>>>0,h=new Uint8Array(128),p=0,raw=0;function u(){st^=st<<13;st^=st>>>17;st^=st<<5;return st>>>0}if(mode==="art")for(let j=0;j<128;j+=32){let z=u();for(let k=0;k<32;k++)h[j+k]=(z>>>k)&1}return {raw:()=>raw,next:()=>{for(let j=0;j<4096;j++){raw++;if(mode==="uniform"){let z=u();if(z===4294967295)continue;let v=z%3-1;if(v)return v===1?"1":"0"}else{let v=0;for(let [ls,t] of rules){let k=(h[(p-ls[0])&127]<<3)|(h[(p-ls[1])&127]<<2)|(h[(p-ls[2])&127]<<1)|h[(p-ls[3])&127];v+=(t>>>k)&1}h[p]=u()>>>31;p=(p+1)&127;if(v>=10)return "1";if(v<=5)return "0"}}throw Error("No nonzero output within limit")}}}
 function count(g,t,start=0){let correct=0;for(let i=start;i<t.length;i++)correct+=+(g.next()===t[i]);return correct}
 const summary={lengths:q.map(t=>t.length),attempts_per_generator:N,fit_anchor:11,modes:{}};
 for(let mode of ["art","uniform"]){
 const a=tasks.map(t=>({headCount:0,tailCount:0,headBest:null,tailFirst:null,maxHead:0,maxTail:0}));
 for(let i=0;i<N;i++){const seed=seedFor(i);if(!seed)continue;const g=stream(seed,mode);let str="";for(let j=0;j<11;j++){str+=g.next();if(!tasks.some(t=>t.head.startsWith(str)||t.tail.startsWith(str)))break}
 for(let k=0;k<tasks.length;k++){let t=tasks[k],z=a[k];let h=0,l=0;while(h<str.length&&str[h]===t.head[h])h++;while(l<str.length&&str[l]===t.tail[l])l++;z.maxHead=Math.max(h,z.maxHead);z.maxTail=Math.max(l,z.maxTail);
 if(l===11){z.tailCount++;if(!z.tailFirst)z.tailFirst={seed,attempt:i+1}}
 if(h===11){z.headCount++;const g2=stream(seed,mode);const c=count(g2,t.fit);if(!z.headBest||c>z.headBest.fitCorrect)z.headBest={seed,attempt:i+1,fitCorrect:c,fitN:t.fit.length}}
 }
 }
 const rows=tasks.map((t,i)=>{const z=a[i],ones=[...t.fit].filter(c=>c==="1").length,base=ones*2>=t.fit.length?"1":"0";let row={from:t.from,to:t.to,dir:t.dir,n:t.test.length,baseline:[...t.test].filter(c=>c===base).length,...z};
 if(z.headBest){const g=stream(z.headBest.seed,mode);count(g,t.fit);row.headBest.testCorrect=count(g,t.test);row.headBest.raw=g.raw();if(t.from===1&&t.dir===1||t.from===4&&t.dir===-1){row.frozenContinuation=[{quarter:t.to,correct:row.headBest.testCorrect,n:t.test.length}];for(let j=t.to-1+t.dir;j>=0&&j<4;j+=t.dir){let test=t.dir===1?q[j]:rev(q[j]);row.frozenContinuation.push({quarter:j+1,correct:count(g,test),n:test.length})}}}
 if(z.tailFirst){const g=stream(z.tailFirst.seed,mode);count(g,t.tail);row.tailFirst.testCorrect=count(g,t.test);row.tailFirst.raw=g.raw()}
 return row});
 summary.modes[mode]=rows;
 }
 return summary
}
const fs=require('node:fs');const s=fs.readFileSync(process.argv[2]||'nba_results_01.txt','utf8').trim();if(!/^[01]+$/.test(s)||s.length<100)throw Error('Expected binary sequence');console.log(JSON.stringify(quarterExperiment(s,Number(process.argv[3]||200000)),null,2));
