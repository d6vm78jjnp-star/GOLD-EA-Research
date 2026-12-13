function run(a,mode="basket",cost=.3,delay=0,lev=1000){
let positions=new Map(), pending=[],tr=[],events=[],signals=[],balance=1e6,id=0,max=0,reject=0,lc=0;
for(let i=60;i<a.length;i++){
const b=a[i], risk=price=>{let eq=balance,loss=0;for(const x of positions.values()){let n=(x.s*(price-x.price)-cost)*150;eq+=n;loss+=Math.max(0,-n)}return {eq,loss,margin:positions.size*price*150/lev}};
function close(x,why){let net=(x.s*(b.o-x.price)-cost)*150;balance+=net;positions.delete(x.id);tr.push({...x,exit:b.t,exitPrice:b.o,net,why});events.push([i,"exit",x.id,b.o,.01])}
let r=risk(b.o);if(r.margin&&r.eq/r.margin<=.2){lc++;for(const x of positions.values())close(x,"stopout")}
let due=pending.filter(x=>x.due===i);pending=pending.filter(x=>x.due!==i);
for(const x of due.filter(x=>x.exit)){let y=positions.get(x.id);if(!y)continue;close(y,"signal");if(mode==="basket"&&y.parent===null)for(const z of positions.values())if(z.parent===y.id)close(z,"parent")}
for(const x of due.filter(x=>!x.exit)){r=risk(b.o);if((x.parent!==null&&!positions.has(x.parent))||r.loss>=90000||r.eq-r.margin<b.o*150/lev+cost*150){reject++;continue}if(x.parent!==null)positions.get(x.parent).added=true;positions.set(x.id,{id:x.id,parent:x.parent,s:x.s,i,t:b.t,price:b.o,lot:.01});events.push([i,"entry",x.id,b.o,.01])}
let loss=0;for(const x of positions.values())loss+=Math.max(0,(cost-x.s*((x.s===1?b.l:b.h)-x.price))*150);max=Math.max(max,loss);
let hist=a.slice(i-60,i),hi=Math.max(...hist.map(x=>x.h)),lo=Math.min(...hist.map(x=>x.l)),atr=a.slice(i-19,i+1).reduce((v,x,k)=>v+Math.max(x.h-x.l,Math.abs(x.h-a[i-20+k].c),Math.abs(x.l-a[i-20+k].c))/20,0);
let s=b.c>hi?1:b.c<lo?-1:0,m=b.c-a[i-5].c,sm=b.c-a[i-15].c;if(s)signals.push([i,s]);
for(const x of positions.values()){if(pending.some(y=>y.exit&&y.id===x.id))continue;let limit=x.s*sm>atr&&x.s*(b.c-x.price)>cost?45:30;if((Date.parse(b.t)-Date.parse(x.t))/60000+1>=limit||s===-x.s||x.s*m<-.5*atr)pending.push({id:x.id,exit:true,due:i+1+delay});else if(x.parent===null&&!x.added&&!pending.some(y=>y.parent===x.id)&&x.s*(b.c-x.price)>Math.max(cost,atr)&&x.s*m>atr&&loss<90000){pending.push({id:id++,parent:x.id,s:x.s,due:i+1+delay})}}
if(s&&loss<90000)pending.push({id:id++,parent:null,s,due:i+1+delay})
}
let g=tr.reduce((v,x)=>v+Math.max(0,x.net),0),l=tr.reduce((v,x)=>v+Math.max(0,-x.net),0);return {pf:g/l,net:g-l,count:tr.length,max,reject,lc,open:positions.size,pending:pending.length,tr,events,signals}}
// chronological array {t,o,h,l,c}; run(a)

if(typeof require!=="undefined"&&require.main===module){const fs=require("fs");const a=process.argv.slice(2).flatMap(p=>fs.readFileSync(p,"utf8").trim().split(/\r?\n/).slice(1).map(l=>{const [t,o,h,lw,c]=l.split(",");return {t,o:+o,h:+h,l:+lw,c:+c}}));console.log(JSON.stringify(run(a)));}
