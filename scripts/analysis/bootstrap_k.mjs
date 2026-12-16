import { readFile } from 'node:fs/promises';
// 2026-12-16 修正：原 LCG 因 32 位截断/浮点精度，周期仅约 16400，会重复抽样；改为 mulberry32。
// 数据改为指向 data/ 登记副本（原 _w0/_w1 保留）。
const D = (await readFile('/sdcard/Download/data/49275990572_dual_ttf.csv','utf8')).trim().split('\n').slice(1).map(l=>l.split(',').map(Number));
const S = (await readFile('/sdcard/Download/data/49276007789_single_ttf.csv','utf8')).trim().split('\n').slice(1).map(l=>l.split(',').map(Number));
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296;};}
const rnd = mulberry32(12345);
function kfit(t){
  const nu=t.length; let best=null;
  for(let k=0.3;k<=12;k+=0.02){
    const s=t.reduce((a,x)=>a+Math.pow(x,k),0);
    const l=Math.pow(s/nu,1/k);
    let v=0;
    for(const x of t){ v+=Math.log(k)-k*Math.log(l)+(k-1)*Math.log(x)-Math.pow(x/l,k); }
    if(!best||v>best.v) best={k,v};
  }
  return best.k;
}
function group(rows,h){ return rows.filter(r=>r[0]===h && r[3]===0).map(r=>r[2]); }
const hs=[...new Set(D.map(r=>r[0]))].sort((a,b)=>a-b);
function boot(t,B=400){ const ks=[]; for(let b=0;b<B;b++){ const s=[]; for(let i=0;i<t.length;i++) s.push(t[Math.floor(rnd()*t.length)]); ks.push(kfit(s)); } ks.sort((a,b)=>a-b); return [ks[Math.floor(0.025*B)], ks[Math.floor(0.975*B)]]; }
console.log('h1       dual_k CI        single_k CI');
const diffs=[];
for(const h of hs){
  const d=group(D,h), s=group(S,h);
  const kd=kfit(d), ks_=kfit(s);
  const cd=boot(d), cs=boot(s);
  diffs.push(ks_-kd);
  console.log(String(h).padEnd(7), kd.toFixed(2).padStart(5), '['+cd[0].toFixed(2)+','+cd[1].toFixed(2)+']', '  ', ks_.toFixed(2).padStart(5), '['+cs[0].toFixed(2)+','+cs[1].toFixed(2)+']');
}
const mean=diffs.reduce((a,b)=>a+b,0)/diffs.length;
console.log('单机制−双机制 k 差（九档均值）:', mean.toFixed(3));
