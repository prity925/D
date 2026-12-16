import { readFile } from 'node:fs/promises';
// 2026-12-16 修正：原 LCG 周期约 16400 → 改 mulberry32；打印符号改为与 bootstrap 一致（双−单）；数据指向 data/ 登记副本。
const D=(await readFile('/sdcard/Download/data/49275990572_dual_ttf.csv','utf8')).trim().split('\n').slice(1).map(l=>l.split(',').map(Number));
const S=(await readFile('/sdcard/Download/data/49276007789_single_ttf.csv','utf8')).trim().split('\n').slice(1).map(l=>l.split(',').map(Number));
const hs=[...new Set(D.map(r=>r[0]))].sort((a,b)=>a-b);
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296;};}
const rnd=mulberry32(987);
function slope(rows){
 const pts=hs.map(h=>{const g=rows.filter(r=>r[0]===h&&r[3]===0);const m=g.reduce((a,r)=>a+r[2],0)/g.length;return [Math.log(h),Math.log(m)];});
 const n=pts.length,mx=pts.reduce((a,p)=>a+p[0],0)/n,my=pts.reduce((a,p)=>a+p[1],0)/n;
 return pts.reduce((a,p)=>a+(p[0]-mx)*(p[1]-my),0)/pts.reduce((a,p)=>a+(p[0]-mx)**2,0);
}
const sd0=slope(D), ss0=slope(S);
console.log('双机制斜率',sd0.toFixed(3),'单机制斜率',ss0.toFixed(3),'（双−单）',(sd0-ss0).toFixed(3));
const diffs=[];
for(let b=0;b<600;b++){
 const Db=[],Sb=[];
 for(const h of hs){
  const gd=D.filter(r=>r[0]===h&&r[3]===0), gs=S.filter(r=>r[0]===h&&r[3]===0);
  for(let i=0;i<gd.length;i++) Db.push([h,0,gd[Math.floor(rnd()*gd.length)][2],0]);
  for(let i=0;i<gs.length;i++) Sb.push([h,0,gs[Math.floor(rnd()*gs.length)][2],0]);
 }
 diffs.push(slope(Db)-slope(Sb));
}
diffs.sort((a,b)=>a-b);
console.log('（双−单）斜率差 bootstrap 95% 区间:',diffs[Math.floor(0.025*600)].toFixed(3),diffs[Math.floor(0.975*600)].toFixed(3));
