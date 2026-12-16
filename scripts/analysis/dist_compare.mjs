import { readFile } from 'node:fs/promises';
const D = (await readFile('/sdcard/Download/data/49275990572_dual_ttf.csv','utf8')).trim().split('\n').slice(1).map(l=>l.split(',').map(Number));
const S = (await readFile('/sdcard/Download/data/49276007789_single_ttf.csv','utf8')).trim().split('\n').slice(1).map(l=>l.split(',').map(Number));

function llWeibull(t){const n=t.length;let best=-1e18,kbest=0;
 for(let k=0.3;k<=12;k+=0.01){const s=t.reduce((a,x)=>a+Math.pow(x,k),0);const l=Math.pow(s/n,1/k);
  let v=0;for(const x of t)v+=Math.log(k)-k*Math.log(l)+(k-1)*Math.log(x)-Math.pow(x/l,k);
  if(v>best){best=v;kbest=k;}}
 return {ll:best,k:kbest};}
function llLogNormal(t){const n=t.length;const lg=t.map(Math.log);const mu=lg.reduce((a,b)=>a+b,0)/n;
 const sd=Math.sqrt(lg.reduce((a,b)=>a+(b-mu)**2,0)/n);
 return -n*(Math.log(sd)+0.5*Math.log(2*Math.PI))-lg.reduce((a,b)=>a+b,0)-lg.reduce((a,b)=>a+((b-mu)/sd)**2/2,0);}
function llInvGauss(t){const n=t.length;const mu=t.reduce((a,b)=>a+b,0)/n;
 let lam=1/(t.reduce((a,x)=>a+1/x,0)/n-1/mu); if(lam<=0)lam=1e9;
 return t.reduce((a,x)=>a+0.5*Math.log(lam)-0.5*Math.log(2*Math.PI)-1.5*Math.log(x)-lam*(x-mu)**2/(2*mu*mu*x),0);}
function llGamma(t){const n=t.length;const m=t.reduce((a,b)=>a+b,0)/n;
 const lm=t.reduce((a,b)=>a+Math.log(b),0)/n;const s=Math.log(m)-lm;
 // Newton 求 shape
 let a=(3-s+Math.sqrt((s-3)**2+24*s))/(12*s);
 for(let i=0;i<50;i++){const dig=1; a=a-(Math.log(a)-digamma(a)-s)/(1/a-trigamma(a));}
 const theta=m/a;
 return t.reduce((x=>0),0)+t.reduce((v,y)=>v+(a-1)*Math.log(y)-y/theta-a*Math.log(theta)-lgamma(a),0);}
const GC=[0.99999999999980993,676.5203681218851,-1259.1392167224028,771.32342877765313,-176.61502916214059,12.507343278686905,-0.13857109526572012,9.9843695780195716e-6,1.5056327351493116e-7];
function lgamma(z){if(z<0.5)return Math.log(Math.PI/Math.sin(Math.PI*z))-lgamma(1-z);
 z-=1;let x=GC[0];for(let i=1;i<9;i++)x+=GC[i]/(z+i);
 const t=z+7.5;return 0.5*Math.log(2*Math.PI)+(z+0.5)*Math.log(t)-t+Math.log(x);}
function digamma(z){let r=0;while(z<7){r-=1/z;z+=1;}
 z-=0.5;return r+Math.log(z);}
function trigamma(z){let r=0;while(z<7){r+=1/(z*z);z+=1;}
 return r+1/z+0.5/(z*z);}

const hs=[...new Set(D.map(r=>r[0]))].sort((a,b)=>a-b);
console.log('h1       weibull  lognorm  invgauss  gamma  (对数似然)');
let tw=0,tl=0,ti=0,tg=0;
for(const h of hs){
 const t=D.filter(r=>r[0]===h&&r[3]===0).map(r=>r[2]);
 const w=llWeibull(t).ll, l=llLogNormal(t), i=llInvGauss(t), g=llGamma(t);
 tw+=w;tl+=l;ti+=i;tg+=g;
 console.log(String(h).padEnd(7),w.toFixed(0).padStart(8),l.toFixed(0).padStart(8),i.toFixed(0).padStart(9),g.toFixed(0).padStart(6));
}
console.log('全池    ',tw.toFixed(0),tl.toFixed(0),ti.toFixed(0),tg.toFixed(0));
