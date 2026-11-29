"""Live 'test stand' animation for the front page (HTML canvas, loops continuously)."""
import json
import numpy as np
import streamlit as st


def hero_data(res, unit='mm', f=1.0, dec=2):
    sim, bb, nz, u = res['sim'], res['bb'], res['nz'], res['u']
    tEnd = float(sim['t'][-1])
    tt = np.linspace(0, tEnd, 700)
    step = max(1, int(np.ceil(len(bb['xs']) / 201)))
    d = bb['d'][::step, ::step][::-1] * 1e3                     # mm, rows flipped for canvas
    d = np.where(np.isnan(d), -2.0, np.where(d < 0, -1.0, d))
    ws = np.linspace(0, bb['wmax'], 120)
    rp = np.sqrt(np.interp(ws, bb['w'], bb['Aport']) / np.pi) * 1e3
    return dict(
        name=res['geom']['name'], t=np.round(tt, 4).tolist(), tEnd=tEnd, tb=float(sim['tb']),
        F=np.round(np.interp(tt, sim['t'], sim['F']), 2).tolist(),
        Pc=np.round(np.interp(tt, sim['t'], sim['Pc']) / 1e6, 4).tolist(),
        mdot=np.round(np.interp(tt, sim['t'], sim['mnoz']), 5).tolist(),
        w=np.round(np.interp(tt, sim['t'], sim['w']) * 1e3, 3).tolist(),
        Fmax=float(sim['Fmax']), Pmax=float(sim['Pmax'] / 1e6), mdotMax=float(sim['mdotPeak']),
        Itot=float(sim['Itot']),
        grid=dict(n=int(d.shape[0]), dx=float((bb['xs'][1] - bb['xs'][0]) * step * 1e3),
                  d=np.round(d, 2).ravel().tolist()),
        wmax=float(bb['wmax'] * 1e3), wPort=np.round(ws * 1e3, 3).tolist(), rPort=np.round(rp, 3).tolist(),
        R=u['D'] / 2, L=u['L'], rt=nz['Dt'] / 2 * 1e3, re=nz['De'] / 2 * 1e3,
        Lc=nz['Lconv'] * 1e3, Ld=nz['Ldiv'] * 1e3, Dt=nz['Dt'] * 1e3, eps=nz['eps'],
        unit=unit, f=f, dec=dec)


def render_hero(res, unit='mm', f=1.0, dec=2, height=500):
    html = TEMPLATE.replace('__DATA__', json.dumps(hero_data(res, unit, f, dec)))
    if hasattr(st, 'iframe'):                       # newer Streamlit
        st.iframe(html, height=height)
    else:                                           # older Streamlit
        import streamlit.components.v1 as components
        components.html(html, height=height)


TEMPLATE = r"""<!DOCTYPE html><html><head>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;min-width:0}
body{margin:0;font-family:Inter,system-ui,sans-serif;color:#14171c;background:#fff}
.card{background:#fff;border:1px solid #ececea;border-radius:22px;box-shadow:0 10px 30px rgba(20,23,28,.06);padding:22px 26px 18px;height:476px;display:grid;grid-template-columns:300px minmax(0,1fr) 230px;gap:26px;align-items:stretch;margin:2px}
.col{display:flex;flex-direction:column;align-items:center;justify-content:flex-end}
canvas{display:block}
#grain{width:280px;height:280px}
#side{width:100%;height:300px}
.lab{margin-top:10px;text-align:center;line-height:1.3}
.lab b{font-weight:600;font-size:17px;display:block}
.lab span{font-size:14px;color:#6b7080;font-variant-numeric:tabular-nums;white-space:nowrap}
.panel{display:flex;flex-direction:column;align-items:flex-end;justify-content:space-between;text-align:right}
.k{font-size:14px;color:#6b7080}
.time{font:700 52px/1 Inter;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.gauge{display:flex;align-items:center;gap:12px}
.gauge svg{width:84px;height:84px}
.big{font:600 26px/1.1 Inter;font-variant-numeric:tabular-nums;white-space:nowrap}
.big small{font-size:14px;color:#6b7080;font-weight:500;margin-left:3px}
#trace{width:230px;height:74px}
button{font:500 13px Inter;border:1px solid #e1e1dd;background:#fff;border-radius:999px;padding:6px 14px;cursor:pointer;color:#14171c}
button:hover{background:#f6f6f4}
@media(max-width:900px){.card{grid-template-columns:220px minmax(0,1fr);height:auto}#grain{width:200px;height:200px}.panel{grid-column:1/3;flex-direction:row;flex-wrap:wrap;align-items:center;gap:14px}#side{height:220px}}
</style></head><body>
<div class="card">
  <div class="col"><canvas id="grain"></canvas><div class="lab"><b>Grain</b><span id="lg"></span></div></div>
  <div class="col"><canvas id="side"></canvas><div class="lab"><b>Motor + nozzle</b><span id="lm"></span></div></div>
  <div class="panel">
    <div><div class="k">Time</div><div class="time" id="tm">0:00.00</div><div class="k" id="spd"></div></div>
    <div class="gauge"><div><div class="k">Chamber P</div><div class="big" id="pc">0.00<small>MPa</small></div></div>
      <svg viewBox="0 0 84 84"><circle cx="42" cy="42" r="34" fill="none" stroke="#ececea" stroke-width="8"/><circle id="arc" cx="42" cy="42" r="34" fill="none" stroke="#2a78d6" stroke-width="8" stroke-linecap="round" transform="rotate(-90 42 42)" stroke-dasharray="0 999"/></svg></div>
    <div><div class="k">Thrust</div><div class="big" id="ft">0<small>N</small></div></div>
    <div><div class="k">Mass flow</div><div class="big" id="md">0.000<small>kg/s</small></div></div>
    <canvas id="trace"></canvas>
    <button id="pp" type="button">Pause</button>
  </div>
</div>
<script>
{
const D=__DATA__;
const $=id=>document.getElementById(id);
const PROP=[226,224,216],GAS0=[255,255,255],GAS1=[253,214,190],FL=[235,104,52],INK='#14171c',BLUE='#5b63d6';
const DUR=Math.min(9,Math.max(5,D.tEnd*1.6)),HOLD=1.4,rate=D.tEnd/DUR;
$('spd').textContent=(rate>=1?rate.toFixed(1)+'× faster':(1/rate).toFixed(1)+'× slower')+' than real time';
const lerp=(a,b,f)=>a+(b-a)*f;
function at(arr,t){const n=D.t.length,f=Math.min(n-1,Math.max(0,t/D.tEnd*(n-1))),i=Math.min(n-2,Math.floor(f)),g=f-i;return lerp(arr[i],arr[i+1],g)}
function rPort(w){const W=D.wPort,n=W.length,f=Math.min(n-1,Math.max(0,w/D.wmax*(n-1))),i=Math.min(n-2,Math.floor(f));return lerp(D.rPort[i],D.rPort[i+1],f-i)}
function fit(c){const r=c.getBoundingClientRect(),dpr=window.devicePixelRatio||1,W=Math.round(r.width*dpr),H=Math.round(r.height*dpr);if(c.width!==W||c.height!==H){c.width=W;c.height=H}return [W,H,dpr]}

// ---------- grain cross-section ----------
const G=D.grid,n=G.n,off=document.createElement('canvas');off.width=n;off.height=n;
const octx=off.getContext('2d'),img=octx.createImageData(n,n),px=img.data,dd=Float32Array.from(G.d);
function drawGrain(w,pfrac){
  const live=w<D.wmax-1e-6,gas=GAS0.map((v,i)=>lerp(v,GAS1[i],live?pfrac*0.85:0));
  for(let k=0;k<dd.length;k++){const v=dd[k],p=k*4;
    if(v<=-1.5){px[p+3]=0;continue}
    const s=v<0?-9:(v-w)/G.dx,f=s<=-0.8?0:s>=0.8?1:(s+0.8)/1.6;
    let r=lerp(gas[0],PROP[0],f),g=lerp(gas[1],PROP[1],f),b=lerp(gas[2],PROP[2],f);
    if(live&&v>=0){const h=Math.exp(-s*s/1.6);r=lerp(r,FL[0],h);g=lerp(g,FL[1],h);b=lerp(b,FL[2],h)}
    px[p]=r;px[p+1]=g;px[p+2]=b;px[p+3]=255}
  octx.putImageData(img,0,0);
  const c=$('grain'),[W,H,dpr]=fit(c),x=c.getContext('2d'),m=6*dpr,S=Math.min(W,H)-2*m;
  x.clearRect(0,0,W,H);x.save();x.beginPath();x.arc(W/2,H/2,S/2,0,7);x.clip();
  x.imageSmoothingEnabled=true;x.imageSmoothingQuality='high';x.drawImage(off,(W-S)/2,(H-S)/2,S,S);x.restore();
  x.beginPath();x.arc(W/2,H/2,S/2,0,7);x.lineWidth=2.4*dpr;x.strokeStyle=INK;x.stroke();
}

// ---------- side view + particles ----------
const parts=[];let spawnAcc=0;
const Lg=Math.min(D.L,2.4*2*D.R),wall=3;
function geom(W,H,dpr){
  const plume=Math.max(0.42*Lg,2.6*D.re),tot=Lg+D.Lc+D.Ld+plume+12;
  const s=Math.min((W-10*dpr)/tot,(H-30*dpr)/(2*(D.R+wall)+8));
  return {s,x0:(W-s*tot)/2+6*s,cy:H/2,plume};
}
function wallR(xmm){ // inner radius of nozzle wall at axial position (relative to grain aft end)
  if(xmm<=D.Lc)return lerp(D.R,D.rt,xmm/D.Lc);return lerp(D.rt,D.re,Math.min(1,(xmm-D.Lc)/D.Ld))}
function drawSide(t,w,F,pfrac,mdot,dt,clock){
  const c=$('side'),[W,H,dpr]=fit(c),x=c.getContext('2d'),g=geom(W,H,dpr),s=g.s,X=v=>g.x0+v*s,cy=g.cy;
  x.clearRect(0,0,W,H);
  const live=w<D.wmax-1e-6,rp=Math.min(D.R,rPort(w)),gas=`rgb(${GAS0.map((v,i)=>Math.round(lerp(v,GAS1[i],pfrac*0.85))).join(',')})`;
  // plume
  if(F>0.5){
    const fl=1+0.05*Math.sin(clock*37)+0.035*Math.sin(clock*23+1),Lp=g.plume*Math.min(1,F/D.Fmax)*fl,xe=X(Lg+D.Lc+D.Ld);
    const gr=x.createLinearGradient(xe,0,xe+Lp*s,0);gr.addColorStop(0,'rgba(235,104,52,.75)');gr.addColorStop(.35,'rgba(246,170,90,.45)');gr.addColorStop(1,'rgba(255,210,150,0)');
    x.fillStyle=gr;x.beginPath();x.moveTo(xe,cy-D.re*s);
    x.quadraticCurveTo(xe+Lp*s*0.45,cy-D.re*s*1.55,xe+Lp*s,cy);x.quadraticCurveTo(xe+Lp*s*0.45,cy+D.re*s*1.55,xe,cy+D.re*s);x.closePath();x.fill();
  }
  // gas in port + nozzle
  x.fillStyle=gas;x.beginPath();x.moveTo(X(0),cy-rp*s);x.lineTo(X(Lg),cy-rp*s);x.lineTo(X(Lg),cy-D.R*s);
  x.lineTo(X(Lg+D.Lc),cy-D.rt*s);x.lineTo(X(Lg+D.Lc+D.Ld),cy-D.re*s);x.lineTo(X(Lg+D.Lc+D.Ld),cy+D.re*s);x.lineTo(X(Lg+D.Lc),cy+D.rt*s);
  x.lineTo(X(Lg),cy+D.R*s);x.lineTo(X(Lg),cy+rp*s);x.lineTo(X(0),cy+rp*s);x.closePath();x.fill();
  // propellant
  x.fillStyle=`rgb(${PROP.join(',')})`;
  if(rp<D.R){x.fillRect(X(0),cy-D.R*s,Lg*s,(D.R-rp)*s);x.fillRect(X(0),cy+rp*s,Lg*s,(D.R-rp)*s)}
  // burning surface glow
  if(live){x.save();x.shadowColor='rgba(235,104,52,.9)';x.shadowBlur=10*dpr;x.strokeStyle='rgb(235,104,52)';x.lineWidth=2.2*dpr;
    x.beginPath();x.moveTo(X(0),cy-rp*s);x.lineTo(X(Lg),cy-rp*s);x.moveTo(X(0),cy+rp*s);x.lineTo(X(Lg),cy+rp*s);x.stroke();x.restore()}
  // particles
  const sp=420*mdot/D.mdotMax;spawnAcc+=sp*dt;
  while(spawnAcc>=1&&parts.length<520){spawnAcc-=1;parts.push({x:Math.random()*Lg,y:(Math.random()*2-1)*0.92,a:1})}
  if(spawnAcc>=1)spawnAcc=0;
  x.fillStyle=BLUE;
  for(let i=parts.length-1;i>=0;i--){const p=parts[i];
    let r,v;
    if(p.x<Lg){r=rp;v=25+0.9*p.x}
    else if(p.x<Lg+D.Lc+D.Ld){const xn=p.x-Lg;r=wallR(xn);v=(25+0.9*Lg)*Math.pow(D.R/r,1.2)}
    else{const xo=p.x-Lg-D.Lc-D.Ld;r=D.re*(1+0.5*xo/g.plume);v=1400;p.a-=dt*2.2}
    p.x+=v*dt*(0.85+0.3*((i*7919)%10)/10);
    if(p.a<=0||p.x>Lg+D.Lc+D.Ld+g.plume){parts.splice(i,1);continue}
    const yy=cy+p.y*Math.max(0.5,r-1.2)*s;
    x.globalAlpha=Math.max(0,p.a)*0.85;x.beginPath();x.arc(X(p.x),yy,1.7*dpr,0,7);x.fill()}
  x.globalAlpha=1;
  // casing + nozzle walls
  x.strokeStyle=INK;x.lineWidth=2*dpr;x.lineJoin='round';
  for(const sg of [-1,1]){
    x.beginPath();x.moveTo(X(-5),cy+sg*(D.R+wall)*s);x.lineTo(X(Lg),cy+sg*(D.R+wall)*s);
    x.lineTo(X(Lg+D.Lc),cy+sg*(D.rt+wall)*s);x.lineTo(X(Lg+D.Lc+D.Ld),cy+sg*(D.re+wall)*s);x.lineTo(X(Lg+D.Lc+D.Ld),cy+sg*D.re*s);
    x.lineTo(X(Lg+D.Lc),cy+sg*D.rt*s);x.lineTo(X(Lg),cy+sg*D.R*s);x.stroke();
    x.fillStyle='#d4d4cf';x.beginPath();x.moveTo(X(Lg),cy+sg*D.R*s);x.lineTo(X(Lg+D.Lc),cy+sg*D.rt*s);x.lineTo(X(Lg+D.Lc+D.Ld),cy+sg*D.re*s);
    x.lineTo(X(Lg+D.Lc+D.Ld),cy+sg*(D.re+wall)*s);x.lineTo(X(Lg+D.Lc),cy+sg*(D.rt+wall)*s);x.lineTo(X(Lg),cy+sg*(D.R+wall)*s);x.closePath();x.fill();x.stroke();
  }
  x.fillStyle=INK;x.fillRect(X(-5),cy-(D.R+wall)*s,5*s,2*(D.R+wall)*s);
  x.strokeStyle='#b8b8b3';x.setLineDash([5*dpr,4*dpr]);x.lineWidth=1*dpr;x.beginPath();x.moveTo(X(-5),cy);x.lineTo(X(Lg+D.Lc+D.Ld),cy);x.stroke();x.setLineDash([]);
  if(Lg<D.L){x.fillStyle='#9aa0aa';x.font=`${11*dpr}px Inter`;x.fillText('grain length shortened to fit',X(0),cy+(D.R+wall)*s+14*dpr)}
}

// ---------- thrust trace ----------
function drawTrace(t){
  const c=$('trace'),[W,H,dpr]=fit(c),x=c.getContext('2d'),pad=4*dpr;x.clearRect(0,0,W,H);
  const px=v=>pad+(W-2*pad)*v/D.tEnd,py=v=>H-pad-(H-2*pad)*v/D.Fmax;
  x.beginPath();D.t.forEach((tt,i)=>i?x.lineTo(px(tt),py(D.F[i])):x.moveTo(px(tt),py(D.F[i])));
  x.strokeStyle='#cfd6e4';x.lineWidth=2*dpr;x.stroke();
  x.beginPath();let first=true;for(let i=0;i<D.t.length&&D.t[i]<=t;i++){first?x.moveTo(px(D.t[i]),py(D.F[i])):x.lineTo(px(D.t[i]),py(D.F[i]));first=false}
  x.strokeStyle='#2a78d6';x.stroke();
  x.fillStyle='#eb6834';x.beginPath();x.arc(px(t),py(at(D.F,t)),4.5*dpr,0,7);x.fill();
}

// ---------- loop ----------
let simT=0,hold=0,last=performance.now(),paused=false,clock=0;
const fmt=t=>Math.floor(t/60)+':'+(t%60).toFixed(2).padStart(5,'0');
function frame(now){
  const dt=Math.min(0.05,(now-last)/1000);last=now;
  if(!paused){clock+=dt;
    if(simT>=D.tEnd){hold+=dt;if(hold>HOLD){simT=0;hold=0;parts.length=0}}
    else simT=Math.min(D.tEnd,simT+dt*rate)}
  const t=simT,w=at(D.w,t),Pc=at(D.Pc,t),F=at(D.F,t),md=at(D.mdot,t),pf=Math.min(1,Pc/D.Pmax);
  drawGrain(w,pf);drawSide(t,w,F,pf,paused?0:md,paused?0:dt,clock);drawTrace(t);
  $('tm').textContent=fmt(t);$('pc').innerHTML=Pc.toFixed(2)+'<small>MPa</small>';
  $('ft').innerHTML=Math.round(F)+'<small>N</small>';$('md').innerHTML=md.toFixed(3)+'<small>kg/s</small>';
  $('arc').setAttribute('stroke-dasharray',(213.6*Math.min(1,Pc/(1.1*D.Pmax))).toFixed(1)+' 999');
  $('lg').textContent=w>=D.wmax-1e-6?`${D.name} · burned out`:`web ${(w/D.f).toFixed(D.dec)} of ${(D.wmax/D.f).toFixed(D.dec)} ${D.unit}`;
  $('lm').textContent=`throat ${(D.Dt/D.f).toFixed(D.dec)} ${D.unit} · Ae/At ${D.eps.toFixed(2)} · ${Math.round(D.Itot)} N·s`;
  requestAnimationFrame(frame);
}
$('pp').addEventListener('click',()=>{paused=!paused;$('pp').textContent=paused?'Play':'Pause'});
requestAnimationFrame(frame);
}
</script></body></html>"""
