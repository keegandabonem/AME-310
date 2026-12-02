"""Interactive 'test stand' animation (HTML canvas inside the Streamlit page).

Features: play / pause / restart / step / next-event, speed, loop, scrubbable progress bar,
phase narration, clickable part labels with explanations, big live readouts,
and a results card at the end of each burn.
"""
import json
import numpy as np
import streamlit as st

G0 = 9.81


def _events(res):
    sim = res['sim']
    t, Pc, F, tb = sim['t'], sim['Pc'], sim['F'], sim['tb']
    p_ref = np.interp(0.1 * tb, t, Pc)
    i_rise = int(np.argmax(Pc >= 0.9 * p_ref))
    i_peak = int(np.argmax(F))
    r_txt = res['fmt_len'](res['u']['r'])
    ev = [
        (0.0, 'Ignition', 'The igniter lights the exposed port surface. Gas starts to fill the chamber, but pressure is still close to ambient, so there is almost no thrust yet.'),
        (float(t[i_rise]), 'Pressure rise', 'Gas is made faster than the nozzle lets it out, so the chamber pressure climbs in a few milliseconds until gas in = gas out.'),
        (0.3 * tb, 'Steady burn', f'Mass in is about equal to mass out. The burning surface moves outward at {r_txt}/s, and thrust follows the size of the burning surface.'),
        (float(t[i_peak]), 'Peak thrust', 'The burning surface is at its largest here, so the most gas is being made: mass flow, pressure and thrust all peak.'),
        (float(tb), 'Burnout', 'The web is gone: no propellant is left, so no more gas is made.'),
        (float(tb) + 0.25 * (float(t[-1]) - float(tb)), 'Tail-off', 'The gas left in the chamber vents through the nozzle. Pressure and thrust decay to zero.'),
        (float(t[-1]), 'Done', 'The burn is over. The results card sums up what happened.'),
    ]
    ev.sort(key=lambda e: e[0])
    return [dict(t=e[0], name=e[1], text=e[2]) for e in ev]


def _info(res):
    nz, sim, bb, u, inp = res['nz'], res['sim'], res['bb'], res['u'], res['inp']
    L = res['fmt_len']
    a_t = np.sqrt(inp['k'] * inp['R'] * nz['Tt'])
    return {
        'grain': ('Propellant grain', f"The solid fuel and oxidizer, cast as one piece. Only the port surface burns (the outside and ends are inhibited). This grain holds {sim['mprop']:.2f} kg of propellant."),
        'port': ('Port / combustion chamber', f"The hollow core where the hot gas collects. Chamber pressure here is what pushes gas out of the nozzle. Target {u['Pc']:g} MPa, peak {sim['Pmax'] / 1e6:.2f} MPa, gas at {nz['Tc']:.0f} K."),
        'surface': ('Burning surface', f"The face of the propellant that is on fire. It moves outward at the burn rate ({L(u['r'])}/s). Its area sets how much gas is made each second: m_dot = rho x A_b x r."),
        'casing': ('Motor casing', f"The pressure vessel holding everything. It must survive the peak chamber pressure ({sim['Pmax'] / 1e6:.2f} MPa). Inner diameter {L(u['D'])}."),
        'conv': ('Convergent section', f"Narrows the flow so the slow chamber gas speeds up toward the throat. Length {L(nz['Lconv'] * 1e3)} at a {u['convHalfAngle']:g} deg half-angle."),
        'throat': ('Throat', f"The narrowest point. The gas reaches the speed of sound here (Mach 1, about {a_t:.0f} m/s). Its size ({L(nz['Dt'] * 1e3)}) sets the chamber pressure for a given mass flow."),
        'div': ('Divergent section (bell)', f"Past the throat the gas is supersonic, and a widening passage makes it go faster still. Exit diameter {L(nz['De'] * 1e3)}, area ratio Ae/At = {nz['eps']:.2f}."),
        'plume': ('Exhaust plume', f"Gas leaves at {nz['Ve']:.0f} m/s (Mach {nz['Me']:.2f}). Thrust = mass flow x exhaust velocity, so this jet is what pushes the motor forward."),
    }


def hero_data(res, summary, unit='mm', f=1.0, dec=2):
    sim, bb, nz, u = res['sim'], res['bb'], res['nz'], res['u']
    tEnd = float(sim['t'][-1])
    tt = np.linspace(0, tEnd, 800)
    step = max(1, int(np.ceil(len(bb['xs']) / 201)))
    d = bb['d'][::step, ::step][::-1] * 1e3
    d = np.where(np.isnan(d), -2.0, np.where(d < 0, -1.0, d))
    ws = np.linspace(0, bb['wmax'], 120)
    rp = np.sqrt(np.interp(ws, bb['w'], bb['Aport']) / np.pi) * 1e3
    return dict(
        name=res['geom']['name'], t=np.round(tt, 4).tolist(), tEnd=tEnd, tb=float(sim['tb']),
        F=np.round(np.interp(tt, sim['t'], sim['F']), 2).tolist(),
        Pc=np.round(np.interp(tt, sim['t'], sim['Pc']) / 1e6, 4).tolist(),
        mdot=np.round(np.interp(tt, sim['t'], sim['mnoz']), 5).tolist(),
        w=np.round(np.interp(tt, sim['t'], sim['w']) * 1e3, 3).tolist(),
        Ab=np.round(np.interp(tt, sim['t'], sim['Ab']) * 1e6, 1).tolist(),
        Fmax=float(sim['Fmax']), Pmax=float(sim['Pmax'] / 1e6), mdotMax=float(sim['mdotPeak']),
        Itot=float(sim['Itot']),
        grid=dict(n=int(d.shape[0]), dx=float((bb['xs'][1] - bb['xs'][0]) * step * 1e3), d=np.round(d, 2).ravel().tolist()),
        wmax=float(bb['wmax'] * 1e3), wPort=np.round(ws * 1e3, 3).tolist(), rPort=np.round(rp, 3).tolist(),
        R=u['D'] / 2, L=u['L'], rt=nz['Dt'] / 2 * 1e3, re=nz['De'] / 2 * 1e3,
        Lc=nz['Lconv'] * 1e3, Ld=nz['Ldiv'] * 1e3, Dt=nz['Dt'] * 1e3, eps=nz['eps'],
        unit=unit, f=f, dec=dec, imperial=unit in ('in', 'ft'),
        events=_events(res), info=_info(res), summary=summary)


def render_hero(res, summary, unit='mm', f=1.0, dec=2, height=760, autoplay=True, start_frac=0.0, key=''):
    data = hero_data(res, summary, unit, f, dec)
    data['autoplay'] = autoplay
    data['startFrac'] = start_frac
    html = TEMPLATE.replace('__DATA__', json.dumps(data))
    if hasattr(st, 'iframe'):
        st.iframe(html, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(html, height=height)


TEMPLATE = r"""<!DOCTYPE html><html><head>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;min-width:0}
body{margin:0;font-family:Inter,system-ui,sans-serif;color:#14171c;background:#fff}
.card{position:relative;background:#fff;border:1px solid #ececea;border-radius:22px;box-shadow:0 10px 30px rgba(20,23,28,.06);padding:18px 22px 14px;margin:2px}
.top{display:flex;justify-content:space-between;gap:20px;align-items:flex-start}
.phase{display:inline-flex;align-items:center;gap:8px;font-weight:600;font-size:15px;background:#fff3ec;color:#a1400f;border-radius:999px;padding:5px 12px}
.phase i{width:9px;height:9px;border-radius:50%;background:#eb6834;display:inline-block}
.narr{font-size:15px;color:#3c414c;margin-top:8px;max-width:72ch;line-height:1.45;min-height:44px}
.clock{text-align:right;flex:none}
.clock .k{font-size:13px;color:#6b7080}
.time{font:700 46px/1 Inter;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.stage{position:relative;margin-top:6px}
#side{width:100%;height:290px;display:block}
.chip{position:absolute;transform:translate(-50%,-50%);font:600 12px Inter;background:#fff;border:1.5px solid #14171c;border-radius:999px;padding:4px 10px;cursor:pointer;white-space:nowrap;box-shadow:0 2px 6px rgba(0,0,0,.08)}
.chip:hover,.chip.on{background:#14171c;color:#fff}
.hint{position:absolute;left:0;top:0;font-size:12px;color:#8a8f99}
.row{display:grid;grid-template-columns:220px minmax(0,1fr) minmax(0,1.1fr);gap:18px;align-items:stretch;margin-top:8px}
#grain{width:210px;height:210px;display:block;margin:auto;cursor:pointer}
.tiles{display:grid;grid-template-rows:repeat(3,1fr);gap:8px}
.tile{border-radius:14px;padding:8px 14px;border:1px solid #ececea;position:relative;overflow:hidden}
.tile .k{font-size:13px;color:#6b7080;display:flex;justify-content:space-between}
.tile .v{font:700 28px/1.15 Inter;font-variant-numeric:tabular-nums;white-space:nowrap}
.tile .v small{font-size:14px;font-weight:500;color:#6b7080;margin-left:4px}
.tile .bar{position:absolute;left:0;bottom:0;height:4px;border-radius:2px}
#trace{width:100%;height:210px;display:block}
.ctrl{display:flex;align-items:center;gap:8px;margin-top:10px;flex-wrap:wrap}
.btn{font:600 14px Inter;height:38px;min-width:38px;padding:0 12px;border-radius:10px;border:1px solid #e1e1dd;background:#fff;color:#14171c;cursor:pointer}
.btn:hover{background:#f4f4f1}.btn.pri{background:#14171c;color:#fff;border-color:#14171c}
.prog{flex:1;min-width:200px;padding:0 8px;display:flex;flex-direction:column;gap:3px}
.prog input{width:100%;accent-color:#eb6834;height:20px;margin:0}
.ticks{position:relative;height:16px;font-size:11px;color:#8a8f99}
.ticks span{position:absolute;transform:translateX(-50%);white-space:nowrap;cursor:pointer}
select{font:500 13px Inter;height:38px;border-radius:10px;border:1px solid #e1e1dd;padding:0 8px;background:#fff}
label.lp{font-size:13px;display:flex;align-items:center;gap:5px;color:#3c414c}
.info{position:absolute;right:18px;top:92px;width:330px;background:#fff;border:1px solid #e1e1dd;border-radius:16px;box-shadow:0 14px 40px rgba(20,23,28,.16);padding:14px 16px;display:none;z-index:5}
.info h4{margin:0 0 6px;font-size:16px}.info p{margin:0;font-size:14px;line-height:1.5;color:#3c414c}
.info .x{position:absolute;right:10px;top:8px;border:0;background:none;font-size:18px;cursor:pointer;color:#8a8f99}
.info .live{margin-top:8px;font-size:13px;color:#a1400f;font-weight:600}
.res{position:absolute;inset:0;background:rgba(255,255,255,.94);border-radius:22px;display:none;align-items:center;justify-content:center;z-index:6}
.res .box{max-width:760px;width:92%;}
.res h3{font-size:26px;margin:0 0 4px}.res .sub{color:#6b7080;margin-bottom:14px}
.res .stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-bottom:14px}
.res .st{border:1px solid #ececea;border-radius:12px;padding:8px 12px}.res .st b{display:block;font-size:20px;font-variant-numeric:tabular-nums}.res .st span{font-size:12px;color:#6b7080}
.res ul{margin:0 0 14px;padding-left:20px;line-height:1.55;font-size:15px}
.res .acts{display:flex;gap:10px;align-items:center}
@media(max-width:820px){.row{grid-template-columns:1fr}.res .stats{grid-template-columns:repeat(2,minmax(0,1fr))}.info{left:12px;right:12px;width:auto}}
</style></head><body>
<div class="card" id="card">
  <div class="top">
    <div><span class="phase"><i></i><span id="ph">Ignition</span></span><div class="narr" id="narr"></div></div>
    <div class="clock"><div class="k">Time</div><div class="time" id="tm">0:00.00</div><div class="k" id="spdlab"></div></div>
  </div>
  <div class="stage" id="stage"><canvas id="side"></canvas><div class="hint">Click a label to learn what that part does</div></div>
  <div class="row">
    <div><canvas id="grain" title="Click for info"></canvas><div style="text-align:center;font-size:13px;color:#6b7080;margin-top:4px" id="lg"></div></div>
    <div class="tiles">
      <div class="tile" style="background:#f3f7fe"><div class="k"><span>Thrust</span><span id="fpk"></span></div><div class="v" id="vF">0</div><div class="bar" id="bF" style="background:#2a78d6"></div></div>
      <div class="tile" style="background:#fff4ee"><div class="k"><span>Chamber pressure</span><span id="ppk"></span></div><div class="v" id="vP">0</div><div class="bar" id="bP" style="background:#eb6834"></div></div>
      <div class="tile" style="background:#f0f8f4"><div class="k"><span>Mass flow out</span><span id="mpk"></span></div><div class="v" id="vM">0</div><div class="bar" id="bM" style="background:#1f8a5b"></div></div>
    </div>
    <div><canvas id="trace"></canvas></div>
  </div>
  <div class="ctrl">
    <button class="btn" id="bRestart" title="Restart">⟲ Restart</button>
    <button class="btn" id="bBack" title="Step back">◀</button>
    <button class="btn pri" id="bPlay">❚❚ Pause</button>
    <button class="btn" id="bFwd" title="Step forward">▶</button>
    <button class="btn" id="bNext" title="Jump to the next event and pause">Next event ⏭</button>
    <div class="prog"><input type="range" id="scrub" min="0" max="1000" value="0" aria-label="Progress"><div class="ticks" id="ticks"></div></div>
    <select id="spd" aria-label="Speed"><option value="auto">Auto speed</option><option value="0.25">0.25× real</option><option value="0.5">0.5× real</option><option value="1">1× real</option><option value="2">2× real</option></select>
    <label class="lp"><input type="checkbox" id="loop"> Loop</label>
  </div>
  <div class="info" id="info"><button class="x" id="ix">×</button><h4 id="ih"></h4><p id="ip"></p><div class="live" id="il"></div></div>
  <div class="res" id="res"><div class="box">
    <h3 id="rh"></h3><div class="sub" id="rs"></div><div class="stats" id="rstats"></div><ul id="rl"></ul>
    <div class="acts"><button class="btn pri" id="rReplay">⟲ Replay</button><button class="btn" id="rClose">Close</button><span id="rcd" style="font-size:13px;color:#6b7080"></span></div>
  </div></div>
</div>
<script>
{
const D=__DATA__;
const $=id=>document.getElementById(id);
const PROP=[226,224,216],GAS0=[255,255,255],GAS1=[253,214,190],FL=[235,104,52],INK='#14171c',BLUE='#5b63d6';
const lerp=(a,b,f)=>a+(b-a)*f;
function at(arr,t){const n=D.t.length,f=Math.min(n-1,Math.max(0,t/D.tEnd*(n-1))),i=Math.min(n-2,Math.floor(f));return lerp(arr[i],arr[i+1],f-i)}
function rPort(w){const n=D.wPort.length,f=Math.min(n-1,Math.max(0,w/D.wmax*(n-1))),i=Math.min(n-2,Math.floor(f));return lerp(D.rPort[i],D.rPort[i+1],f-i)}
function fit(c){const r=c.getBoundingClientRect(),dpr=window.devicePixelRatio||1,W=Math.round(r.width*dpr),H=Math.round(r.height*dpr);if(W&&H&&(c.width!==W||c.height!==H)){c.width=W;c.height=H}return [c.width,c.height,dpr]}
const fmtL=mm=>(mm/D.f).toFixed(D.dec)+' '+D.unit;

// ---------- grain cross-section ----------
const G=D.grid,n=G.n,off=document.createElement('canvas');off.width=n;off.height=n;
const octx=off.getContext('2d'),img=octx.createImageData(n,n),px=img.data,dd=Float32Array.from(G.d);
function drawGrain(w,pf){
  const live=w<D.wmax-1e-6,gas=GAS0.map((v,i)=>lerp(v,GAS1[i],live?pf*0.85:0));
  for(let k=0;k<dd.length;k++){const v=dd[k],p=k*4;
    if(v<=-1.5){px[p+3]=0;continue}
    const s=v<0?-9:(v-w)/G.dx,f=s<=-0.8?0:s>=0.8?1:(s+0.8)/1.6;
    let r=lerp(gas[0],PROP[0],f),g=lerp(gas[1],PROP[1],f),b=lerp(gas[2],PROP[2],f);
    if(live&&v>=0){const h=Math.exp(-s*s/1.6);r=lerp(r,FL[0],h);g=lerp(g,FL[1],h);b=lerp(b,FL[2],h)}
    px[p]=r;px[p+1]=g;px[p+2]=b;px[p+3]=255}
  octx.putImageData(img,0,0);
  const c=$('grain'),[W,H,dpr]=fit(c),x=c.getContext('2d'),m=5*dpr,S=Math.min(W,H)-2*m;
  x.clearRect(0,0,W,H);x.save();x.beginPath();x.arc(W/2,H/2,S/2,0,7);x.clip();
  x.imageSmoothingEnabled=true;x.imageSmoothingQuality='high';x.drawImage(off,(W-S)/2,(H-S)/2,S,S);x.restore();
  x.beginPath();x.arc(W/2,H/2,S/2,0,7);x.lineWidth=2.4*dpr;x.strokeStyle=INK;x.stroke();
}

// ---------- side view ----------
const parts=[];let spawnAcc=0;
const Lg=Math.min(D.L,2.4*2*D.R),wall=3;
let GEO=null;
function geom(W,H,dpr){
  const plume=Math.max(0.42*Lg,2.6*D.re),tot=Lg+D.Lc+D.Ld+plume+12;
  const s=Math.min((W-10*dpr)/tot,(H-60*dpr)/(2*(D.R+wall)+8));
  return {s,x0:(W-s*tot)/2+6*s,cy:H/2+6*dpr,plume,dpr};
}
function wallR(xn){if(xn<=D.Lc)return lerp(D.R,D.rt,xn/D.Lc);return lerp(D.rt,D.re,Math.min(1,(xn-D.Lc)/D.Ld))}
function drawSide(w,F,pf,mdot,dt,clock){
  const c=$('side'),[W,H,dpr]=fit(c),x=c.getContext('2d'),g=geom(W,H,dpr),s=g.s,X=v=>g.x0+v*s,cy=g.cy;GEO={g,W,H,dpr};
  x.clearRect(0,0,W,H);
  const live=w<D.wmax-1e-6,rp=Math.min(D.R,rPort(w)),gas=`rgb(${GAS0.map((v,i)=>Math.round(lerp(v,GAS1[i],pf*0.85))).join(',')})`;
  if(F>0.5){
    const fl=1+0.05*Math.sin(clock*37)+0.035*Math.sin(clock*23+1),Lp=g.plume*Math.min(1,F/D.Fmax)*fl,xe=X(Lg+D.Lc+D.Ld);
    const gr=x.createLinearGradient(xe,0,xe+Lp*s,0);gr.addColorStop(0,'rgba(235,104,52,.78)');gr.addColorStop(.35,'rgba(246,170,90,.45)');gr.addColorStop(1,'rgba(255,210,150,0)');
    x.fillStyle=gr;x.beginPath();x.moveTo(xe,cy-D.re*s);x.quadraticCurveTo(xe+Lp*s*0.45,cy-D.re*s*1.55,xe+Lp*s,cy);x.quadraticCurveTo(xe+Lp*s*0.45,cy+D.re*s*1.55,xe,cy+D.re*s);x.closePath();x.fill();
  }
  x.fillStyle=gas;x.beginPath();x.moveTo(X(0),cy-rp*s);x.lineTo(X(Lg),cy-rp*s);x.lineTo(X(Lg),cy-D.R*s);
  x.lineTo(X(Lg+D.Lc),cy-D.rt*s);x.lineTo(X(Lg+D.Lc+D.Ld),cy-D.re*s);x.lineTo(X(Lg+D.Lc+D.Ld),cy+D.re*s);x.lineTo(X(Lg+D.Lc),cy+D.rt*s);
  x.lineTo(X(Lg),cy+D.R*s);x.lineTo(X(Lg),cy+rp*s);x.lineTo(X(0),cy+rp*s);x.closePath();x.fill();
  x.fillStyle=`rgb(${PROP.join(',')})`;
  if(rp<D.R){x.fillRect(X(0),cy-D.R*s,Lg*s,(D.R-rp)*s);x.fillRect(X(0),cy+rp*s,Lg*s,(D.R-rp)*s)}
  if(live){x.save();x.shadowColor='rgba(235,104,52,.9)';x.shadowBlur=10*dpr;x.strokeStyle='rgb(235,104,52)';x.lineWidth=2.4*dpr;
    x.beginPath();x.moveTo(X(0),cy-rp*s);x.lineTo(X(Lg),cy-rp*s);x.moveTo(X(0),cy+rp*s);x.lineTo(X(Lg),cy+rp*s);x.stroke();x.restore()}
  const sp=480*mdot/D.mdotMax;spawnAcc+=sp*dt;
  while(spawnAcc>=1&&parts.length<600){spawnAcc-=1;parts.push({x:Math.random()*Lg,y:(Math.random()*2-1)*0.92,a:1,j:Math.random()})}
  if(spawnAcc>=1)spawnAcc=0;
  x.fillStyle=BLUE;
  for(let i=parts.length-1;i>=0;i--){const p=parts[i];let r,v;
    if(p.x<Lg){r=rp;v=25+0.9*p.x}
    else if(p.x<Lg+D.Lc+D.Ld){r=wallR(p.x-Lg);v=(25+0.9*Lg)*Math.pow(D.R/r,1.2)}
    else{const xo=p.x-Lg-D.Lc-D.Ld;r=D.re*(1+0.5*xo/g.plume);v=1400;p.a-=dt*2.2}
    p.x+=v*dt*(0.85+0.3*p.j);
    if(p.a<=0||p.x>Lg+D.Lc+D.Ld+g.plume){parts.splice(i,1);continue}
    x.globalAlpha=Math.max(0,p.a)*0.85;x.beginPath();x.arc(X(p.x),cy+p.y*Math.max(0.5,r-1.2)*s,1.8*dpr,0,7);x.fill()}
  x.globalAlpha=1;
  x.strokeStyle=INK;x.lineWidth=2*dpr;x.lineJoin='round';
  for(const sg of [-1,1]){
    x.beginPath();x.moveTo(X(-5),cy+sg*(D.R+wall)*s);x.lineTo(X(Lg),cy+sg*(D.R+wall)*s);x.lineTo(X(Lg+D.Lc),cy+sg*(D.rt+wall)*s);
    x.lineTo(X(Lg+D.Lc+D.Ld),cy+sg*(D.re+wall)*s);x.lineTo(X(Lg+D.Lc+D.Ld),cy+sg*D.re*s);x.lineTo(X(Lg+D.Lc),cy+sg*D.rt*s);x.lineTo(X(Lg),cy+sg*D.R*s);x.stroke();
    x.fillStyle='#d4d4cf';x.beginPath();x.moveTo(X(Lg),cy+sg*D.R*s);x.lineTo(X(Lg+D.Lc),cy+sg*D.rt*s);x.lineTo(X(Lg+D.Lc+D.Ld),cy+sg*D.re*s);
    x.lineTo(X(Lg+D.Lc+D.Ld),cy+sg*(D.re+wall)*s);x.lineTo(X(Lg+D.Lc),cy+sg*(D.rt+wall)*s);x.lineTo(X(Lg),cy+sg*(D.R+wall)*s);x.closePath();x.fill();x.stroke();
  }
  x.fillStyle=INK;x.fillRect(X(-5),cy-(D.R+wall)*s,5*s,2*(D.R+wall)*s);
  x.strokeStyle='#b8b8b3';x.setLineDash([5*dpr,4*dpr]);x.lineWidth=1*dpr;x.beginPath();x.moveTo(X(-5),cy);x.lineTo(X(Lg+D.Lc+D.Ld),cy);x.stroke();x.setLineDash([]);
  if(Lg<D.L){x.fillStyle='#9aa0aa';x.font=`${11*dpr}px Inter`;x.fillText('grain shortened to fit',X(0),cy+(D.R+wall)*s+14*dpr)}
  placeChips(w);
}

// ---------- clickable labels ----------
const CHIPS=[['grain','Grain'],['port','Chamber'],['surface','Burning surface'],['casing','Casing'],['conv','Convergent'],['throat','Throat'],['div','Divergent'],['plume','Exhaust']];
const chipEl={};
for(const [k,lab] of CHIPS){const b=document.createElement('button');b.className='chip';b.textContent=lab;b.onclick=()=>openInfo(k);$('stage').appendChild(b);chipEl[k]=b}
function placeChips(w){
  if(!GEO)return;const {g,dpr}=GEO,s=g.s,X=v=>(g.x0+v*s)/dpr,Y=v=>(g.cy+v*s)/dpr,rp=Math.min(D.R,rPort(w)),top=-(D.R+wall);
  const pos={grain:[X(Lg*0.18),Y(-(rp+D.R)/2)],port:[X(Lg*0.5),Y(0)],surface:[X(Lg*0.78),Y(rp)],casing:[X(Lg*0.42),Y(top)-14],
    conv:[X(Lg+D.Lc*0.5),Y(top)-14],throat:[X(Lg+D.Lc),Y(D.R+wall)+14],div:[X(Lg+D.Lc+D.Ld*0.7),Y(-(D.re+wall))-14],plume:[X(Lg+D.Lc+D.Ld+g.plume*0.45),Y(0)]};
  for(const k in pos){const L=Math.round(pos[k][0])+'px',T_=Math.round(pos[k][1])+'px';if(chipEl[k].style.left!==L)chipEl[k].style.left=L;if(chipEl[k].style.top!==T_)chipEl[k].style.top=T_}
}
let openK=null;
function openInfo(k){openK=k;const [h,p]=D.info[k];$('ih').textContent=h;$('ip').textContent=p;$('info').style.display='block';for(const c in chipEl)chipEl[c].classList.toggle('on',c===k);liveInfo()}
function liveInfo(){if(!openK)return;const t=T,w=at(D.w,t),P=at(D.Pc,t),ab=at(D.Ab,t);let s='';
  if(openK==='port')s=`Right now: ${P.toFixed(2)} MPa`;else if(openK==='surface')s=`Right now: ${(ab/(D.f*D.f)).toPrecision(4)} ${D.unit}² burning`;
  else if(openK==='grain')s=`Right now: ${fmtL(Math.max(0,D.wmax-w))} of web left`;else if(openK==='plume')s=`Right now: ${Math.round(at(D.F,t))} N of thrust`;
  else if(openK==='throat')s=`Right now: ${at(D.mdot,t).toFixed(3)} kg/s squeezing through`;$('il').textContent=s}
$('ix').onclick=()=>{openK=null;$('info').style.display='none';for(const c in chipEl)chipEl[c].classList.remove('on')};
$('grain').onclick=()=>openInfo('grain');

// ---------- trace ----------
function drawTrace(t){
  const c=$('trace'),[W,H,dpr]=fit(c),x=c.getContext('2d');x.clearRect(0,0,W,H);
  const l=36*dpr,r=40*dpr,tp=20*dpr,b=22*dpr,px=v=>l+(W-l-r)*v/D.tEnd,pyF=v=>H-b-(H-b-tp)*v/(D.Fmax*1.08),pyP=v=>H-b-(H-b-tp)*v/(D.Pmax*1.08);
  x.font=`${11*dpr}px Inter`;x.fillStyle='#6b7080';
  x.strokeStyle='#ececea';x.lineWidth=1*dpr;for(let i=0;i<=4;i++){const yy=tp+(H-b-tp)*i/4;x.beginPath();x.moveTo(l,yy);x.lineTo(W-r,yy);x.stroke()}
  x.textAlign='left';x.fillStyle='#2a78d6';x.fillText('Thrust [N]',l,12*dpr);x.textAlign='right';x.fillStyle='#eb6834';x.fillText('Pressure [MPa]',W-r+30*dpr,12*dpr);
  x.fillStyle='#6b7080';x.textAlign='right';x.fillText(Math.round(D.Fmax),l-4*dpr,pyF(D.Fmax)+4*dpr);x.fillText('0',l-4*dpr,H-b+4*dpr);
  x.textAlign='left';x.fillText(D.Pmax.toFixed(1),W-r+4*dpr,pyP(D.Pmax)+4*dpr);
  x.textAlign='center';x.fillText('0 s',l,H-6*dpr);x.fillText(D.tEnd.toFixed(1)+' s',W-r,H-6*dpr);
  const line=(arr,py,col,dash,upto)=>{x.beginPath();let first=true;for(let i=0;i<D.t.length;i++){if(upto!=null&&D.t[i]>upto)break;const X=px(D.t[i]),Y=py(arr[i]);first?x.moveTo(X,Y):x.lineTo(X,Y);first=false}x.strokeStyle=col;x.lineWidth=2*dpr;x.setLineDash(dash);x.stroke();x.setLineDash([])};
  line(D.F,pyF,'#d3deef',[]);line(D.Pc,pyP,'#f6d6c6',[5*dpr,4*dpr]);
  line(D.F,pyF,'#2a78d6',[],t);line(D.Pc,pyP,'#eb6834',[5*dpr,4*dpr],t);
  x.strokeStyle='#14171c';x.lineWidth=1*dpr;x.beginPath();x.moveTo(px(t),tp);x.lineTo(px(t),H-b);x.stroke();
  x.fillStyle='#2a78d6';x.beginPath();x.arc(px(t),pyF(at(D.F,t)),4.5*dpr,0,7);x.fill();
}

// ---------- events ----------
const EV=D.events;
function evAt(t){let e=EV[0];for(const v of EV)if(t>=v.t-1e-9)e=v;return e}
const ticks=$('ticks');
for(const e of EV){if(e.name==='Done')continue;const sp=document.createElement('span');sp.textContent=e.name;const fr=e.t/D.tEnd;sp.style.left=(100*fr)+'%';if(fr<0.04)sp.style.transform='none';if(fr>0.96)sp.style.transform='translateX(-100%)';sp.onclick=()=>{T=e.t;pause()};ticks.appendChild(sp)}
// spread overlapping tick labels
requestAnimationFrame(()=>{let last=-1e9;for(const sp of ticks.children){const r=sp.getBoundingClientRect();if(r.left<last+4){sp.style.display='none'}else last=r.right}});

// ---------- results card ----------
function showResults(){const S=D.summary;$('rh').textContent=S.headline;$('rs').textContent=S.sub;
  $('rstats').innerHTML=S.stats.map(s=>`<div class="st"><span>${s[0]}</span><b>${s[1]}</b></div>`).join('');
  $('rl').innerHTML=S.bullets.map(b=>`<li>${b}</li>`).join('');$('res').style.display='flex'}
function hideResults(){$('res').style.display='none';$('rcd').textContent='';cd=-1}
$('rReplay').onclick=()=>{hideResults();T=0;shown=false;play()};$('rClose').onclick=()=>{hideResults()};

// ---------- loop ----------
let T=D.startFrac*D.tEnd,playing=D.autoplay,last=performance.now(),clock=0,shown=false,cd=-1;
function rate(){const v=$('spd').value;if(v==='auto')return D.tEnd/Math.min(10,Math.max(5,D.tEnd*1.6));return +v}
function updSpd(){const r=rate();$('spdlab').textContent=r>=0.999&&r<=1.001?'real time':(r>1?r.toFixed(1)+'× faster':(1/r).toFixed(1)+'× slower')+' than real time'}
$('spd').onchange=updSpd;updSpd();
function play(){playing=true;$('bPlay').textContent='❚❚ Pause';if(T>=D.tEnd){T=0;shown=false}}
function pause(){playing=false;$('bPlay').textContent='▶ Play'}
$('bPlay').onclick=()=>{hideResults();playing?pause():play()};
$('bRestart').onclick=()=>{hideResults();T=0;shown=false;parts.length=0;play()};
const STEP=()=>D.tEnd/80;
$('bBack').onclick=()=>{hideResults();pause();T=Math.max(0,T-STEP())};
$('bFwd').onclick=()=>{hideResults();pause();T=Math.min(D.tEnd,T+STEP())};
$('bNext').onclick=()=>{hideResults();pause();const nx=EV.find(e=>e.t>T+1e-6);T=nx?nx.t:D.tEnd;if(T>=D.tEnd)showResults()};
$('scrub').oninput=e=>{hideResults();pause();T=D.tEnd*e.target.value/1000};
if(!playing)pause();
const fmt=t=>Math.floor(t/60)+':'+(t%60).toFixed(2).padStart(5,'0');
const lbf=N=>(N*0.224809).toFixed(0)+' lbf',psi=M=>(M*145.038).toFixed(0)+' psi';
$('fpk').textContent='peak '+Math.round(D.Fmax)+' N';$('ppk').textContent='peak '+D.Pmax.toFixed(2)+' MPa';$('mpk').textContent='peak '+D.mdotMax.toFixed(3)+' kg/s';
function frame(now){
  const dt=Math.min(0.05,(now-last)/1000);last=now;clock+=dt;
  if(playing){T+=dt*rate();
    if(T>=D.tEnd){T=D.tEnd;
      if(!shown){shown=true;showResults();if($('loop').checked)cd=4}else if(cd<0&&!$('loop').checked)pause()}
    if(cd>=0){cd-=dt;$('rcd').textContent='Replaying in '+Math.ceil(Math.max(0,cd))+'…';if(cd<=0){hideResults();T=0;shown=false;parts.length=0}}
  }
  const t=T,w=at(D.w,t),Pc=at(D.Pc,t),F=at(D.F,t),md=at(D.mdot,t),pf=Math.min(1,Pc/D.Pmax);
  drawGrain(w,pf);drawSide(w,F,pf,playing?md:0,playing?dt:0,clock);drawTrace(t);
  $('tm').textContent=fmt(t);
  $('vF').innerHTML=Math.round(F)+'<small>N'+(D.imperial?' · '+lbf(F):'')+'</small>';
  $('vP').innerHTML=Pc.toFixed(2)+'<small>MPa'+(D.imperial?' · '+psi(Pc):'')+'</small>';
  $('vM').innerHTML=md.toFixed(3)+'<small>kg/s</small>';
  $('bF').style.width=(100*F/D.Fmax)+'%';$('bP').style.width=(100*Pc/D.Pmax)+'%';$('bM').style.width=(100*md/D.mdotMax)+'%';
  const e=evAt(t);$('ph').textContent=e.name;$('narr').textContent=e.text;
  $('lg').textContent=w>=D.wmax-1e-6?'Grain burned out':`Web burned ${(w/D.f).toFixed(D.dec)} of ${(D.wmax/D.f).toFixed(D.dec)} ${D.unit}`;
  if(document.activeElement!==$('scrub'))$('scrub').value=Math.round(1000*t/D.tEnd);
  $('scrub').style.background='';
  liveInfo();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
}
</script></body></html>"""
