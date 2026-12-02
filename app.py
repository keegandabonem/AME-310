"""Solid Motor Lab - Streamlit app. Run with:  streamlit run app.py

Sections: Learn (concepts), Build (simulator), Test (compare + predict), Challenges (missions, points).
"""
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import srm_model as M
import game as Gm
import learn_content as LC
from hero import render_hero

st.set_page_config(page_title='Solid Motor Lab', page_icon='🚀', layout='wide')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif&family=Inter:wght@400;500;600;700&display=swap');
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"]{background:#ffffff}
html, body, [class*="css"], .stMarkdown, p, label{font-family:Inter, sans-serif}
h1{font-family:'Instrument Serif', serif !important;font-weight:400 !important;font-size:4rem !important;letter-spacing:-.01em;line-height:1.02 !important;padding-bottom:0 !important}
.lede{font-size:1.25rem;color:#5b6170;margin:.2rem 0 1rem;max-width:66ch}
[data-testid="stMetric"]{background:#fff;border:1px solid #ececea;border-radius:16px;padding:12px 16px}
[data-testid="stMetricValue"]{font-weight:700}
.block-container{padding-top:2rem;max-width:1400px}
.kpi{border-radius:16px;padding:14px 18px;border:1px solid #ececea}
.kpi span{font-size:14px;color:#5b6170;display:block}
.kpi b{font-size:30px;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap}
.kpi small{font-size:14px;color:#5b6170;margin-left:4px}
.card{border:1px solid #ececea;border-radius:16px;padding:16px 18px;background:#fff;height:100%}
.card h4{margin:0 0 6px;font-size:17px}
.pill{display:inline-block;border-radius:999px;padding:2px 10px;font-size:13px;font-weight:600;background:#f2f2ef;margin-right:6px}
.up{color:#1f7a3d;font-weight:600}.down{color:#b3261e;font-weight:600}.same{color:#6b7080}
.badge{display:inline-block;border:1px solid #ececea;border-radius:12px;padding:8px 10px;margin:0 6px 6px 0;font-size:14px}
.badge.off{opacity:.35}
</style>''', unsafe_allow_html=True)

BLUE, ORANGE, GREEN, GREY, PROP = '#2a78d6', '#eb6834', '#1f8a5b', '#8a8f99', '#d9d9d2'
UNITS = {'in': 25.4, 'ft': 304.8, 'mm': 1.0, 'cm': 10.0, 'm': 1000.0}
DEC = {'in': 3, 'ft': 4, 'mm': 2, 'cm': 3, 'm': 4}
COUNT_DIMS = {(3, 0), (4, 1)}
CUSTOM = 'Custom (type your own)'
ss = st.session_state


# ---------------- state ----------------
def init_state():
    d = M.default_inputs(1)
    for k, v in dict(unit='in', _unit_prev='in', section='Build', mission=None, mission_best={}, quiz_done={},
                     ach=[], grains_tried=[], pred_pts=0, pred_correct=0, pred_mode=False, pending_pred=False,
                     last_pred=None, learn_quiz=None, A=None, B=None, ab_pred=None, cur_u=None, prev_u=None,
                     cur_key=None, gtype=1, prop=CUSTOM, last_eval=None, player='').items():
        ss.setdefault(k, v)
    f = UNITS[ss['unit']]
    ss.setdefault('Isp', d['Isp']); ss.setdefault('rho', d['rho']); ss.setdefault('Pc', d['Pc'])
    ss.setdefault('r', d['r'] / f); ss.setdefault('D', d['D'] / f); ss.setdefault('L', d['L'] / f)
    ss.setdefault('Vfree', d['Vfree'] * 1000 / f ** 3)


init_state()


@st.cache_data(show_spinner='Running the motor model...', max_entries=64)
def run_model(u_items):
    return M.srm_run(dict(u_items))


@st.cache_data(show_spinner=False)
def default_runs():
    return {g: M.srm_run(M.default_inputs(g)) for g in range(1, 7)}


def award(key):
    if key not in ss['ach']:
        ss['ach'].append(key)
        ic, name, _ = Gm.ACHIEVEMENTS[key]
        st.toast(f'{ic} Achievement unlocked: {name} (+{Gm.ACH_POINTS} pts)')


def total_points():
    return sum(ss['mission_best'].values()) + ss['pred_pts'] + sum(ss['quiz_done'].values()) + \
        (ss['learn_quiz'] or 0) + Gm.ACH_POINTS * len(ss['ach'])


def convert_units():
    a = UNITS[ss['_unit_prev']] / UNITS[ss['unit']]
    for key in list(ss.keys()):
        if key in ('D', 'L', 'r') or (re.fullmatch(r'g\d_\d', key) and (int(key[1]), int(key[3])) not in COUNT_DIMS):
            ss[key] = ss[key] * a
        elif key == 'Vfree':
            ss[key] = ss[key] * a ** 3
    ss['_unit_prev'] = ss['unit']


def num(container, label, key, default, **kw):
    ss.setdefault(key, float(default))
    lo, hi = kw.get('min_value'), kw.get('max_value')
    if lo is not None and ss[key] < lo:
        ss[key] = float(lo)
    if hi is not None and ss[key] > hi:
        ss[key] = float(hi)
    return container.number_input(label, key=key, **kw)


def start_mission(mid):
    ms = Gm.MISSION_BY_ID[mid]
    f = UNITS[ss['unit']]
    d = M.default_inputs(ms['grains'][0])
    ss['mission'] = mid
    ss['gtype'] = ms['grains'][0]
    ss['prop'] = ms['props'][0]
    for k, v in d.items():
        if k in ('D', 'L', 'r'):
            ss[k] = v / f
    for i, v in enumerate(d['grainDims']):
        ss[f"g{ms['grains'][0]}_{i}"] = v if (ms['grains'][0], i) in COUNT_DIMS else v / f
    for k, v in ms['fixed'].items():
        ss[k] = v / f if k in ('D', 'L') else v
    ss['Pc'] = 5.0
    ss['last_eval'] = None


def exit_mission():
    ss['mission'] = None
    ss['prop'] = CUSTOM
    ss['last_eval'] = None


def set_prop():
    p = ss['prop']
    if p in M.PROPELLANTS:
        pr = M.PROPELLANTS[p]
        ss['Isp'], ss['rho'], ss['r'] = pr['Isp'], pr['rho'], pr['r'] / UNITS[ss['unit']]


# ---------------- sidebar ----------------
mission = Gm.MISSION_BY_ID.get(ss['mission']) if ss['mission'] else None
with st.sidebar:
    st.markdown(f"### ⭐ {total_points()} points\n{len(ss['ach'])} of {len(Gm.ACHIEVEMENTS)} achievements")
    if mission:
        st.info(f"**Mission:** {mission['title']}\n\nSome inputs are locked or limited for this mission.")
        st.button('Exit mission', on_click=exit_mission, width='stretch')
    st.header('Design inputs')
    st.selectbox('Length unit', list(UNITS), key='unit', on_change=convert_units,
                 format_func=lambda x: {'in': 'inches (in)', 'ft': 'feet (ft)', 'mm': 'millimetres (mm)',
                                        'cm': 'centimetres (cm)', 'm': 'metres (m)'}[x])
    U = ss['unit']
    f = UNITS[U]
    fmt = f'%.{DEC[U]}f'
    tiny = 10 ** -(DEC[U] + 1)
    ln = lambda mm: mm / f
    Lfmt = lambda mm: f'{mm / f:.{DEC[U]}f} {U}'

    grains = mission['grains'] if mission else list(range(1, 7))
    if ss['gtype'] not in grains:
        ss['gtype'] = grains[0]
    gtype = st.selectbox('Grain (port) shape', grains, key='gtype', format_func=lambda i: M.NAMES[i - 1])
    st.caption(f'Usually {M.KIND[gtype - 1]} with the default sizes.')

    props = mission['props'] if mission else [CUSTOM] + list(M.PROPELLANTS)
    if ss['prop'] not in props:
        ss['prop'] = props[0]
        set_prop()
    st.selectbox('Propellant', props, key='prop', on_change=set_prop)
    locked_prop = ss['prop'] in M.PROPELLANTS
    if locked_prop:
        set_prop()
    lim = (mission or {}).get('max', {})
    fixed = (mission or {}).get('fixed', {})
    for k, v in fixed.items():
        ss[k] = v / f if k in ('D', 'L') else v

    c1, c2 = st.columns(2)
    Isp = num(c1, 'Isp [s]', 'Isp', 150.0, min_value=1.0, disabled=locked_prop)
    r_u = num(c2, f'Burn rate [{U}/s]', 'r', 7.0 / f, min_value=tiny, format=fmt, disabled=locked_prop)
    rho = num(c1, 'Density [kg/m³]', 'rho', 1750.0, min_value=1.0, disabled=locked_prop)
    Pc = num(c2, 'Chamber P [MPa]', 'Pc', 5.0, min_value=0.2, max_value=lim.get('Pc'))
    D_u = num(c1, f'Grain OD [{U}]', 'D', 75 / f, min_value=tiny, format=fmt, disabled='D' in fixed,
              max_value=lim['D'] / f if 'D' in lim else None)
    L_u = num(c2, f'Grain length [{U}]', 'L', 300 / f, min_value=tiny, format=fmt, disabled='L' in fixed,
              max_value=lim['L'] / f if 'L' in lim else None)
    if locked_prop:
        st.caption('Isp, burn rate and density come from the propellant preset.' + ('' if mission else ' Pick "Custom" to type your own.'))

    st.subheader(f'{M.NAMES[gtype - 1]} dimensions')
    dims, cols = [], st.columns(2)
    for i, (lab, v) in enumerate(zip(M.LABELS[gtype - 1], M.DEFAULT_DIMS[gtype - 1])):
        if (gtype, i) in COUNT_DIMS:
            dims.append(num(cols[i % 2], lab, f'g{gtype}_{i}', v, min_value=1.0, step=1.0, format='%.0f'))
        else:
            dims.append(num(cols[i % 2], lab.replace('[mm]', f'[{U}]'), f'g{gtype}_{i}', ln(v), min_value=tiny, format=fmt) * f)

    d0 = M.default_inputs(1)
    with st.expander('Fixed values (exhaust, nozzle, solver)'):
        dis = bool(mission)
        c1, c2 = st.columns(2)
        k = c1.number_input('k = cp/cv', value=d0['k'], min_value=1.001, format='%.3f', disabled=dis)
        Mm = c2.number_input('Molar mass [g/mol]', value=d0['M'], min_value=1.0, disabled=dis)
        Pa = c1.number_input('Ambient P [kPa]', value=d0['Pa'], min_value=0.1, disabled=dis)
        Vf_u = num(c2, f'Free volume [{U}³]', 'Vfree', d0['Vfree'] * 1000 / f ** 3, min_value=0.0, format='%.4g', disabled=dis)
        conv = c1.number_input('Inlet half-angle [°]', value=d0['convHalfAngle'], min_value=1.0, max_value=89.0, disabled=dis)
        div = c2.number_input('Exit half-angle [°]', value=d0['divHalfAngle'], min_value=1.0, max_value=89.0, disabled=dis)
        gridN = st.slider('Burnback grid N', 151, 501, d0['gridN'], step=10, disabled=dis)
        if mission:
            k, Mm, Pa, conv, div, gridN = d0['k'], d0['M'], d0['Pa'], d0['convHalfAngle'], d0['divHalfAngle'], d0['gridN']
            Vf_u = d0['Vfree'] * 1000 / f ** 3

u = dict(grainType=gtype, grainDims=tuple(dims), Isp=Isp, r=r_u * f, rho=rho, Pc=Pc, D=D_u * f, L=L_u * f,
         Pa=Pa, k=k, M=Mm, convHalfAngle=conv, divHalfAngle=div, Vfree=Vf_u * f ** 3 / 1000, gridN=gridN,
         prop=ss['prop'])


def ukey(x):
    return tuple((kk, tuple(round(v, 6) for v in vv) if isinstance(vv, tuple) else round(vv, 6) if isinstance(vv, float) else vv)
                 for kk, vv in sorted(x.items()))


def conv_text(s):
    """Rewrite '12 mm' style numbers in mission text into the chosen unit."""
    if U == 'mm':
        return s
    c = lambda x: f'{float(x.replace(",", "")) / f:.{DEC[U]}f}'.rstrip('0').rstrip('.')
    s = re.sub(r'(\d[\d,]*(?:\.\d+)?)\s*×\s*(\d[\d,]*(?:\.\d+)?)\s*mm', lambda m_: f'{c(m_[1])} × {c(m_[2])} {U}', s)
    s = re.sub(r'(\d[\d,]*(?:\.\d+)?)–(\d[\d,]*(?:\.\d+)?)\s*mm', lambda m_: f'{c(m_[1])}–{c(m_[2])} {U}', s)
    return re.sub(r'(\d[\d,]*(?:\.\d+)?)\s*mm', lambda m_: f'{c(m_[1])} {U}', s)


def prep(r_):
    r_['fmt_len'] = Lfmt
    r_['warnings'] = M.check_limits(r_, Lfmt)
    return r_


def run(uu):
    return prep(run_model(tuple(uu.items())))


# ---------------- header + navigation ----------------
st.title('Solid Motor Lab')
st.markdown('<p class="lede">Learn how a solid rocket motor works, build your own, test it against another design, then take on engineering missions for points.</p>', unsafe_allow_html=True)
SECTIONS = ['Learn', 'Build', 'Test', 'Challenges']
if hasattr(st, 'segmented_control'):
    section = st.segmented_control('Section', SECTIONS, key='section', label_visibility='collapsed') or 'Build'
else:
    section = st.radio('Section', SECTIONS, key='section', horizontal=True, label_visibility='collapsed')

try:
    res = run(u)
except ValueError as e:
    st.error(f'**Design problem:** {e} Change the inputs in the sidebar to continue.')
    st.stop()

nz, sim, bb, geom = res['nz'], res['sim'], res['bb'], res['geom']
met = Gm.metrics(res)
summ = Gm.summary(res, Lfmt)

# history for "what changed" + achievements
key_now = ukey(u)
if ss['cur_key'] != key_now:
    if ss['cur_u'] is not None:
        ss['prev_u'] = ss['cur_u']
        if ss['pred_mode']:
            ss['pending_pred'] = True
    ss['cur_u'], ss['cur_key'] = dict(u), key_now
award('first_fire')
if gtype not in ss['grains_tried']:
    ss['grains_tried'].append(gtype)
if len(ss['grains_tried']) == 6:
    award('explorer')
if met['neutral'] <= 1.05:
    award('steady')


# ---------------- shared pieces ----------------
def base_layout(fig, xt, yt, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), showlegend=False, hovermode='x unified',
                      template='plotly_white', font=dict(size=14), paper_bgcolor='white', plot_bgcolor='white')
    fig.update_xaxes(title=xt, title_font=dict(size=14), gridcolor='#efefec')
    fig.update_yaxes(title=yt, title_font=dict(size=14), gridcolor='#efefec')
    return fig


def kpis(items):
    cols = st.columns(len(items))
    for c, (lab, val, unit, bg) in zip(cols, items):
        c.markdown(f'<div class="kpi" style="background:{bg}"><span>{lab}</span><b>{val}<small>{unit}</small></b></div>',
                   unsafe_allow_html=True)


def show_warnings(r_):
    for w in r_['warnings']:
        (st.error if w['level'] == 'error' else st.warning)(f"**{w['title']}.** {w['msg']}")


def chart_thrust(r_, h=380):
    s = r_['sim']
    m_ = Gm.metrics(r_)
    fig = go.Figure(go.Scatter(x=s['t'], y=s['F'], line=dict(color=BLUE, width=3), fill='tozeroy',
                               fillcolor='rgba(42,120,214,.12)', name='Thrust', hovertemplate='%{y:.0f} N'))
    fig.add_hline(y=m_['Favg'], line_dash='dash', line_color=GREY,
                  annotation_text=f"average {m_['Favg']:.0f} N", annotation_position='top left')
    ip = int(np.argmax(s['F']))
    fig.add_trace(go.Scatter(x=[s['t'][ip]], y=[s['F'][ip]], mode='markers+text', text=[f"peak {s['F'][ip]:.0f} N"],
                             textposition='top left', marker=dict(size=10, color=ORANGE), hoverinfo='skip'))
    fig.add_vline(x=s['tb'], line_dash='dot', line_color=GREY, annotation_text='burnout', annotation_position='bottom left')
    fig.add_annotation(x=s['tb'] * 0.5, y=m_['Favg'] * 0.45, text=f"shaded area = total impulse<br><b>{m_['Itot']:,.0f} N·s</b>",
                       showarrow=False, font=dict(size=13, color='#1d4f91'))
    base_layout(fig, 'Time [s]', 'Thrust [N]', h).update_yaxes(range=[0, 1.18 * s['Fmax']])
    return fig


def chart_mdot(r_, h=340):
    s = r_['sim']
    fig = go.Figure([go.Scatter(x=s['t'], y=s['mgen'], line=dict(color=ORANGE, width=2.5), name='Made by burning grain', hovertemplate='%{y:.3f} kg/s'),
                     go.Scatter(x=s['t'], y=s['mnoz'], line=dict(color=BLUE, width=2.5), name='Leaving through nozzle', hovertemplate='%{y:.3f} kg/s')])
    base_layout(fig, 'Time [s]', 'Mass flow rate [kg/s]', h)
    fig.update_layout(showlegend=True, legend=dict(orientation='h', y=1.14, x=0))
    i_tb = min(len(s['t']) - 1, int(np.searchsorted(s['t'], s['tb'])))
    fig.add_annotation(x=s['tb'], y=s['mnoz'][i_tb] * 0.6, text='tail-off:<br>chamber empties', showarrow=True, ax=50, ay=-10, font=dict(size=12))
    return fig


def chart_pc(r_, h=340):
    s, uu = r_['sim'], r_['u']
    fig = go.Figure(go.Scatter(x=s['t'], y=s['Pc'] / 1e6, line=dict(color=ORANGE, width=2.5), name='Chamber pressure', hovertemplate='%{y:.2f} MPa'))
    fig.add_hline(y=uu['Pc'], line_dash='dash', line_color=GREY, annotation_text=f"target {uu['Pc']:g} MPa", annotation_position='bottom right')
    base_layout(fig, 'Time [s]', 'Chamber pressure [MPa]', h).update_yaxes(range=[0, 1.25 * max(uu['Pc'], s['Pmax'] / 1e6)])
    if U in ('in', 'ft'):
        fig.update_yaxes(title='Chamber pressure [MPa]  (1 MPa = 145 psi)')
    return fig


def chart_ab(r_, h=340):
    b, uu = r_['bb'], r_['u']
    sel = b['w'] <= b['wmax'] - 1.5 * b['dx']
    fig = go.Figure(go.Scatter(x=ln(b['w'][sel] * 1e3), y=b['P'][sel] * 1e3 * uu['L'] / f ** 2, line=dict(color=GREEN, width=2.5),
                               fill='tozeroy', fillcolor='rgba(31,138,91,.08)', hovertemplate=f'%{{y:.4g}} {U}²'))
    base_layout(fig, f'Web burned [{U}]  (how far the flame has eaten in)', f'Burning area [{U}²]', h).update_yaxes(rangemode='tozero')
    return fig


def graph_block(title, fig, help_key):
    st.markdown(f'**{title}**')
    st.plotly_chart(fig, width='stretch')
    with st.expander('What does this graph tell us?'):
        st.markdown(LC.GRAPH_HELP[help_key])


def prediction_points(pairs):
    """pairs: list of (guess, actual). Awards 10 pts per correct guess."""
    n = sum(g == a for g, a in pairs)
    ss['pred_pts'] += 10 * n
    ss['pred_correct'] += n
    if ss['pred_correct'] >= 3:
        award('fortune')
    return n


def explain_block(u0, u1, title='What changed and why'):
    r0 = run(u0)
    changes, deltas, lesson = Gm.explain(u0, u1, r0, res, Lfmt)
    if not changes:
        return
    st.subheader(title)
    c1, c2 = st.columns([1.1, 1])
    with c1:
        for ch in changes:
            st.markdown(f"**{ch['name']}:** {ch['what']}  \n{ch['why']}")
        if lesson:
            st.info(lesson)
    with c2:
        rows = []
        for d in deltas:
            if abs(d['pct']) < 0.5:
                cls, arrow = 'same', '→'
            else:
                cls, arrow = ('up', '▲') if d['pct'] > 0 else ('down', '▼')
            rows.append(f"<tr><td>{d['name']}</td><td style='text-align:right'>{d['before']}</td><td style='text-align:right'>{d['after']}</td>"
                        f"<td class='{cls}' style='text-align:right'>{arrow} {d['pct']:+.1f}%</td></tr>")
        st.markdown("<table style='width:100%;font-size:15px'><tr><th>Result</th><th style='text-align:right'>Before</th>"
                    "<th style='text-align:right'>Now</th><th style='text-align:right'>Change</th></tr>" + ''.join(rows) + '</table>',
                    unsafe_allow_html=True)


# ============================== LEARN ==============================
if section == 'Learn':
    st.header('How a solid rocket motor works')
    cols = st.columns(4)
    for c, (h, t) in zip(cols, LC.STEPS):
        c.markdown(f'<div class="card"><h4>{h}</h4>{t}</div>', unsafe_allow_html=True)

    st.subheader('Explore the motor')
    st.write('This is your current design, paused mid-burn. **Click any label** on the motor to see what that part does, then press Play or use *Next event* to walk through the burn step by step.')
    render_hero(res, summ, U, f, DEC[U], autoplay=False, start_frac=0.35)

    st.subheader('Key terms')
    live = dict(thrust=f"{met['Fmax']:,.0f} N peak, {met['Favg']:,.0f} N average", mdot=f"{met['mdotPeak']:.3f} kg/s peak",
                pc=f"{met['Pmax']:.2f} MPa peak", isp=f"{u['Isp']:g} s → exhaust at {9.81 * u['Isp']:,.0f} m/s",
                r=f"{Lfmt(u['r'])}/s", web=f"web {Lfmt(bb['wmax'] * 1e3)}, burn time {met['tb']:.2f} s",
                ab=f"{met['profile']} ({sim['Ab'].max() / f ** 2 * 1e6:.4g} {U}² at peak)",
                impulse=f"{met['Itot']:,.0f} N·s → class {met['cls']} ({Gm.class_range(met['cls'])})",
                throat=f"{Lfmt(met['Dt'])} diameter", eps=f"{met['eps']:.2f}, exit Mach {nz['Me']:.2f}",
                port=f"port ÷ throat = {met['port_thr']:.2f}", tc=f"{met['Tc']:,.0f} K")
    cols = st.columns(2)
    for i, (term, text, eq, lk, tip) in enumerate(LC.GLOSSARY):
        with cols[i % 2].expander(term):
            st.write(text)
            if eq:
                st.latex(eq)
            st.markdown(f'**In your design now:** {live[lk]}  \n**Try it:** {tip}')

    st.subheader('Grain shapes and their thrust curves')
    runs = default_runs()
    fig = make_subplots(rows=2, cols=3, subplot_titles=[f"{M.NAMES[g - 1]} · {Gm.metrics(prep(runs[g]))['profile']}" for g in range(1, 7)],
                        vertical_spacing=0.16, horizontal_spacing=0.06)
    for g in range(1, 7):
        s = runs[g]['sim']
        fig.add_trace(go.Scatter(x=s['t'], y=s['F'], line=dict(color=BLUE, width=2), fill='tozeroy',
                                 fillcolor='rgba(42,120,214,.1)', hovertemplate='%{y:.0f} N'), row=(g - 1) // 3 + 1, col=(g - 1) % 3 + 1)
    fig.update_layout(height=520, showlegend=False, template='plotly_white', margin=dict(l=10, r=10, t=40, b=10), font=dict(size=13))
    fig.update_xaxes(title_text='Time [s]', row=2)
    fig.update_yaxes(title_text='Thrust [N]', col=1)
    st.plotly_chart(fig, width='stretch')
    st.caption(f'Same propellant and {conv_text("75 × 300 mm")} casing for all six. Only the port shape changes, and that alone reshapes the thrust curve.')

    st.subheader('Knowledge check')
    st.write('5 points per correct answer (first try). Get all five for the Scholar achievement.')
    with st.form('learnquiz'):
        answers = [st.radio(q, opts, index=None, key=f'lq{i}') for i, (q, opts, _) in enumerate(LC.QUIZ)]
        sub = st.form_submit_button('Check my answers', type='primary')
    if sub:
        n = sum(a == LC.QUIZ[i][1][LC.QUIZ[i][2]] for i, a in enumerate(answers))
        first = ss['learn_quiz'] is None
        if first:
            ss['learn_quiz'] = 5 * n
            if n == 5:
                award('scholar')
        st.success(f'{n} of 5 correct.' + (f' +{5 * n} pts.' if first else ' (Points count from your first try only.)'))
        for i, (q, opts, ans) in enumerate(LC.QUIZ):
            if answers[i] != opts[ans]:
                st.markdown(f'- {q} → **{opts[ans]}**')

    with st.expander('How the simulator calculates (equations and validation)'):
        st.latex(r'h_1 + \frac{V_1^2}{2} = h_2 + \frac{V_2^2}{2}, \quad \dot m = \frac{VA}{v}, \quad Pv = RT, \quad \frac{T_2}{T_1} = \left(\frac{P_2}{P_1}\right)^{(k-1)/k}, \quad \frac{dm}{dt} = \dot m_{in} - \dot m_{out}')
        st.markdown('''1. **Burnback:** the grain face goes on a grid; each point's distance to the port edge tells when it burns. Burning area = d(port area)/d(web).
2. **Chamber temperature** from Ve = g0·Isp and ideal expansion to ambient.
3. **Throat** where mass flow per area (V/v) is largest; areas from continuity.
4. **Burn** integrated with RK45 (like MATLAB ode45) from ignition to tail-off.

Assumptions: inhibited outside and ends, constant burn rate, chamber gas at Tc, F = ṁ·g0·Isp. Propellant presets and costs are approximate values for learning.''')
        if st.button('Run validation checks'):
            vrows, extra, allOK = M.run_validation()
            (st.success if allOK else st.error)('All checks passed.' if allOK else 'Some checks failed.')
            st.dataframe(pd.DataFrame([{'Check': x['check'], 'Error': f"{x['err']:.1e}", 'Result': 'PASS' if x['ok'] else 'FAIL'} for x in extra]),
                         hide_index=True, width='stretch')

# ============================== BUILD ==============================
elif section == 'Build':
    if mission:
        st.info(f"**Mission active: {mission['title']}.** Design here, then go to **Challenges** to check your objectives and submit.")
    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1])
    c1.toggle('Prediction mode: guess before you see results', key='pred_mode',
              help='When on, each time you change an input you first predict what will happen. 10 points per correct guess.')
    if c2.button('Save as design A', width='stretch'):
        ss['A'], ss['ab_pred'] = dict(u), None
        st.toast('Saved as design A')
    if c3.button('Save as design B', width='stretch'):
        ss['B'], ss['ab_pred'] = dict(u), None
        st.toast('Saved as design B')
    c4.button('Compare in Test →', width='stretch', on_click=lambda: ss.update(section='Test'))

    if ss['pred_mode'] and ss['pending_pred'] and ss['prev_u'] is not None:
        st.subheader('Predict first')
        ch = Gm.changed_inputs(ss['prev_u'], u)
        names = ', '.join(Gm.INPUT_NAMES[x] for x in ch) or 'nothing important'
        st.write(f'You changed: **{names}**. Before you see the results, what do you think happens compared with your previous design?')
        with st.form('predform'):
            guesses = [st.radio(lab, Gm.PRED_CHOICES, horizontal=True, index=None, key=f'pg_{k_}') for lab, k_ in Gm.PRED_ITEMS]
            go_ = st.form_submit_button('Lock in prediction and run', type='primary')
        if go_:
            if None in guesses:
                st.warning('Answer all three first.')
            else:
                m0 = Gm.metrics(run(ss['prev_u']))
                pairs = [(g, Gm.actual_direction(m0[k_], met[k_])) for g, (lab, k_) in zip(guesses, Gm.PRED_ITEMS)]
                n = prediction_points(pairs)
                ss['last_pred'] = dict(n=n, rows=[(lab, g, a) for (g, a), (lab, _) in zip(pairs, Gm.PRED_ITEMS)])
                ss['pending_pred'] = False
                st.rerun()
        st.stop()

    if ss['last_pred']:
        lp = ss['last_pred']
        st.success(f"**Prediction result: {lp['n']} of 3 correct (+{10 * lp['n']} pts).** " +
                   ' · '.join(f"{lab}: you said *{g.lower()}*, it {a.lower()} {'✅' if g == a else '❌'}" for lab, g, a in lp['rows']))
        ss['last_pred'] = None

    render_hero(res, summ, U, f, DEC[U])
    st.caption('Play, pause, restart, step one frame (◀ ▶) or jump event by event (Next event). Drag the progress bar to scrub. Click any label on the motor to learn what it does.')

    kpis([('Peak thrust', f"{met['Fmax']:,.0f}", 'N', '#f3f7fe'), ('Total impulse', f"{met['Itot']:,.0f}", f"N·s · class {met['cls']}", '#f3f7fe'),
          ('Peak chamber pressure', f"{met['Pmax']:.2f}", 'MPa', '#fff4ee'), ('Peak mass flow', f"{met['mdotPeak']:.3f}", 'kg/s', '#f0f8f4')])
    st.write('')
    kpis([('Burn time', f"{met['tb']:.2f}", 's', '#fafaf8'), ('Throat diameter', f"{ln(met['Dt']):.{DEC[U]}f}", U, '#fafaf8'),
          ('Exit diameter', f"{ln(met['De']):.{DEC[U]}f}", U, '#fafaf8'), ('Propellant', f"{met['mprop']:.2f}", 'kg', '#fafaf8')])
    st.write('')
    show_warnings(res)

    if ss['prev_u'] is not None and Gm.changed_inputs(ss['prev_u'], u):
        try:
            explain_block(ss['prev_u'], u)
        except ValueError:
            pass

    st.subheader('Results summary')
    st.markdown(f"<div class='card'><h4>{summ['headline']}</h4><div style='color:#5b6170;margin-bottom:8px'>{summ['sub']}</div><ul style='margin:0;padding-left:20px;line-height:1.6'>" +
                ''.join(f'<li>{b}</li>' for b in summ['bullets']) + '</ul></div>', unsafe_allow_html=True)

    st.subheader('Graphs')
    graph_block(f"Thrust: {met['profile']} curve, {met['Itot']:,.0f} N·s total impulse", chart_thrust(res), 'thrust')
    c1, c2, c3 = st.columns(3)
    with c1:
        graph_block('Mass flow: gas made vs gas leaving', chart_mdot(res), 'mdot')
    with c2:
        graph_block(f"Chamber pressure: peaks at {met['Pmax']:.2f} MPa", chart_pc(res), 'pc')
    with c3:
        graph_block(f"Burning area: {met['profile']} grain", chart_ab(res), 'ab')

    st.subheader('More detail')
    t1, t2, t3 = st.tabs(['Pressure burnback map', 'Nozzle', 'Full results'])
    with t1:
        R = ln(u['D'] / 2)
        th = np.linspace(0, 2 * np.pi, 181)
        xs_u = ln(bb['xs'] * 1e3)
        dmm = bb['d'] * 1e3
        tburn = np.where(dmm >= 0, dmm / u['r'], np.nan)
        zP = np.where(np.isnan(tburn), np.nan, np.interp(np.nan_to_num(tburn, nan=0.0), sim['t'], sim['Pc']) / 1e6)
        fr = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 0.95]) * sim['tb']
        wl_u = ln(u['r'] * fr)
        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown('**Chamber pressure when each point of propellant burns**, with the burning surface at six moments')
            fig = go.Figure([
                go.Heatmap(x=xs_u, y=xs_u, z=zP, zmin=0, zmax=1.05 * sim['Pmax'] / 1e6, zsmooth='best',
                           colorscale=[[0, '#f2f6fd'], [0.35, '#a9c4ee'], [0.7, '#2a78d6'], [1, '#0d2f6b']],
                           colorbar=dict(title='Pc [MPa]', thickness=12, outlinewidth=0),
                           hovertemplate=f'x %{{x:.{DEC[U]}f}}, y %{{y:.{DEC[U]}f}} {U}<br>Pc = %{{z:.2f}} MPa<extra></extra>'),
                go.Contour(x=xs_u, y=xs_u, z=np.where(dmm >= 0, ln(dmm), np.nan), showscale=False,
                           contours=dict(coloring='none', start=wl_u[1], end=wl_u[-1] + 1e-9, size=wl_u[1],
                                         showlabels=True, labelfont=dict(size=11, color='#14171c')),
                           line=dict(color=ORANGE, width=2), hoverinfo='skip'),
                go.Scatter(x=R * np.cos(th), y=R * np.sin(th), line=dict(color='#14171c', width=2), hoverinfo='skip')])
            fig.update_layout(height=560, margin=dict(l=10, r=10, t=10, b=10), showlegend=False, template='plotly_white', font=dict(size=13))
            fig.update_xaxes(title=f'x [{U}]', range=[-R * 1.06, R * 1.06], showgrid=False, zeroline=False)
            fig.update_yaxes(title=f'y [{U}]', range=[-R * 1.06, R * 1.06], scaleanchor='x', showgrid=False, zeroline=False)
            st.plotly_chart(fig, width='stretch')
            st.caption(f'Orange lines: burning surface, labelled with web burned [{U}]. White: starting port.')
        with c2:
            snap = pd.DataFrame({'Time [s]': fr, f'Web [{U}]': wl_u, 'Pc [MPa]': np.interp(fr, sim['t'], sim['Pc']) / 1e6,
                                 'Thrust [N]': np.interp(fr, sim['t'], sim['F']),
                                 f'Burn area [{U}²]': np.interp(u['r'] * fr * 1e-3, bb['w'], bb['P']) * 1e3 * u['L'] / f ** 2})
            st.dataframe(snap.style.format({'Time [s]': '{:.2f}', f'Web [{U}]': f'{{:.{DEC[U]}f}}', 'Pc [MPa]': '{:.2f}',
                                            'Thrust [N]': '{:.0f}', f'Burn area [{U}²]': '{:.4g}'}), hide_index=True, width='stretch')
    with t2:
        rt, re_, rc = ln(met['Dt'] / 2), ln(met['De'] / 2), ln(u['D'] / 2)
        Lc, Ld = ln(nz['Lconv'] * 1e3), ln(nz['Ldiv'] * 1e3)
        o = ln(1.0)
        stub, wall = 0.35 * Lc + 5 * o, 3 * o
        xw, yw = [-Lc - stub, -Lc, 0, Ld], [rc, rc, rt, re_]
        fig = go.Figure()
        for sgn in (1, -1):
            fig.add_trace(go.Scatter(x=xw + xw[::-1], y=[sgn * v for v in yw] + [sgn * (v + wall) for v in yw[::-1]],
                                     fill='toself', fillcolor=PROP, line=dict(color='#14171c', width=1), hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=[xw[0], Ld], y=[0, 0], line=dict(color=GREY, dash='dashdot', width=1), hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=[0, 0], y=[-rt, rt], line=dict(color=BLUE, width=2), hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=[Ld, Ld], y=[-re_, re_], line=dict(color=ORANGE, width=2), hoverinfo='skip'))
        for x, y, txt, anc in [(0, -rc - wall - 6 * o, f'Throat (Mach 1): {2 * rt:.{DEC[U]}f} {U}', 'top'),
                               (Ld, re_ + wall + 4 * o, f"Exit (Mach {nz['Me']:.2f}): {2 * re_:.{DEC[U]}f} {U}", 'bottom'),
                               (-Lc / 2, rc + wall + 4 * o, f'convergent {Lc:.{DEC[U]}f} {U}', 'bottom'),
                               (Ld / 2, -rc - wall - 17 * o, f'divergent {Ld:.{DEC[U]}f} {U}', 'top')]:
            fig.add_annotation(x=x, y=y, text=txt, showarrow=False, yanchor=anc)
        base_layout(fig, f'Axial position [{U}]', f'Radius [{U}]', 420).update_layout(hovermode=False)
        fig.update_yaxes(scaleanchor='x', range=[-rc - wall - 30 * o, rc + wall + 20 * o])
        st.plotly_chart(fig, width='stretch')
        vc = res['inp']['R'] * nz['Tc'] / res['inp']['Pc']
        st.dataframe(pd.DataFrame({'Station': ['Chamber', 'Throat', 'Exit (P = Pa)'], 'P [MPa]': [u['Pc'], nz['Pt'] / 1e6, u['Pa'] / 1e3],
                                   'T [K]': [nz['Tc'], nz['Tt'], nz['Te']], 'V [m/s]': [0.0, nz['Vt'], nz['Ve']],
                                   'v [m³/kg]': [vc, nz['vt'], nz['ve']], f'Diameter [{U}]': [ln(u['D']), ln(met['Dt']), ln(met['De'])]}).style.format(precision=4),
                     hide_index=True, width='stretch')
    with t3:
        rows = [('Mass flow', 'Peak mass flow rate', f"{sim['mdotPeak']:.4f}", 'kg/s'), ('Mass flow', 'Average mass flow rate', f"{sim['mdotAvg']:.4f}", 'kg/s'),
                ('Mass flow', 'Propellant mass', f"{sim['mprop']:.3f}", 'kg'), ('Nozzle', 'Throat diameter', f"{ln(met['Dt']):.{DEC[U]}f}", U),
                ('Nozzle', 'Exit diameter', f"{ln(met['De']):.{DEC[U]}f}", U), ('Nozzle', 'Expansion ratio Ae/At', f"{nz['eps']:.3f}", ''),
                ('Nozzle', 'Exit Mach number', f"{nz['Me']:.3f}", ''), ('Nozzle', 'Convergent length', f"{ln(nz['Lconv'] * 1e3):.{DEC[U]}f}", U),
                ('Nozzle', 'Divergent length', f"{ln(nz['Ldiv'] * 1e3):.{DEC[U]}f}", U), ('Chamber', 'Required chamber temperature', f"{nz['Tc']:.0f}", 'K'),
                ('Chamber', f"Peak chamber pressure (target {u['Pc']:g} MPa)", f"{sim['Pmax'] / 1e6:.3f}", 'MPa'),
                ('Chamber', 'Port area / throat area', f"{met['port_thr']:.2f}", ''), ('Performance', 'Burn time (web gone)', f"{sim['tb']:.3f}", 's'),
                ('Performance', 'Action time (F > 10% peak)', f"{sim['tAction']:.3f}", 's'), ('Performance', 'Total impulse', f"{sim['Itot']:.1f}", 'N·s'),
                ('Performance', 'Peak / average thrust', f"{sim['Fmax']:.1f} / {sim['Favg']:.1f}", 'N'),
                ('Performance', 'Motor class', f"{met['cls']}{round(sim['Favg'])}", ''), ('Cost', 'Estimated build cost', f"{met['cost']:.0f}", '$')]
        df = pd.DataFrame(rows, columns=['Section', 'Quantity', 'Value', 'Unit'])
        st.dataframe(df, hide_index=True, width='stretch', height=36 * len(rows) + 40)
        ts = pd.DataFrame({'t_s': sim['t'], 'thrust_N': sim['F'], 'Pc_MPa': sim['Pc'] / 1e6, 'mdot_gen_kg_s': sim['mgen'],
                           'mdot_nozzle_kg_s': sim['mnoz'], f'web_{U}': ln(sim['w'] * 1e3)})
        c1, c2 = st.columns(2)
        c1.download_button('Download results (CSV)', df.to_csv(index=False), 'srm_results.csv', 'text/csv')
        c2.download_button('Download time series (CSV)', ts.to_csv(index=False), 'srm_time_series.csv', 'text/csv')

# ============================== TEST ==============================
elif section == 'Test':
    st.header('Test: compare two designs')
    st.write('Save designs from **Build** as **A** and **B** (or use the buttons below for your current design). Predict which one wins, then see the side-by-side results and why they differ.')
    c1, c2, c3, c4 = st.columns(4)
    if c1.button('Save current as A', width='stretch'):
        ss['A'], ss['ab_pred'] = dict(u), None
    if c2.button('Save current as B', width='stretch'):
        ss['B'], ss['ab_pred'] = dict(u), None
    A, B = ss['A'], ss['B']

    def load(x):
        ss['gtype'] = x['grainType']
        if not ss['mission']:
            ss['prop'] = x.get('prop', CUSTOM)
        for kk in ('Isp', 'rho', 'Pc'):
            ss[kk] = x[kk]
        for kk in ('r', 'D', 'L'):
            ss[kk] = x[kk] / UNITS[ss['unit']]
        for i, v in enumerate(x['grainDims']):
            ss[f"g{x['grainType']}_{i}"] = v if (x['grainType'], i) in COUNT_DIMS else v / UNITS[ss['unit']]
        ss['section'] = 'Build'

    if A:
        c3.button('Load A into Build', width='stretch', on_click=load, args=(A,))
    if B:
        c4.button('Load B into Build', width='stretch', on_click=load, args=(B,))

    def desc(x):
        return (f"{M.NAMES[x['grainType'] - 1]} · {Lfmt(x['D'])} × {Lfmt(x['L'])} · Isp {x['Isp']:g} s · "
                f"r {Lfmt(x['r'])}/s · Pc {x['Pc']:g} MPa" + (f" · {x['prop']}" if x.get('prop') not in (None, CUSTOM) else ''))

    c1, c2 = st.columns(2)
    c1.markdown(f"<div class='card' style='border:2px solid {BLUE}'><h4>Design A</h4>{desc(A) if A else 'Not saved yet.'}</div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='card' style='border:2px solid {ORANGE}'><h4>Design B</h4>{desc(B) if B else 'Not saved yet.'}</div>", unsafe_allow_html=True)

    if A and B:
        try:
            rA, rB = run(A), run(B)
        except ValueError as e:
            st.error(f'One of the saved designs is invalid: {e}')
            st.stop()
        mA, mB = Gm.metrics(rA), Gm.metrics(rB)
        items = [('Peak thrust', 'Fmax'), ('Burn time', 'tb'), ('Total impulse', 'Itot'), ('Throat diameter', 'Dt')]
        if ss['ab_pred'] is None:
            st.subheader('Predict first')
            with st.form('abpred'):
                g = [st.radio(f'Which has the bigger **{lab.lower()}**?', ['A', 'About the same', 'B'], horizontal=True, index=None, key=f'ab_{k_}')
                     for lab, k_ in items]
                cA, cB = st.columns(2)
                go_ = cA.form_submit_button('Lock in and compare', type='primary')
                skip = cB.form_submit_button('Skip prediction')
            if go_ or skip:
                if go_ and None in g:
                    st.warning('Answer all four, or skip.')
                    st.stop()
                pairs = []
                for guess, (lab, k_) in zip(g, items):
                    d_ = Gm.actual_direction(mA[k_], mB[k_])
                    pairs.append((guess, {'Goes up': 'B', 'Goes down': 'A', 'About the same': 'About the same'}[d_], lab))
                n = prediction_points([(p[0], p[1]) for p in pairs]) if go_ else 0
                ss['ab_pred'] = dict(n=n, rows=pairs, skipped=bool(skip))
                award('compare')
                st.rerun()
            st.stop()

        ap = ss['ab_pred']
        if not ap['skipped']:
            st.success(f"**Prediction: {ap['n']} of 4 correct (+{10 * ap['n']} pts).** " +
                       ' · '.join(f"{lab}: you said {g_}, answer {a_} {'✅' if g_ == a_ else '❌'}" for g_, a_, lab in ap['rows']))
        if st.button('Predict again'):
            ss['ab_pred'] = None
            st.rerun()

        st.subheader('Side by side')
        rows = []
        for lab, key_, unit_, fm in Gm.OUT_ROWS:
            a_, b_ = mA[key_], mB[key_]
            fa = Lfmt(a_) if unit_ == 'len' else fm.format(a_) + ' ' + unit_
            fb = Lfmt(b_) if unit_ == 'len' else fm.format(b_) + ' ' + unit_
            rows.append(dict(Result=lab, A=fa, B=fb, Change=f"{100 * (b_ - a_) / a_:+.1f}%" if a_ else ''))
        rows += [dict(Result='Thrust profile', A=mA['profile'], B=mB['profile'], Change=''),
                 dict(Result='Motor class', A=mA['cls'], B=mB['cls'], Change=''),
                 dict(Result='Warnings', A=str(len(rA['warnings'])), B=str(len(rB['warnings'])), Change='')]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')

        def overlay(fa, fb, title, xt, yt, h=340):
            fig = go.Figure([go.Scatter(x=fa[0], y=fa[1], name='A', line=dict(color=BLUE, width=3)),
                             go.Scatter(x=fb[0], y=fb[1], name='B', line=dict(color=ORANGE, width=3))])
            base_layout(fig, xt, yt, h)
            fig.update_layout(showlegend=True, legend=dict(orientation='h', y=1.12, x=0))
            st.markdown(f'**{title}**')
            st.plotly_chart(fig, width='stretch')

        sA, sB = rA['sim'], rB['sim']
        overlay((sA['t'], sA['F']), (sB['t'], sB['F']), 'Thrust', 'Time [s]', 'Thrust [N]', 400)
        c1, c2, c3 = st.columns(3)
        with c1:
            overlay((sA['t'], sA['Pc'] / 1e6), (sB['t'], sB['Pc'] / 1e6), 'Chamber pressure', 'Time [s]', 'Pressure [MPa]')
        with c2:
            overlay((sA['t'], sA['mnoz']), (sB['t'], sB['mnoz']), 'Mass flow', 'Time [s]', 'Mass flow [kg/s]')
        with c3:
            def abline(r_):
                b_ = r_['bb']
                sel = b_['w'] <= b_['wmax'] - 1.5 * b_['dx']
                return ln(b_['w'][sel] * 1e3), b_['P'][sel] * 1e3 * r_['u']['L'] / f ** 2
            overlay(abline(rA), abline(rB), 'Burning area', f'Web burned [{U}]', f'Area [{U}²]')

        changes, deltas, lesson = Gm.explain(A, B, rA, rB, Lfmt)
        st.subheader('Why they differ')
        if changes:
            for ch in changes:
                st.markdown(f"**{ch['name']}:** {ch['what']}  \n{ch['why']}")
            if lesson:
                st.info(lesson)
        else:
            st.write('A and B have the same inputs.')
        st.markdown(f"**Verdict:** design **{'A' if mA['Itot'] > mB['Itot'] else 'B'}** delivers more total impulse "
                    f"({max(mA['Itot'], mB['Itot']):,.0f} vs {min(mA['Itot'], mB['Itot']):,.0f} N·s). "
                    f"Design **{'A' if mA['Fmax'] > mB['Fmax'] else 'B'}** hits harder at peak, and design "
                    f"**{'A' if mA['tb'] > mB['tb'] else 'B'}** burns longer.")
    else:
        st.info('Save two designs to compare them. Tip: save your current design as A, change one input in the sidebar, then save it as B.')

# ============================== CHALLENGES ==============================
else:
    st.header('Challenges')
    best = ss['mission_best']
    stars_total = sum(ss.get(f'stars_{m_["id"]}', 0) for m_ in Gm.MISSIONS)
    c1, c2, c3 = st.columns(3)
    c1.metric('Total points', total_points())
    c2.metric('Missions complete', f"{sum(1 for v in best.values() if v > 0)} / {len(Gm.MISSIONS)}")
    c3.metric('Stars', f'{stars_total} / {3 * len(Gm.MISSIONS)}')

    if mission:
        st.subheader(f"Mission: {mission['title']}")
        st.markdown(f"<span class='pill'>{mission['level']}</span> <span class='pill'>Concept: {mission['concept']}</span>", unsafe_allow_html=True)
        st.write(conv_text(mission['brief']))
        ev = Gm.evaluate(mission, res)
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.markdown('**Objectives**')
            for lab, ok, val in ev['objs']:
                st.markdown(f"{'✅' if ok else '⬜'} {conv_text(lab)} — now **{conv_text(val)}**")
            if ev['cons']:
                st.markdown('**Constraints (must hold)**')
                for lab, ok, val in ev['cons']:
                    st.markdown(f"{'✅' if ok else '❌'} {conv_text(lab)} — now **{conv_text(val)}**")
            st.markdown(f"**Efficiency bonus:** {ev['eff_label']} — now **{conv_text(ev['eff_value'])}**")
            names = dict(D='diameter', L='length', Pc='pressure')
            locks = []
            if mission['fixed']:
                locks.append('fixed ' + ', '.join(f"{names[kk]} {Lfmt(v)}" for kk, v in mission['fixed'].items()))
            if mission['max']:
                locks.append('max ' + ', '.join(f"{names[kk]} {Lfmt(v) if kk in ('D', 'L') else f'{v:g} MPa'}" for kk, v in mission['max'].items()))
            if len(mission['grains']) < 6:
                locks.append('grain: ' + ', '.join(M.NAMES[g - 1] for g in mission['grains']))
            if len(mission['props']) == 1:
                locks.append('propellant: ' + mission['props'][0])
            st.caption('Resources: ' + ' · '.join(locks))
            with st.expander('Need a hint?'):
                st.write(mission['hint'])
        with c2:
            st.plotly_chart(chart_thrust(res, h=300), width='stretch')
            show_warnings(res)
            st.caption(f"Estimated cost ${met['cost']:.0f} · {met['mprop']:.2f} kg propellant · {met['profile']} thrust")

        if st.button('Submit design', type='primary', disabled=not ev['done']):
            ss['last_eval'] = dict(id=mission['id'], score=ev['score'], stars=ev['stars'], eff=ev['eff'], base=ev['base'])
            if ev['score'] > best.get(mission['id'], 0):
                best[mission['id']] = ev['score']
            ss[f"stars_{mission['id']}"] = max(ss.get(f"stars_{mission['id']}", 0), ev['stars'])
            award('mission1')
            if ev['stars'] == 3:
                award('perfect')
            if mission['id'] == 'final':
                award('certified')
        if not ev['done']:
            st.caption('Meet every objective and constraint to submit.')

        le = ss['last_eval']
        if le and le['id'] == mission['id']:
            st.success(f"**Mission complete! {'⭐' * le['stars']}{'☆' * (3 - le['stars'])}  Score {le['score']}** "
                       f"= {le['base']} for completing + {le['score'] - le['base']} efficiency bonus ({100 * le['eff']:.0f}%).")
            q, opts, ans, why = mission['quiz']
            st.markdown('**Debrief question** (+20 pts on your first answer)')
            if mission['id'] in ss['quiz_done']:
                st.write(f'{q} → **{opts[ans]}**. {why}')
            else:
                with st.form(f"dq_{mission['id']}"):
                    pick = st.radio(q, opts, index=None)
                    okq = st.form_submit_button('Answer')
                if okq and pick is not None:
                    ss['quiz_done'][mission['id']] = 20 if pick == opts[ans] else 0
                    (st.success if pick == opts[ans] else st.error)(('Correct! +20 pts. ' if pick == opts[ans] else f'Not quite: the answer is **{opts[ans]}**. ') + why)
            st.markdown('**What you learned:** ' + mission['concept'])
        st.divider()

    st.subheader('Missions')
    st.caption('Beginner missions are open. Finish 2 Beginner missions to unlock Intermediate, and 2 Intermediate to unlock Advanced. Stars: ⭐ complete, ⭐⭐ efficient, ⭐⭐⭐ near-optimal.')
    for lvl in ('Beginner', 'Intermediate', 'Advanced'):
        st.markdown(f'#### {lvl}')
        ms_ = [m_ for m_ in Gm.MISSIONS if m_['level'] == lvl]
        cols = st.columns(len(ms_))
        for c, m_ in zip(cols, ms_):
            with c.container(border=True):
                stars = ss.get(f"stars_{m_['id']}", 0)
                st.markdown(f"**{m_['title']}**  \n{'⭐' * stars}{'☆' * (3 - stars)} · best {best.get(m_['id'], 0)} pts")
                st.caption(conv_text(m_['brief']))
                if not Gm.unlocked(m_, best):
                    st.button('🔒 Locked', key=f"lk_{m_['id']}", disabled=True, width='stretch')
                elif ss['mission'] == m_['id']:
                    st.button('Active', key=f"ac_{m_['id']}", disabled=True, width='stretch')
                else:
                    st.button('Start mission', key=f"st_{m_['id']}", on_click=start_mission, args=(m_['id'],), width='stretch')

    st.subheader('Achievements')
    st.markdown(''.join(f"<span class='badge {'' if k_ in ss['ach'] else 'off'}'>{ic} <b>{nm}</b> · {d_}</span>"
                        for k_, (ic, nm, d_) in Gm.ACHIEVEMENTS.items()), unsafe_allow_html=True)
    st.caption(f'Each achievement is worth {Gm.ACH_POINTS} points. Predictions earn 10 points per correct guess; debrief questions 20.')

    st.subheader('Leaderboard')
    c1, c2 = st.columns([2, 1])
    with c1:
        lb = Gm.lb_load()
        if lb:
            st.dataframe(pd.DataFrame(lb[:15]).rename(columns=dict(name='Name', score='Points', missions='Missions', stars='Stars', date='Date')),
                         hide_index=True, width='stretch')
        else:
            st.write('No scores yet. Be the first!')
        st.caption('Scores are shared by everyone using this app and reset when the app restarts.')
    with c2:
        name = st.text_input('Your name', key='player', max_chars=24)
        if st.button('Submit my score', type='primary', disabled=not name.strip()):
            Gm.lb_submit(name.strip(), total_points(), sum(1 for v in best.values() if v > 0), stars_total)
            st.toast('Score submitted!')
            st.rerun()
