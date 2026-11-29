"""SRM simulator - Streamlit front end. Run with:  streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import srm_model as M
from hero import render_hero

st.set_page_config(page_title='SRM Simulator', page_icon='🚀', layout='wide')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif&family=Inter:wght@400;500;600&display=swap');
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"]{background:#ffffff}
html, body, [class*="css"], .stMarkdown, p, label{font-family:Inter, sans-serif}
h1{font-family:'Instrument Serif', serif !important;font-weight:400 !important;font-size:4.2rem !important;letter-spacing:-.01em;line-height:1.02 !important;padding-bottom:0 !important}
.lede{font-size:1.35rem;color:#5b6170;margin:.2rem 0 1.2rem;max-width:62ch}
[data-testid="stMetric"]{background:#fff;border:1px solid #ececea;border-radius:16px;padding:14px 18px}
[data-testid="stMetricValue"]{font-weight:600}
.block-container{padding-top:2.2rem;max-width:1400px}
</style>''', unsafe_allow_html=True)

BLUE, ORANGE, GREY, PROP = '#2a78d6', '#eb6834', '#8a8f99', '#d9d9d2'


@st.cache_data(show_spinner='Running the motor model...')
def run_model(u_items):
    return M.srm_run(dict(u_items))


@st.cache_data(show_spinner='Running all six grains...')
def validation():
    return M.run_validation()


def base_layout(fig, xt, yt, h=330):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                      hovermode='x unified', template='plotly_white')
    fig.update_xaxes(title=xt)
    fig.update_yaxes(title=yt)
    return fig


# ---------------- units ----------------
UNITS = {'in': 25.4, 'ft': 304.8, 'mm': 1.0, 'cm': 10.0, 'm': 1000.0}   # mm per unit
DEC = {'in': 3, 'ft': 4, 'mm': 2, 'cm': 3, 'm': 4}
COUNT_DIMS = {(3, 0), (4, 1)}                                          # star points, wagon-wheel slots
ss = st.session_state
ss.setdefault('unit', 'in')
ss.setdefault('_unit_prev', ss['unit'])


def convert_units():
    a = UNITS[ss['_unit_prev']] / UNITS[ss['unit']]
    for key in list(ss.keys()):
        if key in ('D', 'L', 'r') or (key.startswith('g') and '_' in key and key[1:].split('_')[0].isdigit()
                                       and (int(key[1:].split('_')[0]), int(key.split('_')[1])) not in COUNT_DIMS):
            ss[key] = ss[key] * a
        elif key == 'Vfree':
            ss[key] = ss[key] * a ** 3
    ss['_unit_prev'] = ss['unit']


def num(container, label, key, default, **kw):
    ss.setdefault(key, float(default))
    return container.number_input(label, key=key, **kw)


# ---------------- sidebar inputs ----------------
with st.sidebar:
    st.header('Motor inputs')
    st.selectbox('Length unit', list(UNITS), key='unit', on_change=convert_units,
                 format_func=lambda x: {'in': 'inches (in)', 'ft': 'feet (ft)', 'mm': 'millimetres (mm)',
                                        'cm': 'centimetres (cm)', 'm': 'metres (m)'}[x])
    U = ss['unit']
    f = UNITS[U]                       # mm per display unit
    fmt = f'%.{DEC[U]}f'
    tiny = 10 ** -(DEC[U] + 1)
    ln = lambda mm: mm / f             # mm -> display unit

    gtype = st.selectbox('Grain (port) geometry', range(1, 7), format_func=lambda i: M.NAMES[i - 1])
    d = M.default_inputs(gtype)
    st.caption(f'Usually {M.KIND[gtype - 1]} with the default sizes.')

    c1, c2 = st.columns(2)
    Isp = c1.number_input('Isp [s]', value=d['Isp'], min_value=1.0)
    r_u = num(c2, f'Burn rate [{U}/s]', 'r', ln(d['r']), min_value=tiny, format=fmt)
    rho = c1.number_input('Density [kg/m³]', value=d['rho'], min_value=1.0)
    Pc = c2.number_input('Chamber P [MPa]', value=d['Pc'], min_value=0.2)
    D_u = num(c1, f'Grain OD [{U}]', 'D', ln(d['D']), min_value=tiny, format=fmt)
    L_u = num(c2, f'Grain length [{U}]', 'L', ln(d['L']), min_value=tiny, format=fmt)

    st.subheader(f'{M.NAMES[gtype - 1]} dimensions')
    dims = []
    cols = st.columns(2)
    for i, (lab, v) in enumerate(zip(M.LABELS[gtype - 1], M.DEFAULT_DIMS[gtype - 1])):
        if (gtype, i) in COUNT_DIMS:
            dims.append(num(cols[i % 2], lab, f'g{gtype}_{i}', v, min_value=1.0, step=1.0, format='%.0f'))
        else:
            dims.append(num(cols[i % 2], lab.replace('[mm]', f'[{U}]'), f'g{gtype}_{i}', ln(v),
                            min_value=tiny, format=fmt) * f)

    with st.expander('Fixed values (exhaust, nozzle, solver)'):
        c1, c2 = st.columns(2)
        k = c1.number_input('k = cp/cv', value=d['k'], min_value=1.001, format='%.3f')
        Mm = c2.number_input('Molar mass [g/mol]', value=d['M'], min_value=1.0)
        Pa = c1.number_input('Ambient P [kPa]', value=d['Pa'], min_value=0.1)
        Vf_u = num(c2, f'Free volume [{U}³]', 'Vfree', d['Vfree'] * 1000 / f ** 3, min_value=0.0, format='%.4g')
        conv = c1.number_input('Inlet half-angle [°]', value=d['convHalfAngle'], min_value=1.0, max_value=89.0)
        div = c2.number_input('Exit half-angle [°]', value=d['divHalfAngle'], min_value=1.0, max_value=89.0)
        gridN = st.slider('Burnback grid N', 151, 501, d['gridN'], step=10)

# model runs in mm; everything shown is converted back with ln()
r, D, L = r_u * f, D_u * f, L_u * f
Vfree = Vf_u * f ** 3 / 1000
u = dict(grainType=gtype, grainDims=tuple(dims), Isp=Isp, r=r, rho=rho, Pc=Pc, D=D, L=L,
         Pa=Pa, k=k, M=Mm, convHalfAngle=conv, divHalfAngle=div, Vfree=Vfree, gridN=gridN)

# ---------------- run ----------------
st.title('Solid Motor Lab')
st.markdown('<p class="lede">Pick a grain, set the motor, and watch it burn. The nozzle is sized from your chamber pressure and Isp, then the burn is run from ignition to tail-off.</p>', unsafe_allow_html=True)

try:
    res = run_model(tuple(u.items()))
except ValueError as e:
    st.error(f'Input problem: {e}')
    st.stop()

nz, sim, bb, geom = res['nz'], res['sim'], res['bb'], res['geom']
cls = f"{M.motor_class(sim['Itot'])}{round(sim['Favg'])}"

render_hero(res, U, f, DEC[U])
st.caption('Live test stand: grain cross-section, side view (port shown as an equal-area circle), and readouts. Loops continuously.')

m = st.columns(4)
m[0].metric('Peak mass flow', f"{sim['mdotPeak']:.4f} kg/s")
m[1].metric('Average mass flow', f"{sim['mdotAvg']:.4f} kg/s")
m[2].metric('Throat diameter', f"{ln(nz['Dt'] * 1e3):.{DEC[U]}f} {U}")
m[3].metric('Exit diameter', f"{ln(nz['De'] * 1e3):.{DEC[U]}f} {U}")
m = st.columns(4)
m[0].metric('Expansion ratio Ae/At', f"{nz['eps']:.2f}")
m[1].metric('Peak chamber P', f"{sim['Pmax'] / 1e6:.2f} MPa", f"{(sim['Pmax'] / 1e6 - Pc):+.3f} vs target", delta_color='off')
m[2].metric('Total impulse', f"{sim['Itot']:.0f} N·s")
m[3].metric('Motor class', cls)

for w in res['warnings']:
    st.warning(w)

tabs = st.tabs(['Performance', 'Pressure burnback map', 'Nozzle', 'Full results', 'Validation', 'Model'])

# ---------------- performance ----------------
with tabs[0]:
    t = sim['t']
    fig = go.Figure(go.Scatter(x=t, y=sim['F'], line=dict(color=BLUE, width=2.5), fill='tozeroy',
                               fillcolor='rgba(42,120,214,.1)', name='Thrust'))
    fig.add_vline(x=sim['tb'], line_dash='dot', line_color=GREY, annotation_text='web gone')
    st.subheader(f"Thrust (total impulse {sim['Itot']:.0f} N·s)")
    st.plotly_chart(base_layout(fig, 'Time [s]', 'Thrust [N]', 400), width='stretch')

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('**Mass flow rate**')
        fig = go.Figure([go.Scatter(x=t, y=sim['mgen'], line=dict(color=ORANGE, width=2), name='Generated by grain'),
                         go.Scatter(x=t, y=sim['mnoz'], line=dict(color=BLUE, width=2), name='Through nozzle')])
        base_layout(fig, 'Time [s]', 'ṁ [kg/s]')
        fig.update_layout(showlegend=True, legend=dict(orientation='h', y=-0.3))
        st.plotly_chart(fig, width='stretch')
    with c2:
        st.markdown('**Chamber pressure**')
        fig = go.Figure(go.Scatter(x=t, y=sim['Pc'] / 1e6, line=dict(color=BLUE, width=2), name='Pc'))
        fig.add_hline(y=Pc, line_dash='dash', line_color=GREY, annotation_text=f'target {Pc:g} MPa',
                      annotation_position='top left')
        base_layout(fig, 'Time [s]', 'Pc [MPa]').update_yaxes(range=[0, 1.2 * max(Pc, sim['Pmax'] / 1e6)])
        st.plotly_chart(fig, width='stretch')
    with c3:
        st.markdown('**Burning area vs web burned**')
        sel = bb['w'] <= bb['wmax'] - 1.5 * bb['dx']
        fig = go.Figure(go.Scatter(x=ln(bb['w'][sel] * 1e3), y=bb['P'][sel] * 1e3 * L / f ** 2,
                                   line=dict(color=BLUE, width=2), name='Ab'))
        base_layout(fig, f'Web burned [{U}]', f'Burning area [{U}²]').update_yaxes(rangemode='tozero')
        st.plotly_chart(fig, width='stretch')

# ---------------- pressure burnback map ----------------
with tabs[1]:
    R = ln(D / 2)
    th = np.linspace(0, 2 * np.pi, 181)
    xs_u = ln(bb['xs'] * 1e3)
    dmm = bb['d'] * 1e3
    tburn = np.where(dmm >= 0, dmm / r, np.nan)                       # time the surface reaches each point [s]
    zP = np.interp(np.nan_to_num(tburn, nan=0.0), sim['t'], sim['Pc']) / 1e6
    zP = np.where(np.isnan(tburn), np.nan, zP)
    fr = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 0.95]) * sim['tb']       # snapshot times
    wl = r * fr                                                     # web at those times [mm]
    wl_u = ln(wl)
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
        fig.update_layout(height=600, margin=dict(l=10, r=10, t=10, b=10), showlegend=False, template='plotly_white',
                          plot_bgcolor='white', paper_bgcolor='white')
        fig.update_xaxes(title=f'x [{U}]', range=[-R * 1.06, R * 1.06], showgrid=False, zeroline=False)
        fig.update_yaxes(title=f'y [{U}]', range=[-R * 1.06, R * 1.06], scaleanchor='x', showgrid=False, zeroline=False)
        st.plotly_chart(fig, width='stretch')
        st.caption(f'Orange lines are the burning surface, labelled with web burned [{U}]. White = starting port.')
    with c2:
        st.markdown('**Snapshots**')
        snap = pd.DataFrame({
            'Time [s]': fr,
            f'Web [{U}]': wl_u,
            'Pc [MPa]': np.interp(fr, sim['t'], sim['Pc']) / 1e6,
            'Thrust [N]': np.interp(fr, sim['t'], sim['F']),
            f'Burn area [{U}²]': np.interp(wl * 1e-3, bb['w'], bb['P']) * 1e3 * L / f ** 2})
        st.dataframe(snap.style.format({'Time [s]': '{:.2f}', f'Web [{U}]': f'{{:.{DEC[U]}f}}', 'Pc [MPa]': '{:.2f}',
                                        'Thrust [N]': '{:.0f}', f'Burn area [{U}²]': '{:.4g}'}),
                     hide_index=True, width='stretch')
        fig = go.Figure(go.Scatter(x=ln(sim['w'] * 1e3), y=sim['Pc'] / 1e6, line=dict(color=BLUE, width=2)))
        fig.add_trace(go.Scatter(x=wl_u, y=np.interp(fr, sim['t'], sim['Pc']) / 1e6, mode='markers',
                                 marker=dict(size=10, color=ORANGE, line=dict(color='white', width=2))))
        base_layout(fig, f'Web burned [{U}]', 'Pc [MPa]', 300).update_yaxes(rangemode='tozero')
        fig.update_layout(hovermode='closest')
        st.plotly_chart(fig, width='stretch')
        st.caption(f"Typical behaviour for this shape: {M.KIND[gtype - 1]} (at default sizes).")

# ---------------- nozzle ----------------
with tabs[2]:
    rt, re, rc = ln(nz['Dt'] / 2 * 1e3), ln(nz['De'] / 2 * 1e3), ln(D / 2)
    Lc, Ld = ln(nz['Lconv'] * 1e3), ln(nz['Ldiv'] * 1e3)
    o = ln(1.0)                                   # 1 mm in display units, for drawing offsets
    stub, wall = 0.35 * Lc + 5 * o, 3 * o
    dg = DEC[U]
    xw = [-Lc - stub, -Lc, 0, Ld]
    yw = [rc, rc, rt, re]
    st.subheader(f"Conical nozzle · Ae/At = {nz['eps']:.2f} · exit Mach {nz['Me']:.2f}")
    fig = go.Figure()
    for s in (1, -1):
        fig.add_trace(go.Scatter(x=xw + xw[::-1], y=[s * v for v in yw] + [s * (v + wall) for v in yw[::-1]],
                                 fill='toself', fillcolor=PROP, line=dict(color='#14171c', width=1), hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=[xw[0], Ld], y=[0, 0], line=dict(color=GREY, dash='dashdot', width=1), hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=[0, 0], y=[-rt, rt], line=dict(color=BLUE, width=2), hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=[Ld, Ld], y=[-re, re], line=dict(color=ORANGE, width=2), hoverinfo='skip'))
    for x, y, txt, anc in [(0, -rc - wall - 6 * o, f"Throat Dt = {2 * rt:.{dg}f} {U}", 'top'),
                           (Ld, re + wall + 4 * o, f"Exit De = {2 * re:.{dg}f} {U}", 'bottom'),
                           (-Lc / 2, rc + wall + 4 * o, f'L_conv = {Lc:.{dg}f} {U} ({conv:g}°)', 'bottom'),
                           (Ld / 2, -rc - wall - 17 * o, f'L_div = {Ld:.{dg}f} {U} ({div:g}°)', 'top')]:
        fig.add_annotation(x=x, y=y, text=txt, showarrow=False, yanchor=anc)
    base_layout(fig, f'Axial position [{U}]', f'Radius [{U}]', 420).update_layout(hovermode=False)
    fig.update_yaxes(scaleanchor='x', range=[-rc - wall - 30 * o, rc + wall + 20 * o])
    st.plotly_chart(fig, width='stretch')

    vc = res['inp']['R'] * nz['Tc'] / res['inp']['Pc']
    st.dataframe(pd.DataFrame({
        'Station': ['Chamber', 'Throat', 'Exit (P = Pa)'],
        'P [MPa]': [Pc, nz['Pt'] / 1e6, Pa / 1e3],
        'T [K]': [nz['Tc'], nz['Tt'], nz['Te']],
        'V [m/s]': [0.0, nz['Vt'], nz['Ve']],
        'v [m³/kg]': [vc, nz['vt'], nz['ve']],
        f'Diameter [{U}]': [ln(D), ln(nz['Dt'] * 1e3), ln(nz['De'] * 1e3)]}).style.format(precision=4),
        hide_index=True, width='stretch')

# ---------------- full results ----------------
with tabs[3]:
    rows = [
        ('Mass flow', 'Peak mass flow rate', f"{sim['mdotPeak']:.4f}", 'kg/s'),
        ('Mass flow', 'Average mass flow rate (ignition to burnout)', f"{sim['mdotAvg']:.4f}", 'kg/s'),
        ('Mass flow', 'Propellant mass', f"{sim['mprop']:.3f}", 'kg'),
        ('Nozzle', 'Throat diameter', f"{ln(nz['Dt'] * 1e3):.{DEC[U]}f}", U),
        ('Nozzle', 'Exit diameter', f"{ln(nz['De'] * 1e3):.{DEC[U]}f}", U),
        ('Nozzle', 'Expansion ratio Ae/At', f"{nz['eps']:.3f}", ''),
        ('Nozzle', 'Throat P, T, V', f"{nz['Pt'] / 1e6:.3f} MPa, {nz['Tt']:.0f} K, {nz['Vt']:.0f} m/s", ''),
        ('Nozzle', 'Exit P, T, V', f"{Pa / 1e3:.3f} MPa, {nz['Te']:.0f} K, {nz['Ve']:.0f} m/s", ''),
        ('Nozzle', 'Exit Mach number', f"{nz['Me']:.3f}", ''),
        ('Nozzle', f'Convergent length ({conv:g}° half-angle)', f"{ln(nz['Lconv'] * 1e3):.{DEC[U]}f}", U),
        ('Nozzle', f'Divergent length ({div:g}° half-angle)', f"{ln(nz['Ldiv'] * 1e3):.{DEC[U]}f}", U),
        ('Chamber', 'Required chamber temperature', f"{nz['Tc']:.0f}", 'K'),
        ('Chamber', f'Peak chamber pressure (input {Pc:g} MPa)', f"{sim['Pmax'] / 1e6:.3f}", 'MPa'),
        ('Chamber', 'Port area / throat area', f"{bb['Aport0'] / nz['At']:.2f}", ''),
        ('Performance', 'Burn time (web gone)', f"{sim['tb']:.3f}", 's'),
        ('Performance', 'Action time (F > 10% peak)', f"{sim['tAction']:.3f}", 's'),
        ('Performance', 'Total impulse', f"{sim['Itot']:.1f}", 'N·s'),
        ('Performance', 'Peak / average thrust', f"{sim['Fmax']:.1f} / {sim['Favg']:.1f}", 'N'),
        ('Performance', 'Motor class', cls, ''),
        ('Checks', 'Exit velocity vs g0*Isp', f"{nz['IspCheck']:.2e}", ''),
        ('Checks', 'Mass balance error', f"{sim['massResidual']:.2e}", ''),
        ('Checks', 'Gas made vs grain mass', f"{sim['massGenVsGrain']:.2e}", '')]
    df = pd.DataFrame(rows, columns=['Section', 'Quantity', 'Value', 'Unit'])
    st.dataframe(df, hide_index=True, width='stretch', height=36 * len(rows) + 40)

    ts = pd.DataFrame({'t_s': sim['t'], 'thrust_N': sim['F'], 'Pc_MPa': sim['Pc'] / 1e6,
                       'mdot_gen_kg_s': sim['mgen'], 'mdot_nozzle_kg_s': sim['mnoz'], f'web_{U}': ln(sim['w'] * 1e3)})
    c1, c2 = st.columns(2)
    c1.download_button('Download results (CSV)', df.to_csv(index=False), 'srm_results.csv', 'text/csv')
    c2.download_button('Download time series (CSV)', ts.to_csv(index=False), 'srm_time_series.csv', 'text/csv')

# ---------------- validation ----------------
with tabs[4]:
    st.write('Runs all six grains with default inputs and checks the model against textbook and exact results.')
    if st.button('Run validation', type='primary'):
        vrows, extra, allOK = validation()
        (st.success if allOK else st.error)('All checks passed.' if allOK else 'Some checks failed.')
        pf = lambda ok, v: ('PASS ' if ok else 'FAIL ') + f'{v:.1e}'
        st.dataframe(pd.DataFrame([{'Grain': x['name'],
                                    'Ve = g0*Isp': pf(x['ok'][0], x['vals'][0]),
                                    'Mass balance': pf(x['ok'][1], x['vals'][1]),
                                    'Gas made = grain mass': pf(x['ok'][2], x['vals'][2]),
                                    'Pmax within 1% of target': pf(x['ok'][3], x['vals'][3])} for x in vrows]),
                     hide_index=True, width='stretch')
        st.dataframe(pd.DataFrame([{'Check': x['check'],
                                    'Model': '' if x['model'] is None else f"{x['model']:.5f}",
                                    'Reference': '' if x['ref'] is None else f"{x['ref']:.5f}",
                                    'Error': f"{x['err']:.1e}" if x['model'] is not None else f"{100 * x['err']:.3f}%",
                                    'Result': 'PASS' if x['ok'] else 'FAIL'} for x in extra]),
                     hide_index=True, width='stretch')

# ---------------- model ----------------
with tabs[5]:
    st.markdown('**SSSF energy, chamber to any nozzle station**')
    st.latex(r'h_1 + \frac{V_1^2}{2} = h_2 + \frac{V_2^2}{2}, \qquad h = c_pT')
    st.markdown('**Continuity and ideal gas**')
    st.latex(r'\dot m = \frac{VA}{v}, \qquad Pv = RT')
    st.markdown('**Isentropic expansion**')
    st.latex(r'Pv^k = \text{const} \;\Rightarrow\; \frac{T_2}{T_1} = \left(\frac{P_2}{P_1}\right)^{(k-1)/k}')
    st.markdown('**Transient chamber mass**')
    st.latex(r'\frac{dm}{dt} = \dot m_{in} - \dot m_{out}, \quad \dot m_{in} = \rho_p A_b r, \quad P_c = \frac{mRT_c}{V_c}')
    st.markdown('''
1. **Burnback.** Grain face on an N × N grid; each propellant point gets its distance d to the starting port edge. After a web w, points with d ≤ w are gone, so A(w) is the burned area and P = dA/dw (smoothed step ~1.5 cells wide).
2. **Chamber temperature.** Ve = g0·Isp with ideal expansion to ambient: Ve²/2 = cp·Tc·(1 − (Pa/Pc)^((k−1)/k)), solved for Tc.
3. **Throat.** Where ṁ/A = V/v is largest along the expansion (found numerically).
4. **Design mass flow.** At peak burning area, ṁ = (ρp − ρgas)·Ab·r; throat and exit areas from A = ṁv/V.
5. **Burn.** dm/dt integrated with RK45 (same as ode45) from ignition to burnout, then tail-off until Pc ≈ ambient.

**Assumptions:** outer surface and grain ends inhibited; constant burn rate; chamber gas stays at Tc; F = ṁ·g0·Isp.
Default values are a small sugar-type motor; replace with real propellant data before using the results.
''')
