"""Solid rocket motor + nozzle model (Python port of SRM_MASTER.m, AME 310).

Equations (same as class notes):
  SSSF energy:     h1 + V1^2/2 = h2 + V2^2/2,   h = cp*T
  continuity:      mdot = V*A/v
  ideal gas:       P*v = R*T
  expansion:       P*v^k = const  ->  T2/T1 = (P2/P1)^((k-1)/k)
  transient mass:  dm/dt = mdot_in - mdot_out   (chamber)
"""
import math
import numpy as np
from matplotlib.path import Path
from scipy.integrate import solve_ivp
from scipy.optimize import fminbound

G0 = 9.81

NAMES = ['Tubular (circular core)', 'Cross (4-slot)', 'Star',
         'Slotted wagon wheel', 'I-slot (dog-bone)', 'Rod and tube']
LABELS = [['Core diameter [mm]'],
          ['Slot width [mm]', 'Tip-to-tip span [mm]'],
          ['Number of points [-]', 'Tip radius [mm]', 'Valley radius [mm]'],
          ['Centre core diameter [mm]', 'Number of slots [-]', 'Slot width [mm]', 'Slot tip radius [mm]'],
          ['Slot width [mm]', 'Slot height [mm]', 'End-bar length [mm]', 'End-bar thickness [mm]'],
          ['Tube inner diameter [mm]', 'Rod diameter [mm]']]
DEFAULT_DIMS = [[25], [6, 60], [8, 22, 10], [14, 12, 3, 24], [6, 44, 30, 6], [50, 25]]
KIND = ['progressive', 'regressive', 'neutral', 'dual-thrust', 'regressive', 'neutral']


def default_inputs(gtype=1):
    """Example values for a small sugar-type motor. Replace with real propellant data."""
    return dict(grainType=gtype, grainDims=list(DEFAULT_DIMS[gtype - 1]),
                Isp=150.0, r=7.0, rho=1750.0, Pc=5.0, D=75.0, L=300.0,
                Pa=101.325, k=1.13, M=40.0, convHalfAngle=30.0, divHalfAngle=15.0,
                Vfree=20.0, gridN=301)


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def check_inputs(u):
    for n in ['D', 'L', 'Isp', 'r', 'rho', 'Pc']:
        v = u[n]
        need(np.isfinite(v) and v > 0, f'Input "{n}" has to be a positive number.')
    need(u['k'] > 1, 'k = cp/cv has to be greater than 1.')
    need(u['Pc'] * 1e3 > u['Pa'], 'Chamber pressure has to be above ambient.')
    need(all(np.isfinite(v) and v > 0 for v in u['grainDims']),
         'Grain dimensions have to be positive numbers.')


# ---------------- grain shapes ----------------

def circ(r):
    th = np.linspace(0, 2 * np.pi, 241)[:-1]
    return np.column_stack([r * np.cos(th), r * np.sin(th)])


def rect(cx, cy, length, wid, ang):
    c = np.array([[-length / 2, -wid / 2], [length / 2, -wid / 2],
                  [length / 2, wid / 2], [-length / 2, wid / 2]])
    Rm = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    return c @ Rm.T + [cx, cy]


def grain_geometry(gtype, dims, D, si=True):
    """Starting port as polygons (polys joined, holes cut back out). In m if si else mm."""
    R = D / 2
    polys, holes = [], []
    if gtype == 1:
        rc = dims[0] / 2
        need(rc < R, 'Core diameter has to be smaller than the grain diameter.')
        polys = [circ(rc)]
    elif gtype == 2:
        ws, span = dims[:2]
        need(span < D, 'Cross span has to be smaller than the grain diameter.')
        need(ws < span, 'Slot width has to be smaller than the span.')
        polys = [rect(0, 0, span, ws, 0), rect(0, 0, span, ws, np.pi / 2)]
    elif gtype == 3:
        n, ro, ri = round(dims[0]), dims[1], dims[2]
        need(n >= 3, 'A star needs at least 3 points.')
        need(ri < ro < R, 'Need valley radius < tip radius < grain radius.')
        j = np.arange(2 * n)
        rr = np.where(j % 2 == 0, ro, ri)
        th = np.pi / 2 + j * np.pi / n
        polys = [np.column_stack([rr * np.cos(th), rr * np.sin(th)])]
    elif gtype == 4:
        rc, n, ws, rt = dims[0] / 2, round(dims[1]), dims[2], dims[3]
        need(n >= 1, 'Need at least one slot.')
        need(rt < R, 'Slot tip radius has to be smaller than the grain radius.')
        need(rc < rt, 'Slot tip radius has to be bigger than the core radius.')
        polys = [circ(rc)]
        for j in range(n):
            a = np.pi / 2 + 2 * np.pi * j / n
            polys.append(rect(rt / 2 * math.cos(a), rt / 2 * math.sin(a), rt, ws, a))
    elif gtype == 5:
        ws, h, wb, tb = dims[:4]
        need(tb < h / 2, 'End-bar thickness has to be less than half the slot height.')
        need(math.hypot(wb / 2, h / 2) < R, 'The I-slot does not fit in the grain.')
        yb = h / 2 - tb / 2
        polys = [rect(0, 0, h, ws, np.pi / 2), rect(0, yb, wb, tb, 0), rect(0, -yb, wb, tb, 0)]
    elif gtype == 6:
        rt, rr = dims[0] / 2, dims[1] / 2
        need(rr < rt < R, 'Need rod dia < tube inner dia < grain dia.')
        polys, holes = [circ(rt)], [circ(rr)]
    else:
        raise ValueError(f'Unknown grain type {gtype}.')
    s = 1e-3 if si else 1.0
    return dict(type=gtype, name=NAMES[gtype - 1],
                polys=[p * s for p in polys], holes=[p * s for p in holes])


# ---------------- grain burnback ----------------

def port_distance(X, Y, geom, mask):
    """Distance from points (X,Y)[mask] to the nearest port edge, and which start inside the port."""
    pts = np.column_stack([X[mask], Y[mask]])
    inside = np.zeros(len(pts), bool)
    for p in geom['polys']:
        inside |= Path(p).contains_points(pts)
    for p in geom['holes']:
        inside &= ~Path(p).contains_points(pts)
    d2 = np.full(len(pts), np.inf)
    x, y = pts[:, 0], pts[:, 1]
    for p in geom['polys'] + geom['holes']:
        p2 = np.roll(p, -1, axis=0)
        for (ax, ay), (bx, by) in zip(p, p2):
            vx, vy = bx - ax, by - ay
            t = np.clip(((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy), 0, 1)
            np.minimum(d2, (x - ax - t * vx) ** 2 + (y - ay - t * vy) ** 2, out=d2)
    return np.sqrt(d2), inside


def grain_burnback(geom, D, N=301):
    """Burning perimeter P(w) and port area A(w) vs web burned w.

    Every propellant grid point gets its distance d to the starting port edge.
    After burning a web w, all points with d <= w are gone, so A(w) = area with
    d <= w and P(w) = dA/dw. A smoothed step ~1.5 cells wide is used when summing.
    """
    R = D / 2 * 1e-3
    xs = np.linspace(-R, R, N)
    dx = xs[1] - xs[0]
    X, Y = np.meshgrid(xs, xs)
    inGrain = X ** 2 + Y ** 2 <= R ** 2
    dm, inside = port_distance(X, Y, geom, inGrain)
    dm[inside] = -1.0
    d = np.full(X.shape, np.nan)
    d[inGrain] = dm

    dg = dm
    dA, ep = dx ** 2, 1.5 * dx
    wmax = dg.max()
    nw = 400
    w = np.linspace(0, wmax + 2 * ep, nw)
    P = np.full(nw, np.nan)
    A = np.full(nw, np.nan)
    ok = np.where(w >= ep)[0]
    for i in ok:
        z = w[i] - dg
        mid = np.abs(z) <= ep
        zm = z[mid]
        A[i] = (np.count_nonzero(z > ep) + np.sum(0.5 * (1 + zm / ep + np.sin(np.pi * zm / ep) / np.pi))) * dA
        P[i] = np.sum(0.5 / ep * (1 + np.cos(np.pi * zm / ep))) * dA
    i1, i2 = ok[0], ok[1]
    for i in range(i1):  # extend the line back to w = 0
        P[i] = P[i1] + (P[i2] - P[i1]) / (w[i2] - w[i1]) * (w[i] - w[i1])
        A[i] = A[i1] - (w[i1] - w[i]) * (P[i] + P[i1]) / 2
    return dict(w=w, P=np.maximum(P, 0), Aport=A, wmax=wmax, Aport0=A[0],
                Aprop0=np.pi * R ** 2 - A[0], X=X, Y=Y, d=d, dx=dx, xs=xs)


# ---------------- nozzle (SSSF) ----------------

def expand(P, Pc, Tc, k, R, cp):
    """State after expanding from the chamber (Pc, Tc, V ~ 0) to pressure P."""
    T = Tc * (P / Pc) ** ((k - 1) / k)
    V = np.sqrt(2 * cp * np.maximum(Tc - T, 0))
    v = R * T / P
    return T, V, v, V / v          # G = mdot/A = V/v


def nozzle_design(inp, Abmax):
    k, R, cp, Pc, Pa = inp['k'], inp['R'], inp['cp'], inp['Pc'], inp['Pa']
    nz = {}
    nz['Ve'] = G0 * inp['Isp']
    nz['Tc'] = nz['Ve'] ** 2 / (2 * cp * (1 - (Pa / Pc) ** ((k - 1) / k)))
    # throat = where G is largest along the expansion
    nz['Pt'] = fminbound(lambda P: -expand(P, Pc, nz['Tc'], k, R, cp)[3],
                         0.1 * Pc, 0.999 * Pc, xtol=1e-9 * Pc)
    nz['PtRatio'] = nz['Pt'] / Pc
    nz['Tt'], nz['Vt'], nz['vt'], Gt = expand(nz['Pt'], Pc, nz['Tc'], k, R, cp)
    nz['Te'], Ve2, nz['ve'], Ge = expand(Pa, Pc, nz['Tc'], k, R, cp)
    rho_gas = Pc / (R * nz['Tc'])
    nz['mdotDesign'] = (inp['rho'] - rho_gas) * Abmax * inp['r']
    nz['At'] = nz['mdotDesign'] / Gt
    nz['Ae'] = nz['mdotDesign'] / Ge
    nz['Dt'] = 2 * math.sqrt(nz['At'] / math.pi)
    nz['De'] = 2 * math.sqrt(nz['Ae'] / math.pi)
    nz['eps'] = nz['Ae'] / nz['At']
    nz['Me'] = nz['Ve'] / math.sqrt(k * R * nz['Te'])
    rt, re, rch = nz['Dt'] / 2, nz['De'] / 2, inp['D'] / 2
    nz['Lconv'] = (rch - rt) / math.tan(math.radians(inp['convHalfAngle']))
    nz['Ldiv'] = (re - rt) / math.tan(math.radians(inp['divHalfAngle']))
    nz['IspCheck'] = abs(Ve2 - nz['Ve']) / nz['Ve']
    return nz


def nozzle_mdot(P, inp, nz):
    """Throat flow at chamber pressure P (throat at ambient if choked ratio drops below it)."""
    if P <= inp['Pa']:
        return 0.0
    Pt = max(nz['PtRatio'] * P, inp['Pa'])
    return nz['At'] * expand(Pt, P, nz['Tc'], inp['k'], inp['R'], inp['cp'])[3]


# ---------------- chamber (transient) ----------------

def _dense(sol, refine=4):
    t = sol.t
    tt = [t[:1]]
    for a, b in zip(t[:-1], t[1:]):
        tt.append(a + (b - a) * np.arange(1, refine + 1) / refine)
    tt = np.concatenate(tt)
    return tt, sol.sol(tt)[0]


def chamber_sim(inp, bb, nz):
    R, Tc, L, r, rho = inp['R'], nz['Tc'], inp['L'], inp['r'], inp['rho']
    tb = bb['wmax'] / r
    Ab = lambda t: np.interp(min(r * t, bb['wmax']), bb['w'], bb['P']) * L
    Vc = lambda t: np.interp(min(r * t, bb['wmax']), bb['w'], bb['Aport']) * L + inp['Vfree']
    mout = lambda P: nozzle_mdot(P, inp, nz)

    m0 = inp['Pa'] * Vc(0) / (R * Tc)
    s1 = solve_ivp(lambda t, m: [rho * Ab(t) * r - mout(m[0] * R * Tc / Vc(t))], [0, tb], [m0],
                   method='RK45', rtol=1e-6, atol=1e-9, first_step=1e-6, max_step=tb / 200,
                   dense_output=True)
    t1, m1 = _dense(s1)

    Vend = Vc(tb)
    tau = Vend / (R * Tc) * inp['Pc'] / nz['mdotDesign']
    s2 = solve_ivp(lambda t, m: [-mout(m[0] * R * Tc / Vend)], [tb, tb + 25 * tau], [m1[-1]],
                   method='RK45', rtol=1e-6, atol=1e-9, max_step=tau, dense_output=True)
    t2, m2 = _dense(s2)
    cut = np.where(m2 * R * Tc / Vend <= 1.01 * inp['Pa'])[0]
    if cut.size:
        t2, m2 = t2[:cut[0] + 1], m2[:cut[0] + 1]

    t = np.concatenate([t1, t2[1:]])
    m = np.concatenate([m1, m2[1:]])
    burning = t < tb
    sim = dict(t=t, m=m, tb=tb)
    sim['Vc'] = np.array([Vc(x) for x in t])
    sim['Pc'] = m * R * Tc / sim['Vc']
    sim['w'] = np.minimum(r * t, bb['wmax'])
    sim['Ab'] = np.array([Ab(x) if b else 0.0 for x, b in zip(t, burning)])
    sim['mgen'] = rho * r * sim['Ab']
    sim['mnoz'] = np.array([mout(p) for p in sim['Pc']])
    sim['F'] = sim['mnoz'] * G0 * inp['Isp']

    trap = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    sim['Itot'] = trap(sim['F'], t)
    sim['mprop'] = rho * bb['Aprop0'] * L
    sim['Pmax'] = sim['Pc'].max()
    sim['Fmax'] = sim['F'].max()
    sim['mdotPeak'] = sim['mnoz'].max()
    sim['mdotAvg'] = trap(sim['mnoz'][burning], t[burning]) / tb
    on = np.where(sim['F'] >= 0.1 * sim['Fmax'])[0]
    sim['tAction'] = t[on[-1]] - t[on[0]]
    sim['Favg'] = trap(sim['F'][on], t[on]) / sim['tAction']
    in_tot, out_tot = trap(sim['mgen'], t), trap(sim['mnoz'], t)
    sim['massResidual'] = abs(in_tot - out_tot - (m[-1] - m[0])) / in_tot
    sim['massGenVsGrain'] = abs(in_tot - sim['mprop']) / sim['mprop']
    return sim


# ---------------- run + checks ----------------

# Propellant presets (approximate values for learning, not design data)
PROPELLANTS = {
    'Class example (sugar-type)': dict(Isp=150.0, r=7.0, rho=1750.0, cost=8.0),
    'KNSB (sorbitol sugar)':      dict(Isp=130.0, r=7.5, rho=1800.0, cost=8.0),
    'KNDX (dextrose sugar)':      dict(Isp=125.0, r=10.0, rho=1850.0, cost=10.0),
    'APCP (composite, standard)': dict(Isp=200.0, r=8.0, rho=1750.0, cost=60.0),
    'APCP (composite, fast)':     dict(Isp=195.0, r=14.0, rho=1720.0, cost=70.0),
}


def check_limits(res, L=lambda mm: f'{mm:.1f} mm'):
    """Engineering-constraint checks. Returns dicts: level ('error' or 'warn'), title, msg.
    L formats a length given in mm (so the app can show its own units)."""
    nz, sim, bb, u = res['nz'], res['sim'], res['bb'], res['u']
    out = []
    add = lambda lvl, t, m: out.append(dict(level=lvl, title=t, msg=m))
    pa = bb['Aport0'] / nz['At']
    Pc = sim['Pmax'] / 1e6
    De, Dt, D = nz['De'] * 1e3, nz['Dt'] * 1e3, u['D']
    if pa < 1.2:
        add('error', 'Port smaller than throat',
            f'Port area is only {pa:.2f}x the throat area. The port itself would choke the flow, so the nozzle sizing is not valid.')
    elif pa < 2:
        add('warn', 'Erosive burning risk',
            f'Port area is only {pa:.2f}x the throat area. Below about 2 the fast gas in the port scours the propellant and pressure spikes.')
    if Pc > 10:
        add('error', 'Chamber pressure too high', f'{Pc:.1f} MPa is beyond what a student motor casing can safely hold (aim for under 7 MPa).')
    elif Pc > 7:
        add('warn', 'High chamber pressure', f'{Pc:.1f} MPa needs a heavy casing and a hydrostatic test. Most student motors stay under 7 MPa.')
    if De > D:
        add('warn', 'Nozzle wider than motor', f'Exit diameter {L(De)} is larger than the motor ({L(D)}). It will not fit an airframe this size.')
    if Dt < 3:
        add('warn', 'Tiny throat', f'Throat diameter {L(Dt)} is very hard to machine and easily blocked by slag.')
    if u['L'] / D > 10:
        add('warn', 'Very long, thin grain', f'Length is {u["L"] / D:.1f}x the diameter. Long grains raise erosive burning and handling risk.')
    web_frac = 2 * bb['wmax'] * 1e3 / D
    if web_frac < 0.2:
        add('warn', 'Thin web', f'Web is only {100 * web_frac:.0f}% of the radius. The burn will be short and most of the casing is empty.')
    vl = bb['Aprop0'] / (np.pi * (D / 2e3) ** 2)
    if vl < 0.5:
        add('warn', 'Low volumetric loading', f'Propellant fills only {100 * vl:.0f}% of the casing cross-section. A smaller port would carry more propellant.')
    if sim['tb'] < 0.3:
        add('warn', 'Very short burn', f'Burn time is {sim["tb"]:.2f} s. This is closer to an explosion than a motor burn.')
    if nz['Tc'] > 3800:
        add('warn', 'Chamber temperature too high', f"Required {nz['Tc']:.0f} K is too hot for a solid propellant. Check Isp, k and M.")
    elif nz['Tc'] < 1000:
        add('warn', 'Chamber temperature too low', f"Required {nz['Tc']:.0f} K is unusually low. Check Isp, k and M.")
    if sim['massResidual'] > 1e-3:
        add('warn', 'Solver accuracy', f"Mass balance is off by {100 * sim['massResidual']:.3f}%.")
    return out


def motor_class(I):
    """A = 1.26-2.5 N-s, each letter after that doubles."""
    n = max(1, math.ceil(math.log2(I / 1.25)))
    return chr(ord('A') + n - 1) if n <= 26 else '?'


def srm_run(u):
    check_inputs(u)
    inp = dict(D=u['D'] * 1e-3, L=u['L'] * 1e-3, Isp=u['Isp'], r=u['r'] * 1e-3, rho=u['rho'],
               Pc=u['Pc'] * 1e6, Pa=u['Pa'] * 1e3, k=u['k'], R=8.314 / (u['M'] * 1e-3),
               convHalfAngle=u['convHalfAngle'], divHalfAngle=u['divHalfAngle'],
               Vfree=u['Vfree'] * 1e-6)
    inp['cp'] = inp['k'] * inp['R'] / (inp['k'] - 1)
    geom = grain_geometry(u['grainType'], u['grainDims'], u['D'])
    bb = grain_burnback(geom, u['D'], int(u['gridN']))
    nz = nozzle_design(inp, bb['P'].max() * inp['L'])
    sim = chamber_sim(inp, bb, nz)
    res = dict(u=u, inp=inp, geom=geom, bb=bb, nz=nz, sim=sim)
    res['warnings'] = check_limits(res)
    return res


def run_validation():
    """All six grains with default inputs, plus textbook / exact comparisons."""
    rows, allOK, res = [], True, None
    for gtype in range(1, 7):
        res = srm_run(default_inputs(gtype))
        vals = [res['nz']['IspCheck'], res['sim']['massResidual'], res['sim']['massGenVsGrain'],
                abs(res['sim']['Pmax'] / res['inp']['Pc'] - 1)]
        c = [vals[0] < 1e-12, vals[1] < 1e-3, vals[2] < 5e-3, vals[3] < 0.01]
        rows.append(dict(name=NAMES[gtype - 1], ok=c, vals=vals))
        allOK &= all(c)

    k, Me = res['inp']['k'], res['nz']['Me']
    crit = (2 / (k + 1)) ** (k / (k - 1))
    epsBook = (1 / Me) * ((2 / (k + 1)) * (1 + (k - 1) / 2 * Me ** 2)) ** ((k + 1) / (2 * (k - 1)))
    e1 = abs(res['nz']['PtRatio'] - crit) / crit
    e2 = abs(res['nz']['eps'] - epsBook) / epsBook

    D = 75
    bb = grain_burnback(grain_geometry(1, [25], D), D, 301)
    sel = bb['w'] < bb['wmax'] - 3 * bb['dx']
    ex = 2 * np.pi * (12.5e-3 + bb['w'][sel])
    e3 = np.max(np.abs(bb['P'][sel] - ex) / ex)
    bb = grain_burnback(grain_geometry(6, [50, 25], D), D, 301)
    sel = (bb['w'] > 2 * bb['dx']) & (bb['w'] < bb['wmax'] - 3 * bb['dx'])
    ex = 2 * np.pi * (25e-3 + bb['w'][sel]) + 2 * np.pi * (12.5e-3 - bb['w'][sel])
    e4 = np.max(np.abs(bb['P'][sel] - ex) / ex)

    extra = [dict(check='Throat P ratio vs (2/(k+1))^(k/(k-1))', model=res['nz']['PtRatio'], ref=crit, err=e1, ok=e1 < 1e-4),
             dict(check='Ae/At vs area-Mach relation', model=res['nz']['eps'], ref=epsBook, err=e2, ok=e2 < 1e-4),
             dict(check='Tubular perimeter vs 2*pi*(rc+w)', model=None, ref=None, err=e3, ok=e3 < 0.005),
             dict(check='Rod-and-tube perimeter vs exact', model=None, ref=None, err=e4, ok=e4 < 0.005)]
    allOK &= all(x['ok'] for x in extra)
    return rows, extra, allOK
