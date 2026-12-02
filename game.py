"""Game layer: metrics, missions, scoring, achievements, leaderboard, explanations, predictions."""
import json
import os
import time
import numpy as np

import srm_model as M

G0 = 9.81
LEVEL_BASE = {'Beginner': 100, 'Intermediate': 150, 'Advanced': 200}
CLASS_RANGES = {chr(ord('A') + i): (1.25 * 2 ** i, 1.25 * 2 ** (i + 1)) for i in range(26)}


# ---------------- metrics ----------------

def cost(u, mprop):
    """Rough build cost in $: propellant + casing (scales with length and diameter) + nozzle."""
    per_kg = M.PROPELLANTS.get(u.get('prop', ''), {}).get('cost', 15.0)
    casing = 30 + 0.08 * u['L'] * (u['D'] / 75) ** 1.5
    return per_kg * mprop + casing + 20


def _mean_between(t, F, a, b):
    m = (t >= a) & (t <= b)
    return float(np.mean(F[m])) if m.any() else float('nan')


def metrics(res):
    sim, nz, bb, u = res['sim'], res['nz'], res['bb'], res['u']
    t, F, tb = sim['t'], sim['F'], sim['tb']
    m = (t >= 0.1 * tb) & (t <= 0.9 * tb)
    Fm = F[m] if m.any() else F
    first = _mean_between(t, F, 0.1 * tb, 0.4 * tb)
    lastt = _mean_between(t, F, 0.6 * tb, 0.9 * tb)
    trend = lastt / first if first > 0 else 1.0
    neutral = float(Fm.max() / max(Fm.min(), 1e-9))
    if neutral <= 1.12:
        profile = 'neutral'
    elif trend > 1.08:
        profile = 'progressive'
    elif trend < 0.92:
        profile = 'regressive'
    else:
        profile = 'neutral-ish'
    return dict(
        Fmax=float(sim['Fmax']), Favg=float(sim['Favg']), tb=float(tb), tAction=float(sim['tAction']),
        Itot=float(sim['Itot']), mprop=float(sim['mprop']), mdotPeak=float(sim['mdotPeak']),
        mdotAvg=float(sim['mdotAvg']), Pmax=float(sim['Pmax'] / 1e6), Dt=float(nz['Dt'] * 1e3),
        De=float(nz['De'] * 1e3), eps=float(nz['eps']), Tc=float(nz['Tc']),
        port_thr=float(bb['Aport0'] / nz['At']), neutral=neutral,
        boost=_mean_between(t, F, 0.05 * tb, 0.25 * tb) / max(_mean_between(t, F, 0.5 * tb, 0.9 * tb), 1e-9),
        profile=profile, cls=M.motor_class(sim['Itot']), cost=cost(u, sim['mprop']),
        n_err=sum(w['level'] == 'error' for w in res['warnings']),
        erosive=any(w['title'] in ('Erosive burning risk', 'Port smaller than throat') for w in res['warnings']))


def time_above(res, Fth):
    t, F = res['sim']['t'], res['sim']['F']
    on = (F[1:] >= Fth) & (F[:-1] >= Fth)
    return float(np.sum(np.diff(t)[on]))


# ---------------- missions ----------------
# Lengths in mm. 'fixed' inputs are locked, 'max'/'min' bound inputs, 'grains' limits shapes,
# 'props' lists allowed propellant presets. Objectives/constraints are (label, fn(res, m) -> (ok, shown value)).

def _clamp01(x):
    return float(min(1.0, max(0.0, x)))


MISSIONS = [
    dict(id='first', level='Beginner', title='First burn',
         concept='More burning surface makes more gas each second, so more thrust.',
         brief='Your first motor only makes about 1,250 N at its peak. Make it push harder: reach 1,500 N of peak thrust. The propellant and diameter are fixed, so you can only change the grain length and the core.',
         grains=[1], props=['Class example (sugar-type)'], fixed=dict(D=75.0), max=dict(L=400.0),
         objectives=[('Peak thrust ≥ 1,500 N', lambda r, m: (m['Fmax'] >= 1500, f"{m['Fmax']:.0f} N"))],
         constraints=[],
         eff=('Use as little propellant as possible', lambda r, m: _clamp01((3.0 - m['mprop']) / (3.0 - 2.2)), lambda m: f"{m['mprop']:.2f} kg"),
         quiz=('Why did a longer grain raise the thrust?',
               ['It burns at a higher temperature', 'It has more burning surface, so more gas is made per second', 'It raises the chamber pressure target', 'It makes the nozzle bigger'], 1,
               'Mass flow = density × burning area × burn rate. A longer port has more burning area, so more gas per second and more thrust.'),
         hint='Grain length adds burning area along the whole port.'),

    dict(id='impulse', level='Beginner', title='Bigger bang',
         concept='Total impulse = propellant mass × g0 × Isp. More propellant, more impulse.',
         brief='The rocket team needs 5,000 N·s of total impulse to reach their target altitude. Reach it with a tubular grain in the 75 mm casing, without overbuilding: extra impulse beyond 5,300 N·s costs points.',
         grains=[1], props=['Class example (sugar-type)'], fixed=dict(D=75.0), max=dict(L=700.0),
         objectives=[('Total impulse ≥ 5,000 N·s', lambda r, m: (m['Itot'] >= 5000, f"{m['Itot']:.0f} N·s"))],
         constraints=[],
         eff=('Stay close to 5,000 N·s (don\'t overbuild)', lambda r, m: _clamp01((6500 - m['Itot']) / (6500 - 5300)), lambda m: f"{m['Itot']:.0f} N·s"),
         quiz=('Which change raises total impulse most directly?',
               ['A higher chamber pressure target', 'A faster burn rate', 'More propellant mass', 'A bigger nozzle cone angle'], 2,
               'With Isp fixed, every kilogram of propellant gives g0 × Isp ≈ 1,470 N·s here. Burn rate changes how fast it is delivered, not how much.'),
         hint='Impulse per kg is fixed by Isp. Work out how much propellant you need.'),

    dict(id='sustain', level='Beginner', title='1,000 N for 3 seconds',
         concept='Thrust comes from mass flow; burn time comes from web thickness ÷ burn rate.',
         brief='Design a motor that holds at least 1,000 N of thrust for at least 3 seconds. Any grain shape, casing up to 100 mm wide and 500 mm long. Use as little propellant as you can.',
         grains=[1, 2, 3, 4, 5, 6], props=['Class example (sugar-type)'], fixed={}, max=dict(D=100.0, L=500.0),
         objectives=[('Time above 1,000 N ≥ 3.0 s', lambda r, m: (time_above(r, 1000) >= 3.0, f"{time_above(r, 1000):.2f} s"))],
         constraints=[],
         eff=('Use as little propellant as possible', lambda r, m: _clamp01((4.0 - m['mprop']) / (4.0 - 3.0)), lambda m: f"{m['mprop']:.2f} kg"),
         quiz=('What mainly sets how long this motor burns?',
               ['The throat diameter', 'Web thickness divided by burn rate', 'The chamber pressure target', 'The expansion ratio'], 1,
               'The surface eats through the web at the burn rate, so burn time ≈ web / r. Thrust level is set separately by burning area.'),
         hint='A grain whose thrust stays flat wastes less propellant above the 1,000 N line.'),

    dict(id='nozzle', level='Intermediate', title='Use the nozzle you have',
         concept='Throat area sets chamber pressure: At ≈ ṁ / (Pc × const). Higher pressure → smaller throat.',
         brief='The machine shop already made a nozzle with a 12.0–12.7 mm throat. Make your motor fit it while keeping at least 2,500 N·s of impulse. The 75 × 300 mm casing is fixed and rated to 7 MPa.',
         grains=[1, 2, 3, 4, 5, 6], props=['Class example (sugar-type)'], fixed=dict(D=75.0, L=300.0), max=dict(Pc=7.0),
         objectives=[('Throat diameter 12.0–12.7 mm', lambda r, m: (12.0 <= m['Dt'] <= 12.7, f"{m['Dt']:.2f} mm")),
                     ('Total impulse ≥ 2,500 N·s', lambda r, m: (m['Itot'] >= 2500, f"{m['Itot']:.0f} N·s"))],
         constraints=[('Peak pressure ≤ 7.0 MPa (casing rating)', lambda r, m: (m['Pmax'] <= 7.0, f"{m['Pmax']:.2f} MPa"))],
         eff=('Hit the middle of the throat range (12.35 mm)', lambda r, m: _clamp01(1 - abs(m['Dt'] - 12.35) / 0.35), lambda m: f"{m['Dt']:.2f} mm"),
         quiz=('You raise the chamber pressure target. What happens to the throat?',
               ['It gets bigger', 'It gets smaller', 'It stays the same', 'It disappears'], 1,
               'For the same mass flow, denser high-pressure gas fits through a smaller hole: At ∝ ṁ / Pc.'),
         hint='Two levers: the pressure target, and the peak burning area (grain shape).'),

    dict(id='neutral', level='Intermediate', title='Flat-liner',
         concept='Constant burning area → constant (neutral) thrust.',
         brief='A camera payload needs a smooth ride: during the main burn (10–90% of burn time), the highest thrust may be at most 10% above the lowest. Keep at least 2,000 N·s.',
         grains=[1, 2, 3, 4, 5, 6], props=['Class example (sugar-type)'], fixed=dict(D=75.0), max=dict(L=400.0),
         objectives=[('Max / min thrust in main burn ≤ 1.10', lambda r, m: (m['neutral'] <= 1.10, f"{m['neutral']:.3f}")),
                     ('Total impulse ≥ 2,000 N·s', lambda r, m: (m['Itot'] >= 2000, f"{m['Itot']:.0f} N·s"))],
         constraints=[],
         eff=('Flatter is better (aim for 1.02)', lambda r, m: _clamp01((1.10 - m['neutral']) / 0.08), lambda m: f"{m['neutral']:.3f}"),
         quiz=('Why can a rod-and-tube grain burn neutrally?',
               ['The rod does not burn', 'The tube surface grows while the rod surface shrinks, so the total stays about the same', 'It has a bigger throat', 'It burns at lower pressure'], 1,
               'The outer port grows as it burns outward, the rod shrinks as it burns inward. With the right sizes the two changes cancel.'),
         hint='Look at the burning-area-vs-web graph: you want it flat.'),

    dict(id='boost', level='Intermediate', title='Boost, then sustain',
         concept='Regressive or dual-thrust grains give a hard kick off the pad, then lower thrust.',
         brief='A heavy rocket needs a strong kick to clear the launch rail, then gentler thrust. Make the early thrust (5–25% of the burn) at least 1.5× the late thrust (50–90%). Keep at least 2,000 N·s.',
         grains=[1, 2, 3, 4, 5, 6], props=['Class example (sugar-type)'], fixed=dict(D=75.0), max=dict(L=400.0),
         objectives=[('Early ÷ late thrust ≥ 1.5', lambda r, m: (m['boost'] >= 1.5, f"{m['boost']:.2f}")),
                     ('Total impulse ≥ 2,000 N·s', lambda r, m: (m['Itot'] >= 2000, f"{m['Itot']:.0f} N·s"))],
         constraints=[],
         eff=('Bigger boost (aim for 2.2×)', lambda r, m: _clamp01((m['boost'] - 1.5) / 0.7), lambda m: f"{m['boost']:.2f}×"),
         quiz=('What makes a slotted wagon-wheel grain give a boost first?',
               ['The slots add lots of burning area at the start, which burns away quickly', 'It uses a different propellant', 'Its nozzle is smaller', 'It burns from the outside in'], 0,
               'The slots add a lot of surface early. Once the slots burn out, the area drops to the smaller centre-core level.'),
         hint='Which grain shape starts with a lot of surface that disappears early?'),

    dict(id='erosive', level='Advanced', title='Keep it from eroding',
         concept='Port area must stay well above throat area (≥ 2×) or the gas scours the grain.',
         brief='Make 2,000 N of peak thrust from a 75 mm motor no longer than 450 mm, without erosive burning (port area ≥ 2× throat area) and under 7 MPa. You may pick any propellant.',
         grains=[1, 2, 3, 4, 5, 6], props=list(M.PROPELLANTS), fixed=dict(D=75.0), max=dict(L=450.0, Pc=7.0),
         objectives=[('Peak thrust ≥ 2,000 N', lambda r, m: (m['Fmax'] >= 2000, f"{m['Fmax']:.0f} N"))],
         constraints=[('Port ÷ throat area ≥ 2.0', lambda r, m: (m['port_thr'] >= 2.0, f"{m['port_thr']:.2f}")),
                      ('Peak pressure ≤ 7.0 MPa', lambda r, m: (m['Pmax'] <= 7.0, f"{m['Pmax']:.2f} MPa"))],
         eff=('More total impulse (aim for 3,500 N·s)', lambda r, m: _clamp01((m['Itot'] - 2000) / 1500), lambda m: f"{m['Itot']:.0f} N·s"),
         quiz=('Why does a small port relative to the throat cause erosive burning?',
               ['The gas in the port moves very fast and scrapes the burning surface, raising the burn rate', 'The propellant gets colder', 'The nozzle stops choking', 'It lowers the chamber pressure'], 0,
               'All the gas has to squeeze through the port. If the port is tight, the flow is fast enough to scour the surface and the burn rate (and pressure) spikes.'),
         hint='Faster, higher-Isp propellant makes more thrust from less burning area.'),

    dict(id='budget', level='Advanced', title='On a budget',
         concept='Limited resources: cheap propellant needs more mass and a bigger casing; costly propellant does more per kg.',
         brief='Your team has $150. Build a motor with at least 4,000 N·s of impulse. Propellant costs $8–70/kg; the casing costs more the longer and wider it is. Casing up to 100 × 600 mm.',
         grains=[1, 2, 3, 4, 5, 6], props=list(M.PROPELLANTS), fixed={}, max=dict(D=100.0, L=600.0, Pc=7.0),
         objectives=[('Total impulse ≥ 4,000 N·s', lambda r, m: (m['Itot'] >= 4000, f"{m['Itot']:.0f} N·s"))],
         constraints=[('Cost ≤ $150', lambda r, m: (m['cost'] <= 150, f"${m['cost']:.0f}")),
                      ('No erosive burning', lambda r, m: (not m['erosive'], 'OK' if not m['erosive'] else 'risk'))],
         eff=('Cheaper is better (aim for $100)', lambda r, m: _clamp01((150 - m['cost']) / 50), lambda m: f"${m['cost']:.0f}"),
         quiz=('Why can a lower-Isp sugar propellant win on cost here?',
               ['It burns faster', 'Its much lower price per kg outweighs needing more kg', 'It needs no casing', 'It has a higher density'], 1,
               'Impulse per kg ∝ Isp, so you need ~1.5× more sugar propellant than composite, but it costs ~1/7 as much per kg.'),
         hint='Compare $ per N·s for each propellant: cost per kg ÷ (g0 × Isp).'),

    dict(id='final', level='Advanced', title='Final exam: L-class flight motor',
         concept='Real design balances impulse, thrust, size, pressure, cost and safety at once.',
         brief='Certify a flight motor: L class (2,561–5,120 N·s), average thrust ≥ 1,000 N, at least 2.5 s action time. It must fit a 75 mm airframe (OD and nozzle exit ≤ 75 mm), be ≤ 450 mm long, stay under 6.5 MPa, avoid erosive burning and cost ≤ $200.',
         grains=[1, 2, 3, 4, 5, 6], props=list(M.PROPELLANTS), fixed={}, max=dict(D=75.0, L=450.0, Pc=6.5),
         objectives=[('L class impulse', lambda r, m: (m['cls'] == 'L', f"{m['cls']} ({m['Itot']:.0f} N·s)")),
                     ('Average thrust ≥ 1,000 N', lambda r, m: (m['Favg'] >= 1000, f"{m['Favg']:.0f} N")),
                     ('Action time ≥ 2.5 s', lambda r, m: (m['tAction'] >= 2.5, f"{m['tAction']:.2f} s"))],
         constraints=[('Nozzle exit ≤ 75 mm', lambda r, m: (m['De'] <= 75.0, f"{m['De']:.1f} mm")),
                      ('Peak pressure ≤ 6.5 MPa', lambda r, m: (m['Pmax'] <= 6.5, f"{m['Pmax']:.2f} MPa")),
                      ('No erosive burning', lambda r, m: (not m['erosive'], 'OK' if not m['erosive'] else 'risk')),
                      ('Cost ≤ $200', lambda r, m: (m['cost'] <= 200, f"${m['cost']:.0f}"))],
         eff=('Impulse per dollar (aim for 35 N·s/$)', lambda r, m: _clamp01((m['Itot'] / m['cost'] - 15) / 20), lambda m: f"{m['Itot'] / m['cost']:.1f} N·s/$"),
         quiz=('Your motor is K class and needs to reach L. Which single change is most reliable?',
               ['Raise the chamber pressure target', 'Add propellant (longer grain or smaller port)', 'Change the nozzle cone angle', 'Lower the ambient pressure'], 1,
               'Motor class is set by total impulse, and impulse ≈ propellant mass × g0 × Isp.'),
         hint='Work backwards: L class needs ≥ 2,561 N·s, so at least 2,561 ÷ (g0 × Isp) kg of propellant.'),
]
MISSION_BY_ID = {m['id']: m for m in MISSIONS}


def evaluate(mission, res):
    m = metrics(res)
    objs = [(lab, *fn(res, m)) for lab, fn in mission['objectives']]
    cons = [(lab, *fn(res, m)) for lab, fn in mission['constraints']]
    if m['n_err']:
        cons.append(('No design errors', False, f"{m['n_err']} error(s)"))
    done = all(o[1] for o in objs) and all(c[1] for c in cons)
    eff_label, eff_fn, eff_show = mission['eff']
    eff = eff_fn(res, m) if done else 0.0
    base = LEVEL_BASE[mission['level']]
    score = base + round(0.5 * base * eff) if done else 0
    stars = 0 if not done else (3 if eff >= 0.85 else 2 if eff >= 0.5 else 1)
    return dict(m=m, objs=objs, cons=cons, done=done, eff=eff, eff_label=eff_label, eff_value=eff_show(m),
                base=base, score=score, stars=stars)


def unlocked(mission, best):
    """Beginner open; Intermediate after 2 beginner wins; Advanced after 2 intermediate wins."""
    won = lambda lvl: sum(1 for x in MISSIONS if x['level'] == lvl and best.get(x['id'], 0) > 0)
    if mission['level'] == 'Beginner':
        return True
    if mission['level'] == 'Intermediate':
        return won('Beginner') >= 2
    return won('Intermediate') >= 2


# ---------------- achievements ----------------

ACHIEVEMENTS = {
    'first_fire': ('🔥', 'First fire', 'Run your first simulation'),
    'explorer': ('🧭', 'Explorer', 'Try all six grain shapes'),
    'fortune': ('🔮', 'Fortune teller', 'Make 3 correct predictions'),
    'compare': ('⚖️', 'Side by side', 'Compare two designs in Test'),
    'mission1': ('🎯', 'Mission accomplished', 'Complete your first mission'),
    'perfect': ('⭐', 'Perfectionist', 'Earn 3 stars on a mission'),
    'steady': ('📏', 'Steady hand', 'Build a motor whose thrust varies less than 5%'),
    'scholar': ('📚', 'Scholar', 'Ace the knowledge check in Learn'),
    'certified': ('🏆', 'Certified', 'Pass the final exam'),
}
ACH_POINTS = 25


# ---------------- leaderboard (file-based) ----------------

LB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'leaderboard.json')


def lb_load():
    try:
        with open(LB_FILE) as fh:
            return json.load(fh)
    except Exception:
        return []


def lb_submit(name, score, missions, stars):
    rows = [r for r in lb_load() if r['name'].lower() != name.lower() or r['score'] > score]
    if not any(r['name'].lower() == name.lower() for r in rows):
        rows.append(dict(name=name[:24], score=int(score), missions=int(missions), stars=int(stars),
                         date=time.strftime('%Y-%m-%d')))
    rows.sort(key=lambda r: -r['score'])
    try:
        with open(LB_FILE, 'w') as fh:
            json.dump(rows[:100], fh)
    except Exception:
        pass
    return rows


# ---------------- explanations ----------------

INPUT_NAMES = dict(prop='Propellant', grainType='Grain shape', grainDims='Grain dimensions', Isp='Isp', r='Burn rate',
                   rho='Propellant density', Pc='Chamber pressure target', D='Grain diameter', L='Grain length',
                   k='k (cp/cv)', M='Exhaust molar mass', Pa='Ambient pressure', convHalfAngle='Inlet cone angle',
                   divHalfAngle='Exit cone angle', Vfree='Free volume', gridN='Burnback grid')

WHY = dict(
    prop='A different propellant changes Isp, burn rate and density together, so thrust, burn time and impulse can all move.',
    grainType='The port shape decides how the burning area changes as it burns, so it reshapes the whole thrust curve.',
    grainDims='Changing the port changes how much surface burns at the start and how much propellant is left. A bigger port means more early surface but less propellant and a shorter web.',
    Isp='Isp sets exhaust speed (Ve = g0 × Isp). With the same mass flow, thrust and total impulse scale directly with Isp. A higher Isp also needs a hotter chamber.',
    r='Burn rate is how fast the surface eats into the propellant. Faster means more gas per second (more thrust) but the web is gone sooner (shorter burn). Total impulse hardly changes because the propellant mass is the same.',
    rho='Denser propellant packs more mass into the same grain: more gas per second and more total impulse.',
    Pc='This model sizes the nozzle so the peak pressure hits your target. Higher pressure means a smaller throat and a bigger expansion ratio. Thrust barely moves because the model holds Isp fixed (in a real motor, higher pressure also speeds up the burn and raises Isp a little).',
    D='A wider grain with the same port has a thicker web: a longer burn and more propellant, so more total impulse.',
    L='A longer grain adds burning surface along the whole port: more gas per second and more thrust. Burn time stays about the same because the web thickness did not change.',
    k='k changes how the gas expands, which changes the required chamber temperature and the nozzle size.',
    M='Molar mass changes the gas constant, which changes the required chamber temperature and the nozzle size.',
    Pa='Ambient pressure sets the exit pressure for ideal expansion, so it changes the expansion ratio and exit diameter.',
    convHalfAngle='Cone angles only change how long the nozzle sections are, not the performance in this model.',
    divHalfAngle='Cone angles only change how long the nozzle sections are, not the performance in this model.',
    Vfree='Extra empty volume takes longer to fill at ignition and longer to empty at tail-off.',
    gridN='A finer grid only makes the burnback calculation more precise.')

OUT_ROWS = [('Peak thrust', 'Fmax', 'N', '{:.0f}'), ('Average thrust', 'Favg', 'N', '{:.0f}'),
            ('Burn time', 'tb', 's', '{:.2f}'), ('Total impulse', 'Itot', 'N·s', '{:.0f}'),
            ('Peak mass flow', 'mdotPeak', 'kg/s', '{:.3f}'), ('Propellant mass', 'mprop', 'kg', '{:.3f}'),
            ('Peak chamber P', 'Pmax', 'MPa', '{:.2f}'), ('Throat diameter', 'Dt', 'len', None),
            ('Exit diameter', 'De', 'len', None), ('Chamber temp', 'Tc', 'K', '{:.0f}')]


def changed_inputs(u0, u1):
    keys = ['prop', 'grainType', 'grainDims', 'Isp', 'r', 'rho', 'Pc', 'D', 'L', 'k', 'M', 'Pa',
            'convHalfAngle', 'divHalfAngle', 'Vfree', 'gridN']
    out = []
    for k in keys:
        a, b = u0.get(k), u1.get(k)
        if k == 'grainDims':
            if u0.get('grainType') == u1.get('grainType') and tuple(a) != tuple(b):
                out.append(k)
        elif a != b and not (isinstance(a, float) and isinstance(b, float) and abs(a - b) <= 1e-9 * max(1, abs(a))):
            out.append(k)
    if 'prop' in out:   # the preset already explains Isp/r/rho changes
        out = [k for k in out if k not in ('Isp', 'r', 'rho')]
    return out


def explain(u0, u1, r0, r1, Lfmt):
    """Cause-and-effect between two runs. Returns (changes, deltas, lesson)."""
    m0, m1 = metrics(r0), metrics(r1)
    show = lambda k, v: (Lfmt(v) if k in ('D', 'L') else Lfmt(v) + '/s' if k == 'r' else
                         M.NAMES[v - 1] if k == 'grainType' else
                         ', '.join(f'{x:g}' for x in v) if k == 'grainDims' else f'{v:g}' if isinstance(v, (int, float)) else str(v))
    changes = []
    for k in changed_inputs(u0, u1):
        a, b = u0.get(k), u1.get(k)
        if k == 'grainDims':
            what = 'port dimensions changed'
        else:
            what = f'{show(k, a)} → {show(k, b)}'
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a and k not in ('grainType',):
                what += f' ({100 * (b - a) / a:+.0f}%)'
        changes.append(dict(name=INPUT_NAMES[k], what=what, why=WHY[k]))
    deltas = []
    for lab, key, unit, f in OUT_ROWS:
        a, b = m0[key], m1[key]
        pct = 100 * (b - a) / a if a else 0.0
        fa = Lfmt(a) if unit == 'len' else f.format(a) + ' ' + unit
        fb = Lfmt(b) if unit == 'len' else f.format(b) + ' ' + unit
        deltas.append(dict(name=lab, before=fa, after=fb, pct=pct))
    big = max(deltas, key=lambda d: abs(d['pct']))
    lesson = ''
    if changes and abs(big['pct']) >= 0.5:
        lesson = f"Biggest effect: {big['name'].lower()} {'rose' if big['pct'] > 0 else 'fell'} {abs(big['pct']):.0f}%."
    return changes, deltas, lesson


# ---------------- predictions ----------------

PRED_ITEMS = [('Peak thrust', 'Fmax'), ('Burn time', 'tb'), ('Total impulse', 'Itot')]
PRED_CHOICES = ['Goes up', 'About the same', 'Goes down']


def actual_direction(a, b, tol=0.02):
    if a == 0:
        return 'About the same'
    p = (b - a) / abs(a)
    return 'Goes up' if p > tol else 'Goes down' if p < -tol else 'About the same'


# ---------------- results summary ----------------

def class_range(c):
    lo, hi = CLASS_RANGES.get(c, (0, 0))
    return f'{lo:,.0f}–{hi:,.0f} N·s'


def summary(res, Lfmt):
    m = metrics(res)
    u, nz = res['u'], res['nz']
    grow = {'progressive': ('rises', 'grows'), 'regressive': ('falls', 'shrinks'),
            'neutral': ('stays nearly flat', 'stays nearly constant'), 'neutral-ish': ('stays fairly level', 'changes only a little')}[m['profile']]
    web = Lfmt(res['bb']['wmax'] * 1e3)
    bullets = [
        f"<b>{m['profile'].capitalize()} burn.</b> Thrust {grow[0]} because the burning surface {grow[1]} as the {res['geom']['name'].lower()} port burns outward.",
        f"<b>Total impulse {m['Itot']:,.0f} N·s → class {m['cls']}</b> ({class_range(m['cls'])}). Each letter doubles the impulse.",
        f"<b>Burn time {m['tb']:.2f} s</b> = web {web} ÷ burn rate {Lfmt(u['r'])}/s.",
        f"<b>Each kg of propellant gave {m['Itot'] / m['mprop']:,.0f} N·s</b> (≈ g0 × Isp = {G0 * u['Isp']:,.0f}). More impulse needs more propellant or a better propellant.",
        f"<b>The gas hits Mach 1 at the {Lfmt(m['Dt'])} throat</b> and leaves at Mach {nz['Me']:.2f} ({nz['Ve']:.0f} m/s).",
    ]
    return dict(
        headline=f"Burn complete: {m['cls']}{round(m['Favg'])} motor",
        sub=f"{res['geom']['name']} grain · {m['profile']} thrust · {m['mprop']:.2f} kg of propellant",
        stats=[('Total impulse', f"{m['Itot']:,.0f} N·s"), ('Peak thrust', f"{m['Fmax']:,.0f} N"),
               ('Burn time', f"{m['tb']:.2f} s"), ('Peak mass flow', f"{m['mdotPeak']:.3f} kg/s")],
        bullets=bullets)
