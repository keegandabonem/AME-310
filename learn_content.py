"""Text for the Learn section and the graph explainers."""

STEPS = [
    ('1. Ignite', 'An igniter heats the inside surface of the hollow propellant grain until it catches fire.'),
    ('2. Make gas', 'The burning propellant turns into hot gas. The more surface that is burning, the more gas per second.'),
    ('3. Build pressure', 'The gas is trapped in the chamber except for one small hole, the nozzle throat, so pressure builds up.'),
    ('4. Accelerate', 'The nozzle squeezes the gas to the speed of sound at the throat, then lets it expand to supersonic speed. Throwing that mass backward pushes the rocket forward.'),
]

# (term, plain English, LaTeX or '', key into live values, try-it tip)
GLOSSARY = [
    ('Thrust', 'The force that pushes the rocket forward, in newtons (N). It is how hard the exhaust jet pushes back on the motor.',
     r'F = \dot m \, V_e = \dot m \, g_0 \, I_{sp}', 'thrust', 'Make the grain longer: more burning surface means more gas per second, so more thrust.'),
    ('Mass flow rate', 'How many kilograms of gas leave the nozzle every second. It is set by how much propellant is burning right now.',
     r'\dot m = \rho_p \, A_b \, r', 'mdot', 'Raise the burn rate: the same surface makes gas faster.'),
    ('Chamber pressure', 'How hard the hot gas pushes on the inside of the motor. It must be high enough for the nozzle to work well, but low enough for the casing to survive.',
     r'P_c = \frac{m R T_c}{V_c}', 'pc', 'Raise the pressure target and watch the throat get smaller.'),
    ('Specific impulse (Isp)', 'How efficient the propellant is: seconds of 1 N of thrust per newton of propellant weight. Higher Isp means faster exhaust and more push per kilogram.',
     r'V_e = g_0 \, I_{sp}', 'isp', 'Switch to the APCP (composite) propellant: higher Isp, more impulse from the same grain.'),
    ('Burn rate', 'How fast the burning surface moves into the propellant, in length per second. It sets how quickly the web is used up.',
     r't_{burn} \approx \frac{\text{web}}{r}', 'r', 'Double the burn rate: thrust roughly doubles and the burn time halves.'),
    ('Grain, port and web', 'The grain is the solid propellant block. The port is the hollow channel down its middle where it burns. The web is the thickness of propellant the flame has to burn through.',
     '', 'web', 'Make the core diameter smaller: thicker web, longer burn.'),
    ('Burning area', 'The total area of propellant surface that is on fire. Thrust follows this area: if it grows the thrust rises (progressive), if it shrinks the thrust falls (regressive), if it stays the same the thrust is flat (neutral).',
     r'A_b = \text{perimeter} \times L', 'ab', 'Compare the tubular and rod-and-tube grains on the burning-area graph.'),
    ('Total impulse and motor class', 'Thrust added up over the whole burn (area under the thrust curve), in N·s. It decides how high the rocket can go. Motor classes A, B, C... each double the impulse of the one before.',
     r'I = \int F\,dt \approx m_{prop} \, g_0 \, I_{sp}', 'impulse', 'Add propellant until you move up one class letter.'),
    ('Throat', 'The narrowest point of the nozzle. The gas reaches exactly the speed of sound here (Mach 1). Its size controls the chamber pressure.',
     r'A_t = \frac{\dot m}{(\rho V)_{throat}}', 'throat', 'Click the throat label on the motor diagram.'),
    ('Expansion ratio and exit Mach', 'The exit area divided by the throat area. Past the throat a widening nozzle makes supersonic gas go even faster, until it reaches the outside air pressure.',
     r'\varepsilon = A_e / A_t', 'eps', 'Raise the chamber pressure: the gas has more room to expand, so the expansion ratio rises.'),
    ('Erosive burning', 'If the port is too small compared to the throat, the gas rushes through the port so fast that it scrapes the burning surface, the burn rate jumps and pressure can spike. Keep port area at least 2× the throat area.',
     r'\frac{A_{port}}{A_t} \geq 2', 'port', 'Shrink the core diameter until the erosive-burning warning appears.'),
    ('Chamber temperature', 'How hot the gas in the chamber must be to reach your Isp. Real solid propellants are about 1,600–3,600 K.',
     r'\tfrac{1}{2}V_e^2 = c_p T_c \left[1 - (P_a/P_c)^{(k-1)/k}\right]', 'tc', 'Raise Isp and see the required chamber temperature climb.'),
]

QUIZ = [
    ('Which change makes a motor produce more thrust right away?',
     ['A thicker web', 'More burning surface', 'A lower chamber pressure', 'A longer nozzle'], 1),
    ('What decides how long a motor burns?',
     ['Web thickness ÷ burn rate', 'Throat size', 'Nozzle cone angle', 'Ambient pressure'], 0),
    ('A thrust curve that rises during the burn is called...',
     ['Neutral', 'Regressive', 'Progressive', 'Erosive'], 2),
    ('Where does the gas reach Mach 1?',
     ['In the chamber', 'At the nozzle exit', 'At the throat', 'In the plume'], 2),
    ('Total impulse is best described as...',
     ['Peak thrust', 'Thrust × burn time (area under the thrust curve)', 'Chamber pressure × throat area', 'Mass flow ÷ Isp'], 1),
]

GRAPH_HELP = {
    'thrust': "**What it shows:** how hard the motor pushes at each moment. **Why it has this shape:** thrust = mass flow × exhaust speed, and mass flow follows the burning area, so the curve has the same shape as the burning-area graph. **Area under the curve** (shaded) is the total impulse, which decides how high a rocket goes. The dashed line is the average thrust.",
    'mdot': "**What it shows:** gas made by the burning grain (orange) and gas leaving through the nozzle (blue), in kg/s. **Why they differ:** at ignition the chamber has to fill up first, so less gas leaves than is made. At burnout no gas is made, but the leftover gas keeps flowing out (tail-off). In between they match: the chamber is balanced.",
    'pc': "**What it shows:** the pressure inside the motor. **Why it matters:** the casing has to hold this pressure, and the nozzle needs it to accelerate the gas. The nozzle in this simulator is sized so the peak pressure lands on your target (dashed line). Pressure follows the burning area: more surface, more gas, higher pressure.",
    'ab': "**What it shows:** how much propellant surface is on fire as the flame eats through the web. **Why it matters:** this is the grain's fingerprint. Rising = progressive (thrust grows), falling = regressive (thrust drops), flat = neutral (steady thrust). Changing the port shape is how engineers shape a thrust curve.",
}
