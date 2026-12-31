#!/usr/bin/env python3
"""Writes tests/quantities/pint_formulas.tsv: textbook formulas and whether
their dimensions agree, judged by pint.  Each formula stands there as printed,
and once more with one symbol of its right side squared, which is wrong except
where all symbols are numbers (Snell's law).  pint decides in every case.
tests/quantities/check.rs compares `check_formulas` with the table.

    pip install pint==0.26
    python3 scripts/gen_pint_formulas.py > tests/quantities/pint_formulas.tsv

A row: the symbols with their dimensions in half steps (length, mass, time,
current, temperature, amount, luminous intensity), the formula, the verdict.
"""
import math, random, re, sys
import pint
u = pint.UnitRegistry()
R = random.Random(5)
T = r"""
F = m*a | F:N m:kg a:m/s^2
E = m*v^2/2 | E:J m:kg v:m/s
E = m*g*h + m*v^2/2 | E:J m:kg v:m/s g:m/s^2 h:m
T = 2*pi*sqrt(l/g) | T:s l:m g:m/s^2
T = 2*pi*sqrt(m/k) | T:s m:kg k:N/m
v^2 = v0^2 + 2*a*(x - x0) | v:m/s v0:m/s a:m/s^2 x:m x0:m
x = x0 + v0*t + a*t^2/2 | x:m x0:m v0:m/s t:s a:m/s^2
F = G*m1*m2/r^2 | F:N G:m^3/kg/s^2 m1:kg m2:kg r:m
T^2 = 4*pi^2*r^3/(G*M) | T:s r:m G:m^3/kg/s^2 M:kg
v = sqrt(2*G*M/r) | v:m/s G:m^3/kg/s^2 M:kg r:m
F = m*v^2/r | F:N m:kg v:m/s r:m
P = F*v | P:W F:N v:m/s
P = tau*w | P:W tau:N*m w:1/s
tau = J*alpha | tau:N*m J:kg*m^2 alpha:1/s^2
L = J*w | L:J*s J:kg*m^2 w:1/s
E = J*w^2/2 | E:J J:kg*m^2 w:1/s
p + rho*v^2/2 + rho*g*h = p0 | p:Pa rho:kg/m^3 v:m/s g:m/s^2 h:m p0:Pa
Q = pi*r^4*dp/(8*eta*l) | Q:m^3/s r:m dp:Pa eta:Pa*s l:m
F = 6*pi*eta*r*v | F:N eta:Pa*s r:m v:m/s
F = rho*v^2*A*cd/2 | F:N rho:kg/m^3 v:m/s A:m^2 cd:1
Re = rho*v*d/eta | Re:1 rho:kg/m^3 v:m/s d:m eta:Pa*s
v = sqrt(g*lam/(2*pi)*tanh(2*pi*d/lam)) | v:m/s g:m/s^2 lam:m d:m
w^2 = g*k + sigma*k^3/rho | w:1/s g:m/s^2 k:1/m sigma:N/m rho:kg/m^3
p = 2*sigma/r | p:Pa sigma:N/m r:m
h = 2*sigma*cos(theta)/(rho*g*r) | h:m sigma:N/m theta:1 rho:kg/m^3 g:m/s^2 r:m
v = sqrt(K/rho) | v:m/s K:Pa rho:kg/m^3
v = sqrt(gamma*R*T/M) | v:m/s gamma:1 R:J/mol/K T:K M:kg/mol
p*V = n*R*T | p:Pa V:m^3 n:mol R:J/mol/K T:K
(p + a*n^2/V^2)*(V - n*b) = n*R*T | p:Pa V:m^3 n:mol R:J/mol/K T:K a:Pa*m^6/mol^2 b:m^3/mol
Q = m*c*dT | Q:J m:kg c:J/kg/K dT:K
P = sigma*A*T^4 | P:W sigma:W/m^2/K^4 A:m^2 T:K
P = k*A*dT/d | P:W k:W/m/K A:m^2 dT:K d:m
eta = 1 - Tc/Th | eta:1 Tc:K Th:K
S = k*ln(W) | S:J/K k:J/K W:1
dS = n*cv*ln(T2/T1) + n*R*ln(V2/V1) | dS:J/K n:mol cv:J/mol/K R:J/mol/K T1:K T2:K V1:m^3 V2:m^3
v = sqrt(3*k*T/m) | v:m/s k:J/K T:K m:kg
f = 4*pi*(m/(2*pi*k*T))^(3/2)*v^2*exp(-m*v^2/(2*k*T)) | f:s/m m:kg k:J/K T:K v:m/s
k = A*exp(-Ea/(R*T)) | k:1/s A:1/s Ea:J/mol R:J/mol/K T:K
U = R*i | U:V R:ohm i:A
P = i^2*R | P:W i:A R:ohm
P = U^2/R | P:W U:V R:ohm
q = C*U*(1 - exp(-t/(R*C))) | q:C C:F U:V t:s R:ohm
i = U/R*exp(-t*R/L) | i:A U:V R:ohm t:s L:H
f = 1/(2*pi*sqrt(L*C)) | f:Hz L:H C:F
Z = sqrt(R^2 + (w*L - 1/(w*C))^2) | Z:ohm R:ohm w:1/s L:H C:F
W = C*U^2/2 | W:J C:F U:V
W = L*i^2/2 | W:J L:H i:A
F = q1*q2/(4*pi*e0*r^2) | F:N q1:C q2:C e0:F/m r:m
Ef = q/(4*pi*e0*r^2) | Ef:V/m q:C e0:F/m r:m
C = e0*er*A/d | C:F e0:F/m er:1 A:m^2 d:m
B = mu0*i/(2*pi*r) | B:T mu0:H/m i:A r:m
B = mu0*N*i/l | B:T mu0:H/m N:1 i:A l:m
F = q*v*B | F:N q:C v:m/s B:T
r = m*v/(q*B) | r:m m:kg v:m/s q:C B:T
c = 1/sqrt(e0*mu0) | c:m/s e0:F/m mu0:H/m
S = Ef*B/mu0 | S:W/m^2 Ef:V/m B:T mu0:H/m
u = e0*Ef^2/2 + B^2/(2*mu0) | u:J/m^3 e0:F/m Ef:V/m B:T mu0:H/m
delta = sqrt(2*rho/(w*mu)) | delta:m rho:ohm*m w:1/s mu:H/m
Un = sqrt(4*k*T*R*df) | Un:V k:J/K T:K R:ohm df:Hz
E = h*f | E:J h:J*s f:Hz
E = h*c/lam | E:J h:J*s c:m/s lam:m
lam = h/(m*v) | lam:m h:J*s m:kg v:m/s
Ek = h*f - W | Ek:J h:J*s f:Hz W:J
a0 = 4*pi*e0*hb^2/(m*q^2) | a0:m e0:F/m hb:J*s m:kg q:C
En = -m*q^4/(8*e0^2*h^2*n^2) | En:J m:kg q:C e0:F/m h:J*s n:1
alpha = q^2/(4*pi*e0*hb*c) | alpha:1 q:C e0:F/m hb:J*s c:m/s
E = sqrt(p^2*c^2 + m^2*c^4) | E:J p:kg*m/s c:m/s m:kg
g = 1/sqrt(1 - v^2/c^2) | g:1 v:m/s c:m/s
t = t0/sqrt(1 - v^2/c^2) | t:s t0:s v:m/s c:m/s
rs = 2*G*M/c^2 | rs:m G:m^3/kg/s^2 M:kg c:m/s
Th = hb*c^3/(8*pi*G*M*k) | Th:K hb:J*s c:m/s G:m^3/kg/s^2 M:kg k:J/K
lp = sqrt(hb*G/c^3) | lp:m hb:J*s G:m^3/kg/s^2 c:m/s
B = 2*h*f^3/c^2/(exp(h*f/(k*T)) - 1) | B:J/m^2 h:J*s f:Hz c:m/s k:J/K T:K
lam = b/T | lam:m b:m*K T:K
dl = h/(m*c)*(1 - cos(theta)) | dl:m h:J*s m:kg c:m/s theta:1
N = N0*exp(-t*ln(2)/th) | N:1 N0:1 t:s th:s
A = lam*N | A:Bq lam:1/s N:1
n1*sin(a1) = n2*sin(a2) | n1:1 a1:1 n2:1 a2:1
1/f = 1/a + 1/b | f:m a:m b:m
1/f = (n - 1)*(1/r1 - 1/r2) | f:m n:1 r1:m r2:m
theta = 1.22*lam/d | theta:1 lam:m d:m
f = f0*(c + v)/(c - w) | f:Hz f0:Hz c:m/s v:m/s w:m/s
I = P/(4*pi*r^2) | I:W/m^2 P:W r:m
s = F/A | s:Pa F:N A:m^2
dl = F*l/(E*A) | dl:m F:N l:m E:Pa A:m^2
w = F*l^3/(48*E*I) | w:m F:N l:m E:Pa I:m^4
F = pi^2*E*I/(K*l)^2 | F:N E:Pa I:m^4 K:1 l:m
s = M*y/I | s:Pa M:N*m y:m I:m^4
KI = Y*s*sqrt(pi*a) | KI:Pa*m^(1/2) Y:1 s:Pa a:m
Gc = KI^2/E | Gc:J/m^2 KI:Pa*m^(1/2) E:Pa
s = sy + k/sqrt(d) | s:Pa sy:Pa k:Pa*m^(1/2) d:m
f = sqrt(T/mu)/(2*l) | f:Hz T:N mu:kg/m l:m
v = ve*ln(m0/m1) - g*t | v:m/s ve:m/s m0:kg m1:kg g:m/s^2 t:s
F = mu*Fn | F:N mu:1 Fn:N
F1 = F2*exp(mu*theta) | F1:N F2:N mu:1 theta:1
v = C*sqrt(r*s) | v:m/s C:m^(1/2)/s r:m s:1
hf = f*l*v^2/(2*g*d) | hf:m f:1 l:m v:m/s g:m/s^2 d:m
Q = A*sqrt(2*g*h) | Q:m^3/s A:m^2 g:m/s^2 h:m
Nu = h*l/k | Nu:1 h:W/m^2/K l:m k:W/m/K
Gr = g*b*dT*l^3/nu^2 | Gr:1 g:m/s^2 b:1/K dT:K l:m nu:m^2/s
x = sqrt(2*D*t) | x:m D:m^2/s t:s
D = k*T/(6*pi*eta*r) | D:m^2/s k:J/K T:K eta:Pa*s r:m
j = D*(c1 - c2)/d | j:mol/m^2/s D:m^2/s c1:mol/m^3 c2:mol/m^3 d:m
Pi = c*R*T | Pi:Pa c:mol/m^3 R:J/mol/K T:K
U = U0 - R*T/(z*Fa)*ln(Q) | U:V U0:V R:J/mol/K T:K z:1 Fa:C/mol Q:1
dG = dH - T*dS | dG:J/mol dH:J/mol T:K dS:J/mol/K
v = vm*c/(Km + c) | v:mol/m^3/s vm:mol/m^3/s c:mol/m^3 Km:mol/m^3
ld = sqrt(e0*er*k*T/(2*n*q^2)) | ld:m e0:F/m er:1 k:J/K T:K n:1/m^3 q:C
wp = sqrt(n*q^2/(e0*m)) | wp:1/s n:1/m^3 q:C e0:F/m m:kg
R = rho*l/A | R:ohm rho:ohm*m l:m A:m^2
i = i0*(exp(q*U/(n*k*T)) - 1) | i:A i0:A q:C U:V n:1 k:J/K T:K
UH = i*B/(n*q*d) | UH:V i:A B:T n:1/m^3 q:C d:m
E = I/r^2 | E:lx I:cd r:m
x = A*exp(-c*t/(2*m))*cos(w*t + phi) | x:m A:m c:kg/s t:s m:kg w:1/s phi:1
A = (F/m)/sqrt((w0^2 - w^2)^2 + (c*w/m)^2) | A:m F:N m:kg w0:1/s w:1/s c:kg/s
theta = atan2(y, x) | theta:1 y:m x:m
d = sqrt(x^2 + y^2) | d:m x:m y:m
T2 = T1*(p2/p1)^((g - 1)/g) | T1:K T2:K p1:Pa p2:Pa g:1
"""
ORDER = ["[length]","[mass]","[time]","[current]","[temperature]","[substance]","[luminosity]"]
def dims(unit):
    q = u.Quantity(1, "" if unit == "1" else unit.replace("^", "**").replace("Hz", "1/s").replace("Bq", "1/s").replace("lx", "cd/m**2"))
    d = dict(q.dimensionality)
    half = [2*d.pop(k, 0) for k in ORDER]
    assert not d and all(abs(x - round(x)) < 1e-12 for x in half), (unit, d, half)
    return q, [round(x) for x in half]
def number(f):
    def g(*a):
        a = [x.to("").magnitude if hasattr(x, "to") else x for x in a]
        return u.Quantity(f(*a), "")
    return g
def atan2(y, x): return u.Quantity(math.atan2(y.to(x.units).magnitude, x.magnitude), "")
FN = {n: number(getattr(math, n)) for n in ("sin","cos","exp","tanh")}
FN["ln"] = number(math.log); FN["atan2"] = atan2; FN["pi"] = math.pi
FN["sqrt"] = lambda x: (x if hasattr(x, "to") else u.Quantity(x, "")) ** 0.5
def judge(formula, syms):
    """pint's verdict: evaluate with values near 1, and compare the dimensions of the sides."""
    for attempt in range(60):
        env = {s: q * R.uniform(0.2, 0.8) for s, (q, _) in syms.items()}
        try:
            l, r = [eval(side.replace("^", "**").replace("(1/2)", "0.5"), {**FN, **env}) for side in formula.split(" = ")]
            l, r = [x if hasattr(x, "to") else u.Quantity(x, "") for x in (l, r)]
            dl, dr = [{k: v for k, v in dict(x.to_base_units().dimensionality).items() if abs(v) > 1e-9} for x in (l, r)]
            return "ok" if dl.keys() == dr.keys() and all(abs(dl[k]-dr[k]) < 1e-9 for k in dl) else "bad"
        except (pint.DimensionalityError,): return "bad"
        except (ValueError, OverflowError, ZeroDivisionError): continue   # a root or logarithm of a negative number
    return "novalue"
out = sys.stdout
print(f"# Written by scripts/gen_pint_formulas.py with pint {pint.__version__}; do not edit.")
for line in T.strip().splitlines():
    formula, table = line.split(" | ")
    syms = {s.split(":")[0]: dims(s.split(":", 1)[1]) for s in table.split()}
    lhs, rhs = formula.split(" = ")
    names = [s for s, (_, d) in syms.items() if any(d) and re.search(r"\b%s\b" % s, rhs)] or [s for s in syms if re.search(r"\b%s\b" % s, rhs)]
    s = R.choice(names)
    broken = lhs + " = " + re.sub(r"\b%s\b" % s, "(%s*%s)" % (s, s), rhs, count=1)
    for f in (formula, broken):
        v = judge(f, syms)
        out.write(",".join("%s=%s" % (k, " ".join(map(str, d))) for k, (_, d) in syms.items()) + "\t" + f + "\t" + v + "\n")
