# -*- coding: utf-8 -*-
# Python 3.x, SymPy + NumPy + Matplotlib

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

# =========================
# Schritt 1: Parameterdefinition
# =========================
r, Dm, Em, Dp, Ep, Rm, Rp, d31, E33, p, nu = sp.symbols(
    'r Dm Em Dp Ep Rm Rp d31 E33 p nu', real=True
)

# Annahmen
sp.assume.global_assumptions.clear()
sp.assume(r >= 0)
sp.assume(Dm > 0); sp.assume(Em > 0); sp.assume(Dp > 0); sp.assume(Ep > 0)
sp.assume(Rm > 0); sp.assume(Rp > 0)
sp.assume(Rp < Rm)
sp.assume((nu > 0) & (nu < 0.5))

# Werte (SI)
werte = {
    Rp: 3e-3,
    Rm: 3.35e-3,
    Dm: 110e-6,
    Em: 170e9,
    Dp: 190e-6,
    Ep: 66e9,
    p:  3e5,
    nu: 0.3,
    d31: -210e-12,
    E33: 0.8e6,
}

# Kreisradius-Vektor für Plots
r_lauf = np.linspace(0.0, float(werte[Rm]), 100)

# Biegesteifigkeit Membran
D = Em*Dm**3/(12*(1 - nu**2))

# =========================
# Schritt 2: Biegeline nach „Timoshenko“ (Kirchhoff-Love)
# =========================
w_timoshenko_sym = p/(64*D) * (Rm**2 - r**2)**2
w_timoshenko_num = sp.lambdify(r, sp.simplify(sp.expand(w_timoshenko_sym.subs(werte))), 'numpy')
w_timoshenko_vals_um = w_timoshenko_num(r_lauf) * 1e6  # µm

# =========================
# Schritt 3: Biegeline nach Horsch (stückweise)
# =========================
# HINWEIS: Füge hier deine beiden langen SymPy-Ausdrücke ein.
# Regeln beim Übersetzen von MATLAB nach SymPy:
#   ^  -> **
#   log(x) -> sp.log(x)
#   explizite Multiplikation verwenden: a*b, keine impliziten Produkte

# --- Region 1: w_horsch_region_1_sym = ...
w_horsch_region_1_sym = sp.sympify("0")  # <<< ERSETZEN: vollständigen Ausdruck hier einsetzen

# --- Region 2: w_horsch_region_2_sym = ...
w_horsch_region_2_sym = sp.sympify("0")  # <<< ERSETZEN: vollständigen Ausdruck hier einsetzen

# Stückweise Funktion
w_horsch_sym = sp.Piecewise(
    (w_horsch_region_1_sym, sp.StrictLessThan(r, Rp)),
    (w_horsch_region_2_sym, True)
)

# Numerische Auswertung als Funktion
w_horsch_num = sp.lambdify(r, sp.simplify(sp.expand(w_horsch_sym.subs(werte))), 'numpy')
w_horsch_vals_um = w_horsch_num(r_lauf) * 1e6  # µm

# =========================
# Schritt 4: Biegeenergie
# =========================
def axisymm_Laplace(w):
    # Lw = (1/r) d/dr ( r * dw/dr )
    return (1/r) * sp.diff(r * sp.diff(w, r), r)

Lw_T = axisymm_Laplace(w_timoshenko_sym)
integrand_T = (Lw_T**2) * r
Eb_T_sym = sp.pi * D * sp.integrate(integrand_T, (r, 0, Rm))

# Horsch
Lw_H = axisymm_Laplace(w_horsch_sym)
integrand_H = (Lw_H**2) * r
Eb_H_sym = sp.pi * D * sp.integrate(integrand_H, (r, 0, Rm))

Eb_T = float(Eb_T_sym.subs(werte))
Eb_H = float(Eb_H_sym.subs(werte))
dEb_pct = (Eb_H/Eb_T - 1.0) * 100.0

# =========================
# Schritt 5: Arbeit des Drucks
# =========================
Wd_T_sym = 2*sp.pi*p * sp.integrate(r*w_timoshenko_sym, (r, 0, Rm))
Wd_H_sym = 2*sp.pi*p * sp.integrate(r*w_horsch_sym, (r, 0, Rm))

Wd_T = float(Wd_T_sym.subs(werte))
Wd_H = float(Wd_H_sym.subs(werte))
dWd_pct = (Wd_H/Wd_T - 1.0) * 100.0

# =========================
# Schritt 6: Potenzial und Energiefreisetzungsrate
# =========================
Pi_T_sym = Eb_T_sym - Wd_T_sym
Pi_H_sym = Eb_H_sym - Wd_H_sym

a = sp.symbols('a', positive=True, real=True)

Pi_T_a = sp.simplify(Pi_T_sym.subs(Rm, a))
Pi_H_a = sp.simplify(Pi_H_sym.subs(Rm, a))

G_T_sym = -(1/(2*sp.pi*a)) * sp.diff(Pi_T_a, a)
G_H_sym = -(1/(2*sp.pi*a)) * sp.diff(Pi_H_a, a)

G_T_fun = sp.lambdify(a, sp.simplify(G_T_sym.subs(werte)), 'numpy')
G_H_fun = sp.lambdify(a, sp.simplify(G_H_sym.subs(werte)), 'numpy')

a_min = float(werte[Rm])
a_max = 3.5e-3
a_vals = np.linspace(a_min, a_max, 100)

G_T_vals = G_T_fun(a_vals)
G_H_vals = G_H_fun(a_vals)

# Werte bei a = Rm
G_T_at_Rm = float(G_T_fun(a_min))
G_H_at_Rm = float(G_H_fun(a_min))
dG_pct = (G_H_at_Rm/G_T_at_Rm - 1.0) * 100.0

print(f"Biegeenergie Timoshenko: {Eb_T:.6e} J")
print(f"Biegeenergie Horsch:     {Eb_H:.6e} J   (Δ = {dEb_pct:.2f} %)")
print(f"Druckarbeit Timoshenko:  {Wd_T:.6e} J")
print(f"Druckarbeit Horsch:      {Wd_H:.6e} J   (Δ = {dWd_pct:.2f} %)")
print(f"G_T(a=Rm): {G_T_at_Rm:.6e} J/m^2")
print(f"G_H(a=Rm): {G_H_at_Rm:.6e} J/m^2   (Δ = {dG_pct:.2f} %)")

# =========================
# Schritt 7: Plots
# =========================
# Deflection
plt.figure()
plt.plot(r_lauf*1e3, w_timoshenko_vals_um, linewidth=2, label='Timoshenko/Kirchhoff')
plt.plot(r_lauf*1e3, w_horsch_vals_um, linewidth=2, label='Horsch')
plt.xlabel('r [mm]'); plt.ylabel('w [µm]')
plt.grid(True); plt.legend(); plt.title('Biegelinien')
plt.tight_layout()

# Energy release rate
plt.figure()
plt.plot(a_vals*1e3, G_T_vals, linewidth=2, label='Timoshenko/Kirchhoff')
plt.plot(a_vals*1e3, G_H_vals, linewidth=2, label='Horsch')
plt.xlabel('Risslänge a [mm]'); plt.ylabel('G [J/m²]')
plt.grid(True); plt.legend(); plt.title('Energiefreisetzungsrate G(a)')
plt.tight_layout()
plt.show()
