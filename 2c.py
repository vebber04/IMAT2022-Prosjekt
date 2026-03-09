print('Hello World!')
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter    #pilllowwriter for å lagre GIF

# Modell- og numerikkparametere
L_left, L_right = -1000.0, 1000.0      # simuleringsområde (m)
Nx               = 1600                 # romoppløsning
x                = np.linspace(L_left, L_right, Nx)     # posisjonspunkter i intervallet [-1000, 1000]
dx               = x[1] - x[0]          # steglengde

# Noen andre parametere
v_max = 14.0     # m/s (≈ 50.4 km/t)
u_max = 0.20     # biler/m
p     = 1        # velg 1, 2 eller 5 (Høyere verdi = mer responsiv kjøring)

# 200 biler i [-1000, 0]
Ncars        = 200
interval_len = 0.0 - (-1000.0)         # = 1000 m
rho0         = Ncars / interval_len     # = 0.2 biler/m
if rho0 > u_max:
    print("Bilene overlapper! endre parameterne dine.")
    rho0 = u_max

# Tidsdiskretisering (CFL)
CFL   = 0.45
dt    = CFL * dx / v_max               # valg for Lax–Friedrichs
T_end = 70.0                           # tid som simulerers i sekunder
Nt    = int(np.ceil(T_end / dt))

# hvor ofte frames vises i animasjonen
sample_every   = max(1, Nt // 300)     # ~300 frames maks
save_animation = True                  # True: lagre. False: bare vis


# Initialtilstand u(x,0)

u = np.zeros_like(x)
mask_init = (x >= -1000.0) & (x <= 0.0)
u[mask_init] = rho0

# Fluks og Lax–Friedrichs-skjema

def v_of(u_arr):
    u_clip = np.clip(u_arr, 0.0, u_max)
    return v_max * (1.0 - (u_clip / u_max)**p)

def flux(u_arr):
    return u_arr * v_of(u_arr)

def step_lax_friedrichs(u_arr, dx, dt):
    # kopi for randbehandling
    uL = u_arr.copy()

    # venstre: ingen biler kommer
    uL[0] = 0.0
    # høyre: fri utstrømning av biler
    uL[-1] = uL[-2]

    f = flux(uL)
    unew = uL.copy()
    # Lax–Friedrichs-oppdatering for indre punkter
    unew[1:-1] = 0.5*(uL[2:] + uL[:-2]) - 0.5*(dt/dx)*(f[2:] - f[:-2])

    # grenser som gjør at vi ikke får negative tettheter eller tettheter som overstiger u_max
    np.clip(unew, 0.0, u_max, out=unew)
    return unew

# Forberede animasjonsdata snitt i [-1000,0], og u(x,t)-data for hver frame

iL = np.searchsorted(x, -1000.0, side='left')
iR = np.searchsorted(x, 0.0,      side='right')
x_sub = x[iL:iR]

times = [0.0]
mean_density = [np.trapezoid(u[iL:iR], x_sub) / (x_sub[-1] - x_sub[0])]
U_snaps = [u.copy()]
T_snaps = [0.0]

t = 0.0
for n in range(Nt):
    u = step_lax_friedrichs(u, dx, dt)
    t += dt
    if (n+1) % sample_every == 0:
        times.append(t)
        mean_density.append(np.trapezoid(u[iL:iR], x_sub) / (x_sub[-1] - x_sub[0]))
        U_snaps.append(u.copy())
        T_snaps.append(t)

times = np.array(times)
mean_density = np.array(mean_density)
U_snaps = np.array(U_snaps)  # [Nsnap, Nx]
T_snaps = np.array(T_snaps)

# Bygg animasjonen
#    Øvre akse: u(x,t) som linjeplot (viser [-1000,0] og litt foran krysset)
#    Nedre akse: snitt-tetthet i [-1000,0] over tid + markør
fig = plt.figure(figsize=(9, 6))
gs = fig.add_gridspec(2, 1, height_ratios=[2, 1], hspace=0.28)
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[1, 0])

# Øvre akse (romprofil)
line_main, = ax1.plot([], [], lw=2.0, color='tab:blue')
ax1.axvline(0.0, color='k', lw=1.0, ls='--', alpha=0.7)
ax1.set_xlim(-1000.0, 1000.0)   # vis køen + litt foran kryss
ax1.set_ylim(0.0, u_max*1.05)
ax1.set_xlabel("Posisjon x (m)")
ax1.set_ylabel("Tetthet u (biler/m)")
ax1.set_title(f"Tetthet u(x,t) – p={p}")

# Nedre akse (snitt-tetthet)
line_mean, = ax2.plot([], [], lw=2.0, color='tab:green')
point_mean, = ax2.plot([], [], 'ro')
ax2.set_xlim(0.0, T_snaps[-1])
ax2.set_ylim(0.0, max(1e-6, mean_density.max())*1.05)
ax2.set_xlabel("Tid (s)")
ax2.set_ylabel("Snitt-tetthet i [-1000,0] (biler/m)")
ax2.set_title("Gjennomsnittlig tetthet i [-1000,0]")

def init(): #intiialiseringsfunksjon for animasjonen
    # start-ramme
    u0 = U_snaps[0]
    line_main.set_data(x, u0)
    line_mean.set_data([0], [mean_density[0]])
    point_mean.set_data([0], [mean_density[0]])
    return line_main, line_mean, point_mean

def update(k):
    uk = U_snaps[k]
    tk = T_snaps[k]
    # Øvre akse
    line_main.set_data(x, uk)
    # Nedre akse
    line_mean.set_data(T_snaps[:k+1], mean_density[:k+1])
    point_mean.set_data([tk], [mean_density[k]])
    ax1.set_title(f"Tetthet u(x,t) – p={p}, t={tk:5.1f} s")
    return line_main, line_mean, point_mean

anim = FuncAnimation(fig, update, frames=len(T_snaps),
                     init_func=init, blit=True, interval=40)

# lagrer animasjonen som GIF
if save_animation:
    try:
        anim.save("oppgave_2c_trafikk.gif", writer=PillowWriter(fps=30))
        print("Lagret: oppgave_2c_trafikk.gif")
    except Exception as e:
        print("Kunne ikke lagre GIF:", e)

plt.show()