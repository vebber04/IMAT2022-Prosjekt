import numpy as np
import matplotlib.pyplot as plt
import os

# Verdier
alpha_brod = 1e-7   # m^2/s
alpha_luft = 1e-8   # m^2/s
T_brod0 = 15.0      # °C
T_luft0 = 200.0     # °C
T_oven  = 200.0     # °C
target  = 60.0      # °C (midt i brødet)

# Geometri: 0.1 m luft + 0.2 m brød + 0.1 m luft = 0.4 m totalt
L = 0.4  # meter (2D-tverrsnitt: 0 <= x,y <= 0.4)

# Rutenett
Nx = Ny = 201
dx = L/(Nx-1)
dt = 0.9 * (1/(2*alpha_brod*(1/dx**2 + 1/dx**2)))  # stabilitet bruker maks alpha
rx = dt/dx**2

# Lager temperaturfelt
u = np.full((Ny, Nx), T_luft0)

x = np.linspace(0, L, Nx)
y = np.linspace(0, L, Ny)
X, Y = np.meshgrid(x, y)

#Brød i midten: 0.1 <= x,y <= 0.3
brod = (X >= 0.1) & (X <= 0.3) & (Y >= 0.1) & (Y <= 0.3)
u[brod] = T_brod0

# Stykkvis alpha-felt
alpha = np.where(brod, alpha_brod, alpha_luft)

# Randbetingelser
u[0,:] = u[-1,:] = u[:,0] = u[:,-1] = T_oven

#Plot-funksjon
out_dir = "oppgave7_plots"
os.makedirs(out_dir, exist_ok=True)

def heatplot(U, navn, t_s):
    plt.figure(figsize=(6, 3.8))
    plt.imshow(U, origin="lower", cmap="coolwarm", vmin=15, vmax=200, aspect="auto")
    plt.colorbar(label="Temperatur (°C)")
    plt.title(f"{navn} (t = {t_s/60:.1f} min)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{navn}.png"), dpi=200)
    plt.close()

#Startplot
heatplot(u, "start", 0.0)

center = (Ny//2, Nx//2)  # midt i domenet = midt i brødet
t = 0.0

# Finner sluttid (når midten av brødet når 60°C)
u_tmp = u.copy()
t_end = None
for n in range(1, 300000):
    un = u_tmp.copy()
    lap = (un[1:-1,2:] - 2*un[1:-1,1:-1] + un[1:-1,:-2] +
           un[2:,1:-1] - 2*un[1:-1,1:-1] + un[:-2,1:-1])

    u_tmp[1:-1,1:-1] = un[1:-1,1:-1] + alpha[1:-1,1:-1] * rx * lap
    u_tmp[0,:] = u_tmp[-1,:] = u_tmp[:,0] = u_tmp[:,-1] = T_oven

    t = n*dt
    if u_tmp[center] >= target:
        t_end = t
        break

t_mid = 0.5 * t_end
print(f"Midten når 60°C ved t ≈ {t_end/60:.1f} min")

# lagrer midt- og slutt-plot
u = np.full((Ny, Nx), T_luft0)
u[brod] = T_brod0
u[0,:] = u[-1,:] = u[:,0] = u[:,-1] = T_oven

saved_mid = False
for n in range(1, 300000):
    un = u.copy()
    lap = (un[1:-1,2:] - 2*un[1:-1,1:-1] + un[1:-1,:-2] +
           un[2:,1:-1] - 2*un[1:-1,1:-1] + un[:-2,1:-1])

    u[1:-1,1:-1] = un[1:-1,1:-1] + alpha[1:-1,1:-1] * rx * lap
    u[0,:] = u[-1,:] = u[:,0] = u[:,-1] = T_oven

    t = n*dt

    if (not saved_mid) and t >= t_mid:
        heatplot(u, "midtpunkt", t)
        saved_mid = True

    if u[center] >= target:
        heatplot(u, "slutt", t)
        break

print("Plot lagret i mappa:", out_dir)