import numpy as np
import matplotlib.pyplot as plt
import os

#Verdier
alpha = 1e-7      # m^2/s (brødskorpe)
T0 = 15.0         # °C (start)
T_oven = 200.0    # °C (randtemperatur)
target = 60.0     # °C (vi vil finne når midten når dette)

# Geometri (rektangel)
Lx, Ly = 0.10, 0.06   # meter

#Rutenett
Nx, Ny = 101, 61
dx = Lx/(Nx-1)
dy = Ly/(Ny-1)

#Tidssteg (stabilitet for eksplisitt 2D)
dt_max = 1/(2*alpha*(1/dx**2 + 1/dy**2))
dt = 0.9*dt_max
rx = alpha*dt/dx**2
ry = alpha*dt/dy**2
print("dt =", dt, "s,  rx+ry =", rx+ry)

# Starttemperatur + randbetingelser
u = np.full((Ny, Nx), T0)
u[0,:] = u[-1,:] = u[:,0] = u[:,-1] = T_oven

# Plot-funksjon
out_dir = "heat2d_brod"
os.makedirs(out_dir, exist_ok=True)

def heatplot(U, title, filename):
    plt.figure(figsize=(6, 3.8))
    plt.imshow(U, origin="lower", extent=[0, Lx, 0, Ly],
               aspect="auto", cmap="coolwarm", vmin=15, vmax=200)
    plt.colorbar(label="Temperatur (°C)")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, filename), dpi=200)
    plt.close()

#Tidspunkter vi vil lagre varmeplot for (sekunder
save_times = [0, 300, 600, 900, 1200, 1800]   # 0, 5, 10, 15, 20, 30 min
next_k = 0                                     # peker til neste tidspunkt i lista

heatplot(u, "t = 0.0 min", "heat_0s.png")       # plot ved start

#Finne midtpunkt
center = (Ny//2, Nx//2)

# Forlengs Euler + 5-punkts Laplace
t = 0.0
max_steps = 500000

for n in range(1, max_steps + 1):
    un = u.copy()

    #Oppdater indre punkter (randen holdes fast)
    u[1:-1, 1:-1] = (
        un[1:-1, 1:-1]
        + rx*(un[1:-1, 2:] - 2*un[1:-1, 1:-1] + un[1:-1, :-2])
        + ry*(un[2:, 1:-1] - 2*un[1:-1, 1:-1] + un[:-2, 1:-1])
    )

    # Re-påfør randbetingelser
    u[0,:] = u[-1,:] = u[:,0] = u[:,-1] = T_oven

    t = n * dt

    # Lagring av varmeplot når vi passerer et ønsket tidspunkt
    if next_k < len(save_times) and t >= save_times[next_k]:
        st = save_times[next_k]
        heatplot(u, f"t = {st/60:.1f} min", f"heat_{st}s.png")
        next_k += 1

    #sjekk om midten har nådd 60°C
    if u[center] >= target:
        reached_time = t
        heatplot(u, f"Midten når 60°C ved t = {t/60:.2f} min", "heat_reach60.png")
        break

print(f"Midten når 60°C ved t ≈ {reached_time:.1f} s = {reached_time/60:.2f} min")