import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Parametere (brødskorpe i ovn)
alpha = 1e-7
T0, T_oven = 15.0, 200.0
Lx, Ly = 0.10, 0.06
Nx, Ny = 101, 61

# Rutenett og stabilt tidssteg (for eksplisitt 2D)
dx, dy = Lx/(Nx-1), Ly/(Ny-1)
dt = 0.9 * (1/(2*alpha*(1/dx**2 + 1/dy**2)))  # dt så rx+ry <= 1/2
rx, ry = alpha*dt/dx**2, alpha*dt/dy**2

# Starttemperatur + randbetingelser
u = np.full((Ny, Nx), T0)
u[0,:] = u[-1,:] = u[:,0] = u[:,-1] = T_oven

# Plot-oppsett
fig, ax = plt.subplots()
im = ax.imshow(u, origin="lower", cmap="coolwarm", vmin=15, vmax=200, aspect="auto")
plt.colorbar(im, ax=ax, label="Temperatur (°C)")
title = ax.set_title("")

# Ett tidssteg med forlengs Euler + 5-punkts Laplace
def step(U):
    Un = U.copy()
    U[1:-1, 1:-1] = (Un[1:-1, 1:-1]
        + rx*(Un[1:-1, 2:] - 2*Un[1:-1, 1:-1] + Un[1:-1, :-2])
        + ry*(Un[2:, 1:-1] - 2*Un[1:-1, 1:-1] + Un[:-2, 1:-1])
    )
    U[0,:] = U[-1,:] = U[:,0] = U[:,-1] = T_oven  # hold randen på 200°C
    return U

t = 0.0

# Animasjonsoppdatering
def update(_):
    global u, t
    for _ in range(15):      # 15 tidssteg per frame
        u = step(u)
        t += dt
    im.set_data(u)
    title.set_text(f"t = {t/60:.2f} min")
    return [im, title]

ani = animation.FuncAnimation(fig, update, frames=200, interval=50, blit=False)

#Lagring av GIF 
ani.save("temperature_evolution.gif", writer="pillow", fps=20)
plt.close(fig)
print("Lagret: temperature_evolution.gif")