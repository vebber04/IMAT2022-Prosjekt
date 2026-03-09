import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# definisjonsområde
x_min, x_max = -5.0, 5.0
y_min, y_max =  0.0, 2.0

# Antall punkter i hver retning (inkl. randpunkter)
Nx = 201   # antall intervaller (øk for mindre steglenge) (denne er x-akse)
Ny = 81

x = np.linspace(x_min, x_max, Nx)
y = np.linspace(y_min, y_max, Ny)
dx = x[1] - x[0]
dy = y[1] - y[0]

# Initier løsning og randbetingelser
u = np.zeros((Nx, Ny), dtype=float)

# Rand: venstre og høyre kant (x = -5 og x = 5)
u[0,  :] = np.sin(2.0*np.pi*y)         # u(-5,y)
u[-1, :] = np.sin(2.0*np.pi*y)         # u( 5,y)

# Rand: bunn og topp (y = 0 og y = 2)
u[:, 0]  = 0.0                         # u(x,0)
u[:, -1] = np.sin(np.pi*x)             # u(x,2)

# SOR-parametre og konvergens
# Optimalt omega for Laplace kan estimeres; 1.8–1.95 fungerer visst ofte bra.
omega = 1.9        # over-relaksasjonsfaktor (1.0 er ren Gauss–Seidel)
tol   = 1e-6       # stopp når maksimal endring < tol
it_max = 50_000    # maks grense for iterasjoner så pc-en ikke sprenger

dx2, dy2 = dx*dx, dy*dy
k = 1.0 / (2.0*(dx2 + dy2))         # f=0, så RHS=0

# Iterer (Gauss–Seidel/SOR)
def sor_step(u):    #Én SOR-oppdatering over alle indre punkter
    maxdiff = 0.0
    for i in range(1, Nx-1):
        # Bruk GS-oppdatering med allerede oppdatert u[i, j-1] og u[i-1, j]
        for j in range(1, Ny-1):
            u_new = ((u[i+1, j] + u[i-1, j]) * dy2 + (u[i, j+1] + u[i, j-1]) * dx2) * k
            # SOR-blanding
            upd = (1.0 - omega) * u[i, j] + omega * u_new
            diff = abs(upd - u[i, j])
            if diff > maxdiff:
                maxdiff = diff
            u[i, j] = upd
    return maxdiff

it = 0
while it < it_max:
    it += 1
    max_change = sor_step(u)
    if it % 200 == 0 or it == 1:
        print(f"Iter {it:6d}  max endring = {max_change:.3e}")
    if max_change < tol:
        print(f"\nKonvergerte etter {it} iterasjoner (max endring {max_change:.3e} < {tol}).")
        break
else:
    print("\nAdvarsel: nådde it_max uten å nå toleranse.")

# Visualisering
X, Y = np.meshgrid(x, y, indexing='ij')

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)

# Konturplott
cs = ax[0].contourf(X, Y, u, levels=30, cmap="viridis")
ax[0].set_xlabel("x")
ax[0].set_ylabel("y")
ax[0].set_title("Løsning u(x,y) – konturer")
fig.colorbar(cs, ax=ax[0])

# 3D-visualisering
from mpl_toolkits.mplot3d import Axes3D  # nødvendig for 3D-plotting
ax3d = fig.add_subplot(1, 2, 2, projection='3d')
surf = ax3d.plot_surface(X, Y, u, cmap=cm.viridis, linewidth=0, antialiased=True)
ax3d.set_xlabel("x")
ax3d.set_ylabel("y")
ax3d.set_zlabel("u")
ax3d.set_title("Løsning u(x,y) – 3D")
fig.colorbar(surf, ax=ax[1], shrink=0.6)

# Finne verdien plottet stabiliserers (øyemål) | Sier oss egentlig ikke så mye, men ville sjekke verdien
ix = np.argmin(np.abs(x - 0.0)) #finner de nærmeste indeksene for punktet vi vil undersøke
iy = np.argmin(np.abs(y - 0.0)) # ----||----
print(f"u(0, 0) ≈ {u[ix, iy]:.6f} (ved indeks ix={ix}, iy={iy})")

plt.show()