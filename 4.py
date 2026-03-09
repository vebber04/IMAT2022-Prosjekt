import numpy as np
import matplotlib.pyplot as plt

def f(x):
    return np.cos(np.pi * x)

def u0(x):
    return 1 + x + 5*np.sin(np.pi * x)

xmin, xmax = -1.0, 1.0
N = 100                 
dx = (xmax - xmin) / N
h = dx
x = np.linspace(xmin, xmax, N+1)

k = 0.4 * h**2        
T = 1.0                 
Nt = int(T / k)
k = T / Nt             
t = np.linspace(0.0, T, Nt+1)

u_venstre = 0.0
u_høyre = 2.0  

U = u0(x).copy()
U[0] = u_venstre
U[-1] = u_høyre

snap_times = [0.0, 0.05, 0.10, 0.20, 0.50, 1.0]
snap_idx = [np.argmin(np.abs(t - ts)) for ts in snap_times]
snaps = {}

for n in range(Nt+1):
    if n in snap_idx:
        snaps[t[n]] = U.copy()

    if n == Nt:
        break

    Unew = U.copy()

    Uxx = (U[2:] - 2*U[1:-1] + U[:-2]) / h**2
    Unew[1:-1] = U[1:-1] + k*(Uxx - f(x[1:-1]))

    Unew[0] = u_venstre
    Unew[-1] = u_høyre

    U = Unew

plt.figure(figsize=(8,5))
for ts in sorted(snaps.keys()):
    plt.plot(x, snaps[ts], label=f"t={ts:.2f}")
plt.title("Varmeligning, 1D")
plt.xlabel("x")
plt.ylabel("u(x,t)")
plt.grid(True)
plt.legend()
plt.show()
