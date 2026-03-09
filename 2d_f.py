import numpy as np
import matplotlib.pyplot as plt

xmin, xmax = -1000, 1000 
vmax = 14 
umax = 1 / 5 
CFL = 0.9  
p_values = [1, 2, 5]  
T = 70  
N = 1601 
x = np.linspace(xmin, xmax, N)
dx = x[1] - x[0]


def v(u, p):
    u = np.clip(u, 0.0, umax)
    return vmax * (1.0 - (u / umax) ** p)  #Funksjon av fart: v(u)


def J(u, p):
    return u * v(u, p)  #Fluksen


fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

for p in p_values:
    dt = CFL * dx / (p * vmax) 
    Nt = int(T / dt)
    dt = T / Nt
    t = np.linspace(0, T, Nt + 1)

    u = np.zeros_like(x)
    u[x < 0] = umax  #Kø til venstre for lyskrysset
    u[0] = 0.0  #Randbetingeler
    u[-1] = 0.0

    P = np.zeros(Nt + 1)  #Posisjon til bil ved x=-1000
    V = np.zeros(Nt + 1)  #Farten til en bil
    P[0] = -1000.0  
    V[0] = 0.0 #Bilen starter i ro

    for n in range(Nt):  # Regner frem bilen og tettheten ett tidssteg om gangen
        uP = np.interp(P[n], x, u)  
        V[n] = v(uP, p)  
        P[n + 1] = np.clip(P[n] + dt * V[n], xmin, xmax)  

        u[0] = 0.0  #Randbetingelser
        u[-1] = 0.0

        u_new = u.copy()
        u_new[1:-1] = 0.5 * (u[2:] + u[:-2]) - (dt / (2 * dx)) * (J(u[2:], p) - J(u[:-2], p))  # Lax-Friedrichs
        u_new[0] = 0.0  #Randbetingelser
        u_new[-1] = 0.0  
        u = u_new

    uP = np.interp(P[-1], x, u)  #Tetthet ved siste posisjon
    V[-1] = v(uP, p)  #Siste fartverdi

    ax[0].plot(t, V, label=f"p={p}")
    ax[1].plot(t, P, label=f"p={p}")

ax[0].set_ylabel("V(t) [m/s]")
ax[0].grid(True) 
ax[0].legend()
ax[0].set_title("Bil ved start x=-1000 | p=1,2,5")

ax[1].set_xlabel("t [s]")
ax[1].set_ylabel("P(t) [m]")
ax[1].grid(True) 
ax[1].legend() 

plt.tight_layout() 
plt.show()


fig2, ax2 = plt.subplots(figsize=(8, 6))

for p in p_values:
    dt = CFL * dx / (p * vmax)
    Nt = int(T / dt)
    dt = T / Nt
    t = np.linspace(0, T, Nt + 1)

    u = np.zeros_like(x)
    u[x < 0] = umax  #Tettheten starter ved umax
    u[0] = 0.0  # Randbetingelser
    u[-1] = 0.0 

    U = np.zeros((Nt + 1, N))
    U[0] = u.copy()

    for n in range(Nt):  # Regner frem tettheten for alle tidspunkter
        u_new = u.copy() 
        u_new[1:-1] = 0.5 * (u[2:] + u[:-2]) - (dt / (2 * dx)) * (J(u[2:], p) - J(u[:-2], p))  # Lax-Friedrichs
        u_new[0] = 0.0  # Randbetingelser
        u_new[-1] = 0.0  
        u = np.clip(u_new, 0.0, umax)
        U[n + 1] = u.copy()  # Lagrer løsningen ved neste tid

    K = np.zeros(Nt + 1)
    neg_indeks = np.where((x < 0) & (x > xmin + dx))[0]  # Punktene i køen vi vil fokusere på

    for n in range(Nt + 1):  # Finner grensen mellom stillestående og biler som beveger seg
        moving = U[n, neg_indeks] < umax 
        stillestående = np.where(~moving)[0]  # Indeksene til biler som fortsatt står stille

        if len(stillestående) == 0:  # Alle bilene er i bevegelse
            K[n] = x[neg_indeks[0]]
        else:
            siste_stillestående = stillestående[-1]  # Siste bil som fortsatt står stille
            if siste_stillestående == len(neg_indeks) - 1:
                K[n] = 0.0  # Bilen nærmest lyskrysset som begynner å kjøre
            else:
                K[n] = x[neg_indeks[siste_stillestående + 1]]  # Første bil bak grensen som nå beveger seg

    ax2.plot(t, K, linewidth=2, label=f"p={p}") 

    idx_all = np.where(K <= x[neg_indeks[0]])[0]
    if len(idx_all) > 0:
        print(f"p={p} t = {t[idx_all[0]]:.2f} s")

ax2.set_title("K(t): posisjon til bilen som starter å bevege seg ved tid t")
ax2.set_xlabel("t [s]")
ax2.set_ylabel("K(t) [m]")
ax2.grid(True) 
ax2.legend()  

plt.tight_layout() 
plt.show()  
