import numpy as np
import matplotlib.pyplot as plt

vmax = 30.0
umax = 1.0
a = 5.0  #parameter for log-funksjon

u = np.linspace(0, umax, 400)

v1 = vmax * np.cos((np.pi/2) * (u/umax))
v2 = vmax * (1 - np.log(1 + a*u) / np.log(1 + a*umax))
v3 = vmax * (1-(u/umax))

plt.figure()
plt.plot(u, v1, label="v1(u) = vmax*cos((pi/2)*(u/umax))")
plt.plot(u, v2, label="v2(u) = vmax*(1 - ln(1+a u)/ln(1+a umax))")
plt.plot(u,v3)
plt.xlabel("u (tetthet)")
plt.ylabel("v(u) (fart)")
plt.title("To alternative hastighetsfunksjoner")
plt.grid(True)
plt.legend()
plt.show()