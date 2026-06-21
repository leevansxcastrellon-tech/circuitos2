import numpy as np
import matplotlib.pyplot as plt

# Definir los fasores (Magnitud, Ángulo en grados)
fasores = {
    'V_AN (Carga)': (77.57, -108),
    'V_an (Terminal)': (77.73, -121.24),
    'I_a (Corriente) x10': (4.97 * 10, -147.81) # Se multiplica x10 para que sea visible junto a los voltajes
}

fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(6, 6))

for nombre, (mag, ang) in fasores.items():
    ax.annotate('', xy=(np.radians(ang), mag), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", lw=2.5))
    ax.text(np.radians(ang), mag + 5, nombre, fontsize=10, fontweight='bold')

ax.set_title("Diagrama Fasorial - Inciso C (Método RMS / Coseno)", fontsize=12, pad=20)
ax.set_rlim(0, 90)
plt.grid(True)
plt.show()