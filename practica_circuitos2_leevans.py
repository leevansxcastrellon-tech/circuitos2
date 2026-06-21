import control as ct 

import matplotlib.pyplot as plt 

 

# Definir función de transferencia 

num = [1, 2] 

den = [1, 3, 2] 

 

H = ct.tf(num, den) 

 

print("Función de transferencia:") 

print(H) 

 

print("Polos:", ct.poles(H)) 

print("Ceros:", ct.zeros(H)) 

t, y = ct.step_response(H) 
 
plt.figure() 
plt.plot(t, y) 
plt.xlabel("Tiempo (s)") 
plt.ylabel("Salida") 
plt.title("Respuesta al escalón") 
plt.grid(True) #Activa grid en la gráfica 
plt.show() 
ct.pole_zero_map(H)
plt.show()

H2 = ct.tf([10], [1, 4, 13])

print("Polos:", ct.poles(H2))

ct.bode_plot(H2, dB=True, Hz=False, deg=True)
plt.show()
