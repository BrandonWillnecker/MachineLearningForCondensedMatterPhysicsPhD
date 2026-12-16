import numpy as np
import matplotlib.pyplot as plt

# 8x8 Ave= 16.207018299999998 , Med= 16.24845 , Std= 0.7205762614152023 , Min= 14.8641 , Max= 23.2804 , Q1= 15.655999999999999 , Q3= 16.572525
# 16x16 Ave= 65.83470940000001 , Med= 65.55765 , Std= 1.5942505611827895 , Min= 62.6362 , Max= 78.5553 , Q1= 64.701625 , Q3= 66.7714
# 32x32 Ave= 272.20496999999995 , Med= 269.62699999999995 , Std= 9.56129577395763 , Min= 260.387 , Max= 332.125 , Q1= 267.55225 , Q3= 272.44525

n_values = [8,16,32]
t_values = [16.207018299999998, 65.83470940000001, 272.20496999999995]
t_std_values = [0.7205762614152023, 1.5942505611827895, 9.56129577395763]

quad_fit = np.polynomial.Polynomial.fit(n_values, t_values, 2)
c, b, a = quad_fit.convert().coef # y = ax^2 + bx + c

x_values = np.linspace(n_values[0],n_values[-1],100)
y_values = [a*n**2 + b* n+ c for n in x_values]

plt.scatter(n_values,t_values,color="Black",label="Sampled Points")
plt.plot(x_values,y_values,color="Black",label="Quadratic Fit: " + rf"${a:.2f}n^{{{2}}} + {b:.2f}n + {c:.2f}$")
plt.xlim(n_values[0],n_values[-1])
plt.xticks(np.arange(n_values[0],n_values[-1]+4,4))
plt.xlabel("Lattice Size n")
plt.ylabel("Average runtime (ms)")
plt.title("Scaling of NN inference average runtime")
plt.legend()
plt.show()