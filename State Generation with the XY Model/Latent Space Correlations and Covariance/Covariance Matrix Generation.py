import numpy as np
import matplotlib.pyplot as plt

n = 4000
d = 60

z = [[] for i in range(d)]

data = open("latent_space_distribution_T_0.6.txt").read()
i = 0
for line in data.split("\n"):
    for value in line.split(" "):
        if value != "":
            z[i].append(float(value))
    i+=1
    
C = [[0 for i in range(d)] for j in range(d)]

for i in range(d):
    mu_i = 0.0
    for k in range(n):
        mu_i += z[i][k]/n
        
    for j in range(d):
        mu_j = 0.0
        for k in range(n):
            mu_j += z[j][k]/n
            
        for k in range(n):
            C[i][j] += (z[i][k] - mu_i)*(z[j][k] - mu_j)/(n-1)

plt.figure(1)
plt.imshow(C,extent=[0.5, d + 0.5, d + 0.5, 0.5],vmin=-0.0008,vmax=0.004)
plt.xlabel(r'j')
plt.ylabel(r'i')
plt.yticks([1,10,20,30,40,50,60])
plt.xticks([1,10,20,30,40,50,60])
plt.title(r"Covariance Matrix $C_{ij}$ at $T=0.6$")
plt.colorbar()

z1 = z[0]
z2 = z[1]
z3 = z[2]

plt.figure(2)
for i in range(1000):
    plt.scatter(z1[i],z2[i],color="Black")
plt.xlabel(r"$z_1$")
plt.ylabel(r"$z_2$")
plt.title(r"Scatter plot of $(z_1,z_2)$ from 1K latent space vectors")
plt.xlim(-0.25,0.25)
plt.ylim(-0.25,0.25)

plt.figure(3)
for i in range(1000):
    plt.scatter(z2[i],z3[i],color="Black")
plt.xlabel(r"$z_2$")
plt.ylabel(r"$z_3$")
plt.title(r"Scatter plot of $(z_2,z_3)$ from 1K latent space vectors")
plt.xlim(-0.25,0.25)
plt.ylim(-0.25,0.25)

plt.show()

