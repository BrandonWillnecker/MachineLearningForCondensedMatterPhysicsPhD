import numpy as np
import matplotlib.pyplot as plt

#AlAs / InP / GaAs / AlAs

Eg_AlAs = 3.06
Eg_InP = 1.35
Eg_GaAs = 1.52

X_AlAs = 3.5
X_InP = 4.48
X_GaAs = 4.57

ROWS = 3
COLS = 5

energy_transition_matrix = [[1.652509, 1.714212, 1.828683, 1.909139, 2.045837],
                            [2.025336, 2.062825, 2.157357, 2.317309, 2.406760],
                            [2.541682, 2.541035, 2.717855, 2.735962, 2.876592]]

energy_transition_matrix_found = [[1.48112, 1.65205, 1.75591, 1.89239, 2.04635],
                                  [1.86621, 2.03714,   2.141, 2.27747, 2.43144],
                                  [2.39886, 2.56978, 2.67364, 2.81012, 2.96409]]
                                  
electron_energies = [-4.41778, -4.03269, -3.50004]
hole_energies = [-5.8989, -6.06983, -6.17369, -6.31017, -6.46413]
thicknesses = [2.72906,2.00782,2.59616,4.61498]
Eg = [Eg_AlAs, Eg_InP,Eg_GaAs,Eg_AlAs]
X = [X_AlAs, X_InP, X_GaAs, X_GaAs]

fitness =  [24.2566,   5.2957,    0.232236,  0.232236,  0.0959869, 0.0959869, 0.0761651, 0.0761651, 0.0744002, 0.0720076, 0.070298,  0.070298,  0.0696894, 0.0696668, 0.0694   , 0.0692462, 0.0692462, 0.0688583, 0.0688583, 0.0688583, 0.0688023, 0.0688023, 0.0688023, 0.0688023, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0687887, 0.0659981, 0.0659981, 0.0646691, 0.0646691, 0.0616386, 0.0609614, 0.0599684, 0.0599684, 0.0599684, 0.0599684, 0.0599684, 0.0599684, 0.0599684, 0.0598801, 0.0598801, 0.0598801, 0.0598801, 0.0598801, 0.0598801, 0.0598801, 0.0598801, 0.0598801, 0.0598801, 0.0598801, 0.0598801, ]
fitness = [-f for f in fitness]

runtimes = [291,163,100,103,94,106,112,160,153,202,216,221,204,216,204,210,193,204,175,153,144,159,142,160,142,137,137,160,144,157,155,156,142,158,155,143,141,154,151,155,150,158,139,160,161,160,151,151,151,144,164,155,165,167,172,159,154,149,155,153,156,150,161,144,160,151,158,151,159,149,166,144,151,167,155,157,153,154,155,161,151,150,157,156,158,162,159,154,144,140,133,137,144,134,144,145,142,136,136,132]
ave_runtime = np.mean(runtimes)
print(ave_runtime)

cumulative_runtimes = [0]
for r in runtimes[0:-1]:
    cumulative_runtimes.append(cumulative_runtimes[-1] + r/1000.0)
    
x_values = np.arange(0,len(fitness))

abs_error_matrix = [[abs(energy_transition_matrix[row][col]-energy_transition_matrix_found[row][col]) for col in range(COLS)] for row in range(ROWS)]
rel_error_matrix = [[abs(energy_transition_matrix[row][col]-energy_transition_matrix_found[row][col])/energy_transition_matrix[row][col] for col in range(COLS)] for row in range(ROWS)]

sum_error = np.sum(abs_error_matrix)
print("Sum error",sum_error,"eV")

#Plot Fitness values
plt.figure(1)
plt.plot(x_values,fitness,color="Black")
plt.title("Fitness vs. Generation")
plt.ylabel("Top Fitness Value")
plt.xlabel("Generation")
plt.ylim(min(fitness),5)
plt.xlim(0,x_values[-1])

#Plot Runtime values
plt.figure(2)
plt.plot(x_values,runtimes,color="Black")
plt.title("Runtime Per Generation")
plt.ylabel("Runtime (ms)")
plt.xlabel("Generation")
plt.xlim(0,x_values[-1])

#Plot Cumulative runtime values
plt.figure(3)
plt.plot(x_values,cumulative_runtimes,color="Black")
plt.title("Cumulative Runtime Per Generation")
plt.ylabel("Cumulative Runtime (s)")
plt.xlabel("Generation")
plt.ylim(0,cumulative_runtimes[-1])
plt.xlim(0,x_values[-1])

#Plot abs error matrix
plt.figure(4)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title("Absolute Errors for Tansition Energies\nAlAs / InP / GaAs / AlAs")
plt.imshow(abs_error_matrix)
plt.colorbar()
print("Absolute Errors for Transition Energies - AlAs / InP / GaAs / AlAs")
print(np.matrix(abs_error_matrix))

#Plot rel error matrix
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title("Relative Errors for Transition Energies\nAlAs / InP / GaAs / AlAs")
plt.imshow(rel_error_matrix)
plt.colorbar()
print("Relative Errors for Transition Energies - AlAs / InP / GaAs / AlAs")
print(np.matrix(rel_error_matrix))


#Plot quantum well
#AlAs / InP / GaAs / AlAs
plt.figure(6)
n = len(thicknesses)
z = 0
x1_values = []
y1_values = []
for i in range(n):
    plt.plot([z,z+thicknesses[i]],[-X[i],-X[i]],color="Blue")
    if i<n-1:
        plt.plot([z+thicknesses[i],z+thicknesses[i]],[-X[i],-X[i+1]],color="Blue")
    
    plt.plot([z,z+thicknesses[i]],[-X[i]-Eg[i],-X[i]-Eg[i]],color="Red")  
    if i<n-1:
        plt.plot([z+thicknesses[i],z+thicknesses[i]],[-X[i]-Eg[i],-X[i+1]-Eg[i+1]],color="Red")
    z += thicknesses[i]
 
for row in range(ROWS):
    plt.plot([0,z],[electron_energies[row],electron_energies[row]],color="Black")
for col in range(COLS):
    plt.plot([0,z],[hole_energies[col],hole_energies[col]],color="Black")
    
plt.title("Quantum Well\nAlAs / InP / GaAs / AlAs")
plt.xlabel("Height (nm)")
plt.ylabel("Energy (eV)")
plt.xlim(0,z)
    
    
plt.show()
    
    
