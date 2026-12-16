import numpy as np
import matplotlib.pyplot as plt

#AlAs / GaAs / AlAs

Eg_AlAs = 3.06
Eg_GaAs = 1.52

X_AlAs = 3.5
X_GaAs = 4.57

ROWS = 3
COLS = 5

energy_transition_matrix = [[1.652509, 1.714212, 1.828683, 1.909139, 2.045837],
                            [2.025336, 2.062825, 2.157357, 2.317309, 2.406760],
                            [2.541682, 2.541035, 2.717855, 2.735962, 2.876592]]

energy_transition_matrix_found = [[1.64793, 1.70946, 1.80916,  1.9408, 2.08201],
                                  [1.98203, 2.04356, 2.14326,  2.2749, 2.41611],
                                  [2.51705, 2.57858, 2.67828, 2.80992, 2.95113]]
                                  
electron_energies = [-4.46184, -4.12774, -3.59271]
hole_energies = [-6.10977, -6.1713, -6.271, -6.40264, -6.54385]

thicknesses = [16.3402,5.10678,18.374]
Eg = [Eg_AlAs,Eg_GaAs,Eg_AlAs]
X = [X_AlAs, X_GaAs, X_AlAs]

fitness =   [43.5149,   35.0338,   14.0201,   14.0201,   8.13845,   0.0232784, 0.0232784, 0.0232784, 0.0232784, 0.0232784, 0.0226165, 0.0223801, 0.0223801, 0.0223061, 0.0223061, 0.0222676, 0.0222465, 0.0222465, 0.0222431, 0.0222431, 0.0222328, 0.0219506, 0.0217601, 0.0217209, 0.0217154, 0.0217004, 0.0216942, 0.0216925, 0.0216881, 0.0216817, 0.0216817, 0.0216817, 0.0216817, 0.0216817, 0.0216817, 0.0216817, 0.0216817, 0.0216817, 0.0216817, 0.0216817, 0.0216814, 0.0216795, 0.0216795, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216759, 0.0216751, 0.0216751, 0.0216751, 0.0216751, 0.0216751, 0.0216751, 0.0216751, 0.0216751, 0.0216751, 0.0216751, 0.0216751, 0.0216751]
fitness = [-f for f in fitness]

runtimes = [485  ,280  ,203  ,140  ,137  ,139  ,147  ,163  ,165  ,135  ,111  ,107  ,116  ,121  ,133  ,153  ,171  ,189  ,193  ,226  ,240  ,244  ,261  ,260  ,271  ,315  ,340  ,424  ,500  ,510  ,508  ,548  ,615  ,691  ,697  ,731  ,701  ,687  ,680  ,699  ,719  ,781  ,836  ,903  ,893  ,926  ,914  ,873  ,888  ,873  ,850  ,880  ,908  ,889  ,911  ,896  ,861  ,881  ,868  ,886  ,892  ,871  ,867  ,871  ,876  ,907  ,873  ,885  ,860  ,907  ,884  ,877  ,884  ,888  ,910  ,867  ,890  ,889  ,888  ,887  ,863  ,850  ,867  ,936  ,916  ,1269 ,1226 ,932  ,919  ,883  ,965  ,1001 ,1034 ,1036 ,1049 ,1026 ,966  ,1020 ,1057 ,1022]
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
plt.title("Absolute Errors for Tansition Energies\nAlAs / GaAs / AlAs")
plt.imshow(abs_error_matrix)
plt.colorbar()
print("Absolute Errors for Transition Energies - AlAs / GaAs / AlAs")
print(np.matrix(abs_error_matrix))

#Plot rel error matrix
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title("Relative Errors for Transition Energies\nAlAs / GaAs / AlAs")
plt.imshow(rel_error_matrix)
plt.colorbar()
print("Relative Errors for Transition Energies - AlAs / GaAs / AlAs")
print(np.matrix(rel_error_matrix))


#Plot quantum well
#AlAs / GaAs / AlAs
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
    
plt.title("Quantum Well\nAlAs / GaAs / AlAs")
plt.xlabel("Height (nm)")
plt.ylabel("Energy (eV)")
plt.xlim(0,z)
    
    
plt.show()
    
    
