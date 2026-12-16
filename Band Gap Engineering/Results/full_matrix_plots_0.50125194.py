import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.66892,1.74229,1.86,1.87252,2.01064,], [2.05662,2.12998,2.24769,2.26021,2.39834,], [2.5229,2.59627,2.71397,2.72649,2.86462,], ]
electron_energies = [-4.44493, -4.05724, -3.59095, ]
hole_energies = [-6.11385, -6.18722, -6.30493, -6.31745, -6.45557, ]
layer_types = ['GaAs' , 'AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [1.30098, 7.98282, 4.58493, 13.7873, ]
Eg = [1.519, 3.06, 1.519, 3.06, ]
X = [4.57, 3.5, 4.57, 3.5, ]
fitness = [-69.9871, -28.3105, -12.7026, -12.7026, -1.75184, -1.10543, -1.10514, -1.10514, -0.734285, -0.553257, -0.552973, -0.552973, -0.501371, -0.501371, -0.501371, -0.501371, -0.501371, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, -0.501252, ]
runtimes = [143.863, 101.704, 65.5825, 57.6288, 67.2688, 104.02, 124.292, 149.895, 151.493, 154.703, 171.417, 177.718, 188.05, 166.475, 174.544, 181.315, 200.775, 188.458, 185.599, 180.499, 182.158, 170.448, 184.325, 186.71, 178.594, 175.954, 158.404, 188.942, 175.116, 188.416, 176.1, 177.671, 190.821, 186.432, 170.755, 170.155, 173.458, 183.263, 170.385, 195.912, 169.563, 178.61, 181.805, 185.59, 166.452, 167.752, 161.273, 191.57, 166.186, 179.552, 174.251, 184.284, 183.065, 186.941, 181.967, 175.811, 166.689, 175.4, 194.081, 174.279, 187.153, 178.436, 171.1, 173.109, 161.727, 181.581, 173.31, 194.73, 202.329, 191.25, 199.09, 188.956, 170.088, 195.725, 194.003, 186.614, 166.784, 183.412, 163.363, 167.178, 169.024, 170.634, 178.31, 171.675, 182.34, 189.604, 177.52, 176.322, 182.301, 193.244, 176.163, 185.9, 184.161, 189.5, 200.546, 175.504, 165.191, 170.67, 176.625, 181.308, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.101704, 0.167286, 0.224915, 0.292184, 0.396203, 0.520495, 0.67039, 0.821883, 0.976586, 1.148, 1.32572, 1.51377, 1.68025, 1.85479, 2.0361, 2.23688, 2.42534, 2.61094, 2.79143, 2.97359, 3.14404, 3.32836, 3.51507, 3.69367, 3.86962, 4.02803, 4.21697, 4.39208, 4.5805, 4.7566, 4.93427, 5.12509, 5.31152, 5.48228, 5.65243, 5.82589, 6.00915, 6.17954, 6.37545, 6.54501, 6.72363, 6.90543, 7.09102, 7.25747, 7.42522, 7.5865, 7.77807, 7.94425, 8.12381, 8.29806, 8.48234, 8.6654, 8.85235, 9.03431, 9.21012, 9.37681, 9.55221, 9.74629, 9.92057, 10.1077, 10.2862, 10.4573, 10.6304, 10.7921, 10.9737, 11.147, 11.3417, 11.5441, 11.7353, 11.9344, 12.1233, 12.2934, 12.4892, 12.6832, 12.8698, 13.0366, 13.22, 13.3833, 13.5505, 13.7195, 13.8902, 14.0685, 14.2402, 14.4225, 14.6121, 14.7896, 14.9659, 15.1482, 15.3415, 15.5176, 15.7035, 15.8877, 16.0772, 16.2778, 16.4533, 16.6185, 16.7891, 16.9657, 17.1471, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.0164144,0.028079,0.0313152,0.03662,0.035192,], [0.0312808,0.0671594,0.0903347,0.0570965,0.00842166,], [0.0187843,0.0552304,0.00388241,0.00946856,0.0119727,], ]
sum_error = 0.50125194
rel_error_matrix = [[0.00993302,0.0163801,0.0171245,0.0191814,0.0172018,], [0.0154447,0.032557,0.0418728,0.0246391,0.00349917,], [0.00739049,0.0217354,0.00142848,0.00346078,0.0041621,], ]
thermal_error_matrix = [[0.631323,1.07996,1.20443,1.40846,1.35354,], [1.20311,2.58305,3.47441,2.19602,0.32391,], [0.722472,2.12425,0.149323,0.364175,0.460487,], ]
print('Layer Types',layer_types)
print('Thicknesses',thicknesses)
print('Sum Error',sum_error,'eV')
print('Ave Sum Error',sum_error/15)
print('Average Runtime',ave_runtime,'ms')
print('Abs Error Matrix\n',np.matrix(abs_error_matrix))
print('Rel Error Matrix\n',np.matrix(rel_error_matrix))
print('Thermal Error Matrix\n',np.matrix(thermal_error_matrix))
plt.figure(1)
plt.plot(x_values,fitness,color='Black')
plt.title('Fitness vs. Generation')
plt.ylabel('Top Fitness Value')
plt.xlabel('Generation')
plt.ylim(min(fitness),5)
plt.xlim(0,x_values[-1])
plt.figure(2)
plt.plot(x_values,runtimes,color='Black')
plt.title('Runtime Per Generation')
plt.ylabel('Runtime (ms)')
plt.xlabel('Generation')
plt.xlim(0,x_values[-1])
plt.figure(3)
plt.plot(x_values,cumulative_runtimes,color='Black')
plt.title('Cumulative Runtime Per Generation')
plt.ylabel('Cumulative Runtime (s)')
plt.xlabel('Generation')
plt.ylim(0,cumulative_runtimes[-1])
plt.xlim(0,x_values[-1])
plt.figure(4)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Absolute Errors for Tansition Energies\nGaAs / AlAs / GaAs / AlAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nGaAs / AlAs / GaAs / AlAs')
plt.imshow(rel_error_matrix)
plt.colorbar()
plt.figure(6)
n = len(thicknesses)
z = 0
x1_values = []
y1_values = []
for i in range(n):
    plt.plot([z,z+thicknesses[i]],[-X[i],-X[i]],color='Blue')
    if i<n-1:
        plt.plot([z+thicknesses[i],z+thicknesses[i]],[-X[i],-X[i+1]],color='Blue')
    plt.plot([z,z+thicknesses[i]],[-X[i]-Eg[i],-X[i]-Eg[i]],color='Red')
    if i<n-1:
        plt.plot([z+thicknesses[i],z+thicknesses[i]],[-X[i]-Eg[i],-X[i+1]-Eg[i+1]],color='Red')
    z += thicknesses[i]
for row in range(ROWS):
    plt.plot([0,z],[electron_energies[row],electron_energies[row]],color='Black')
for col in range(COLS):
    plt.plot([0,z],[hole_energies[col],hole_energies[col]],color='Black')
plt.title('Quantum Well\nGaAs / AlAs / GaAs / AlAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()