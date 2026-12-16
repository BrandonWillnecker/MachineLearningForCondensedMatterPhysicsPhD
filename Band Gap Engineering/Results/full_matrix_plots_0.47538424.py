import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64796,1.7095,1.80921,1.94084,2.08206,], [1.98203,2.04357,2.14328,2.27492,2.41614,], [2.51709,2.57863,2.67834,2.80997,2.9512,], ]
electron_energies = [-4.46183, -4.12776, -3.5927, ]
hole_energies = [-6.10979, -6.17133, -6.27104, -6.40267, -6.54389, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [9.84132, 5.10578, 13.3819, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-1.97843, -1.97843, -1.96348, -0.475502, -0.475502, -0.475502, -0.475423, -0.475386, -0.475386, -0.475386, -0.475386, -0.475386, -0.475386, -0.475386, -0.475386, -0.475386, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, -0.475384, ]
runtimes = [381.223, 289.42, 219.884, 199.278, 203.105, 219.984, 205.143, 222.859, 255.745, 257.825, 292.707, 257.904, 252.707, 241.399, 236.562, 234.813, 242.752, 234.488, 238.387, 240.065, 247.587, 221.951, 261.599, 216.584, 245.658, 247.626, 249.007, 246.008, 245.157, 246.121, 229.044, 233.734, 226.297, 246.947, 248.422, 248.04, 252.482, 253.767, 221.493, 216.729, 222.112, 246.681, 238.406, 235.151, 240.413, 246.58, 228.574, 220.664, 225.59, 222.88, 235.818, 245.266, 228.729, 250.814, 246.199, 245.398, 248.282, 240.263, 249.919, 232.955, 240.171, 225.199, 243.537, 235.113, 222.526, 226.334, 214.874, 223.688, 243.586, 261.775, 224.526, 228.287, 237.938, 229.462, 230.234, 223.991, 218.759, 229.712, 231.306, 227.61, 235.699, 245.49, 222.252, 225.686, 230.198, 223.827, 223.275, 233.136, 226.054, 259.392, 237.896, 224.041, 224.848, 239.153, 256.708, 226.354, 230.692, 238.17, 222.835, 229.07, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.28942, 0.509304, 0.708582, 0.911688, 1.13167, 1.33681, 1.55967, 1.81542, 2.07324, 2.36595, 2.62385, 2.87656, 3.11796, 3.35452, 3.58933, 3.83209, 4.06657, 4.30496, 4.54503, 4.79261, 5.01456, 5.27616, 5.49275, 5.7384, 5.98603, 6.23504, 6.48105, 6.7262, 6.97232, 7.20137, 7.4351, 7.6614, 7.90835, 8.15677, 8.40481, 8.65729, 8.91106, 9.13255, 9.34928, 9.57139, 9.81807, 10.0565, 10.2916, 10.532, 10.7786, 11.0072, 11.2279, 11.4534, 11.6763, 11.9121, 12.1574, 12.3861, 12.637, 12.8832, 13.1286, 13.3768, 13.6171, 13.867, 14.1, 14.3401, 14.5653, 14.8089, 15.044, 15.2665, 15.4928, 15.7077, 15.9314, 16.175, 16.4368, 16.6613, 16.8896, 17.1275, 17.357, 17.5872, 17.8112, 18.03, 18.2597, 18.491, 18.7186, 18.9543, 19.1998, 19.422, 19.6477, 19.8779, 20.1017, 20.325, 20.5582, 20.7842, 21.0436, 21.2815, 21.5055, 21.7304, 21.9695, 22.2263, 22.4526, 22.6833, 22.9215, 23.1443, 23.3734, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.0045507,0.00471592,0.0194751,0.0317017,0.0362248,], [0.0433033,0.0192544,0.0140746,0.0423937,0.00937629,], [0.0245905,0.0375943,0.0395138,0.074012,0.0746031,], ]
sum_error = 0.47538424
rel_error_matrix = [[0.00275381,0.00275107,0.0106498,0.0166052,0.0177066,], [0.0213808,0.00933402,0.00652398,0.0182944,0.00389581,], [0.00967489,0.0147949,0.0145386,0.0270516,0.0259345,], ]
thermal_error_matrix = [[0.175027,0.181382,0.749042,1.2193,1.39326,], [1.66551,0.740556,0.541329,1.63053,0.360626,], [0.945788,1.44594,1.51976,2.84662,2.86935,], ]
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
plt.title('Absolute Errors for Tansition Energies\nAlAs / GaAs / AlAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nAlAs / GaAs / AlAs')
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
plt.title('Quantum Well\nAlAs / GaAs / AlAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()