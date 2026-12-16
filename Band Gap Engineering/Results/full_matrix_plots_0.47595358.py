import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64791,1.70943,1.80915,1.94079,2.08213,], [1.98201,2.04353,2.14324,2.27489,2.41622,], [2.51714,2.57866,2.67837,2.81002,2.95135,], ]
electron_energies = [-4.46185, -4.12776, -3.59263, ]
hole_energies = [-6.10976, -6.17129, -6.271, -6.40264, -6.54398, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [14.835, 5.10998, 5.47184, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-19.7737, -10.458, -10.458, -0.524094, -0.496064, -0.484309, -0.477987, -0.477306, -0.477098, -0.476909, -0.476873, -0.476873, -0.476681, -0.476558, -0.476422, -0.476225, -0.476202, -0.476082, -0.476021, -0.476021, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, -0.475954, ]
runtimes = [178.756, 130.642, 95.4029, 128.997, 136.895, 149.221, 144.995, 172.562, 144.818, 168.556, 175.211, 167.995, 162.257, 154.595, 179.804, 180.348, 188.1, 177.189, 185.577, 166.444, 179.399, 175.542, 183.946, 179.146, 167.669, 171.587, 177.61, 188.607, 189.01, 177.737, 179.281, 178.861, 165.392, 175.934, 186.366, 175.025, 186.404, 176.589, 193.759, 196.35, 172.353, 191.048, 188.437, 169.353, 179.226, 204.616, 201.23, 187.351, 185.508, 182.702, 191.82, 212.488, 188.004, 193.144, 162.408, 178.984, 183.548, 177.388, 177.997, 175.344, 173.933, 168.035, 167.642, 166.055, 174.475, 181.326, 184.848, 183.487, 191.038, 193.672, 175.206, 181.435, 179.389, 192.788, 185.396, 191.217, 199.646, 167.442, 170.985, 189.609, 185.835, 190.919, 198.159, 183.893, 197.949, 181.041, 174.534, 174.984, 181.26, 183.973, 181.637, 182.103, 192.505, 192.367, 195.453, 183.388, 189.771, 198.116, 203.111, 205.665, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.130642, 0.226045, 0.355042, 0.491937, 0.641158, 0.786153, 0.958715, 1.10353, 1.27209, 1.4473, 1.6153, 1.77755, 1.93215, 2.11195, 2.2923, 2.4804, 2.65759, 2.84317, 3.00961, 3.18901, 3.36455, 3.5485, 3.72764, 3.89531, 4.0669, 4.24451, 4.43312, 4.62213, 4.79986, 4.97914, 5.158, 5.3234, 5.49933, 5.6857, 5.86072, 6.04713, 6.22372, 6.41747, 6.61382, 6.78618, 6.97722, 7.16566, 7.33501, 7.51424, 7.71886, 7.92008, 8.10744, 8.29294, 8.47565, 8.66747, 8.87996, 9.06796, 9.2611, 9.42351, 9.6025, 9.78604, 9.96343, 10.1414, 10.3168, 10.4907, 10.6587, 10.8264, 10.9924, 11.1669, 11.3482, 11.5331, 11.7166, 11.9076, 12.1013, 12.2765, 12.4579, 12.6373, 12.8301, 13.0155, 13.2067, 13.4064, 13.5738, 13.7448, 13.9344, 14.1202, 14.3112, 14.5093, 14.6932, 14.8912, 15.0722, 15.2467, 15.4217, 15.603, 15.7869, 15.9686, 16.1507, 16.3432, 16.5356, 16.731, 16.9144, 17.1042, 17.3023, 17.5054, 17.7111, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00460124,0.00477743,0.0195371,0.0316502,0.0362902,], [0.0433309,0.0192931,0.0141137,0.0424223,0.0094645,], [0.0245466,0.0376272,0.0394814,0.074055,0.0747628,], ]
sum_error = 0.47595358
rel_error_matrix = [[0.0027844,0.00278695,0.0106837,0.0165783,0.0177385,], [0.0213944,0.00935274,0.00654211,0.0183067,0.00393247,], [0.00965763,0.0148078,0.0145267,0.0270672,0.0259901,], ]
thermal_error_matrix = [[0.176971,0.183747,0.751427,1.21731,1.39578,], [1.66657,0.742041,0.542833,1.63163,0.364019,], [0.944101,1.4472,1.51852,2.84827,2.87549,], ]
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