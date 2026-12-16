import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64793,1.70946,1.80917,1.94081,2.08211,], [1.98203,2.04355,2.14327,2.27491,2.41621,], [2.51714,2.57867,2.67838,2.81002,2.95132,], ]
electron_energies = [-4.46188, -4.12778, -3.59267, ]
hole_energies = [-6.10981, -6.17133, -6.27105, -6.40269, -6.54399, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [6.0592, 5.104, 10.5112, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-22.5617, -22.5617, -0.761557, -0.710447, -0.710447, -0.512634, -0.50088, -0.500789, -0.500752, -0.495984, -0.495984, -0.493856, -0.4903, -0.487576, -0.487464, -0.487423, -0.485094, -0.484193, -0.482579, -0.481781, -0.480721, -0.480641, -0.47974, -0.479632, -0.478964, -0.478565, -0.477931, -0.477684, -0.477357, -0.477245, -0.476917, -0.476917, -0.476693, -0.476548, -0.476548, -0.476483, -0.476358, -0.476318, -0.476288, -0.476237, -0.476105, -0.476105, -0.475966, -0.475966, -0.47587, -0.475863, -0.475863, -0.475863, -0.475863, -0.475863, -0.475752, -0.475752, -0.475752, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, -0.475749, ]
runtimes = [219.468, 170.35, 142.499, 145.458, 135.999, 124.643, 86.4956, 88.9229, 88.2466, 95.2843, 82.3919, 82.1015, 88.5394, 85.3047, 89.7257, 88.2996, 84.8547, 92.5478, 89.9304, 92.4343, 97.2474, 98.5298, 102.943, 106.411, 117.456, 109.526, 105.038, 92.7554, 106.181, 99.7694, 111.129, 112.58, 109.932, 101.822, 106.27, 102.328, 111.876, 101.588, 111.372, 121.393, 118.664, 105.598, 132.146, 125.429, 109.888, 120.971, 115.507, 144.131, 123.476, 127.648, 132.568, 118.437, 130.233, 126.804, 131.177, 132.224, 142.64, 142.18, 127, 139.219, 127.019, 125.502, 125.58, 134.688, 135.454, 134.813, 145.626, 130.88, 130.338, 125.498, 138.379, 133.889, 136.889, 131.253, 135.913, 132.636, 141.854, 132.322, 144.607, 133.804, 132.501, 139.186, 124.461, 135.504, 127.78, 133.677, 127.247, 132.938, 137.008, 145.878, 139.026, 125.997, 131.741, 139.206, 142.358, 133.165, 140.887, 134.027, 135.799, 138.858, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.17035, 0.31285, 0.458308, 0.594307, 0.71895, 0.805445, 0.894368, 0.982615, 1.0779, 1.16029, 1.24239, 1.33093, 1.41624, 1.50596, 1.59426, 1.67912, 1.77166, 1.86159, 1.95403, 2.05128, 2.14981, 2.25275, 2.35916, 2.47662, 2.58614, 2.69118, 2.78394, 2.89012, 2.98989, 3.10101, 3.21359, 3.32353, 3.42535, 3.53162, 3.63395, 3.74582, 3.84741, 3.95878, 4.08018, 4.19884, 4.30444, 4.43658, 4.56201, 4.6719, 4.79287, 4.90838, 5.05251, 5.17599, 5.30364, 5.4362, 5.55464, 5.68487, 5.81168, 5.94285, 6.07508, 6.21772, 6.3599, 6.4869, 6.62612, 6.75314, 6.87864, 7.00422, 7.13891, 7.27436, 7.40917, 7.5548, 7.68568, 7.81602, 7.94151, 8.07989, 8.21378, 8.35067, 8.48192, 8.61784, 8.75047, 8.89233, 9.02465, 9.16926, 9.30306, 9.43556, 9.57475, 9.69921, 9.83471, 9.96249, 10.0962, 10.2234, 10.3564, 10.4934, 10.6392, 10.7783, 10.9043, 11.036, 11.1752, 11.3176, 11.4507, 11.5916, 11.7256, 11.8614, 12.0003, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00457644,0.00475454,0.0195104,0.0316716,0.0362778,], [0.0433085,0.0192726,0.0140893,0.0424032,0.00944972,], [0.0245402,0.0376318,0.0394731,0.0740581,0.0747321,], ]
sum_error = 0.47574925
rel_error_matrix = [[0.00276939,0.0027736,0.0106691,0.0165895,0.0177325,], [0.0213834,0.0093428,0.00653084,0.0182985,0.00392632,], [0.0096551,0.0148096,0.0145236,0.0270684,0.0259794,], ]
thermal_error_matrix = [[0.176017,0.182867,0.7504,1.21814,1.3953,], [1.66571,0.741253,0.541898,1.63089,0.363451,], [0.943853,1.44737,1.51819,2.84839,2.87431,], ]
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