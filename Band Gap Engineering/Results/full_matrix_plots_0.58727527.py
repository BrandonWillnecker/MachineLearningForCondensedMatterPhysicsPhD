import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.67263,1.7344,1.8358,1.88027,1.97317,], [2.07791,2.13968,2.24108,2.28555,2.37845,], [2.5188,2.58057,2.68197,2.72644,2.81934,], ]
electron_energies = [-4.4371, -4.03182, -3.59093, ]
hole_energies = [-6.10973, -6.1715, -6.2729, -6.31737, -6.41026, ]
layer_types = ['GaAs' , 'AlAs' , 'GaAs' , ]
thicknesses = [1.31792, 5.89121, 5.36577, ]
Eg = [1.519, 3.06, 1.519, ]
X = [4.57, 3.5, 4.57, ]
fitness = [-41.7454, -18.4143, -18.4143, -18.4143, -13.6282, -13.6282, -13.6282, -13.6282, -13.6282, -13.6282, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -12.5474, -1.8262, -1.8262, -1.8262, -1.53782, -1.25238, -0.895247, -0.58754, -0.587389, -0.587389, -0.587389, -0.587389, -0.587387, -0.587387, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, -0.587275, ]
runtimes = [175.407, 131.467, 110.65, 85.7637, 79.0347, 69.9852, 52.6441, 37.5667, 42.8635, 51.4225, 74.0551, 63.3183, 58.2625, 61.2941, 51.5934, 54.3046, 56.9434, 56.6022, 49.7226, 61.4422, 56.172, 54.2767, 51.6619, 61.5955, 59.3176, 56.8052, 48.9356, 52.5852, 52.3133, 67.5066, 55.7398, 50.3628, 52.4365, 49.2764, 57.0272, 63.4902, 51.9305, 53.0779, 55.868, 57.0975, 59.3308, 56.4535, 60.7855, 58.7626, 50.2933, 54.199, 54.3687, 54.8884, 50.5669, 60.4355, 51.0821, 49.5798, 62.7022, 46.0864, 48.6549, 55.4122, 51.4829, 44.8273, 57.556, 52.9843, 57.8597, 57.4331, 46.9552, 58.0689, 60.1218, 50.9893, 54.6838, 48.0434, 59.0511, 53.1514, 51.1633, 51.6827, 48.8718, 54.3968, 46.4085, 54.4128, 49.0517, 51.6176, 54.5702, 51.2624, 64.9953, 56.6085, 61.6591, 50.3016, 42.3684, 49.3114, 58.8177, 54.363, 48.3438, 53.8168, 54.3582, 55.897, 53.6976, 54.9446, 55.7814, 58.2307, 48.9852, 55.2884, 49.6637, 57.6319, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.131467, 0.242117, 0.327881, 0.406915, 0.4769, 0.529544, 0.567111, 0.609975, 0.661397, 0.735452, 0.798771, 0.857033, 0.918327, 0.969921, 1.02423, 1.08117, 1.13777, 1.18749, 1.24894, 1.30511, 1.35938, 1.41105, 1.47264, 1.53196, 1.58876, 1.6377, 1.69029, 1.7426, 1.81011, 1.86585, 1.91621, 1.96864, 2.01792, 2.07495, 2.13844, 2.19037, 2.24345, 2.29931, 2.35641, 2.41574, 2.4722, 2.53298, 2.59174, 2.64204, 2.69624, 2.7506, 2.80549, 2.85606, 2.9165, 2.96758, 3.01716, 3.07986, 3.12595, 3.1746, 3.23001, 3.2815, 3.32632, 3.38388, 3.43686, 3.49472, 3.55216, 3.59911, 3.65718, 3.7173, 3.76829, 3.82298, 3.87102, 3.93007, 3.98322, 4.03438, 4.08607, 4.13494, 4.18934, 4.23574, 4.29016, 4.33921, 4.39083, 4.4454, 4.49666, 4.56165, 4.61826, 4.67992, 4.73022, 4.77259, 4.8219, 4.88072, 4.93508, 4.98343, 5.03725, 5.0916, 5.1475, 5.2012, 5.25614, 5.31192, 5.37015, 5.41914, 5.47443, 5.52409, 5.58172, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.0201218,0.0201888,0.00711524,0.0288686,0.0726714,], [0.0525777,0.0768588,0.0837243,0.0317554,0.0283115,], [0.0228813,0.0395358,0.0358868,0.00952148,0.0572565,], ]
sum_error = 0.58727527
rel_error_matrix = [[0.0121765,0.0117773,0.00389091,0.0151212,0.0355216,], [0.02596,0.037259,0.0388087,0.0137036,0.0117633,], [0.00900241,0.0155589,0.0132041,0.00348012,0.0199043,], ]
thermal_error_matrix = [[0.773916,0.776493,0.273663,1.11033,2.79505,], [2.02222,2.95611,3.22016,1.22136,1.0889,], [0.880049,1.52061,1.38026,0.366211,2.20217,], ]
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
plt.title('Absolute Errors for Tansition Energies\nGaAs / AlAs / GaAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nGaAs / AlAs / GaAs')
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
plt.title('Quantum Well\nGaAs / AlAs / GaAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()