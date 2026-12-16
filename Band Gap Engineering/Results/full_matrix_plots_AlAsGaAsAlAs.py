import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64792,1.70946,1.80916,1.9408,2.08201,], [1.98201,2.04355,2.14325,2.27489,2.4161,], [2.51703,2.57857,2.67828,2.80991,2.95112,], ]
electron_energies = [-4.46185, -4.12776, -3.59273, ]
hole_energies = [-6.10977, -6.1713, -6.27101, -6.40264, -6.54386, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [12.471, 5.10404, 12.4267, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-44.153, -0.569961, -0.569961, -0.186885, -0.186885, -0.0224918, -0.0223075, -0.0223, -0.0222761, -0.0222481, -0.0222431, -0.0222396, -0.0220438, -0.0217698, -0.0217138, -0.0216941, -0.0216941, -0.0216935, -0.0216866, -0.0216858, -0.0216842, -0.0216842, -0.0216842, -0.0216838, -0.0216838, -0.0216838, -0.0216838, -0.0216816, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, -0.0216766, ]
runtimes = [765, 595, 437, 546, 664, 676, 703, 708, 734, 842, 880, 794, 858, 912, 969, 946, 956, 989, 1073, 1143, 974, 963, 1087, 1084, 1020, 1053, 898, 787, 824, 994, 1094, 994, 926, 907, 909, 880, 860, 937, 866, 832, 943, 856, 920, 851, 827, 956, 964, 914, 857, 878, 883, 844, 914, 831, 852, 909, 919, 941, 895, 842, 915, 889, 862, 906, 857, 938, 917, 1005, 908, 639, 656, 658, 759, 1024, 983, 1042, 960, 864, 829, 809, 774, 961, 1047, 960, 1018, 975, 938, 1008, 996, 1006, 932, 972, 960, 917, 1050, 825, 642, 646, 627, 622, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.595, 1.032, 1.578, 2.242, 2.918, 3.621, 4.329, 5.063, 5.905, 6.785, 7.579, 8.437, 9.349, 10.318, 11.264, 12.22, 13.209, 14.282, 15.425, 16.399, 17.362, 18.449, 19.533, 20.553, 21.606, 22.504, 23.291, 24.115, 25.109, 26.203, 27.197, 28.123, 29.03, 29.939, 30.819, 31.679, 32.616, 33.482, 34.314, 35.257, 36.113, 37.033, 37.884, 38.711, 39.667, 40.631, 41.545, 42.402, 43.28, 44.163, 45.007, 45.921, 46.752, 47.604, 48.513, 49.432, 50.373, 51.268, 52.11, 53.025, 53.914, 54.776, 55.682, 56.539, 57.477, 58.394, 59.399, 60.307, 60.946, 61.602, 62.26, 63.019, 64.043, 65.026, 66.068, 67.028, 67.892, 68.721, 69.53, 70.304, 71.265, 72.312, 73.272, 74.29, 75.265, 76.203, 77.211, 78.207, 79.213, 80.145, 81.117, 82.077, 82.994, 84.044, 84.869, 85.511, 86.157, 86.784, 87.406, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00458837,0.00475502,0.0195194,0.0316602,0.0361729,], [0.0433261,0.0192788,0.0141041,0.0424204,0.00933909,], [0.0246472,0.0375361,0.0395772,0.0739515,0.074532,], ]
sum_error = 0.47540855
rel_error_matrix = [[0.00277661,0.00277388,0.010674,0.0165835,0.0176812,], [0.0213921,0.00934581,0.00653769,0.0183059,0.00388036,], [0.00969721,0.014772,0.0145619,0.0270294,0.0259098,], ]
print('Layer Types',layer_types)
print('Thicknesses',thicknesses)
print('Sum Error',sum_error,'eV')
print('Average Runtime',ave_runtime,'ms')
print('Abs Error Matrix\n',np.matrix(abs_error_matrix))
print('Rel Error Matrix\n',np.matrix(rel_error_matrix))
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