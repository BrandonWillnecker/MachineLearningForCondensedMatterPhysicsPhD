import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.65438,1.70855,1.79775,1.91968,2.06728,], [2.00961,2.06378,2.15298,2.27491,2.42251,], [2.4616,2.51576,2.60497,2.7269,2.8745,], ]
electron_energies = [-4.45276, -4.09753, -3.64554, ]
hole_energies = [-6.10715, -6.16131, -6.25052, -6.37244, -6.52004, ]
layer_types = ['GaAs' , 'AlAs' , 'Ge' , ]
thicknesses = [5.75014, 1, 1, ]
Eg = [1.519, 3.06, 0.67, ]
X = [4.57, 3.5, 4.03, ]
fitness = [-32.7881, -24.9339, -15.0145, -8.56467, -1.00533, -0.536719, -0.536564, -0.536564, -0.536564, -0.536564, -0.536564, -0.536461, -0.53643, -0.53643, -0.53643, -0.53643, -0.53643, -0.53643, -0.53643, -0.53643, -0.53643, -0.53643, -0.53643, -0.53643, -0.53643, -0.53643, -0.53643, -0.53643, -0.53643, -0.53643, -0.439969, -0.439969, -0.4398, -0.439706, -0.438274, -0.438274, -0.437266, -0.43373, -0.421163, -0.400941, -0.400941, -0.400941, -0.400941, -0.400941, -0.397692, -0.383873, -0.383873, -0.383873, -0.383873, -0.383873, -0.383873, -0.383873, -0.383873, -0.383873, -0.383873, -0.383873, -0.383873, -0.383873, -0.383873, -0.383873, -0.383873, -0.383873, -0.383873, -0.383873, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, -0.379038, ]
runtimes = [295.042, 355.802, 265.572, 228.681, 209.702, 163.826, 89.4002, 78.4475, 59.2536, 101.539, 91.5569, 84.5751, 92.6729, 106.113, 94.7779, 90.7425, 70.8804, 91.6562, 75.5052, 97.5428, 64.7267, 66.1423, 71.7429, 71.2579, 77.2052, 68.3677, 67.2816, 54.767, 71.5728, 56.0489, 95.3294, 90.292, 67.8383, 58.1277, 48.0281, 48.3121, 106.747, 70.0702, 73.0523, 31.4427, 30.201, 31.1527, 47.8522, 38.3888, 30.05, 55.1858, 44.8973, 33.0302, 31.5953, 46.5766, 26.9589, 40.9061, 44.3608, 60.0414, 30.4303, 36.1371, 30.9374, 56.9813, 45.0068, 66.1036, 39.3753, 46.9768, 39.2129, 49.6282, 44.1505, 36.3949, 52.4629, 32.37, 64.8889, 68.5539, 75.3206, 77.2881, 51.1043, 31.9717, 35.04, 39.3239, 93.114, 31.607, 55.8997, 40.7619, 49.9384, 37.9165, 55.4424, 36.2514, 32.9887, 32.5807, 44.9872, 47.0258, 66.1273, 51.528, 74.2487, 52.8239, 63.1804, 75.9149, 35.7166, 47.1944, 45.075, 40.155, 30.6048, 24.4589, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.355802, 0.621374, 0.850055, 1.05976, 1.22358, 1.31298, 1.39143, 1.45068, 1.55222, 1.64378, 1.72836, 1.82103, 1.92714, 2.02192, 2.11266, 2.18354, 2.2752, 2.3507, 2.44825, 2.51297, 2.57911, 2.65086, 2.72212, 2.79932, 2.86769, 2.93497, 2.98974, 3.06131, 3.11736, 3.21269, 3.30298, 3.37082, 3.42895, 3.47697, 3.52529, 3.63203, 3.7021, 3.77516, 3.8066, 3.8368, 3.86795, 3.9158, 3.95419, 3.98424, 4.03943, 4.08433, 4.11736, 4.14895, 4.19553, 4.22249, 4.26339, 4.30775, 4.36779, 4.39823, 4.43436, 4.4653, 4.52228, 4.56729, 4.63339, 4.67277, 4.71974, 4.75896, 4.80858, 4.85273, 4.88913, 4.94159, 4.97396, 5.03885, 5.10741, 5.18273, 5.26001, 5.31112, 5.34309, 5.37813, 5.41745, 5.51057, 5.54217, 5.59807, 5.63884, 5.68877, 5.72669, 5.78213, 5.81839, 5.85137, 5.88395, 5.92894, 5.97597, 6.04209, 6.09362, 6.16787, 6.2207, 6.28388, 6.35979, 6.39551, 6.4427, 6.48778, 6.52793, 6.55854, 6.583, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00187564,0.00566578,0.0309287,0.0105406,0.0214424,], [0.0157211,0.000951529,0.00437236,0.0423989,0.0157497,], [0.0800793,0.0252707,0.112883,0.0090642,0.00209451,], ]
sum_error = 0.3790381
rel_error_matrix = [[0.00113502,0.00330518,0.0169131,0.00552113,0.010481,], [0.00776221,0.000461274,0.00202672,0.0182966,0.00654394,], [0.0315064,0.00994504,0.0415337,0.00331298,0.000728121,], ]
thermal_error_matrix = [[0.07214,0.217915,1.18957,0.405408,0.824708,], [0.604657,0.0365973,0.168168,1.63073,0.605757,], [3.07997,0.97195,4.34164,0.348623,0.080558,], ]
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
plt.title('Absolute Errors for Tansition Energies\nGaAs / AlAs / Ge')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nGaAs / AlAs / Ge')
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
plt.title('Quantum Well\nGaAs / AlAs / Ge')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()