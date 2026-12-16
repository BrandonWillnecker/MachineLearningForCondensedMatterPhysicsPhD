import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.6511,1.70353,1.78992,1.90813,2.05153,], [1.99973,2.05217,2.13856,2.25677,2.40017,], [2.56162,2.61406,2.70045,2.81866,2.96206,], ]
electron_energies = [-4.45547, -4.10684, -3.54495, ]
hole_energies = [-6.10657, -6.15901, -6.2454, -6.36361, -6.50701, ]
layer_types = ['AlAs' , 'GaAs' , ]
thicknesses = [6.62513, 5.85394, ]
Eg = [3.06, 1.519, ]
X = [3.5, 4.57, ]
fitness = [-33.0251, -21.0847, -13.2234, -13.2231, -12.6455, -12.4392, -12.2244, -1.53385, -1.28656, -0.591988, -0.591701, -0.45994, -0.45994, -0.459295, -0.459295, -0.459023, -0.459023, -0.458857, -0.458687, -0.458687, -0.458589, -0.458589, -0.458589, -0.45841, -0.458338, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, -0.458275, ]
runtimes = [203.382, 105.818, 89.9932, 82.1855, 67.5707, 73.1269, 57.2459, 60.137, 45.1501, 57.112, 55.9738, 50.8805, 47.4004, 54.1895, 44.5448, 55.2079, 44.2898, 56.4257, 53.3754, 53.2588, 45.6447, 64.27, 56.9652, 54.4596, 51.2295, 64.6439, 65.379, 57.1693, 53.653, 56.444, 50.0683, 59.4857, 58.1167, 67.0886, 69.8437, 72.5104, 70.0346, 61.8195, 62.9393, 62.7623, 60.3167, 51.5958, 59.2434, 56.9768, 66.7171, 52.8842, 57.0847, 69.3692, 64.299, 56.4611, 57.4962, 59.078, 69.6525, 55.9418, 55.5712, 63.1526, 67.2773, 60.4984, 63.5656, 56.1346, 55.0703, 62.9208, 66.9094, 66.2611, 63.6929, 67.1124, 66.2702, 67.9868, 53.322, 52.648, 62.2167, 52.9153, 61.594, 51.5201, 66.1529, 65.2674, 56.5408, 56.392, 63.9377, 63.6544, 58.9878, 55.6802, 67.2111, 52.0369, 67.1402, 63.2285, 66.2691, 63.0957, 62.4899, 63.2568, 52.493, 55.984, 65.241, 67.1447, 64.613, 55.2103, 67.2981, 60.8118, 64.4737, 58.3071, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.105818, 0.195811, 0.277997, 0.345568, 0.418694, 0.47594, 0.536077, 0.581227, 0.638339, 0.694313, 0.745194, 0.792594, 0.846784, 0.891328, 0.946536, 0.990826, 1.04725, 1.10063, 1.15389, 1.19953, 1.2638, 1.32077, 1.37523, 1.42645, 1.4911, 1.55648, 1.61365, 1.6673, 1.72374, 1.77381, 1.8333, 1.89141, 1.9585, 2.02835, 2.10086, 2.17089, 2.23271, 2.29565, 2.35841, 2.41873, 2.47033, 2.52957, 2.58655, 2.65326, 2.70615, 2.76323, 2.8326, 2.8969, 2.95336, 3.01086, 3.06994, 3.13959, 3.19553, 3.2511, 3.31425, 3.38153, 3.44203, 3.5056, 3.56173, 3.6168, 3.67972, 3.74663, 3.81289, 3.87658, 3.9437, 4.00997, 4.07795, 4.13128, 4.18392, 4.24614, 4.29906, 4.36065, 4.41217, 4.47832, 4.54359, 4.60013, 4.65652, 4.72046, 4.78412, 4.8431, 4.89878, 4.96599, 5.01803, 5.08517, 5.1484, 5.21467, 5.27776, 5.34025, 5.40351, 5.456, 5.51199, 5.57723, 5.64437, 5.70899, 5.7642, 5.83149, 5.89231, 5.95678, 6.01509, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00140977,0.0106783,0.0387584,0.00100553,0.00569725,], [0.0256031,0.0106575,0.0187986,0.0605416,0.00659204,], [0.0199416,0.0730231,0.017406,0.082696,0.0854666,], ]
sum_error = 0.45827532
rel_error_matrix = [[0.000853108,0.00622927,0.0211947,0.000526693,0.0027848,], [0.0126414,0.00516648,0.00871371,0.0261258,0.00273897,], [0.00784582,0.0287375,0.00640431,0.0302256,0.0297111,], ]
thermal_error_matrix = [[0.0542219,0.410704,1.49071,0.0386742,0.219125,], [0.984733,0.409906,0.723023,2.32852,0.25354,], [0.766983,2.80858,0.669461,3.18061,3.28718,], ]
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
plt.title('Absolute Errors for Tansition Energies\nAlAs / GaAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nAlAs / GaAs')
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
plt.title('Quantum Well\nAlAs / GaAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()