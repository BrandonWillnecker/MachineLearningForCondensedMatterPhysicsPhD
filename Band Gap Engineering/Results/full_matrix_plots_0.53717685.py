import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.66767,1.72717,1.82313,1.8767,1.96429,], [2.05743,2.11694,2.21289,2.26646,2.35405,], [2.55198,2.61149,2.70744,2.76101,2.8486,], ]
electron_energies = [-4.44133, -4.05156, -3.55702, ]
hole_energies = [-6.109, -6.1685, -6.26446, -6.31802, -6.40561, ]
layer_types = ['GaAs' , 'AlAs' , 'GaAs' , ]
thicknesses = [1.27164, 1.06715, 5.37292, ]
Eg = [1.519, 3.06, 1.519, ]
X = [4.57, 3.5, 4.57, ]
fitness = [-25.6585, -25.6585, -17.528, -10.4753, -10.2647, -0.587276, -0.58261, -0.58261, -0.578533, -0.578533, -0.575991, -0.575991, -0.574417, -0.574417, -0.570269, -0.567317, -0.558579, -0.558579, -0.554517, -0.554517, -0.546658, -0.546658, -0.539312, -0.539312, -0.539312, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537428, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, -0.537177, ]
runtimes = [158.316, 74.2713, 50.9114, 54.611, 66.0083, 66.5999, 35.3842, 31.4931, 38.9506, 27.6404, 31.7068, 30.5896, 33.4552, 36.7452, 32.0069, 32.0676, 29.9424, 29.6635, 26.9618, 36.0351, 32.3853, 32.7751, 28.7567, 27.2772, 24.5009, 27.5669, 29.3759, 27.8795, 26.0275, 36.3922, 23.8742, 23.7913, 29.3213, 27.401, 21.9847, 28.4534, 34.6772, 24.8785, 25.3466, 25.2662, 25.0335, 21.4094, 24.0213, 24.0671, 25.8745, 31.1705, 26.9272, 30.1158, 31.9085, 27.8271, 25.9502, 31.078, 26.5633, 25.8329, 30.2533, 21.6562, 28.63, 27.6384, 29.9843, 27.7543, 25.6459, 27.9359, 23.5875, 25.6732, 21.91, 29.9838, 26.3328, 25.6062, 30.3017, 21.0293, 21.0965, 27.6924, 28.4087, 32.7857, 27.5639, 24.2494, 25.1681, 27.5608, 23.6595, 28.4281, 26.9676, 30.9342, 29.2387, 17.2953, 29.0095, 30.6587, 21.08, 27.2096, 24.7822, 27.336, 29.6195, 22.41, 23.2408, 22.4045, 24.2551, 26.8438, 21.1803, 26.3633, 26.3528, 28.3453, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.0742713, 0.125183, 0.179794, 0.245802, 0.312402, 0.347786, 0.379279, 0.41823, 0.44587, 0.477577, 0.508167, 0.541622, 0.578367, 0.610374, 0.642442, 0.672384, 0.702047, 0.729009, 0.765044, 0.79743, 0.830205, 0.858961, 0.886239, 0.910739, 0.938306, 0.967682, 0.995562, 1.02159, 1.05798, 1.08186, 1.10565, 1.13497, 1.16237, 1.18435, 1.21281, 1.24748, 1.27236, 1.29771, 1.32298, 1.34801, 1.36942, 1.39344, 1.41751, 1.44338, 1.47455, 1.50148, 1.53159, 1.5635, 1.59133, 1.61728, 1.64836, 1.67492, 1.70076, 1.73101, 1.75266, 1.78129, 1.80893, 1.83892, 1.86667, 1.89232, 1.92025, 1.94384, 1.96951, 1.99142, 2.02141, 2.04774, 2.07335, 2.10365, 2.12468, 2.14577, 2.17347, 2.20188, 2.23466, 2.26222, 2.28647, 2.31164, 2.3392, 2.36286, 2.39129, 2.41826, 2.44919, 2.47843, 2.49573, 2.52474, 2.55539, 2.57647, 2.60368, 2.62847, 2.6558, 2.68542, 2.70783, 2.73107, 2.75348, 2.77773, 2.80458, 2.82576, 2.85212, 2.87847, 2.90682, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.0151594,0.0129614,0.00555432,0.0324429,0.0815516,], [0.0320961,0.0541122,0.0555356,0.050849,0.0527108,], [0.0102983,0.0704503,0.0104144,0.0250461,0.0279946,], ]
sum_error = 0.53717685
rel_error_matrix = [[0.00917355,0.00756113,0.00303733,0.0169935,0.0398622,], [0.0158473,0.0262321,0.0257424,0.0219431,0.0219011,], [0.00405175,0.027725,0.00383183,0.00915441,0.00973187,], ]
thermal_error_matrix = [[0.583053,0.498515,0.213628,1.2478,3.1366,], [1.23447,2.08124,2.13598,1.95573,2.02734,], [0.396087,2.70963,0.400552,0.963312,1.07672,], ]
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