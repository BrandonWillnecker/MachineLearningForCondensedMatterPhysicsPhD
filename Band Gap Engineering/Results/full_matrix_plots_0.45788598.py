import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.65108,1.70351,1.78991,1.90812,2.05152,], [1.99969,2.05212,2.13852,2.25673,2.40013,], [2.5614,2.61384,2.70024,2.81845,2.96185,], ]
electron_energies = [-4.4555, -4.10688, -3.54517, ]
hole_energies = [-6.10657, -6.15901, -6.2454, -6.36362, -6.50702, ]
layer_types = ['AlAs' , 'GaAs' , ]
thicknesses = [11.8271, 5.81751, ]
Eg = [3.06, 1.519, ]
X = [3.5, 4.57, ]
fitness = [-36.2066, -20.5645, -20.4891, -20.4726, -0.711851, -0.532398, -0.50187, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, -0.457886, ]
runtimes = [240.3, 132.804, 113.598, 136.326, 96.9652, 90.8253, 120.88, 105.365, 112.54, 117.372, 97.1151, 98.6423, 113.316, 105.82, 101.81, 102.781, 101.692, 111.785, 106.39, 107.895, 111.685, 105.442, 98.4531, 102.366, 109.962, 109.374, 99.6198, 108.528, 102.105, 102.743, 101.995, 106.061, 116.816, 108.391, 104.312, 102.094, 106.143, 108.964, 105.631, 113.871, 103.898, 107.295, 113.774, 108.393, 110.868, 99.8657, 103.411, 115.649, 105.414, 104.666, 108.354, 126.225, 100.009, 100.858, 104.599, 106.114, 114.939, 114.512, 106.397, 100.575, 119.267, 108.955, 100.207, 102.541, 93.5534, 101.712, 101.997, 122.431, 123.953, 119.611, 112.686, 115.116, 128.595, 133.073, 107.912, 106.925, 101.496, 105.554, 119.923, 110.098, 119.314, 105.987, 114.422, 108.572, 114.005, 102.946, 115.366, 123.89, 125.044, 98.7824, 116.941, 109.222, 110.944, 121.287, 118.936, 112.144, 122.686, 116.034, 118.705, 115.49, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.132804, 0.246403, 0.382728, 0.479694, 0.570519, 0.691399, 0.796764, 0.909304, 1.02668, 1.12379, 1.22243, 1.33575, 1.44157, 1.54338, 1.64616, 1.74785, 1.85964, 1.96603, 2.07392, 2.18561, 2.29105, 2.3895, 2.49187, 2.60183, 2.71121, 2.81082, 2.91935, 3.02146, 3.1242, 3.2262, 3.33226, 3.44907, 3.55746, 3.66177, 3.76387, 3.87001, 3.97898, 4.08461, 4.19848, 4.30238, 4.40967, 4.52345, 4.63184, 4.74271, 4.84257, 4.94598, 5.06163, 5.16705, 5.27171, 5.38007, 5.50629, 5.6063, 5.70716, 5.81176, 5.91787, 6.03281, 6.14732, 6.25372, 6.35429, 6.47356, 6.58251, 6.68272, 6.78526, 6.87882, 6.98053, 7.08252, 7.20496, 7.32891, 7.44852, 7.56121, 7.67632, 7.80492, 7.93799, 8.0459, 8.15283, 8.25432, 8.35988, 8.4798, 8.5899, 8.70921, 8.8152, 8.92962, 9.03819, 9.1522, 9.25514, 9.37051, 9.4944, 9.61944, 9.71823, 9.83517, 9.94439, 10.0553, 10.1766, 10.2956, 10.4077, 10.5304, 10.6464, 10.7651, 10.8806, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00143266,0.0107031,0.0387751,0.00101936,0.00568295,], [0.0256469,0.0107033,0.0188363,0.0605764,0.00662732,], [0.0197215,0.0728011,0.0176198,0.082485,0.0852551,], ]
sum_error = 0.45788598
rel_error_matrix = [[0.000866959,0.00624374,0.0212038,0.000533936,0.00277781,], [0.012663,0.00518867,0.00873117,0.0261409,0.00275363,], [0.00775923,0.0286502,0.006483,0.0301484,0.0296376,], ]
thermal_error_matrix = [[0.0551022,0.411657,1.49135,0.0392061,0.218575,], [0.98642,0.411666,0.724472,2.32986,0.254897,], [0.75852,2.80004,0.677686,3.1725,3.27904,], ]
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