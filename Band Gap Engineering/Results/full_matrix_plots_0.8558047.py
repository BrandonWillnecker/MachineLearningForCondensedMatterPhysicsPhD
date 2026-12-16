import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.77889,1.82907,1.89035,2.05175,2.09737,], [2.0317,2.08188,2.14316,2.30456,2.35017,], [2.50244,2.55261,2.6139,2.7753,2.82091,], ]
electron_energies = [-4.3476, -4.0948, -3.62406, ]
hole_energies = [-6.1265, -6.17667, -6.23796, -6.39936, -6.44497, ]
layer_types = ['GaAs' , 'AlAs' , 'GaAs' , ]
thicknesses = [2.36855, 1, 3.864, ]
Eg = [1.519, 3.06, 1.519, ]
X = [4.57, 3.5, 4.57, ]
fitness = [-2.01129, -2.01129, -1.6313, -1.61957, -1.4595, -1.10487, -1.01331, -0.970793, -0.970793, -0.970793, -0.97073, -0.97069, -0.97069, -0.970659, -0.970477, -0.970477, -0.970477, -0.970477, -0.970477, -0.970477, -0.970477, -0.970477, -0.970477, -0.97046, -0.97046, -0.970442, -0.970264, -0.970024, -0.970024, -0.969902, -0.969479, -0.969375, -0.969375, -0.969375, -0.968787, -0.968787, -0.968085, -0.968085, -0.96765, -0.966586, -0.966586, -0.964671, -0.963894, -0.963894, -0.963894, -0.963894, -0.963894, -0.963894, -0.95866, -0.95866, -0.95866, -0.955499, -0.955499, -0.955499, -0.955499, -0.955499, -0.951621, -0.947235, -0.947235, -0.938045, -0.938045, -0.938045, -0.924982, -0.916341, -0.892099, -0.857256, -0.857256, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, -0.855805, ]
runtimes = [291.376, 190.116, 199.583, 223.108, 171.215, 156.836, 133.22, 109.897, 94.3444, 73.0344, 55.1679, 63.6738, 56.9102, 60.1781, 52.9475, 63.8202, 86.3681, 73.4572, 90.2696, 79.2155, 133.03, 105.096, 70.0968, 90.1455, 64.8369, 74.6119, 90.1525, 89.0476, 54.066, 55.0788, 120.074, 112.393, 46.5132, 84.9694, 66.1726, 76.8513, 63.2537, 66.0588, 43.1056, 56.8389, 59.3239, 69.1048, 45.4852, 59.2209, 62.2506, 52.7613, 74.7919, 74.3278, 106.189, 61.1826, 59.3116, 77.2675, 103.343, 39.6188, 84.2235, 59.5204, 90.1859, 62.1233, 63.8111, 78.3097, 48.8215, 44.7953, 60.5863, 55.8835, 89.2015, 93.9965, 49.6522, 46.5576, 102.133, 84.316, 116.115, 42.7316, 61.4571, 61.1984, 37.6762, 46.1845, 80.9804, 135.708, 73.5509, 87.4719, 66.2892, 82.9034, 87.1513, 91.859, 56.2063, 47.3674, 111.081, 66.8193, 42.0567, 59.6846, 71.7548, 64.9665, 51.5969, 47.5314, 74.0084, 81.02, 44.6171, 97.5895, 43.5337, 55.6319, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.190116, 0.389699, 0.612808, 0.784023, 0.940859, 1.07408, 1.18398, 1.27832, 1.35135, 1.40652, 1.4702, 1.52711, 1.58728, 1.64023, 1.70405, 1.79042, 1.86388, 1.95415, 2.03336, 2.16639, 2.27149, 2.34159, 2.43173, 2.49657, 2.57118, 2.66133, 2.75038, 2.80445, 2.85953, 2.9796, 3.09199, 3.13851, 3.22347, 3.28965, 3.3665, 3.42975, 3.49581, 3.53892, 3.59576, 3.65508, 3.72418, 3.76967, 3.82889, 3.89114, 3.9439, 4.01869, 4.09302, 4.19921, 4.26039, 4.31971, 4.39697, 4.50032, 4.53993, 4.62416, 4.68368, 4.77386, 4.83599, 4.8998, 4.97811, 5.02693, 5.07172, 5.13231, 5.18819, 5.2774, 5.37139, 5.42104, 5.4676, 5.56974, 5.65405, 5.77017, 5.8129, 5.87435, 5.93555, 5.97323, 6.01941, 6.10039, 6.2361, 6.30965, 6.39712, 6.46341, 6.54632, 6.63347, 6.72533, 6.78153, 6.8289, 6.93998, 7.0068, 7.04886, 7.10854, 7.1803, 7.24526, 7.29686, 7.34439, 7.4184, 7.49942, 7.54404, 7.64163, 7.68516, 7.74079, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.126384,0.114859,0.0616697,0.142614,0.0515294,], [0.00636506,0.0190547,0.0141957,0.0127468,0.0565851,], [0.0392456,0.01158,0.103958,0.0393355,0.0556817,], ]
sum_error = 0.8558047
rel_error_matrix = [[0.0764798,0.067004,0.0337236,0.0747009,0.0251874,], [0.00314272,0.00923716,0.00658013,0.0055007,0.0235109,], [0.0154408,0.00455719,0.0382502,0.0143772,0.0193568,], ]
thermal_error_matrix = [[4.86091,4.41766,2.37191,5.48517,1.9819,], [0.24481,0.732871,0.545988,0.490262,2.17635,], [1.50945,0.445384,3.9984,1.5129,2.1416,], ]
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