import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64793,1.70946,1.80917,1.94082,2.08214,], [1.98203,2.04356,2.14328,2.27492,2.41624,], [2.51715,2.57868,2.6784,2.81004,2.95136,], ]
electron_energies = [-4.46187, -4.12777, -3.59265, ]
hole_energies = [-6.1098, -6.17133, -6.27105, -6.40269, -6.54401, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [5.93115, 5.11261, 8.65674, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-90.193, -20.9188, -20.9188, -1.49221, -1.49221, -1.48163, -1.24508, -0.974212, -0.561153, -0.558734, -0.498578, -0.498529, -0.496286, -0.496263, -0.496257, -0.492129, -0.492129, -0.490376, -0.487612, -0.48525, -0.483595, -0.483369, -0.482795, -0.481976, -0.480771, -0.480301, -0.479824, -0.479477, -0.478806, -0.478697, -0.478192, -0.478192, -0.478192, -0.477886, -0.477841, -0.477499, -0.477267, -0.476987, -0.476812, -0.476777, -0.476737, -0.476607, -0.476479, -0.476306, -0.476243, -0.476243, -0.476176, -0.476176, -0.476176, -0.476152, -0.476152, -0.475965, -0.475965, -0.475965, -0.475965, -0.475965, -0.475965, -0.475965, -0.475965, -0.475965, -0.475965, -0.475965, -0.475965, -0.475965, -0.475965, -0.475965, -0.475965, -0.475965, -0.475965, -0.475917, -0.475917, -0.47591, -0.47591, -0.475902, -0.475902, -0.475832, -0.475832, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, -0.475817, ]
runtimes = [160.014, 81.0997, 56.5393, 56.3423, 49.5016, 55.093, 54.1234, 55.2091, 43.0416, 48.3143, 37.0531, 45.173, 69.6053, 66.1601, 79.5347, 73.6465, 65.3245, 78.7448, 72.1529, 78.834, 72.8939, 70.3095, 87.1134, 68.755, 80.0395, 75.0808, 89.623, 90.7222, 85.7652, 83.9745, 86.6096, 89.4696, 98.7955, 89.4214, 101.393, 91.6723, 106.017, 84.0692, 90.0126, 96.2664, 93.4018, 93.3432, 112.529, 91.7707, 112.457, 103.981, 102.595, 116.115, 109.524, 110.18, 106.733, 118.906, 115.277, 122.074, 106.49, 111.231, 106.481, 110.887, 123.863, 103.038, 98.9696, 101.224, 104.166, 107.539, 106.158, 106.485, 106.868, 107.447, 114.72, 106.369, 125.154, 120.469, 127.792, 110.133, 113.565, 119.637, 111.85, 114.405, 119.403, 121.768, 111.103, 108.785, 126.467, 114.138, 122.059, 99.7242, 123.139, 117.38, 116.506, 109.438, 126.403, 126.488, 126.435, 110.014, 116.928, 126.908, 105.384, 109.504, 118.829, 124.208, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.0810997, 0.137639, 0.193981, 0.243483, 0.298576, 0.352699, 0.407908, 0.45095, 0.499264, 0.536317, 0.58149, 0.651096, 0.717256, 0.79679, 0.870437, 0.935761, 1.01451, 1.08666, 1.16549, 1.23839, 1.3087, 1.39581, 1.46456, 1.5446, 1.61969, 1.70931, 1.80003, 1.8858, 1.96977, 2.05638, 2.14585, 2.24464, 2.33407, 2.43546, 2.52713, 2.63315, 2.71722, 2.80723, 2.9035, 2.9969, 3.09024, 3.20277, 3.29454, 3.407, 3.51098, 3.61357, 3.72969, 3.83921, 3.94939, 4.05613, 4.17503, 4.29031, 4.41238, 4.51887, 4.6301, 4.73658, 4.84747, 4.97133, 5.07437, 5.17334, 5.27457, 5.37873, 5.48627, 5.59243, 5.69892, 5.80578, 5.91323, 6.02795, 6.13432, 6.25947, 6.37994, 6.50773, 6.61787, 6.73143, 6.85107, 6.96292, 7.07732, 7.19673, 7.3185, 7.4296, 7.53838, 7.66485, 7.77899, 7.90105, 8.00077, 8.12391, 8.24129, 8.35779, 8.46723, 8.59364, 8.72012, 8.84656, 8.95657, 9.0735, 9.20041, 9.30579, 9.4153, 9.53413, 9.65833, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00458074,0.00475121,0.019509,0.0316807,0.0362983,], [0.0433061,0.0192626,0.0140812,0.0423875,0.0094769,], [0.0245323,0.0376472,0.0394595,0.0740793,0.0747647,], ]
sum_error = 0.4758172
rel_error_matrix = [[0.00277199,0.00277166,0.0106683,0.0165942,0.0177425,], [0.0213822,0.00933795,0.00652708,0.0182917,0.00393762,], [0.009652,0.0148157,0.0145186,0.0270761,0.0259907,], ]
thermal_error_matrix = [[0.176182,0.182739,0.750345,1.21849,1.39609,], [1.66562,0.740867,0.541586,1.63029,0.364496,], [0.943551,1.44797,1.51767,2.8492,2.87557,], ]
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