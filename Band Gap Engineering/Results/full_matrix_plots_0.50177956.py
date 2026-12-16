import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.66891,1.7423,1.85997,1.87238,2.01064,], [2.0566,2.12999,2.24766,2.26008,2.39833,], [2.52284,2.59623,2.7139,2.72631,2.86457,], ]
electron_energies = [-4.44494, -4.05724, -3.591, ]
hole_energies = [-6.11385, -6.18723, -6.30491, -6.31732, -6.45558, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , 'GaAs' , ]
thicknesses = [16.7339, 4.53191, 9.49712, 1.26069, ]
Eg = [3.06, 1.519, 3.06, 1.519, ]
X = [3.5, 4.57, 3.5, 4.57, ]
fitness = [-20.8494, -20.8494, -14.2292, -14.2292, -11.8804, -1.12138, -1.12138, -0.833602, -0.833602, -0.734345, -0.553322, -0.553322, -0.553133, -0.501853, -0.501853, -0.501853, -0.501853, -0.501851, -0.501851, -0.501851, -0.501814, -0.501814, -0.501814, -0.501814, -0.50179, -0.50179, -0.50179, -0.50179, -0.50179, -0.50179, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, -0.50178, ]
runtimes = [242.727, 164.891, 196.814, 198.616, 131.477, 118.45, 118.251, 115.545, 132.591, 146.55, 169.016, 166.765, 177.231, 156.369, 180.231, 190.233, 230.477, 225.332, 214.543, 224.39, 239.606, 251.516, 182.724, 243.031, 251.239, 250.638, 220.279, 238.183, 207.851, 244.324, 204.957, 232.92, 213.071, 241.608, 232.654, 197.926, 227.466, 236.474, 240.961, 251.24, 218.077, 229.391, 198.076, 237.546, 237.402, 233.237, 209.298, 218.541, 190.034, 223.393, 227.251, 225.726, 228.042, 249.048, 215.854, 245.446, 240.128, 219.764, 223.37, 245.359, 234.278, 230.949, 226.622, 227.952, 224.815, 241.544, 195.187, 214.275, 216.395, 211.431, 226.624, 203.01, 234.211, 222.79, 242.19, 227.2, 235.64, 218.695, 241.285, 218.073, 217.784, 258.286, 228.922, 249.988, 211.485, 220.539, 222.304, 211.292, 215.321, 213.678, 258.979, 246.046, 248.153, 221.875, 252.268, 223.799, 227.152, 218.207, 224.514, 226.451, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.164891, 0.361705, 0.560321, 0.691799, 0.810249, 0.9285, 1.04405, 1.17664, 1.32319, 1.4922, 1.65897, 1.8362, 1.99257, 2.1728, 2.36303, 2.59351, 2.81884, 3.03338, 3.25777, 3.49738, 3.7489, 3.93162, 4.17465, 4.42589, 4.67653, 4.89681, 5.13499, 5.34284, 5.58716, 5.79212, 6.02504, 6.23811, 6.47972, 6.71238, 6.9103, 7.13777, 7.37424, 7.6152, 7.86644, 8.08452, 8.31391, 8.51199, 8.74953, 8.98693, 9.22017, 9.42947, 9.64801, 9.83804, 10.0614, 10.2887, 10.5144, 10.7425, 10.9915, 11.2074, 11.4528, 11.6929, 11.9127, 12.1361, 12.3814, 12.6157, 12.8467, 13.0733, 13.3012, 13.526, 13.7676, 13.9628, 14.1771, 14.3934, 14.6049, 14.8315, 15.0345, 15.2687, 15.4915, 15.7337, 15.9609, 16.1965, 16.4152, 16.6565, 16.8746, 17.0924, 17.3507, 17.5796, 17.8296, 18.0411, 18.2616, 18.4839, 18.6952, 18.9105, 19.1242, 19.3832, 19.6292, 19.8774, 20.0992, 20.3515, 20.5753, 20.8025, 21.0207, 21.2452, 21.4716, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.0164001,0.0280857,0.031288,0.0367573,0.0351958,], [0.0312669,0.0671666,0.090308,0.0572333,0.008425,], [0.0188403,0.0551953,0.00395131,0.00964761,0.0120182,], ]
sum_error = 0.50177956
rel_error_matrix = [[0.00992436,0.016384,0.0171096,0.0192534,0.0172036,], [0.0154379,0.0325605,0.0418605,0.0246982,0.00350056,], [0.00741254,0.0217216,0.00145383,0.00352622,0.00417793,], ]
thermal_error_matrix = [[0.630773,1.08022,1.20339,1.41374,1.35369,], [1.20257,2.58333,3.47338,2.20128,0.324038,], [0.724627,2.1229,0.151974,0.371062,0.462239,], ]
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
plt.title('Absolute Errors for Tansition Energies\nAlAs / GaAs / AlAs / GaAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nAlAs / GaAs / AlAs / GaAs')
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
plt.title('Quantum Well\nAlAs / GaAs / AlAs / GaAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()