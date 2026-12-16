import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.66895,1.74233,1.86003,1.87254,2.01067,], [2.05665,2.13003,2.24773,2.26024,2.39837,], [2.52291,2.59629,2.71399,2.7265,2.86463,], ]
electron_energies = [-4.44489, -4.05719, -3.59094, ]
hole_energies = [-6.11385, -6.18723, -6.30492, -6.31743, -6.45557, ]
layer_types = ['GaAs' , 'AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [1.25271, 17.6457, 4.56573, 10.3535, ]
Eg = [1.519, 3.06, 1.519, 3.06, ]
X = [4.57, 3.5, 4.57, 3.5, ]
fitness = [-38.2126, -27.7341, -23.0591, -16.192, -11.8853, -11.8853, -2.32819, -2.32819, -2.32819, -2.32819, -3.00534, -2.16711, -2.16711, -2.16711, -1.36354, -1.36354, -1.36354, -1.36354, -1.36354, -1.36354, -1.36354, -1.36354, -1.33395, -1.33395, -1.33395, -1.33395, -1.33395, -1.33395, -1.33395, -1.33395, -1.33395, -1.33395, -1.33395, -1.33395, -1.33395, -1.33395, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, -0.501351, ]
runtimes = [182.909, 120.603, 71.7693, 62.1182, 43.4821, 18.6359, 39.8256, 57.3739, 81.5017, 172.312, 231.236, 246.923, 254.937, 231.562, 290.586, 240.905, 254.909, 239.96, 263.829, 246.521, 242.135, 247.2, 252.224, 261.334, 256.659, 266.315, 265.306, 298.879, 249.823, 269.381, 245.337, 259.333, 252.664, 263.027, 243.842, 267.576, 253.434, 260.803, 246.115, 264.573, 247.994, 251.399, 246.338, 218.713, 258.405, 250.833, 234.698, 262.203, 272.765, 244.198, 268.786, 262.564, 273.444, 233.019, 264.221, 258.042, 256.576, 259.736, 249.511, 228.354, 268.721, 261.52, 272.207, 243.375, 249.883, 239.107, 249.375, 232.311, 278.061, 234.704, 252.11, 251.872, 231.119, 273.332, 248.027, 248.483, 238.522, 237.995, 256.019, 244.667, 226.972, 257.946, 230.59, 214.217, 236.951, 252.002, 247.518, 237.334, 236.285, 249.404, 264.098, 247.456, 221.105, 215.618, 272.336, 249.608, 273.755, 259.943, 270.772, 244.246, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.120603, 0.192372, 0.25449, 0.297973, 0.316608, 0.356434, 0.413808, 0.49531, 0.667621, 0.898858, 1.14578, 1.40072, 1.63228, 1.92287, 2.16377, 2.41868, 2.65864, 2.92247, 3.16899, 3.41112, 3.65832, 3.91055, 4.17188, 4.42854, 4.69486, 4.96016, 5.25904, 5.50887, 5.77825, 6.02358, 6.28292, 6.53558, 6.79861, 7.04245, 7.31003, 7.56346, 7.82426, 8.07038, 8.33495, 8.58294, 8.83434, 9.08068, 9.29939, 9.5578, 9.80863, 10.0433, 10.3055, 10.5783, 10.8225, 11.0913, 11.3538, 11.6273, 11.8603, 12.1245, 12.3826, 12.6391, 12.8989, 13.1484, 13.3767, 13.6455, 13.907, 14.1792, 14.4226, 14.6725, 14.9116, 15.1609, 15.3932, 15.6713, 15.906, 16.1581, 16.41, 16.6411, 16.9144, 17.1625, 17.411, 17.6495, 17.8875, 18.1435, 18.3882, 18.6151, 18.8731, 19.1037, 19.3179, 19.5548, 19.8068, 20.0544, 20.2917, 20.528, 20.7774, 21.0415, 21.2889, 21.51, 21.7257, 21.998, 22.2476, 22.5214, 22.7813, 23.0521, 23.2963, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.016443,0.0281196,0.0313462,0.0366024,0.0351639,], [0.0313175,0.0672081,0.0903738,0.0570707,0.00838542,], [0.0187714,0.0552552,0.00386715,0.00946665,0.0119603,], ]
sum_error = 0.5013511
rel_error_matrix = [[0.00995033,0.0164038,0.0171414,0.0191722,0.017188,], [0.0154629,0.0325806,0.041891,0.024628,0.00348411,], [0.00738543,0.0217451,0.00142287,0.00346008,0.00415779,], ]
thermal_error_matrix = [[0.632424,1.08152,1.20562,1.40778,1.35246,], [1.20452,2.58492,3.47591,2.19503,0.322516,], [0.721977,2.1252,0.148737,0.364102,0.46001,], ]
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
plt.title('Absolute Errors for Tansition Energies\nGaAs / AlAs / GaAs / AlAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nGaAs / AlAs / GaAs / AlAs')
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
plt.title('Quantum Well\nGaAs / AlAs / GaAs / AlAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()