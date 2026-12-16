import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.63054,1.69516,1.79233,1.92017,2.07565,], [1.96318,2.0278,2.12497,2.25281,2.40829,], [2.48047,2.54508,2.64226,2.7701,2.92558,], ]
electron_energies = [-4.48126, -4.14862, -3.63134, ]
hole_energies = [-6.11181, -6.17642, -6.27359, -6.40144, -6.55691, ]
layer_types = ['AlAs' , 'GaAs' , 'Ge' , ]
thicknesses = [4.45125, 4.71756, 1.07706, ]
Eg = [3.06, 1.519, 0.67, ]
X = [3.5, 4.57, 4.03, ]
fitness = [-27.6426, -26.9683, -19.2263, -16.7589, -14.7665, -4.45315, -4.12055, -2.38893, -2.38893, -1.89421, -1.77036, -1.77036, -1.33486, -1.2124, -0.790728, -0.790728, -0.789935, -0.789935, -0.789449, -0.789449, -0.789449, -0.789449, -0.78875, -0.788259, -0.788259, -0.78769, -0.78769, -0.78769, -0.787323, -0.787323, -0.787323, -0.786691, -0.786691, -0.786691, -0.786691, -0.786691, -0.786691, -0.786691, -0.786304, -0.786304, -0.786304, -0.785929, -0.785929, -0.785485, -0.785485, -0.784952, -0.784952, -0.784952, -0.784713, -0.784461, -0.542944, -0.541729, -0.541729, -0.541729, -0.541194, -0.541194, -0.541194, -0.540669, -0.54017, -0.54017, -0.54017, -0.54017, -0.539812, -0.539812, -0.539812, -0.539812, -0.539812, -0.539426, -0.539426, -0.539426, -0.539127, -0.539127, -0.538751, -0.538751, -0.538751, -0.538751, -0.538751, -0.538751, -0.538751, -0.538751, -0.538751, -0.538751, -0.538751, -0.538751, -0.538751, -0.538335, -0.538335, -0.538335, -0.538335, -0.538065, -0.538065, -0.538065, -0.537784, -0.537784, -0.537784, -0.537784, -0.537784, -0.537784, -0.537784, -0.537784, ]
runtimes = [298.754, 271.948, 151.216, 134.823, 163.17, 61.9346, 45.1172, 25.5375, 29.3498, 29.7303, 76.1088, 52.6069, 32.9909, 31.0817, 59.8606, 46.1198, 36.8057, 35.5889, 40.4651, 32.4007, 40.0149, 52.1187, 53.1391, 42.4761, 43.7766, 53.1661, 32.6441, 37.5136, 37.386, 72.4922, 40.419, 62.5353, 76.45, 67.3462, 41.5235, 39.9675, 36.0804, 63.2123, 51.1556, 83.1977, 70.8437, 45.066, 25.3383, 61.6265, 40.758, 47.3217, 92.1622, 50.6178, 49.256, 47.1492, 40.4365, 38.5993, 52.4456, 47.957, 53.2634, 57.8277, 65.7237, 42.6135, 73.5151, 57.8651, 77.3558, 50.7858, 55.0372, 43.6319, 44.2072, 45.189, 46.1861, 54.2548, 54.8493, 61.2493, 35.7842, 43.9133, 39.6056, 74.0055, 42.7324, 53.8585, 56.164, 44.5163, 63.6086, 36.1279, 62.4773, 52.4844, 61.7719, 44.1898, 46.7661, 107.359, 40.7377, 67.4815, 55.6417, 52.6862, 46.5504, 91.3787, 61.5427, 55.5666, 77.5005, 54.164, 44.9623, 56.616, 53.1181, 61.28, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.271948, 0.423164, 0.557987, 0.721157, 0.783092, 0.828209, 0.853747, 0.883096, 0.912827, 0.988936, 1.04154, 1.07453, 1.10562, 1.16548, 1.2116, 1.2484, 1.28399, 1.32446, 1.35686, 1.39687, 1.44899, 1.50213, 1.5446, 1.58838, 1.64155, 1.67419, 1.71171, 1.74909, 1.82158, 1.862, 1.92454, 2.00099, 2.06833, 2.10986, 2.14982, 2.18591, 2.24912, 2.30027, 2.38347, 2.45431, 2.49938, 2.52472, 2.58635, 2.6271, 2.67443, 2.76659, 2.8172, 2.86646, 2.91361, 2.95405, 2.99265, 3.04509, 3.09305, 3.14631, 3.20414, 3.26986, 3.31248, 3.38599, 3.44386, 3.52121, 3.572, 3.62704, 3.67067, 3.71487, 3.76006, 3.80625, 3.8605, 3.91535, 3.9766, 4.01239, 4.0563, 4.09591, 4.16991, 4.21264, 4.2665, 4.32267, 4.36718, 4.43079, 4.46692, 4.5294, 4.58188, 4.64365, 4.68784, 4.73461, 4.84197, 4.88271, 4.95019, 5.00583, 5.05852, 5.10507, 5.19644, 5.25799, 5.31355, 5.39105, 5.44522, 5.49018, 5.5468, 5.59991, 5.66119, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.0219653,0.0190558,0.0363513,0.0110332,0.0298109,], [0.0621521,0.0350287,0.0323851,0.0644965,0.00152802,], [0.0612104,0.00404906,0.0755954,0.0341382,0.0489838,], ]
sum_error = 0.53778386
rel_error_matrix = [[0.0132921,0.0111164,0.0198784,0.00577914,0.0145715,], [0.0306873,0.0169809,0.0150115,0.0278325,0.000634889,], [0.0240826,0.00159347,0.0278144,0.0124776,0.0170284,], ]
thermal_error_matrix = [[0.844818,0.732917,1.39813,0.424353,1.14657,], [2.39047,1.34726,1.24558,2.48064,0.0587702,], [2.35425,0.155733,2.90751,1.31301,1.88399,], ]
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
plt.title('Absolute Errors for Tansition Energies\nAlAs / GaAs / Ge')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nAlAs / GaAs / Ge')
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
plt.title('Quantum Well\nAlAs / GaAs / Ge')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()