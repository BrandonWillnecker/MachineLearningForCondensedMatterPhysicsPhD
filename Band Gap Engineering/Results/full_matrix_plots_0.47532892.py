import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64795,1.70948,1.80919,1.94083,2.08204,], [1.98206,2.04359,2.1433,2.27494,2.41615,], [2.51709,2.57863,2.67834,2.80997,2.95119,], ]
electron_energies = [-4.46186, -4.12775, -3.59272, ]
hole_energies = [-6.10981, -6.17134, -6.27105, -6.40269, -6.5439, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [11.6966, 5.07343, 9.28014, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-33.2694, -22.6061, -10.4867, -5.49217, -5.49217, -1.01222, -1.01222, -0.958786, -0.506737, -0.476336, -0.476336, -0.47629, -0.475654, -0.475613, -0.475516, -0.475516, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475385, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, -0.475329, ]
runtimes = [489.743, 275.394, 187.361, 133.094, 139.103, 158.102, 134.411, 163.762, 164.712, 134.764, 147.871, 309.359, 535.392, 557.824, 639.224, 668.907, 711.185, 726.167, 791.118, 714.127, 694.631, 692.784, 666.943, 700.707, 688.273, 698.319, 687.576, 704.215, 667.287, 682.51, 710.847, 663.319, 675.855, 714.573, 695.881, 672.826, 662.369, 635.753, 553.956, 527.14, 520.444, 531.596, 506.648, 498, 489.132, 472.309, 489.525, 520.315, 500.557, 484.686, 511.957, 519.714, 523.36, 496.282, 520.055, 516.198, 510.623, 548.546, 483.193, 498.254, 533.764, 499.788, 531.89, 492.706, 539.14, 529.401, 488.056, 493.176, 501.629, 485.661, 496.723, 494.524, 482.16, 528.443, 498.076, 507.519, 514.604, 523.607, 514.359, 516.133, 511.834, 500.975, 510.57, 516.716, 505.474, 504.214, 545.734, 517.343, 484.307, 495.239, 501.401, 517.479, 501.079, 492.667, 510.549, 477.281, 482.066, 509.422, 518.948, 507.073, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.275394, 0.462755, 0.595849, 0.734952, 0.893054, 1.02747, 1.19123, 1.35594, 1.4907, 1.63857, 1.94793, 2.48333, 3.04115, 3.68037, 4.34928, 5.06047, 5.78663, 6.57775, 7.29188, 7.98651, 8.67929, 9.34624, 10.0469, 10.7352, 11.4335, 12.1211, 12.8253, 13.4926, 14.1751, 14.886, 15.5493, 16.2251, 16.9397, 17.6356, 18.3084, 18.9708, 19.6065, 20.1605, 20.6876, 21.2081, 21.7397, 22.2463, 22.7443, 23.2335, 23.7058, 24.1953, 24.7156, 25.2162, 25.7009, 26.2128, 26.7325, 27.2559, 27.7522, 28.2722, 28.7884, 29.299, 29.8476, 30.3308, 30.829, 31.3628, 31.8626, 32.3945, 32.8872, 33.4263, 33.9557, 34.4438, 34.937, 35.4386, 35.9242, 36.421, 36.9155, 37.3977, 37.9261, 38.4242, 38.9317, 39.4463, 39.9699, 40.4843, 41.0004, 41.5122, 42.0132, 42.5238, 43.0405, 43.546, 44.0502, 44.5959, 45.1133, 45.5976, 46.0928, 46.5942, 47.1117, 47.6128, 48.1054, 48.616, 49.0933, 49.5753, 50.0847, 50.6037, 51.1108, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00456309,0.00473452,0.0194966,0.0316864,0.0362029,], [0.0432789,0.0192363,0.0140593,0.0423722,0.00939107,], [0.0245872,0.0375915,0.0395195,0.0740125,0.0745969,], ]
sum_error = 0.47532892
rel_error_matrix = [[0.00276131,0.00276192,0.0106615,0.0165972,0.0176959,], [0.0213688,0.00932523,0.00651691,0.0182851,0.00390196,], [0.00967358,0.0147938,0.0145407,0.0270517,0.0259324,], ]
thermal_error_matrix = [[0.175504,0.182097,0.749868,1.21871,1.39242,], [1.66457,0.739859,0.540743,1.6297,0.361195,], [0.94566,1.44583,1.51998,2.84664,2.86911,], ]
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