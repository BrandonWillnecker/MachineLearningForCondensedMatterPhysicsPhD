import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.63024,1.68043,1.76866,1.88489,2.02714,], [2.02004,2.07024,2.15847,2.2747,2.41695,], [2.48777,2.53797,2.6262,2.74243,2.88468,], ]
electron_energies = [-4.47198, -4.08218, -3.61445, ]
hole_energies = [-6.10222, -6.15241, -6.24064, -6.35687, -6.49913, ]
layer_types = ['AlAs' , 'GaAs' , 'GaP' , ]
thicknesses = [3.45552, 4.34353, 1.22115, ]
Eg = [3.06, 1.519, 2.26, ]
X = [3.5, 4.57, 3.8, ]
fitness = [-45.062, -21.2448, -12.7961, -7.90024, -5.28817, -3.94534, -1.91996, -1.88643, -1.24364, -1.24364, -0.906874, -0.906874, -0.617337, -0.611173, -0.611173, -0.420813, -0.420813, -0.420813, -0.407706, -0.394204, -0.394204, -0.389273, -0.389011, -0.389011, -0.388878, -0.388878, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, -0.388821, ]
runtimes = [534.185, 294.878, 163.002, 138.42, 137.588, 127.306, 97.502, 61.7518, 62.0278, 61.2817, 54.9629, 64.9148, 73.9315, 67.8239, 81.4993, 90.7344, 71.854, 69.1615, 77.0785, 97.8797, 106.712, 120.52, 85.2039, 86.6081, 77.568, 95.296, 94.5753, 94.2038, 97.9718, 102.825, 105.162, 99.9877, 107.938, 104.301, 102.172, 108.833, 105.319, 107.071, 114.478, 111.512, 111.524, 93.71, 111.775, 120.379, 108.838, 102.603, 89.2981, 98.8402, 93.7528, 96.7891, 91.9839, 98.185, 115.424, 100.092, 92.9288, 100.78, 96.2526, 95.0255, 101.944, 102.249, 96.563, 96.5424, 102.736, 87.913, 94.57, 100.131, 100.344, 105.24, 93.4702, 107.198, 109.814, 108.215, 93.9987, 95.1842, 110.472, 89.3079, 108.125, 92.7404, 104.729, 106.968, 130.404, 100.048, 123.479, 103.819, 111.834, 103.051, 120.109, 92.0922, 93.1391, 101.026, 94.8727, 89.5573, 94.3672, 94.2788, 108.238, 102.817, 106.571, 99.2521, 102.149, 106.311, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.294878, 0.45788, 0.5963, 0.733888, 0.861194, 0.958696, 1.02045, 1.08248, 1.14376, 1.19872, 1.26363, 1.33757, 1.40539, 1.48689, 1.57762, 1.64948, 1.71864, 1.79572, 1.8936, 2.00031, 2.12083, 2.20603, 2.29264, 2.37021, 2.46551, 2.56008, 2.65428, 2.75226, 2.85508, 2.96024, 3.06023, 3.16817, 3.27247, 3.37464, 3.48348, 3.5888, 3.69587, 3.81034, 3.92186, 4.03338, 4.12709, 4.23887, 4.35924, 4.46808, 4.57069, 4.65998, 4.75882, 4.85258, 4.94937, 5.04135, 5.13954, 5.25496, 5.35505, 5.44798, 5.54876, 5.64501, 5.74004, 5.84198, 5.94423, 6.04079, 6.13734, 6.24007, 6.32799, 6.42256, 6.52269, 6.62303, 6.72827, 6.82174, 6.92894, 7.03875, 7.14697, 7.24097, 7.33615, 7.44662, 7.53593, 7.64406, 7.7368, 7.84153, 7.94849, 8.0789, 8.17895, 8.30242, 8.40624, 8.51808, 8.62113, 8.74124, 8.83333, 8.92647, 9.02749, 9.12237, 9.21192, 9.30629, 9.40057, 9.50881, 9.61162, 9.71819, 9.81745, 9.9196, 10.0259, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.0222714,0.033782,0.060022,0.0242475,0.0186934,], [0.0052917,0.00741172,0.00111079,0.0426106,0.0101902,], [0.0539093,0.00306988,0.0916588,0.00646472,0.00808668,], ]
sum_error = 0.3888209
rel_error_matrix = [[0.0134773,0.019707,0.0328225,0.0127008,0.00913731,], [0.00261275,0.00359299,0.000514886,0.018388,0.00423401,], [0.0212101,0.00120812,0.0337247,0.00236287,0.0028112,], ]
thermal_error_matrix = [[0.856592,1.29931,2.30854,0.932597,0.718979,], [0.203527,0.285066,0.0427228,1.63887,0.391933,], [2.07343,0.118072,3.52534,0.248643,0.311026,], ]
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
plt.title('Absolute Errors for Tansition Energies\nAlAs / GaAs / GaP')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nAlAs / GaAs / GaP')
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
plt.title('Quantum Well\nAlAs / GaAs / GaP')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()