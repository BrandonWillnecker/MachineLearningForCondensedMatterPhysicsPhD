import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64793,1.70947,1.80918,1.94081,2.08202,], [1.98205,2.04359,2.1433,2.27493,2.41615,], [2.51712,2.57866,2.67837,2.80999,2.95121,], ]
electron_energies = [-4.46186, -4.12774, -3.59268, ]
hole_energies = [-6.10979, -6.17133, -6.27104, -6.40267, -6.54389, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [9.11986, 5.06319, 19.8227, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-46.3326, -21.0837, -20.3168, -17.2643, -10.5754, -0.480887, -0.475492, -0.475492, -0.475492, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475371, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, -0.475344, ]
runtimes = [250.361, 178.194, 104.152, 100.27, 139.484, 226.233, 296.23, 341.148, 360.52, 338.714, 332.687, 320.424, 304.472, 306.923, 284.676, 294.947, 271.95, 280.289, 298.175, 282.238, 279.066, 281.151, 272.865, 275.554, 279.035, 267.235, 283.464, 279.561, 269.674, 281.26, 270.601, 258.74, 297.897, 266.402, 286.08, 257.907, 251.407, 255.925, 277.056, 315.543, 320.309, 291.128, 279.759, 281.653, 294.809, 265.783, 274.991, 286.982, 273.802, 263.142, 287.706, 266.567, 275.781, 264.801, 258.23, 266.191, 276.461, 277.401, 277.166, 262.58, 270.497, 299.357, 273.034, 286.799, 270.107, 270.78, 268.214, 272.18, 274.02, 286.238, 272.567, 288.045, 292.554, 264.298, 283.078, 277.591, 264.915, 270.15, 275.858, 279.942, 279.999, 307.867, 317.986, 324.862, 327.239, 309.655, 321.624, 317.39, 308.193, 311.156, 326.372, 317.49, 339.653, 330.849, 300.478, 321.663, 318.536, 335.061, 311.218, 349.128, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.178194, 0.282346, 0.382616, 0.522099, 0.748332, 1.04456, 1.38571, 1.74623, 2.08494, 2.41763, 2.73805, 3.04253, 3.34945, 3.63413, 3.92907, 4.20102, 4.48131, 4.77949, 5.06172, 5.34079, 5.62194, 5.89481, 6.17036, 6.44939, 6.71663, 7.00009, 7.27965, 7.54933, 7.83059, 8.10119, 8.35993, 8.65783, 8.92423, 9.21031, 9.46821, 9.71962, 9.97555, 10.2526, 10.5681, 10.8885, 11.1796, 11.4593, 11.741, 12.0358, 12.3016, 12.5766, 12.8636, 13.1374, 13.4005, 13.6882, 13.9548, 14.2306, 14.4954, 14.7536, 15.0198, 15.2962, 15.5736, 15.8508, 16.1134, 16.3839, 16.6832, 16.9563, 17.2431, 17.5132, 17.784, 18.0522, 18.3244, 18.5984, 18.8846, 19.1572, 19.4452, 19.7378, 20.0021, 20.2852, 20.5627, 20.8277, 21.0978, 21.3737, 21.6536, 21.9336, 22.2415, 22.5595, 22.8843, 23.2116, 23.5212, 23.8428, 24.1602, 24.4684, 24.7796, 25.106, 25.4234, 25.7631, 26.0939, 26.3944, 26.7161, 27.0346, 27.3697, 27.6809, 28.03, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00458026,0.00474119,0.0195042,0.0316678,0.0361862,], [0.0432847,0.0192316,0.0140555,0.0423794,0.00938582,], [0.0245669,0.0376222,0.0394897,0.0740314,0.0746176,], ]
sum_error = 0.47534442
rel_error_matrix = [[0.0027717,0.00276581,0.0106657,0.0165875,0.0176877,], [0.0213716,0.00932292,0.00651514,0.0182882,0.00389978,], [0.0096656,0.0148059,0.0145297,0.0270586,0.0259396,], ]
thermal_error_matrix = [[0.176164,0.182354,0.750161,1.21799,1.39178,], [1.66479,0.739675,0.540596,1.62998,0.360993,], [0.94488,1.44701,1.51884,2.84736,2.86991,], ]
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