import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64793,1.70945,1.80918,1.94082,2.0821,], [1.98203,2.04355,2.14328,2.27492,2.4162,], [2.51711,2.57862,2.67835,2.80999,2.95128,], ]
electron_energies = [-4.46186, -4.12776, -3.59269, ]
hole_energies = [-6.10979, -6.17131, -6.27104, -6.40268, -6.54396, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [7.10922, 5.10762, 6.80596, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-30.169, -16.0924, -16.0924, -16.0924, -16.0924, -16.0924, -14.4116, -14.4116, -14.2403, -13.6448, -13.108, -13.0576, -12.8353, -12.2385, -12.1065, -11.8534, -11.6976, -11.3688, -11.3688, -11.1641, -11.0325, -10.8435, -10.8435, -10.7546, -0.509169, -0.493269, -0.493269, -0.49037, -0.488924, -0.488008, -0.485484, -0.484379, -0.484379, -0.483251, -0.482957, -0.481601, -0.481424, -0.48071, -0.480347, -0.479872, -0.479704, -0.479323, -0.479218, -0.478997, -0.478415, -0.478262, -0.478061, -0.477875, -0.477787, -0.477426, -0.477426, -0.47726, -0.4771, -0.476953, -0.476952, -0.476792, -0.476647, -0.476497, -0.476497, -0.476441, -0.476321, -0.476321, -0.476321, -0.476223, -0.476223, -0.476223, -0.476223, -0.476189, -0.476189, -0.476189, -0.476189, -0.476188, -0.476184, -0.476058, -0.476058, -0.476019, -0.475967, -0.475929, -0.475907, -0.475907, -0.475882, -0.475882, -0.475882, -0.475882, -0.475855, -0.475805, -0.475805, -0.475672, -0.475672, -0.475672, -0.475672, -0.475672, -0.475672, -0.475672, -0.475672, -0.475672, -0.475672, -0.475672, -0.475672, -0.475672, ]
runtimes = [131.677, 121.232, 78.7578, 63.2187, 62.0457, 57.3045, 55.9264, 54.3729, 41.8199, 36.8323, 35.3536, 28.5298, 39.5332, 33.2441, 44.1082, 40.386, 43.4242, 46.5655, 36.9919, 39.7005, 37.2131, 39.2206, 39.6025, 40.1819, 46.8381, 47.6036, 45.5209, 52.5708, 37.686, 49.1036, 50.9635, 48.5491, 50.5683, 44.8351, 52.0514, 49.1242, 52.1715, 55.0851, 55.1709, 57.651, 56.8462, 63.3484, 56.9061, 56.17, 53.1579, 67.6184, 57.6984, 71.1838, 72.2838, 69.2039, 66.7211, 76.9438, 77.6691, 74.9658, 81.5072, 77.7093, 77.8311, 79.9422, 77.6751, 84.7423, 83.1063, 88.5028, 82.7754, 85.5211, 92.7992, 89.0235, 86.0776, 88.7437, 89.6896, 90.2323, 93.7845, 88.0929, 77.8573, 99.5151, 97.3259, 107.227, 102.792, 85.1463, 104.931, 92.3236, 101.048, 97.036, 100.587, 106.623, 102.707, 89.5125, 99.6043, 105.331, 96.8087, 104.578, 106.179, 109.002, 103.26, 120.628, 114.522, 124.212, 107.582, 107.569, 105.751, 105.09, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.121232, 0.199989, 0.263208, 0.325254, 0.382558, 0.438485, 0.492858, 0.534677, 0.57151, 0.606863, 0.635393, 0.674926, 0.70817, 0.752279, 0.792665, 0.836089, 0.882654, 0.919646, 0.959347, 0.99656, 1.03578, 1.07538, 1.11556, 1.1624, 1.21001, 1.25553, 1.3081, 1.34578, 1.39489, 1.44585, 1.4944, 1.54497, 1.5898, 1.64186, 1.69098, 1.74315, 1.79824, 1.85341, 1.91106, 1.9679, 2.03125, 2.08816, 2.14433, 2.19749, 2.2651, 2.3228, 2.39399, 2.46627, 2.53547, 2.6022, 2.67914, 2.75681, 2.83177, 2.91328, 2.99099, 3.06882, 3.14876, 3.22644, 3.31118, 3.39429, 3.48279, 3.56557, 3.65109, 3.74389, 3.83291, 3.91899, 4.00773, 4.09742, 4.18765, 4.28144, 4.36953, 4.44739, 4.5469, 4.64423, 4.75146, 4.85425, 4.93939, 5.04433, 5.13665, 5.2377, 5.33473, 5.43532, 5.54194, 5.64465, 5.73416, 5.83377, 5.9391, 6.03591, 6.14048, 6.24666, 6.35567, 6.45893, 6.57955, 6.69408, 6.81829, 6.92587, 7.03344, 7.13919, 7.24428, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00458074,0.00476456,0.019508,0.0316774,0.0362611,], [0.0433071,0.0192769,0.0140812,0.0423918,0.00943875,], [0.0245762,0.03759,0.0395024,0.0740321,0.0746837,], ]
sum_error = 0.47567177
rel_error_matrix = [[0.00277199,0.00277944,0.0106678,0.0165925,0.0177243,], [0.0213827,0.00934488,0.00652708,0.0182935,0.00392177,], [0.00966926,0.0147932,0.0145344,0.0270589,0.0259626,], ]
thermal_error_matrix = [[0.176182,0.183252,0.750308,1.21836,1.39466,], [1.66566,0.741418,0.541586,1.63045,0.363029,], [0.945238,1.44577,1.51932,2.84739,2.87245,], ]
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