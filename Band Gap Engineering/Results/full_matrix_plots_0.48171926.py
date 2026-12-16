import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64797,1.70949,1.80921,1.94086,2.08349,], [1.98205,2.04358,2.14329,2.27494,2.41757,], [2.51921,2.58073,2.68044,2.8121,2.95472,], ]
electron_energies = [-4.46188, -4.1278, -3.59065, ]
hole_energies = [-6.10986, -6.17138, -6.27109, -6.40274, -6.54537, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [2.88544, 5.12215, 19.6529, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-21.5849, -21.5849, -17.0881, -17.0872, -16.875, -16.875, -16.3798, -16.3771, -16.3745, -16.3745, -16.3733, -16.3732, -16.3685, -14.7765, -14.6049, -14.5554, -14.525, -14.5235, -14.5226, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -14.5225, -4.91107, -4.91107, -4.91107, -4.90909, -4.90749, -4.90749, -4.90638, -4.90638, -4.90516, -4.90472, -4.90472, -4.90452, -4.90421, -4.90421, -4.90417, -4.90417, -4.90415, -4.90415, -4.90411, -4.9041, -4.9041, -4.9041, -4.9041, -4.9041, -4.9041, -4.9041, -4.9041, -4.9041, -4.9041, -4.9041, -4.9041, -4.9041, -4.9041, -4.9041, -4.9041, -4.9041, -4.9041, -4.9041, -1.75024, -1.75024, -1.74364, -1.26181, -0.568138, -0.567685, -0.506248, -0.487202, -0.486142, -0.484788, -0.484788, -0.483051, -0.48303, -0.481719, ]
runtimes = [297.116, 334.695, 358.432, 320.425, 209.012, 94.3178, 84.409, 91.3049, 94.296, 121.916, 101.41, 125.896, 170.997, 166.842, 179.432, 166.026, 252.428, 163.586, 148.204, 154.717, 158.802, 184.72, 175.205, 175.029, 179.554, 162.84, 192.386, 167.612, 171.873, 195.726, 166.234, 177.931, 180.402, 170.047, 203.2, 160.327, 211.662, 169.121, 201.024, 219.427, 207.64, 186.394, 198.542, 173.056, 181.175, 195.319, 166.847, 169.706, 176.285, 195.485, 202.344, 196.772, 250.342, 205.192, 201.437, 250.324, 213.087, 257.956, 227.631, 281.161, 241.507, 254.566, 264.191, 222.637, 239.706, 238.889, 199.913, 253.664, 224.133, 253.922, 235.635, 263.812, 238.964, 259.873, 263.042, 263.125, 216.234, 261.027, 261.616, 249.042, 267.591, 233.835, 255.883, 255.756, 250.951, 283.815, 216.499, 283.24, 303.309, 275.675, 263.598, 234.283, 218.164, 265.805, 229.813, 242.72, 315.034, 283.989, 276.412, 243.404, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.334695, 0.693127, 1.01355, 1.22256, 1.31688, 1.40129, 1.4926, 1.58689, 1.70881, 1.81022, 1.93611, 2.10711, 2.27395, 2.45338, 2.61941, 2.87184, 3.03542, 3.18363, 3.33835, 3.49715, 3.68187, 3.85707, 4.0321, 4.21166, 4.3745, 4.56688, 4.73449, 4.90637, 5.10209, 5.26833, 5.44626, 5.62666, 5.79671, 5.99991, 6.16023, 6.3719, 6.54102, 6.74204, 6.96147, 7.16911, 7.3555, 7.55404, 7.7271, 7.90827, 8.10359, 8.27044, 8.44015, 8.61643, 8.81192, 9.01426, 9.21103, 9.46138, 9.66657, 9.868, 10.1183, 10.3314, 10.5894, 10.817, 11.0982, 11.3397, 11.5942, 11.8584, 12.0811, 12.3208, 12.5597, 12.7596, 13.0132, 13.2374, 13.4913, 13.7269, 13.9907, 14.2297, 14.4896, 14.7526, 15.0157, 15.232, 15.493, 15.7546, 16.0037, 16.2713, 16.5051, 16.761, 17.0167, 17.2677, 17.5515, 17.768, 18.0512, 18.3545, 18.6302, 18.8938, 19.1281, 19.3463, 19.6121, 19.8419, 20.0846, 20.3996, 20.6836, 20.96, 21.2034, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00453591,0.0047183,0.0194741,0.0317203,0.0376515,], [0.0432813,0.0192497,0.0140665,0.0423679,0.0108101,], [0.0224731,0.0396945,0.0374103,0.0761333,0.0781324,], ]
sum_error = 0.48171926
rel_error_matrix = [[0.00274486,0.00275246,0.0106493,0.016615,0.018404,], [0.0213699,0.00933171,0.00652023,0.0182832,0.00449157,], [0.00884182,0.0156214,0.0137646,0.0278269,0.0271614,], ]
thermal_error_matrix = [[0.174458,0.181473,0.749006,1.22001,1.44814,], [1.66467,0.740372,0.541018,1.62954,0.415774,], [0.86435,1.52671,1.43886,2.9282,3.00509,], ]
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