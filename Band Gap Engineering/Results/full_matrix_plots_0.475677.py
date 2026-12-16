import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64793,1.70946,1.80917,1.94081,2.08208,], [1.98201,2.04354,2.14325,2.27489,2.41616,], [2.5171,2.57863,2.67834,2.80998,2.95125,], ]
electron_energies = [-4.46185, -4.12777, -3.59268, ]
hole_energies = [-6.10978, -6.17131, -6.27102, -6.40266, -6.54393, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [9.96715, 5.16062, 6.5638, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-43.8903, -37.3944, -37.3944, -37.3944, -1.02014, -0.761642, -0.502456, -0.502456, -0.476348, -0.476315, -0.476315, -0.476231, -0.476177, -0.476171, -0.476072, -0.476022, -0.476022, -0.475937, -0.475937, -0.475937, -0.47591, -0.47591, -0.47591, -0.475909, -0.475871, -0.475871, -0.475864, -0.475859, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475772, -0.475722, -0.475722, -0.475722, -0.475722, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, -0.475677, ]
runtimes = [203.413, 143.091, 146.662, 101.966, 94.5296, 108.929, 104.45, 123.559, 108.903, 113.952, 111.834, 114.825, 124.768, 128.472, 116.011, 127.194, 116.816, 116.283, 119.76, 114.049, 117.258, 129.329, 111.583, 145.96, 122.538, 128.111, 126.715, 124.836, 134.214, 133.671, 130.693, 142.333, 132.298, 136.788, 144.881, 144.587, 123.962, 132.271, 129.692, 137.069, 141.568, 136.037, 141.469, 140.323, 131.458, 141.148, 138.882, 143.791, 130.639, 124.083, 143.83, 135.988, 128.112, 136.15, 143.013, 133.176, 139.759, 136.943, 158.891, 132.248, 128.093, 145.106, 128.835, 144.927, 131.133, 136.046, 133.145, 144.78, 130.068, 126.973, 137.102, 132.144, 116.485, 143.354, 125.853, 142.622, 129.423, 121.979, 135.166, 140.563, 122.512, 128.26, 121.982, 125.166, 128.464, 149.498, 139.533, 122.55, 128.548, 133.528, 131.639, 124.135, 131.718, 131.68, 130.199, 122.937, 154.381, 132.851, 140.641, 126.911, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.143091, 0.289753, 0.391719, 0.486248, 0.595177, 0.699627, 0.823187, 0.93209, 1.04604, 1.15788, 1.2727, 1.39747, 1.52594, 1.64195, 1.76915, 1.88596, 2.00224, 2.12201, 2.23605, 2.35331, 2.48264, 2.59422, 2.74019, 2.86272, 2.99083, 3.11755, 3.24238, 3.3766, 3.51027, 3.64096, 3.7833, 3.91559, 4.05238, 4.19726, 4.34185, 4.46581, 4.59808, 4.72777, 4.86484, 5.00641, 5.14245, 5.28392, 5.42424, 5.5557, 5.69685, 5.83573, 5.97952, 6.11016, 6.23424, 6.37807, 6.51406, 6.64217, 6.77832, 6.92134, 7.05451, 7.19427, 7.33121, 7.49011, 7.62235, 7.75045, 7.89555, 8.02439, 8.16931, 8.30045, 8.43649, 8.56964, 8.71442, 8.84449, 8.97146, 9.10856, 9.2407, 9.35719, 9.50054, 9.6264, 9.76902, 9.89844, 10.0204, 10.1556, 10.2962, 10.4187, 10.5469, 10.6689, 10.7941, 10.9225, 11.072, 11.2116, 11.3341, 11.4627, 11.5962, 11.7278, 11.852, 11.9837, 12.1154, 12.2456, 12.3685, 12.5229, 12.6557, 12.7964, 12.9233, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00457835,0.0047493,0.0195161,0.0316712,0.0362473,], [0.0433247,0.0192816,0.0141094,0.042418,0.0094049,], [0.0245829,0.0375962,0.0395195,0.0740168,0.0746608,], ]
sum_error = 0.475677
rel_error_matrix = [[0.00277055,0.00277054,0.0106722,0.0165892,0.0177176,], [0.0213914,0.00934719,0.00654012,0.0183049,0.0039077,], [0.00967189,0.0147956,0.0145407,0.0270533,0.0259546,], ]
thermal_error_matrix = [[0.17609,0.182665,0.75062,1.21812,1.39413,], [1.66633,0.741601,0.542668,1.63146,0.361727,], [0.945495,1.44601,1.51998,2.8468,2.87157,], ]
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