import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64796,1.7095,1.8092,1.94085,2.08212,], [1.98205,2.04358,2.14328,2.27493,2.4162,], [2.51714,2.57867,2.67837,2.81002,2.95129,], ]
electron_energies = [-4.46185, -4.12777, -3.59268, ]
hole_energies = [-6.10981, -6.17135, -6.27105, -6.4027, -6.54396, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [6.72054, 5.11011, 10.0036, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-57.3083, -57.3063, -17.0766, -17.0766, -17.0766, -2.09198, -1.86276, -1.62559, -1.12578, -0.918498, -0.622059, -0.55184, -0.517091, -0.516991, -0.509743, -0.506612, -0.500762, -0.495985, -0.495901, -0.493856, -0.492085, -0.491953, -0.490388, -0.488794, -0.486248, -0.48521, -0.48419, -0.484114, -0.483317, -0.482513, -0.481828, -0.480676, -0.480676, -0.480221, -0.479246, -0.478962, -0.478829, -0.478231, -0.478098, -0.477615, -0.477569, -0.477357, -0.477296, -0.477245, -0.47698, -0.476699, -0.476699, -0.476496, -0.476409, -0.476378, -0.476288, -0.476236, -0.476236, -0.476088, -0.476002, -0.475904, -0.475904, -0.475904, -0.47587, -0.475813, -0.475813, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.475597, -0.47558, -0.47558, -0.475577, -0.475577, -0.475577, -0.475577, -0.475577, ]
runtimes = [225.858, 172.163, 160.973, 111.764, 107.772, 79.8832, 68.2918, 72.9932, 91.2072, 86.019, 80.0882, 78.1729, 76.6918, 87.0384, 87.302, 78.6148, 80.2583, 100.126, 85.3119, 107.258, 111.639, 99.4293, 93.1203, 91.5561, 92.3752, 93.1766, 103.196, 99.793, 82.5219, 97.1703, 108.97, 95.975, 103.295, 97.7136, 96.0308, 105.304, 95.058, 100.565, 125.043, 106.659, 103.986, 110.87, 107.213, 116.668, 107.801, 100.899, 117.391, 118.459, 126.6, 131.544, 114.997, 111.363, 115.812, 112.234, 112.02, 127.435, 122.412, 138.239, 142.57, 126.86, 129.215, 145.33, 135.451, 149.502, 133.38, 139.021, 149.168, 122.55, 133.362, 137.2, 142.134, 145.515, 148.914, 161.76, 131.508, 150.934, 132.78, 134.925, 143.6, 141.75, 145.217, 130.82, 135.176, 138.946, 140.198, 137.038, 133.8, 151.348, 147.514, 136.45, 149.32, 144.968, 148.338, 154.185, 135.834, 143.963, 152.504, 150.2, 144.652, 141.196, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.172163, 0.333136, 0.444899, 0.552671, 0.632555, 0.700846, 0.77384, 0.865047, 0.951066, 1.03115, 1.10933, 1.18602, 1.27306, 1.36036, 1.43897, 1.51923, 1.61936, 1.70467, 1.81193, 1.92357, 2.023, 2.11612, 2.20767, 2.30005, 2.39323, 2.49642, 2.59621, 2.67874, 2.77591, 2.88488, 2.98085, 3.08415, 3.18186, 3.27789, 3.3832, 3.47825, 3.57882, 3.70386, 3.81052, 3.91451, 4.02538, 4.13259, 4.24926, 4.35706, 4.45796, 4.57535, 4.69381, 4.82041, 4.95195, 5.06695, 5.17831, 5.29412, 5.40636, 5.51838, 5.64581, 5.76822, 5.90646, 6.04903, 6.17589, 6.30511, 6.45044, 6.58589, 6.73539, 6.86877, 7.00779, 7.15696, 7.27951, 7.41287, 7.55007, 7.69221, 7.83772, 7.98663, 8.1484, 8.2799, 8.43084, 8.56362, 8.69854, 8.84214, 8.98389, 9.12911, 9.25993, 9.39511, 9.53405, 9.67425, 9.81129, 9.94509, 10.0964, 10.2439, 10.3804, 10.5297, 10.6747, 10.823, 10.9772, 11.113, 11.257, 11.4095, 11.5597, 11.7044, 11.8456, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00454688,0.00471592,0.0194832,0.0317084,0.0362782,], [0.0432904,0.0192454,0.0140736,0.0423779,0.00943875,], [0.0245464,0.0376346,0.0394816,0.074059,0.0746968,], ]
sum_error = 0.47557712
rel_error_matrix = [[0.0027515,0.00275107,0.0106542,0.0166087,0.0177327,], [0.0213744,0.00932963,0.00652354,0.0182876,0.00392177,], [0.00965754,0.0148107,0.0145268,0.0270687,0.0259671,], ]
thermal_error_matrix = [[0.17488,0.181382,0.749354,1.21955,1.39532,], [1.66501,0.740207,0.541293,1.62992,0.363029,], [0.944092,1.44748,1.51852,2.84842,2.87295,], ]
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