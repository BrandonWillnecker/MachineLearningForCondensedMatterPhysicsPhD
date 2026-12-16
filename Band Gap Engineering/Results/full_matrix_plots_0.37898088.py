import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.6544,1.70857,1.79777,1.9197,2.0673,], [2.00965,2.06381,2.15302,2.27494,2.42255,], [2.46161,2.51578,2.60498,2.72691,2.87451,], ]
electron_energies = [-4.45275, -4.0975, -3.64554, ]
hole_energies = [-6.10715, -6.16131, -6.25052, -6.37244, -6.52005, ]
layer_types = ['Ge' , 'AlAs' , 'GaAs' , ]
thicknesses = [1, 1.0039, 5.78791, ]
Eg = [0.67, 3.06, 1.519, ]
X = [4.03, 3.5, 4.57, ]
fitness = [-56.9966, -42.3375, -14.6035, -14.5523, -14.0015, -13.768, -13.6144, -13.4867, -13.4867, -13.4867, -13.4867, -10.793, -10.4835, -10.4835, -10.4835, -10.4184, -0.439222, -0.439222, -0.439222, -0.439102, -0.439095, -0.439046, -0.43841, -0.43841, -0.438409, -0.438409, -0.438253, -0.438253, -0.43755, -0.437011, -0.437011, -0.436398, -0.436398, -0.435709, -0.435709, -0.435155, -0.434543, -0.433767, -0.432727, -0.431575, -0.428712, -0.407794, -0.40384, -0.40384, -0.40384, -0.401594, -0.401594, -0.395705, -0.395705, -0.388096, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, -0.378981, ]
runtimes = [243.804, 213.131, 129.529, 71.0522, 61.1723, 56.6221, 57.7083, 65.2257, 58.9381, 49.231, 58.5912, 50.2123, 67.0965, 65.0805, 61.0345, 57.6145, 59.9431, 66.0687, 53.1649, 60.965, 54.8746, 54.2334, 52.5207, 64.196, 57.7939, 54.3943, 49.469, 47.6702, 46.2719, 48.478, 55.0839, 44.8482, 40.013, 49.1448, 45.2544, 48.5319, 36.3699, 37.5535, 34.1361, 33.8456, 44.588, 43.033, 32.8442, 38.565, 36.9445, 36.3889, 45.9374, 30.9087, 39.7856, 37.5632, 31.5886, 33.8328, 33.6347, 33.6863, 33.5453, 30.8611, 29.4219, 36.7919, 36.2504, 30.6828, 34.451, 31.0971, 36.7273, 38.7388, 34.9744, 28.1236, 27.7633, 23.4791, 28.6762, 32.5611, 37.0003, 35.8178, 32.912, 26.2069, 25.7241, 35.3544, 33.9148, 33.8386, 28.6679, 29.9342, 28.2253, 32.8042, 32.6315, 29.7667, 28.6261, 32.6739, 35.1415, 27.4405, 35.5888, 36.5352, 27.8208, 34.348, 37.0823, 27.4573, 35.0535, 27.1607, 31.8327, 30.3836, 33.473, 28.5037, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.213131, 0.34266, 0.413712, 0.474884, 0.531506, 0.589215, 0.65444, 0.713379, 0.76261, 0.821201, 0.871413, 0.93851, 1.00359, 1.06462, 1.12224, 1.18218, 1.24825, 1.30142, 1.36238, 1.41726, 1.47149, 1.52401, 1.58821, 1.646, 1.70039, 1.74986, 1.79753, 1.8438, 1.89228, 1.94737, 1.99221, 2.03223, 2.08137, 2.12663, 2.17516, 2.21153, 2.24908, 2.28322, 2.31706, 2.36165, 2.40469, 2.43753, 2.47609, 2.51304, 2.54943, 2.59537, 2.62627, 2.66606, 2.70362, 2.73521, 2.76904, 2.80268, 2.83636, 2.86991, 2.90077, 2.93019, 2.96698, 3.00324, 3.03392, 3.06837, 3.09947, 3.13619, 3.17493, 3.20991, 3.23803, 3.26579, 3.28927, 3.31795, 3.35051, 3.38751, 3.42333, 3.45624, 3.48245, 3.50817, 3.54353, 3.57744, 3.61128, 3.63995, 3.66988, 3.69811, 3.73091, 3.76354, 3.79331, 3.82193, 3.85461, 3.88975, 3.91719, 3.95278, 3.98931, 4.01714, 4.05148, 4.08857, 4.11602, 4.15108, 4.17824, 4.21007, 4.24045, 4.27393, 4.30243, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00189376,0.00564528,0.0309144,0.0105568,0.0214615,], [0.0156863,0.000988722,0.00434136,0.042366,0.0157855,], [0.0800688,0.0252578,0.112876,0.00905561,0.00208306,], ]
sum_error = 0.37898088
rel_error_matrix = [[0.00114599,0.00329322,0.0169053,0.00552962,0.0104903,], [0.00774502,0.000479305,0.00201235,0.0182824,0.0065588,], [0.0315023,0.00993998,0.0415313,0.00330985,0.000724143,], ]
thermal_error_matrix = [[0.0728369,0.217126,1.18902,0.406031,0.825442,], [0.603318,0.0380278,0.166976,1.62946,0.607133,], [3.07957,0.971455,4.34138,0.348293,0.0801178,], ]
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
plt.title('Absolute Errors for Tansition Energies\nGe / AlAs / GaAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nGe / AlAs / GaAs')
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
plt.title('Quantum Well\nGe / AlAs / GaAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()