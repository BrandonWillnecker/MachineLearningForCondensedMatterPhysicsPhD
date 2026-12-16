import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.63061,1.69522,1.7924,1.92024,2.07432,], [1.96327,2.02787,2.12505,2.25289,2.40698,], [2.48044,2.54505,2.64223,2.77007,2.92415,], ]
electron_energies = [-4.48125, -4.1486, -3.63142, ]
hole_energies = [-6.11187, -6.17648, -6.27365, -6.40149, -6.55558, ]
layer_types = ['Ge' , 'GaAs' , 'AlAs' , ]
thicknesses = [1.11903, 4.68825, 9.68764, ]
Eg = [0.67, 1.519, 3.06, ]
X = [4.03, 4.57, 3.5, ]
fitness = [-21.9157, -21.8199, -5.99774, -5.99774, -5.53461, -3.20403, -1.5184, -1.5184, -0.540174, -0.540174, -0.53968, -0.539329, -0.538594, -0.538594, -0.538054, -0.537719, -0.537266, -0.536852, -0.536852, -0.536471, -0.536312, -0.536061, -0.536061, -0.535814, -0.535388, -0.535388, -0.535133, -0.535024, -0.535024, -0.535024, -0.534925, -0.534925, -0.534667, -0.534667, -0.534483, -0.534483, -0.53441, -0.534353, -0.534353, -0.534243, -0.533996, -0.533996, -0.533968, -0.533911, -0.533833, -0.533833, -0.533833, -0.533833, -0.533833, -0.533833, -0.533833, -0.533833, -0.533833, -0.533833, -0.533833, -0.533833, -0.533833, -0.533833, -0.533833, -0.533833, -0.53377, -0.53377, -0.53368, -0.53368, -0.533604, -0.533604, -0.533531, -0.533531, -0.533531, -0.533521, -0.53349, -0.53349, -0.533354, -0.533354, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, -0.533264, ]
runtimes = [152.674, 154.04, 126.502, 89.4646, 98.7921, 51.3066, 56.3084, 34.2962, 37.5619, 34.5622, 31.1069, 34.2999, 41.1631, 37.2529, 36.2596, 35.622, 36.6767, 36.501, 41.9981, 39.3594, 48.1545, 37.0923, 38.8957, 40.5689, 50.6033, 53.5834, 49.6796, 51.0956, 49.8967, 48.46, 51.9468, 50.6225, 50.323, 47.3108, 51.1408, 55.7418, 51.535, 49.9228, 54.8506, 51.4049, 58.8611, 54.1301, 53.4258, 79.6794, 61.4592, 66.5492, 52.6631, 62.633, 65.184, 64.2313, 58.9211, 76.3132, 53.8199, 53.2033, 64.7018, 57.5828, 49.1881, 67.4455, 55.1065, 63.4608, 59.6925, 56.7263, 62.2846, 72.3206, 62.89, 62.2536, 62.714, 64.3999, 63.6267, 78.0624, 64.6257, 72.043, 70.6991, 61.3757, 70.3631, 67.214, 72.8218, 71.4833, 68.5169, 68.241, 67.0437, 66.2186, 76.1168, 78.927, 67.9717, 70.3903, 75.6671, 67.105, 80.0163, 81.7323, 73.9106, 68.3812, 89.6083, 85.2166, 73.13, 66.8534, 85.3718, 66.9831, 73.5642, 66.6237, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.15404, 0.280543, 0.370008, 0.4688, 0.520106, 0.576415, 0.610711, 0.648273, 0.682835, 0.713942, 0.748242, 0.789405, 0.826658, 0.862917, 0.898539, 0.935216, 0.971717, 1.01372, 1.05307, 1.10123, 1.13832, 1.17722, 1.21779, 1.26839, 1.32197, 1.37165, 1.42275, 1.47264, 1.5211, 1.57305, 1.62367, 1.674, 1.72131, 1.77245, 1.82819, 1.87973, 1.92965, 1.9845, 2.0359, 2.09476, 2.14889, 2.20232, 2.282, 2.34346, 2.41001, 2.46267, 2.5253, 2.59049, 2.65472, 2.71364, 2.78995, 2.84377, 2.89698, 2.96168, 3.01926, 3.06845, 3.1359, 3.191, 3.25446, 3.31416, 3.37088, 3.43317, 3.50549, 3.56838, 3.63063, 3.69335, 3.75775, 3.82137, 3.89943, 3.96406, 4.0361, 4.1068, 4.16818, 4.23854, 4.30575, 4.37858, 4.45006, 4.51858, 4.58682, 4.65386, 4.72008, 4.7962, 4.87512, 4.94309, 5.01348, 5.08915, 5.15626, 5.23627, 5.31801, 5.39192, 5.4603, 5.54991, 5.63512, 5.70825, 5.77511, 5.86048, 5.92746, 6.00102, 6.06765, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.0218952,0.0189896,0.0362836,0.011099,0.0284872,], [0.0620701,0.0349505,0.0323055,0.0644188,0.000216246,], [0.0612397,0.00401592,0.0756271,0.0341046,0.0475607,], ]
sum_error = 0.5332637
rel_error_matrix = [[0.0132497,0.0110777,0.0198414,0.00581361,0.0139245,], [0.0306468,0.016943,0.0149746,0.027799,8.98493e-05,], [0.0240942,0.00158043,0.027826,0.0124653,0.0165337,], ]
thermal_error_matrix = [[0.842122,0.730368,1.39552,0.426884,1.09566,], [2.38731,1.34425,1.24252,2.47765,0.00831714,], [2.35537,0.154459,2.90873,1.31171,1.82926,], ]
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
plt.title('Absolute Errors for Tansition Energies\nGe / GaAs / AlAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nGe / GaAs / AlAs')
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
plt.title('Quantum Well\nGe / GaAs / AlAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()