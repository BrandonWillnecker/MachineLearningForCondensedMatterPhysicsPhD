import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.80583,1.85255,1.92771,2.09808,2.11922,], [2.02902,2.07574,2.1509,2.32127,2.34241,], [2.53706,2.58378,2.65894,2.82931,2.85044,], ]
electron_energies = [-4.32461, -4.10141, -3.59338, ]
hole_energies = [-6.13044, -6.17716, -6.25232, -6.42269, -6.44382, ]
layer_types = ['GaAs' , 'AlAs' , 'GaAs' , ]
thicknesses = [3.74988, 4.9814, 2.3596, ]
Eg = [1.519, 3.06, 1.519, ]
X = [4.57, 3.5, 4.57, ]
fitness = [-32.9132, -32.8121, -21.3011, -21.0171, -1.52238, -1.5223, -1.25864, -1.12682, -0.970499, -0.970448, -0.970448, -0.970372, -0.970372, -0.970372, -0.970372, -0.970285, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, -0.970167, ]
runtimes = [175.739, 52.9471, 48.9081, 40.2384, 36.1856, 47.8095, 50.7381, 49.3759, 58.5424, 45.7205, 59.1204, 51.453, 42.2861, 41.9548, 55.6678, 42.1122, 54.1473, 45.327, 40.3317, 44.2544, 38.2111, 43.972, 45.768, 44.0113, 38.9658, 54.1105, 49.4611, 51.3139, 46.2411, 48.2019, 47.6861, 49.7994, 40.6567, 46.4664, 44.7295, 38.7041, 39.9094, 52.7031, 45.967, 46.305, 51.2855, 43.6825, 41.9495, 43.7453, 47.4874, 46.5497, 44.0323, 45.222, 40.0943, 45.9189, 42.396, 48.3129, 41.587, 37.6758, 45.0706, 43.5964, 51.2493, 44.8257, 47.2922, 45.5793, 42.6857, 43.0355, 56.0414, 46.1142, 52.2369, 47.4694, 41.2134, 46.0692, 44.2288, 39.3673, 46.6937, 41.8821, 51.0476, 41.5075, 46.3393, 45.2649, 45.2146, 44.0163, 37.582, 44.325, 51.3603, 53.8624, 38.6646, 60.9432, 39.6073, 45.9468, 55.862, 53.7664, 54.1097, 44.6819, 44.2307, 48.4979, 45.1032, 47.4749, 47.8934, 43.3367, 45.8811, 44.0747, 41.5033, 49.489, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.0529471, 0.101855, 0.142094, 0.178279, 0.226089, 0.276827, 0.326203, 0.384745, 0.430466, 0.489586, 0.541039, 0.583325, 0.62528, 0.680948, 0.72306, 0.777207, 0.822534, 0.862866, 0.90712, 0.945331, 0.989303, 1.03507, 1.07908, 1.11805, 1.17216, 1.22162, 1.27293, 1.31918, 1.36738, 1.41506, 1.46486, 1.50552, 1.55199, 1.59672, 1.63542, 1.67533, 1.72803, 1.774, 1.8203, 1.87159, 1.91527, 1.95722, 2.00097, 2.04845, 2.095, 2.13904, 2.18426, 2.22435, 2.27027, 2.31267, 2.36098, 2.40257, 2.44024, 2.48531, 2.52891, 2.58016, 2.62499, 2.67228, 2.71786, 2.76054, 2.80358, 2.85962, 2.90573, 2.95797, 3.00544, 3.04665, 3.09272, 3.13695, 3.17632, 3.22301, 3.26489, 3.31594, 3.35745, 3.40379, 3.44905, 3.49427, 3.53829, 3.57587, 3.62019, 3.67155, 3.72541, 3.76408, 3.82502, 3.86463, 3.91058, 3.96644, 4.02021, 4.07431, 4.119, 4.16323, 4.21173, 4.25683, 4.3043, 4.3522, 4.39553, 4.44141, 4.48549, 4.52699, 4.57648, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.153322,0.138341,0.099028,0.188942,0.0733814,], [0.00368524,0.0129187,0.00645518,0.00396299,0.0643508,], [0.00462508,0.0427444,0.0589175,0.0933456,0.0261471,], ]
sum_error = 0.9701667
rel_error_matrix = [[0.092781,0.0807024,0.0541526,0.0989672,0.0358687,], [0.00181957,0.00626263,0.00299217,0.00171017,0.0267375,], [0.00181969,0.0168216,0.0216779,0.034118,0.00908962,], ]
thermal_error_matrix = [[5.89698,5.32081,3.80877,7.267,2.82236,], [0.14174,0.496873,0.248276,0.152423,2.47503,], [0.177888,1.64402,2.26606,3.59022,1.00566,], ]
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
plt.title('Absolute Errors for Tansition Energies\nGaAs / AlAs / GaAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nGaAs / AlAs / GaAs')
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
plt.title('Quantum Well\nGaAs / AlAs / GaAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()