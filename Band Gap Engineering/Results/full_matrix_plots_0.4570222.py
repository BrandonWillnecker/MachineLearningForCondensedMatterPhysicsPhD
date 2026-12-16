import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.65122,1.70365,1.79006,1.90827,2.05165,], [1.99985,2.05229,2.13869,2.2569,2.40029,], [2.56154,2.61397,2.70037,2.81859,2.96197,], ]
electron_energies = [-4.45549, -4.10686, -3.54517, ]
hole_energies = [-6.10671, -6.15915, -6.24555, -6.36376, -6.50715, ]
layer_types = ['GaAs' , 'AlAs' , ]
thicknesses = [5.87263, 19.5183, ]
Eg = [1.519, 3.06, ]
X = [4.57, 3.5, ]
fitness = [-33.4574, -31.0513, -0.591341, -0.459054, -0.457828, -0.457185, -0.457185, -0.457049, -0.457049, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, -0.457022, ]
runtimes = [200.211, 101.998, 84.6753, 79.0728, 58.8854, 79.0322, 122.082, 182.569, 205.618, 193.476, 172.897, 180.002, 198.743, 207.665, 184.651, 180.47, 188.156, 168.522, 188.411, 173.842, 174.265, 175.538, 170.596, 185.952, 176.458, 185.321, 173.556, 183.225, 175.353, 173.898, 190.088, 179.423, 177.4, 181.77, 197.2, 171.279, 181.198, 180.799, 176.248, 180.688, 171.859, 182.077, 179.005, 164.87, 177.255, 186.927, 174.223, 186.417, 173.159, 170.682, 181.919, 175.182, 185.598, 183.313, 170.109, 180.053, 192.998, 163.771, 192.711, 176.366, 187.048, 177.944, 183.027, 169.817, 184.263, 173.158, 183.462, 189.173, 172.12, 173.727, 182.955, 164.17, 171.85, 176.266, 178.52, 185.49, 174.674, 186.091, 175.676, 182.533, 181.892, 186.128, 180.906, 169.24, 183.083, 171.499, 195.634, 177.251, 176.833, 168.635, 178.639, 178.742, 184.806, 173.461, 182.175, 184.787, 169.701, 174.074, 184.952, 194.488, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.101998, 0.186673, 0.265746, 0.324631, 0.403663, 0.525745, 0.708314, 0.913933, 1.10741, 1.28031, 1.46031, 1.65905, 1.86672, 2.05137, 2.23184, 2.41999, 2.58852, 2.77693, 2.95077, 3.12503, 3.30057, 3.47117, 3.65712, 3.83358, 4.0189, 4.19246, 4.37568, 4.55103, 4.72493, 4.91502, 5.09444, 5.27184, 5.45361, 5.65081, 5.82209, 6.00329, 6.18409, 6.36034, 6.54103, 6.71288, 6.89496, 7.07397, 7.23884, 7.41609, 7.60302, 7.77724, 7.96366, 8.13682, 8.3075, 8.48942, 8.6646, 8.8502, 9.03351, 9.20362, 9.38367, 9.57667, 9.74044, 9.93315, 10.1095, 10.2966, 10.4745, 10.6575, 10.8274, 11.0116, 11.1848, 11.3682, 11.5574, 11.7295, 11.9033, 12.0862, 12.2504, 12.4222, 12.5985, 12.777, 12.9625, 13.1372, 13.3233, 13.499, 13.6815, 13.8634, 14.0495, 14.2304, 14.3996, 14.5827, 14.7542, 14.9499, 15.1271, 15.3039, 15.4726, 15.6512, 15.83, 16.0148, 16.1882, 16.3704, 16.5552, 16.7249, 16.899, 17.0839, 17.2784, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00129151,0.0105581,0.0386273,0.000869632,0.00581789,], [0.0254872,0.0105398,0.0186698,0.0604081,0.00647378,], [0.0198538,0.0729373,0.0174809,0.0826259,0.0853813,], ]
sum_error = 0.4570222
rel_error_matrix = [[0.000781547,0.00615917,0.021123,0.00045551,0.00284377,], [0.0125842,0.00510939,0.00865404,0.0260682,0.00268983,], [0.0078113,0.0287038,0.00643186,0.0301999,0.0296814,], ]
thermal_error_matrix = [[0.0496736,0.406082,1.48566,0.0334474,0.223765,], [0.980276,0.405376,0.718071,2.32339,0.248992,], [0.763609,2.80528,0.67234,3.17792,3.2839,], ]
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
plt.title('Absolute Errors for Tansition Energies\nGaAs / AlAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nGaAs / AlAs')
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
plt.title('Quantum Well\nGaAs / AlAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()