import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.8,1.82883,1.95217,2.0603,2.16252,], [2.01487,2.0437,2.16704,2.27517,2.37739,], [2.48766,2.51649,2.63983,2.74796,2.85018,], ]
electron_energies = [-4.34259, -4.12772, -3.65493, ]
hole_energies = [-6.14259, -6.17142, -6.29476, -6.40289, -6.50511, ]
layer_types = ['GaAs' , 'AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [2.5498, 7.47641, 2.92233, 17.7356, ]
Eg = [1.519, 3.06, 1.519, 3.06, ]
X = [4.57, 3.5, 4.57, 3.5, ]
fitness = [-75.7555, -25.2978, -25.2978, -25.2978, -22.5982, -19.1125, -7.42935, -7.42935, -1.68403, -1.68403, -1.40561, -1.40561, -1.11754, -0.961029, -0.960989, -0.959472, -0.95947, -0.95945, -0.95945, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, -0.959222, ]
runtimes = [235.835, 169.666, 129.304, 141.685, 138.817, 96.995, 99.939, 82.7277, 67.9678, 66.8326, 97.3504, 133.621, 253.073, 223.408, 221.025, 215.166, 199.334, 227.485, 212.428, 199.854, 196.032, 222.114, 177.777, 233.13, 226.905, 205.414, 242.458, 236.548, 223.555, 220.857, 218.03, 184.562, 193.753, 222.593, 216.305, 219.991, 220.641, 222.554, 223.958, 220.421, 226.977, 195.082, 205.682, 216.718, 203.423, 244.846, 201.081, 237.388, 215.956, 228.112, 235.477, 239.227, 238.725, 216.729, 203.626, 205.948, 200.709, 219.788, 208.678, 199.843, 210.918, 200.08, 205.214, 190.902, 202.878, 219.724, 219.166, 212.832, 227.241, 171.525, 241.747, 230.308, 228.794, 236.801, 209.515, 218.49, 201.514, 203.642, 224.091, 227.418, 218.941, 228.864, 206.233, 214.13, 222.582, 235.34, 233.294, 205.131, 209.787, 207.927, 231.624, 202.846, 220.473, 211.946, 229.323, 226.507, 204.492, 217.448, 196.957, 219.733, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.169666, 0.29897, 0.440655, 0.579471, 0.676466, 0.776405, 0.859133, 0.927101, 0.993933, 1.09128, 1.2249, 1.47798, 1.70139, 1.92241, 2.13758, 2.33691, 2.56439, 2.77682, 2.97668, 3.17271, 3.39482, 3.5726, 3.80573, 4.03264, 4.23805, 4.48051, 4.71706, 4.94061, 5.16147, 5.3795, 5.56406, 5.75781, 5.98041, 6.19671, 6.4167, 6.63734, 6.8599, 7.08385, 7.30427, 7.53125, 7.72633, 7.93201, 8.14873, 8.35215, 8.597, 8.79808, 9.03547, 9.25143, 9.47954, 9.71502, 9.95424, 10.193, 10.4097, 10.6133, 10.8193, 11.02, 11.2398, 11.4484, 11.6483, 11.8592, 12.0593, 12.2645, 12.4554, 12.6583, 12.878, 13.0972, 13.31, 13.5372, 13.7088, 13.9505, 14.1808, 14.4096, 14.6464, 14.8559, 15.0744, 15.2759, 15.4796, 15.7037, 15.9311, 16.15, 16.3789, 16.5851, 16.7993, 17.0218, 17.2572, 17.4905, 17.6956, 17.9054, 18.1133, 18.3449, 18.5478, 18.7683, 18.9802, 19.2095, 19.436, 19.6405, 19.858, 20.0549, 20.2747, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.147494,0.11462,0.123487,0.151157,0.116685,], [0.0104649,0.0191247,0.00968146,0.0421438,0.0293696,], [0.0540202,0.024544,0.0780258,0.0119939,0.0264108,], ]
sum_error = 0.95922184
rel_error_matrix = [[0.0892543,0.0668644,0.0675278,0.0791757,0.0570353,], [0.005167,0.00927114,0.00448765,0.0181865,0.012203,], [0.0212537,0.00965906,0.0287086,0.00438379,0.00918129,], ]
thermal_error_matrix = [[5.67283,4.40845,4.7495,5.81375,4.48788,], [0.402496,0.735567,0.372364,1.62092,1.1296,], [2.0777,0.944,3.00099,0.461303,1.0158,], ]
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
plt.title('Absolute Errors for Tansition Energies\nGaAs / AlAs / GaAs / AlAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nGaAs / AlAs / GaAs / AlAs')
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
plt.title('Quantum Well\nGaAs / AlAs / GaAs / AlAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()