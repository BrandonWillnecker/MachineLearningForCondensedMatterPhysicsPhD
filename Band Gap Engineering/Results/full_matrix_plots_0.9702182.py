import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.80582,1.85251,1.9277,2.09803,2.11919,], [2.02908,2.07577,2.15096,2.32128,2.34245,], [2.53679,2.58348,2.65867,2.829,2.85016,], ]
electron_energies = [-4.32466, -4.10141, -3.59369, ]
hole_energies = [-6.13048, -6.17717, -6.25236, -6.42269, -6.44385, ]
layer_types = ['GaAs' , 'AlAs' , 'GaAs' , ]
thicknesses = [3.66602, 12.478, 2.28742, ]
Eg = [1.519, 3.06, 1.519, ]
X = [4.57, 3.5, 4.57, ]
fitness = [-1.52239, -1.52239, -1.46816, -1.41019, -1.05697, -0.970423, -0.970423, -0.97039, -0.97039, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, -0.970218, ]
runtimes = [211.182, 95.2465, 75.8932, 60.059, 61.9568, 63.5777, 63.1427, 70.2986, 72.2088, 100.147, 95.0305, 105.696, 107.196, 114.567, 114.27, 106.432, 94.7935, 98.0221, 118.758, 137.372, 123.174, 123.545, 114.706, 123.527, 140.645, 112.289, 114.918, 107.202, 113.842, 134.693, 113.444, 113.29, 110.988, 119.098, 115.086, 107.217, 107.89, 109.365, 124.67, 116.266, 119.007, 132.094, 103.492, 118.454, 113.738, 116.688, 94.0518, 118.757, 99.8957, 108.078, 103.073, 103.761, 106.509, 106.261, 91.0698, 97.8149, 105.098, 100.654, 106.466, 99.4568, 111.501, 102.693, 104.362, 107.485, 106.574, 104.222, 101.041, 100.774, 115.274, 105.389, 96.0446, 106.765, 103.408, 104.226, 104.415, 101.121, 109.016, 99.5851, 106.01, 116.665, 97.7214, 110.071, 105.261, 97.749, 105.772, 99.1077, 99.8462, 106.164, 109.756, 105.69, 100.503, 104.738, 114.565, 108.665, 107.192, 103.6, 110.992, 102.47, 98.9714, 92.6544, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.0952465, 0.17114, 0.231199, 0.293155, 0.356733, 0.419876, 0.490175, 0.562383, 0.66253, 0.757561, 0.863257, 0.970453, 1.08502, 1.19929, 1.30572, 1.40052, 1.49854, 1.6173, 1.75467, 1.87784, 2.00139, 2.11609, 2.23962, 2.38026, 2.49255, 2.60747, 2.71467, 2.82852, 2.96321, 3.07665, 3.18994, 3.30093, 3.42003, 3.53511, 3.64233, 3.75022, 3.85959, 3.98426, 4.10052, 4.21953, 4.35162, 4.45512, 4.57357, 4.68731, 4.804, 4.89805, 5.0168, 5.1167, 5.22478, 5.32785, 5.43161, 5.53812, 5.64438, 5.73545, 5.83327, 5.93836, 6.03902, 6.14548, 6.24494, 6.35644, 6.45913, 6.5635, 6.67098, 6.77756, 6.88178, 6.98282, 7.08359, 7.19887, 7.30426, 7.4003, 7.50707, 7.61047, 7.7147, 7.81911, 7.92024, 8.02925, 8.12884, 8.23485, 8.35151, 8.44923, 8.5593, 8.66457, 8.76231, 8.86809, 8.96719, 9.06704, 9.1732, 9.28296, 9.38865, 9.48915, 9.59389, 9.70846, 9.81712, 9.92431, 10.0279, 10.1389, 10.2414, 10.3403, 10.433, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.153309,0.138294,0.0990137,0.188887,0.0733495,], [0.00374103,0.0129402,0.0064013,0.00397587,0.0643146,], [0.00489306,0.0424421,0.0591874,0.0930347,0.0264347,], ]
sum_error = 0.9702182
rel_error_matrix = [[0.0927735,0.0806751,0.0541448,0.0989382,0.035853,], [0.00184711,0.00627303,0.0029672,0.00171573,0.0267225,], [0.00192513,0.0167027,0.0217773,0.0340044,0.00918958,], ]
thermal_error_matrix = [[5.8965,5.31901,3.80822,7.26488,2.82113,], [0.143886,0.497699,0.246204,0.152918,2.47364,], [0.188195,1.63239,2.27644,3.57826,1.01672,], ]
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