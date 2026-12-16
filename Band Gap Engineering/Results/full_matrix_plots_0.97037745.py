import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.80583,1.85255,1.92771,2.09807,2.11921,], [2.02903,2.07575,2.15091,2.32127,2.34241,], [2.53683,2.58356,2.65871,2.82908,2.85021,], ]
electron_energies = [-4.32461, -4.10141, -3.59361, ]
hole_energies = [-6.13044, -6.17716, -6.25232, -6.42268, -6.44382, ]
layer_types = ['GaAs' , 'AlAs' , 'GaAs' , ]
thicknesses = [3.73508, 7.02903, 2.40209, ]
Eg = [1.519, 3.06, 1.519, ]
X = [4.57, 3.5, 4.57, ]
fitness = [-24.8944, -24.8944, -24.8944, -24.8944, -24.8944, -23.7581, -23.7581, -23.7581, -15.6489, -15.6489, -15.6489, -15.6489, -15.6489, -2.01064, -2.01064, -1.66108, -1.4816, -1.25949, -1.03508, -0.976255, -0.970518, -0.970518, -0.970518, -0.970518, -0.970518, -0.970518, -0.970518, -0.970518, -0.970518, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970486, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, -0.970377, ]
runtimes = [204.791, 186.399, 169.905, 171.794, 165.541, 135.251, 121.945, 86.6283, 59.6773, 66.7832, 58.1242, 48.7884, 58.1826, 52.9313, 65.0279, 56.6838, 58.3438, 62.3403, 57.8595, 49.0199, 50.4521, 58.1314, 56.2901, 51.2602, 52.8602, 47.9257, 51.4578, 62.2702, 55.9202, 64.7095, 55.2356, 48.0457, 60.1743, 55.1987, 56.9402, 67.2259, 59.332, 60.9544, 55.5943, 60.4859, 61.9675, 60.5295, 56.4821, 62.1064, 51.1316, 45.6845, 54.0151, 59.6078, 50.1075, 57.5722, 49.9586, 56.8331, 60.9941, 59.4255, 54.6314, 64.37, 58.3824, 62.9151, 58.4407, 58.9835, 59.788, 55.632, 61.8584, 53.4738, 65.2086, 63.9601, 57.8772, 58.752, 55.9652, 53.5072, 57.2394, 64.2654, 56.8914, 63.4918, 60.3762, 61.0407, 59.5681, 64.1476, 64.6033, 58.5723, 62.6939, 58.7354, 56.9875, 58.8394, 65.2135, 62.6562, 62.6217, 59.7118, 66.7953, 55.388, 69.9009, 59.4276, 56.4049, 53.098, 66.8281, 63.6074, 60.4038, 57.6963, 61.3782, 56.0075, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.186399, 0.356305, 0.528099, 0.69364, 0.828891, 0.950836, 1.03746, 1.09714, 1.16392, 1.22205, 1.27084, 1.32902, 1.38195, 1.44698, 1.50366, 1.56201, 1.62435, 1.68221, 1.73123, 1.78168, 1.83981, 1.8961, 1.94736, 2.00022, 2.04815, 2.0996, 2.16187, 2.21779, 2.2825, 2.33774, 2.38578, 2.44596, 2.50116, 2.5581, 2.62532, 2.68466, 2.74561, 2.8012, 2.86169, 2.92366, 2.98419, 3.04067, 3.10278, 3.15391, 3.19959, 3.25361, 3.31321, 3.36332, 3.42089, 3.47085, 3.52769, 3.58868, 3.64811, 3.70274, 3.76711, 3.82549, 3.8884, 3.94685, 4.00583, 4.06562, 4.12125, 4.18311, 4.23658, 4.30179, 4.36575, 4.42363, 4.48238, 4.53834, 4.59185, 4.64909, 4.71336, 4.77025, 4.83374, 4.89412, 4.95516, 5.01472, 5.07887, 5.14348, 5.20205, 5.26474, 5.32348, 5.38046, 5.4393, 5.50452, 5.56717, 5.6298, 5.68951, 5.7563, 5.81169, 5.88159, 5.94102, 5.99742, 6.05052, 6.11735, 6.18096, 6.24136, 6.29906, 6.36044, 6.41644, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.153321,0.138341,0.0990247,0.188932,0.0733714,], [0.00369096,0.0129259,0.00645185,0.00395918,0.0643542,], [0.00484776,0.0425231,0.0591426,0.0931134,0.0263789,], ]
sum_error = 0.97037745
rel_error_matrix = [[0.0927805,0.0807026,0.0541508,0.0989617,0.0358638,], [0.00182239,0.0062661,0.00299062,0.00170852,0.0267389,], [0.00190731,0.0167346,0.0217608,0.0340332,0.00917018,], ]
thermal_error_matrix = [[5.89694,5.32082,3.80864,7.2666,2.82198,], [0.14196,0.497149,0.248148,0.152276,2.47516,], [0.186452,1.63551,2.27471,3.58129,1.01457,], ]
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