import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.65043,1.71408,1.81703,1.95226,2.09186,], [1.98525,2.0489,2.15185,2.28708,2.42668,], [2.51782,2.58147,2.68442,2.81965,2.95925,], ]
electron_energies = [-4.46107, -4.12625, -3.59368, ]
hole_energies = [-6.1115, -6.17515, -6.2781, -6.41333, -6.55293, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [17.1501, 5.09804, 15.6577, ]
Eg = [3.06, 1.52, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-0.485462, -0.485371, -0.477041, -0.476892, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, -0.476749, ]
runtimes = [493.833, 485.768, 665.857, 632.594, 650.871, 733.598, 792.956, 719.144, 747.675, 724.615, 719.912, 774.929, 813.88, 696.818, 750.401, 755.968, 717.714, 766.562, 760.808, 712.482, 742.353, 720.594, 740.168, 713.188, 729.788, 762.684, 719.167, 742.749, 773.392, 731.782, 738.934, 770.203, 756.486, 780.859, 732.145, 700.739, 784.894, 792.935, 687.018, 756.052, 783.432, 764.652, 784.213, 819.978, 878.289, 781.221, 772.499, 753.986, 784.563, 776.152, 710.879, 716.614, 782.854, 740.307, 762.537, 821.277, 774.667, 785.279, 754.792, 723.49, 770.142, 763.183, 771.699, 785.79, 769.206, 728.315, 759.288, 799.353, 756.748, 693.612, 735.158, 810.481, 782.111, 780.087, 764.225, 723.878, 762.101, 752.279, 783.64, 767.448, 743.426, 808.023, 751.767, 786.467, 756.578, 751.875, 802.759, 761.57, 760.368, 808.319, 700.382, 764.801, 732.172, 872.506, 1078.13, 903.712, 1122.18, 918.174, 906.45, 773.068, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.485768, 1.15162, 1.78422, 2.43509, 3.16869, 3.96164, 4.68079, 5.42846, 6.15308, 6.87299, 7.64792, 8.4618, 9.15861, 9.90901, 10.665, 11.3827, 12.1493, 12.9101, 13.6225, 14.3649, 15.0855, 15.8257, 16.5389, 17.2686, 18.0313, 18.7505, 19.4932, 20.2666, 20.9984, 21.7373, 22.5075, 23.264, 24.0449, 24.777, 25.4778, 26.2627, 27.0556, 27.7426, 28.4987, 29.2821, 30.0468, 30.831, 31.651, 32.5292, 33.3105, 34.083, 34.8369, 35.6215, 36.3977, 37.1085, 37.8252, 38.608, 39.3483, 40.1109, 40.9321, 41.7068, 42.4921, 43.2469, 43.9704, 44.7405, 45.5037, 46.2754, 47.0612, 47.8304, 48.5587, 49.318, 50.1173, 50.8741, 51.5677, 52.3028, 53.1133, 53.8954, 54.6755, 55.4398, 56.1636, 56.9257, 57.678, 58.4617, 59.2291, 59.9725, 60.7806, 61.5323, 62.3188, 63.0754, 63.8272, 64.63, 65.3916, 66.1519, 66.9603, 67.6606, 68.4254, 69.1576, 70.0301, 71.1082, 72.012, 73.1341, 74.0523, 74.9588, 75.7318, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00207925,0.000129223,0.0116531,0.0431186,0.0460229,], [0.040086,0.013922,0.00550675,0.030231,0.0199201,], [0.0238605,0.0404396,0.0334332,0.0836875,0.0826597,], ]
sum_error = 0.47674942
rel_error_matrix = [[0.00125824,7.53833e-05,0.00637238,0.0225854,0.0224959,], [0.0197923,0.00674899,0.00255255,0.0130457,0.00827673,], [0.00938766,0.0159146,0.0123013,0.030588,0.0287353,], ]
thermal_error_matrix = [[0.0799711,0.00497011,0.448195,1.65841,1.77011,], [1.54177,0.535461,0.211798,1.16273,0.766158,], [0.91771,1.55537,1.28589,3.21875,3.17922,], ]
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