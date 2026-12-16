import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64788,1.70942,1.80913,1.94076,2.08198,], [1.98202,2.04356,2.14327,2.2749,2.41612,], [2.51704,2.57858,2.67829,2.80992,2.95114,], ]
electron_energies = [-4.46187, -4.12773, -3.59271, ]
hole_energies = [-6.10975, -6.17129, -6.27099, -6.40263, -6.54385, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [19.3136, 5.10116, 17.302, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-25.2867, -0.244553, -0.244553, -0.0542964, -0.0542964, -0.0322899, -0.0322899, -0.0225611, -0.0225611, -0.0225611, -0.0224109, -0.0223162, -0.0222438, -0.0219874, -0.021985, -0.0217983, -0.0217296, -0.0217248, -0.0216937, -0.0216937, -0.021685, -0.021685, -0.021685, -0.021685, -0.0216846, -0.0216839, -0.0216839, -0.0216839, -0.0216839, -0.0216839, -0.0216839, -0.0216839, -0.0216839, -0.0216839, -0.0216839, -0.0216839, -0.0216839, -0.0216839, -0.0216838, -0.0216838, -0.0216838, -0.0216838, -0.0216838, -0.0216838, -0.0216832, -0.0216829, -0.0216829, -0.0216829, -0.0216829, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216789, -0.0216779, -0.0216779, -0.0216779, -0.0216779, -0.0216779, -0.0216779, -0.0216779, -0.0216779, -0.0216779, -0.0216779, -0.0216779, -0.0216779, -0.0216779, -0.0216779, -0.0216779, -0.0216764, -0.0216764, -0.0216764, -0.0216764, -0.0216764, -0.0216764, -0.0216764, ]
runtimes = [581.706, 368.612, 233.647, 157.775, 190.801, 198.791, 206.898, 201.881, 229.531, 231.627, 196.743, 185.664, 196.628, 209.228, 218.067, 245.707, 273.165, 273.999, 313.521, 334.999, 482.898, 504.342, 519.263, 524.631, 511.845, 524.253, 547.437, 501.397, 490.01, 509.057, 472.923, 475.547, 473.761, 470.112, 472.334, 501.615, 492.615, 477.4, 505.638, 519.728, 600.177, 630.883, 666.153, 640.098, 642.507, 675.911, 657.005, 692.715, 665.794, 667.414, 745.803, 857.005, 866.661, 844.391, 866.821, 862.348, 821.487, 860.079, 885.894, 832.089, 839.569, 881.999, 832.708, 895.761, 848.195, 873.479, 870.799, 856.981, 854.455, 860.969, 822.61, 828.987, 880.114, 900.143, 883.297, 853.877, 864.015, 884.871, 877.806, 866.719, 914.746, 890.423, 916.3, 918.51, 901.576, 936.437, 898.701, 933.945, 889.069, 871.15, 932.224, 898.246, 928.534, 922.837, 965.89, 1063.42, 1213.66, 1207.77, 1207.3, 1240.69, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.368612, 0.602259, 0.760034, 0.950835, 1.14963, 1.35652, 1.5584, 1.78794, 2.01956, 2.21631, 2.40197, 2.5986, 2.80782, 3.02589, 3.2716, 3.54476, 3.81876, 4.13228, 4.46728, 4.95018, 5.45452, 5.97379, 6.49842, 7.01026, 7.53451, 8.08195, 8.58335, 9.07336, 9.58242, 10.0553, 10.5309, 11.0046, 11.4748, 11.9471, 12.4487, 12.9413, 13.4187, 13.9244, 14.4441, 15.0443, 15.6751, 16.3413, 16.9814, 17.6239, 18.2998, 18.9568, 19.6495, 20.3153, 20.9827, 21.7285, 22.5856, 23.4522, 24.2966, 25.1634, 26.0258, 26.8473, 27.7073, 28.5932, 29.4253, 30.2649, 31.1469, 31.9796, 32.8754, 33.7236, 34.597, 35.4678, 36.3248, 37.1793, 38.0402, 38.8629, 39.6918, 40.572, 41.4721, 42.3554, 43.2093, 44.0733, 44.9582, 45.836, 46.7027, 47.6174, 48.5079, 49.4242, 50.3427, 51.2442, 52.1807, 53.0794, 54.0133, 54.9024, 55.7735, 56.7058, 57.604, 58.5325, 59.4554, 60.4213, 61.4847, 62.6983, 63.9061, 65.1134, 66.3541, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00462604,0.00479221,0.0195538,0.0316249,0.0361481,], [0.0433171,0.0192692,0.0140917,0.0424089,0.00936103,], [0.0246398,0.037544,0.0395665,0.0739613,0.0745523,], ]
sum_error = 0.47545695
rel_error_matrix = [[0.0027994,0.00279558,0.0106928,0.016565,0.0176691,], [0.0213876,0.00934118,0.00653194,0.0183009,0.00388947,], [0.00969431,0.0147751,0.014558,0.027033,0.0259169,], ]
thermal_error_matrix = [[0.107669,0.107522,0.411262,0.637116,0.67958,], [0.8226,0.359276,0.251229,0.703882,0.149595,], [0.372858,0.568273,0.559923,1.03973,0.996803,], ]
print('Layer Types',layer_types)
print('Thicknesses',thicknesses)
print('Sum Error',sum_error,'eV')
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