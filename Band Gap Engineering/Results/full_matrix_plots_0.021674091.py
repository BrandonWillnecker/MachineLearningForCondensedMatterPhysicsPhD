import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64786,1.7094,1.80909,1.94074,2.08195,], [1.98198,2.04352,2.14322,2.27486,2.41607,], [2.51701,2.57855,2.67825,2.80989,2.9511,], ]
electron_energies = [-4.4619, -4.12778, -3.59274, ]
hole_energies = [-6.10976, -6.17129, -6.27099, -6.40264, -6.54384, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [16.6983, 5.10456, 20, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-23.9155, -16.6106, -10.2537, -2.01111, -1.45362, -0.310248, -0.129061, -0.0339436, -0.0312301, -0.0312301, -0.022231, -0.0222248, -0.0222248, -0.0222097, -0.0222097, -0.0216851, -0.0216851, -0.0216851, -0.0216797, -0.0216782, -0.0216782, -0.0216782, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216761, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, -0.0216741, ]
runtimes = [566.442, 371.858, 287.026, 279.07, 221.236, 259.848, 346.747, 366.641, 384.853, 459.382, 467.833, 406.927, 326.394, 318.638, 491.458, 614.138, 682.374, 668.881, 669.066, 699.127, 713.484, 728.855, 925.667, 1006.75, 1055.86, 1064.05, 1030.91, 1028.51, 1059.15, 1009.56, 1091.79, 1057.11, 1048.82, 1059.98, 1084.32, 983.591, 891.161, 910.075, 897.885, 943.792, 919.004, 881.588, 895.81, 896.46, 911.661, 928.957, 889.094, 880.742, 932.646, 922.493, 900.201, 926.328, 913.932, 965.56, 972.563, 968.792, 954.853, 1003.87, 1023.17, 1168.15, 1220.06, 1245.58, 1213.93, 1232.22, 1187.28, 1218.31, 1229.14, 1232.62, 1179.31, 1265.67, 1230.29, 1229.71, 1254.3, 1211.58, 1237.85, 1236.99, 1159.46, 1271.51, 1238.87, 1220.13, 1216.77, 1243.91, 1239.56, 1198.35, 1219.68, 1226.37, 1221.53, 1210.47, 1201.46, 1223.92, 1268.18, 1191.79, 1269.9, 1201.04, 1227.73, 1196.86, 1233.17, 1241.08, 1240.17, 1192.68, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.371858, 0.658883, 0.937954, 1.15919, 1.41904, 1.76578, 2.13242, 2.51728, 2.97666, 3.44449, 3.85142, 4.17781, 4.49645, 4.98791, 5.60205, 6.28442, 6.9533, 7.62237, 8.3215, 9.03498, 9.76383, 10.6895, 11.6963, 12.7521, 13.8162, 14.8471, 15.8756, 16.9347, 17.9443, 19.0361, 20.0932, 21.142, 22.202, 23.2863, 24.2699, 25.1611, 26.0711, 26.969, 27.9128, 28.8318, 29.7134, 30.6092, 31.5057, 32.4173, 33.3463, 34.2354, 35.1161, 36.0488, 36.9713, 37.8715, 38.7978, 39.7117, 40.6773, 41.6498, 42.6186, 43.5735, 44.5774, 45.6005, 46.7687, 47.9887, 49.2343, 50.4482, 51.6805, 52.8677, 54.086, 55.3152, 56.5478, 57.7271, 58.9928, 60.2231, 61.4528, 62.7071, 63.9187, 65.1565, 66.3935, 67.553, 68.8245, 70.0633, 71.2835, 72.5002, 73.7441, 74.9837, 76.182, 77.4017, 78.6281, 79.8496, 81.0601, 82.2616, 83.4855, 84.7536, 85.9454, 87.2153, 88.4164, 89.6441, 90.841, 92.0741, 93.3152, 94.5554, 95.7481, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00465083,0.00481558,0.0195891,0.0316011,0.036109,], [0.0433567,0.0193074,0.0141418,0.0424476,0.00930715,], [0.0246701,0.0375152,0.0396073,0.0739319,0.0745077,], ]
sum_error = 0.47555828
rel_error_matrix = [[0.00281441,0.00280921,0.0107121,0.0165525,0.01765,], [0.0214071,0.00935968,0.00655515,0.0183176,0.00386709,], [0.00970622,0.0147637,0.014573,0.0270223,0.0259014,], ]
thermal_error_matrix = [[0.108246,0.108046,0.412005,0.636636,0.678845,], [0.823352,0.359988,0.252121,0.704524,0.148734,], [0.373316,0.567836,0.5605,1.03932,0.996207,], ]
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