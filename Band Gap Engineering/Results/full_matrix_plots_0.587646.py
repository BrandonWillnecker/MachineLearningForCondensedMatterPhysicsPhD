import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.6726,1.73438,1.83579,1.88016,1.97314,], [2.07787,2.13964,2.24106,2.28543,2.37841,], [2.51873,2.58051,2.68192,2.7263,2.81927,], ]
electron_energies = [-4.43716, -4.03189, -3.59103, ]
hole_energies = [-6.10976, -6.17153, -6.27295, -6.31732, -6.4103, ]
layer_types = ['GaAs' , 'AlAs' , 'GaAs' , ]
thicknesses = [5.39722, 9.99854, 1.26882, ]
Eg = [1.519, 3.06, 1.519, ]
X = [4.57, 3.5, 4.57, ]
fitness = [-58.9435, -19.0959, -1.10422, -1.10422, -1.10421, -0.877238, -0.662643, -0.587847, -0.587847, -0.587687, -0.587687, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, -0.587646, ]
runtimes = [186.732, 132.634, 99.946, 74.013, 88.1808, 77.2552, 89.6599, 82.6881, 80.456, 93.259, 88.6997, 86.9934, 91.5933, 85.5553, 86.4754, 83.0449, 89.8897, 84.7684, 82.8723, 85.663, 77.6514, 84.3176, 74.8276, 83.9385, 77.7425, 80.9224, 94.2764, 93.9251, 81.7193, 87.0017, 95.2452, 88.7255, 79.7362, 75.4177, 76.5196, 84.6474, 82.1247, 90.7114, 79.7913, 82.2127, 81.3257, 75.6295, 91.4822, 80.8922, 82.5963, 86.4272, 82.8184, 84.6238, 96.5794, 90.3104, 86.1673, 87.8493, 96.0913, 75.3037, 82.2334, 74.5255, 75.033, 95.2452, 87.7762, 69.8022, 85.6557, 75.163, 74.7429, 87.1682, 80.2182, 79.8729, 76.7026, 94.3586, 73.4129, 90.2724, 83.2201, 81.8845, 82.7448, 76.6314, 77.6229, 89.8623, 81.1831, 86.8692, 89.1922, 87.8992, 88.0596, 79.857, 70.364, 81.3892, 92.3387, 84.725, 77.3411, 77.7305, 81.147, 80.5834, 78.7212, 72.6637, 83.1174, 86.6125, 81.6814, 84.7607, 82.3079, 85.3643, 85.7874, 77.2349, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.132634, 0.23258, 0.306593, 0.394774, 0.472029, 0.561689, 0.644377, 0.724833, 0.818092, 0.906792, 0.993785, 1.08538, 1.17093, 1.25741, 1.34045, 1.43034, 1.51511, 1.59798, 1.68365, 1.7613, 1.84562, 1.92044, 2.00438, 2.08213, 2.16305, 2.25732, 2.35125, 2.43297, 2.51997, 2.61522, 2.70394, 2.78368, 2.85909, 2.93561, 3.02026, 3.10239, 3.1931, 3.27289, 3.3551, 3.43643, 3.51206, 3.60354, 3.68443, 3.76703, 3.85345, 3.93627, 4.0209, 4.11748, 4.20779, 4.29395, 4.3818, 4.47789, 4.5532, 4.63543, 4.70996, 4.78499, 4.88024, 4.96801, 5.03781, 5.12347, 5.19863, 5.27338, 5.36054, 5.44076, 5.52064, 5.59734, 5.6917, 5.76511, 5.85538, 5.9386, 6.02049, 6.10323, 6.17986, 6.25748, 6.34735, 6.42853, 6.5154, 6.60459, 6.69249, 6.78055, 6.86041, 6.93077, 7.01216, 7.1045, 7.18922, 7.26657, 7.3443, 7.42544, 7.50603, 7.58475, 7.65741, 7.74053, 7.82714, 7.90882, 7.99358, 8.07589, 8.16126, 8.24704, 8.32428, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.020088,0.0201631,0.00710332,0.0289758,0.0726957,], [0.0525305,0.0768197,0.083699,0.0318761,0.0283492,], [0.0229526,0.0394726,0.0359361,0.0096662,0.0573182,], ]
sum_error = 0.587646
rel_error_matrix = [[0.012156,0.0117623,0.00388439,0.0151774,0.0355335,], [0.0259367,0.03724,0.038797,0.0137556,0.011779,], [0.00903046,0.0155341,0.0132222,0.00353302,0.0199257,], ]
thermal_error_matrix = [[0.772614,0.775502,0.273205,1.11446,2.79599,], [2.0204,2.9546,3.21919,1.226,1.09035,], [0.882791,1.51818,1.38216,0.371777,2.20455,], ]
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