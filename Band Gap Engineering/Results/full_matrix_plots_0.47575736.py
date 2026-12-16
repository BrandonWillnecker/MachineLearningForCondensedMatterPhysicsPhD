import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64797,1.7095,1.80921,1.94085,2.08217,], [1.98204,2.04357,2.14328,2.27492,2.41624,], [2.51718,2.57871,2.67842,2.81006,2.95138,], ]
electron_energies = [-4.46185, -4.12778, -3.59264, ]
hole_energies = [-6.10982, -6.17136, -6.27107, -6.4027, -6.54402, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [5.57458, 5.07971, 19.8622, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-31.0289, -16.644, -16.644, -10.795, -10.3948, -0.476797, -0.476642, -0.476369, -0.476177, -0.476177, -0.476142, -0.476142, -0.476077, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475857, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, -0.475757, ]
runtimes = [265.899, 199.124, 200.64, 170.157, 207.572, 171.916, 167.858, 180.95, 196.434, 271.998, 263.38, 260.818, 250.905, 283.556, 259.564, 257.12, 288.515, 258.413, 277.602, 244.048, 268.535, 313.445, 273.716, 269.185, 273.836, 259.721, 267.446, 258.702, 272.438, 291.536, 256.261, 283.666, 284.861, 272.808, 259.91, 307.79, 263.677, 314.701, 342.03, 302.072, 295.738, 266.901, 307.916, 271.165, 269.499, 297.18, 298.489, 258.333, 256.222, 317.42, 400.107, 300.767, 322.607, 304.152, 255.651, 288.953, 266.999, 273.964, 252.595, 266.846, 263.871, 327.339, 299.674, 277.716, 266.407, 335.877, 315.215, 328.048, 289.651, 269.788, 275.383, 300.745, 275.587, 284.784, 284.805, 300.969, 264.955, 378.031, 288.634, 305.575, 288.368, 299.115, 320.436, 278.122, 302.115, 295.512, 313.168, 290.893, 284.978, 315.911, 288.072, 266.386, 293.907, 310.561, 320.608, 303.463, 299.164, 289.189, 273.457, 323.011, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.199124, 0.399764, 0.569921, 0.777493, 0.949408, 1.11727, 1.29822, 1.49465, 1.76665, 2.03003, 2.29085, 2.54175, 2.82531, 3.08487, 3.34199, 3.63051, 3.88892, 4.16652, 4.41057, 4.6791, 4.99255, 5.26626, 5.53545, 5.80929, 6.06901, 6.33645, 6.59515, 6.86759, 7.15913, 7.41539, 7.69905, 7.98392, 8.25672, 8.51663, 8.82442, 9.0881, 9.4028, 9.74483, 10.0469, 10.3426, 10.6095, 10.9175, 11.1886, 11.4581, 11.7553, 12.0538, 12.3121, 12.5683, 12.8858, 13.2859, 13.5866, 13.9092, 14.2134, 14.469, 14.758, 15.025, 15.299, 15.5516, 15.8184, 16.0823, 16.4096, 16.7093, 16.987, 17.2534, 17.5893, 17.9045, 18.2326, 18.5222, 18.792, 19.0674, 19.3681, 19.6437, 19.9285, 20.2133, 20.5143, 20.7792, 21.1573, 21.4459, 21.7515, 22.0398, 22.3389, 22.6594, 22.9375, 23.2396, 23.5351, 23.8483, 24.1392, 24.4242, 24.7401, 25.0281, 25.2945, 25.5884, 25.899, 26.2196, 26.5231, 26.8222, 27.1114, 27.3849, 27.7079, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00454021,0.00470924,0.0194703,0.0317069,0.036334,], [0.0432975,0.0192525,0.0140746,0.0423932,0.00948071,], [0.0245016,0.0376794,0.0394306,0.0740957,0.0747907,], ]
sum_error = 0.47575736
rel_error_matrix = [[0.00274746,0.00274718,0.0106472,0.016608,0.01776,], [0.0213779,0.00933309,0.00652398,0.0182942,0.0039392,], [0.0096399,0.0148284,0.014508,0.0270821,0.0259998,], ]
thermal_error_matrix = [[0.174623,0.181125,0.748859,1.2195,1.39746,], [1.66529,0.740482,0.541329,1.63051,0.364643,], [0.942368,1.44921,1.51656,2.84984,2.87657,], ]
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