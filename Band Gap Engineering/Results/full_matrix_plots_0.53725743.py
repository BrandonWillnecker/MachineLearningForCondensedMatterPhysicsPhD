import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.66767,1.72717,1.82312,1.87666,1.96429,], [2.05746,2.11696,2.21291,2.26645,2.35408,], [2.55201,2.61151,2.70746,2.761,2.84863,], ]
electron_energies = [-4.44133, -4.05154, -3.55699, ]
hole_energies = [-6.109, -6.1685, -6.26445, -6.31799, -6.40562, ]
layer_types = ['GaAs' , 'AlAs' , 'GaAs' , ]
thicknesses = [5.50827, 1.01828, 1.2161, ]
Eg = [1.519, 3.06, 1.519, ]
X = [4.57, 3.5, 4.57, ]
fitness = [-58.6523, -1.1569, -1.14941, -0.980636, -0.736948, -0.557733, -0.54762, -0.54762, -0.545729, -0.539386, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537415, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, -0.537257, ]
runtimes = [153.049, 76.3544, 58.3123, 34.0046, 31.7082, 31.6639, 27.7553, 29.0008, 25.8194, 29.586, 32.1905, 28.2168, 32.5944, 26.8072, 23.6892, 33.2822, 27.0034, 18.7785, 25.2054, 31.9726, 37.0955, 34.5498, 29.7144, 20.8953, 33.2897, 29.1376, 27.6895, 26.9797, 26.1897, 32.0864, 27.7676, 22.3501, 23.4288, 26.909, 27.657, 23.0576, 29.7215, 28.6622, 24.4914, 26.697, 30.586, 30.4689, 29.6609, 33.4739, 24.6207, 27.3956, 27.5404, 24.5277, 29.3721, 31.707, 22.5067, 22.5931, 26.4738, 27.295, 26.3706, 25.7259, 22.9326, 25.6838, 25.8948, 25.8481, 21.8289, 23.8688, 31.9505, 31.8092, 25.5058, 27.2725, 28.242, 27.825, 31.1024, 22.4474, 23.3317, 25.1667, 30.2241, 24.8477, 28.1389, 33.4028, 22.3561, 25.5774, 26.2691, 21.3868, 22.8762, 22.9009, 31.7202, 31.5302, 27.6436, 22.3152, 27.0911, 26.1353, 21.8484, 22.4922, 25.9677, 27.5888, 27.9752, 23.7384, 26.3235, 26.4113, 27.1918, 27.6592, 23.1286, 26.0176, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.0763544, 0.134667, 0.168671, 0.200379, 0.232043, 0.259799, 0.288799, 0.314619, 0.344205, 0.376395, 0.404612, 0.437207, 0.464014, 0.487703, 0.520985, 0.547989, 0.566767, 0.591972, 0.623945, 0.661041, 0.69559, 0.725305, 0.7462, 0.77949, 0.808627, 0.836317, 0.863297, 0.889486, 0.921573, 0.94934, 0.97169, 0.995119, 1.02203, 1.04969, 1.07274, 1.10246, 1.13113, 1.15562, 1.18231, 1.2129, 1.24337, 1.27303, 1.3065, 1.33113, 1.35852, 1.38606, 1.41059, 1.43996, 1.47167, 1.49417, 1.51677, 1.54324, 1.57054, 1.59691, 1.62263, 1.64557, 1.67125, 1.69714, 1.72299, 1.74482, 1.76869, 1.80064, 1.83245, 1.85796, 1.88523, 1.91347, 1.9413, 1.9724, 1.99484, 2.01818, 2.04334, 2.07357, 2.09842, 2.12655, 2.15996, 2.18231, 2.20789, 2.23416, 2.25555, 2.27842, 2.30132, 2.33304, 2.36457, 2.39222, 2.41453, 2.44162, 2.46776, 2.48961, 2.5121, 2.53807, 2.56566, 2.59363, 2.61737, 2.64369, 2.6701, 2.6973, 2.72496, 2.74808, 2.7741, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.0151646,0.0129614,0.00555861,0.0324792,0.0815425,], [0.0321276,0.0541384,0.0555575,0.050859,0.0526755,], [0.0103288,0.0704756,0.0103934,0.0250351,0.0279603,], ]
sum_error = 0.53725743
rel_error_matrix = [[0.00917672,0.00756113,0.00303968,0.0170125,0.0398578,], [0.0158629,0.0262448,0.0257526,0.0219474,0.0218865,], [0.00406375,0.027735,0.00382411,0.0091504,0.00971994,], ]
thermal_error_matrix = [[0.583254,0.498515,0.213793,1.2492,3.13625,], [1.23568,2.08225,2.13683,1.95611,2.02598,], [0.39726,2.7106,0.399745,0.96289,1.0754,], ]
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