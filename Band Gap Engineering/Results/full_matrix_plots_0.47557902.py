import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64793,1.70947,1.80917,1.94081,2.08207,], [1.98203,2.04357,2.14327,2.27491,2.41617,], [2.51713,2.57867,2.67837,2.81001,2.95127,], ]
electron_energies = [-4.46186, -4.12776, -3.59266, ]
hole_energies = [-6.1098, -6.17133, -6.27103, -6.40267, -6.54393, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [6.99262, 5.08468, 16.3802, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-37.0796, -16.1804, -16.1799, -22.8342, -1.97798, -1.97798, -1.51462, -1.51426, -1.01984, -0.502226, -0.502113, -0.475651, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, -0.475579, ]
runtimes = [159.938, 138.4, 138.839, 109.146, 150.485, 142, 220.75, 228.185, 257.313, 209.549, 217.578, 215.051, 227.612, 208.008, 215.658, 213.811, 222.481, 228.032, 214.428, 227.278, 219.128, 208.229, 194.151, 218.538, 222.276, 199.532, 218.05, 209.509, 207.889, 202.974, 203.548, 214.3, 229.034, 205.902, 205.49, 210.363, 214.092, 198.378, 218.152, 205.34, 209.642, 218.246, 212.871, 204.867, 202.216, 205.726, 200.655, 234.206, 222.076, 226.585, 220.294, 190.27, 209.798, 211.708, 210.358, 204.757, 197.563, 210.262, 200.533, 210.046, 204.827, 206.252, 209.455, 191.206, 217.139, 198.045, 212.468, 206.509, 232.514, 222.105, 208.892, 202.884, 206.559, 217.068, 202.442, 206.132, 209.575, 197.225, 203.089, 203.449, 208.559, 201.035, 227.949, 222.361, 217.586, 206.621, 219.566, 213.636, 222.251, 205.8, 198.069, 208.225, 216.991, 195.832, 202.846, 220.92, 209.125, 209.061, 226.199, 210.537, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.1384, 0.277239, 0.386385, 0.53687, 0.67887, 0.899621, 1.12781, 1.38512, 1.59467, 1.81225, 2.0273, 2.25491, 2.46292, 2.67857, 2.89238, 3.11487, 3.3429, 3.55732, 3.7846, 4.00373, 4.21196, 4.40611, 4.62465, 4.84692, 5.04646, 5.26451, 5.47402, 5.6819, 5.88488, 6.08843, 6.30273, 6.53176, 6.73766, 6.94315, 7.15352, 7.36761, 7.56599, 7.78414, 7.98948, 8.19912, 8.41737, 8.63024, 8.83511, 9.03732, 9.24305, 9.4437, 9.67791, 9.89998, 10.1266, 10.3469, 10.5371, 10.7469, 10.9586, 11.169, 11.3738, 11.5713, 11.7816, 11.9821, 12.1922, 12.397, 12.6032, 12.8127, 13.0039, 13.221, 13.4191, 13.6315, 13.8381, 14.0706, 14.2927, 14.5016, 14.7045, 14.911, 15.1281, 15.3305, 15.5367, 15.7462, 15.9435, 16.1465, 16.35, 16.5585, 16.7596, 16.9875, 17.2099, 17.4275, 17.6341, 17.8537, 18.0673, 18.2896, 18.4954, 18.6934, 18.9016, 19.1186, 19.3145, 19.5173, 19.7382, 19.9474, 20.1564, 20.3826, 20.5932, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00457406,0.00474262,0.0195137,0.0316702,0.0362325,], [0.0433013,0.0192559,0.0140879,0.0423999,0.00940919,], [0.0245473,0.0376341,0.0394859,0.0740471,0.0746772,], ]
sum_error = 0.47557902
rel_error_matrix = [[0.00276795,0.00276665,0.0106709,0.0165887,0.0177103,], [0.0213798,0.00933471,0.00653017,0.018297,0.00390948,], [0.00965791,0.0148106,0.0145283,0.0270644,0.0259603,], ]
thermal_error_matrix = [[0.175925,0.182409,0.750528,1.21809,1.39356,], [1.66544,0.740611,0.541843,1.63076,0.361892,], [0.944128,1.44747,1.51869,2.84797,2.8722,], ]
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