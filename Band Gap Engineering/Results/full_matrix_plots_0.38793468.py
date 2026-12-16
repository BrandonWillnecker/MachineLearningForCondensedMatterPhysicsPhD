import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.6304,1.6806,1.76882,1.88507,2.02719,], [2.02019,2.07038,2.15861,2.27486,2.41698,], [2.48785,2.53804,2.62626,2.74251,2.88463,], ]
electron_energies = [-4.47196, -4.08217, -3.61452, ]
hole_energies = [-6.10236, -6.15255, -6.24078, -6.35703, -6.49915, ]
layer_types = ['GaP' , 'GaAs' , 'AlAs' , ]
thicknesses = [1.27052, 4.36491, 18.6985, ]
Eg = [2.26, 1.519, 3.06, ]
X = [3.8, 4.57, 3.5, ]
fitness = [-10.6776, -10.6776, -10.3333, -10.2458, -0.928756, -0.928756, -0.92564, -0.781237, -0.533234, -0.533234, -0.457361, -0.457361, -0.456666, -0.405796, -0.388575, -0.38849, -0.388139, -0.388139, -0.388139, -0.388139, -0.388139, -0.388083, -0.388023, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, -0.387935, ]
runtimes = [563.789, 348.45, 180.467, 182.441, 187.787, 172.835, 162.46, 182.593, 164.029, 169.286, 215.13, 193.077, 176.786, 164.777, 219.009, 230.582, 241.048, 244.542, 225.961, 280.798, 303.667, 340.027, 367.291, 399.097, 434.787, 418.372, 387.207, 431.731, 415.967, 430.315, 417.925, 398.538, 432.769, 427.039, 425.564, 419.481, 426.001, 407.621, 431.751, 410.09, 412.585, 414.374, 415.231, 405.399, 420.604, 412.518, 421.933, 428.462, 412.442, 411.215, 420.083, 436.517, 429.226, 421.204, 398.292, 396.136, 415.925, 409.014, 426.899, 414.326, 443.926, 415.916, 433.318, 405.959, 426.028, 418.145, 392.393, 400.537, 430.14, 426.41, 403.18, 391.922, 394.139, 424.096, 438.585, 409.742, 440.077, 445.333, 399.027, 386.031, 406.694, 404.557, 406.439, 417.301, 395.35, 405.09, 421.365, 423.196, 434.546, 427.222, 398.282, 460.53, 391.184, 427.933, 427.027, 405.295, 414.021, 422.666, 416.612, 401.686, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.34845, 0.528917, 0.711359, 0.899145, 1.07198, 1.23444, 1.41703, 1.58106, 1.75035, 1.96548, 2.15855, 2.33534, 2.50012, 2.71913, 2.94971, 3.19076, 3.4353, 3.66126, 3.94206, 4.24573, 4.58575, 4.95304, 5.35214, 5.78693, 6.2053, 6.59251, 7.02424, 7.4402, 7.87052, 8.28845, 8.68698, 9.11975, 9.54679, 9.97235, 10.3918, 10.8178, 11.2255, 11.6572, 12.0673, 12.4799, 12.8943, 13.3095, 13.7149, 14.1355, 14.548, 14.9699, 15.3984, 15.8108, 16.2221, 16.6421, 17.0787, 17.5079, 17.9291, 18.3274, 18.7235, 19.1394, 19.5485, 19.9754, 20.3897, 20.8336, 21.2495, 21.6828, 22.0888, 22.5148, 22.933, 23.3254, 23.7259, 24.156, 24.5825, 24.9856, 25.3776, 25.7717, 26.1958, 26.6344, 27.0441, 27.4842, 27.9295, 28.3286, 28.7146, 29.1213, 29.5258, 29.9323, 30.3496, 30.7449, 31.15, 31.5714, 31.9946, 32.4291, 32.8563, 33.2546, 33.7152, 34.1063, 34.5343, 34.9613, 35.3666, 35.7806, 36.2033, 36.6199, 37.0216, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.022104,0.0336156,0.0598599,0.0240706,0.0186458,], [0.00514436,0.00755811,0.00125289,0.0424538,0.0102179,], [0.0538356,0.00299716,0.0915904,0.00654793,0.00804067,], ]
sum_error = 0.38793468
rel_error_matrix = [[0.013376,0.0196099,0.0327339,0.0126081,0.009114,], [0.00254,0.00366396,0.000580752,0.0183203,0.0042455,], [0.0211811,0.0011795,0.0336995,0.00239328,0.00279521,], ]
thermal_error_matrix = [[0.850155,1.29291,2.3023,0.925793,0.717145,], [0.19786,0.290696,0.0481881,1.63284,0.392996,], [2.0706,0.115275,3.52271,0.251843,0.309256,], ]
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
plt.title('Absolute Errors for Tansition Energies\nGaP / GaAs / AlAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nGaP / GaAs / AlAs')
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
plt.title('Quantum Well\nGaP / GaAs / AlAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()