import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.65585,1.72181,1.82813,1.96263,2.05447,], [2.00988,2.07585,2.18216,2.31666,2.4085,], [2.42684,2.49281,2.59912,2.73362,2.82546,], ]
electron_energies = [-4.45543, -4.1014, -3.68444, ]
hole_energies = [-6.11128, -6.17724, -6.28356, -6.41806, -6.5099, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , 'Ge' , ]
thicknesses = [1.09793, 4.85456, 1, 1.08196, ]
Eg = [3.06, 1.519, 3.06, 0.67, ]
X = [3.5, 4.57, 3.5, 4.03, ]
fitness = [-41.5655, -28.4629, -2.42932, -2.42932, -2.42932, -2.42932, -2.42932, -2.42932, -2.42932, -2.42932, -1.33406, -1.33406, -1.14737, -1.14737, -1.14737, -1.14737, -1.14737, -1.14737, -1.10184, -1.10184, -1.10184, -1.04348, -1.04348, -1.04348, -1.04348, -1.04348, -1.04348, -0.978756, -0.978255, -0.904072, -0.902678, -0.902678, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.479529, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.468194, -0.46744, -0.46744, -0.46744, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, -0.46456, ]
runtimes = [321.83, 311.317, 303.912, 270.942, 238.703, 222.019, 307.954, 304.185, 333.271, 238.228, 203.649, 333.115, 362.789, 273.835, 305.734, 314.104, 275.542, 264.012, 229.137, 254.745, 270.04, 231.61, 313.918, 236.825, 217.61, 333.929, 260.702, 128.4, 102.023, 66.2654, 89.4198, 123.95, 96.3035, 120.279, 106.896, 288.946, 95.6834, 87.4577, 120.2, 204.968, 163.89, 115.968, 164.271, 85.5622, 134.098, 89.0155, 57.9092, 137.307, 202.997, 124.344, 149.409, 112.01, 198.409, 116.196, 128.865, 177.558, 126.263, 67.5026, 156.17, 192.665, 179.671, 125.884, 91.3866, 86.4192, 199.859, 214.903, 147.932, 232.837, 192.339, 113.762, 110.354, 69.4699, 126.047, 70.6135, 132.427, 147.559, 101.671, 124.053, 87.8009, 218.395, 296.058, 219.688, 199.826, 168.433, 197.49, 84.2226, 143.446, 203.099, 117.508, 122.239, 241.673, 144.846, 124.522, 158.998, 106.408, 114.03, 193.253, 95.9159, 140.229, 157.351, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.311317, 0.615229, 0.886171, 1.12487, 1.34689, 1.65485, 1.95903, 2.2923, 2.53053, 2.73418, 3.0673, 3.43008, 3.70392, 4.00965, 4.32376, 4.5993, 4.86331, 5.09245, 5.34719, 5.61723, 5.84884, 6.16276, 6.39959, 6.6172, 6.95113, 7.21183, 7.34023, 7.44225, 7.50852, 7.59794, 7.72189, 7.81819, 7.93847, 8.04537, 8.33431, 8.42999, 8.51745, 8.63765, 8.84262, 9.00651, 9.12248, 9.28675, 9.37231, 9.50641, 9.59542, 9.65333, 9.79064, 9.99364, 10.118, 10.2674, 10.3794, 10.5778, 10.694, 10.8229, 11.0004, 11.1267, 11.1942, 11.3504, 11.543, 11.7227, 11.8486, 11.94, 12.0264, 12.2262, 12.4412, 12.5891, 12.8219, 13.0143, 13.128, 13.2384, 13.3078, 13.4339, 13.5045, 13.6369, 13.7845, 13.8862, 14.0102, 14.098, 14.3164, 14.6125, 14.8322, 15.032, 15.2004, 15.3979, 15.4821, 15.6256, 15.8287, 15.9462, 16.0684, 16.3101, 16.4549, 16.5795, 16.7385, 16.8449, 16.9589, 17.1522, 17.2481, 17.3883, 17.5456, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.0033381,0.00760078,0.000552297,0.0534865,0.00863171,], [0.015456,0.0130208,0.0248067,0.000650406,0.00174165,], [0.114842,0.048229,0.118731,0.00234318,0.0511301,], ]
sum_error = 0.4645598
rel_error_matrix = [[0.00202002,0.00443398,0.000302019,0.028016,0.00421916,], [0.00763131,0.0063121,0.0114987,0.000280673,0.000723648,], [0.0451833,0.0189801,0.0436856,0.000856437,0.0177745,], ]
thermal_error_matrix = [[0.128388,0.292338,0.0212422,2.05717,0.331989,], [0.59446,0.500798,0.954105,0.0250156,0.0669864,], [4.41699,1.85496,4.56658,0.0901222,1.96654,], ]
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
plt.title('Absolute Errors for Tansition Energies\nAlAs / GaAs / AlAs / Ge')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nAlAs / GaAs / AlAs / Ge')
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
plt.title('Quantum Well\nAlAs / GaAs / AlAs / Ge')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()