import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.80585,1.85259,1.92773,2.09772,2.12,], [2.02908,2.07583,2.15097,2.32095,2.34323,], [2.54178,2.58852,2.66367,2.83365,2.85593,], ]
electron_energies = [-4.32457, -4.10133, -3.58864, ]
hole_energies = [-6.13042, -6.17716, -6.2523, -6.42229, -6.44456, ]
layer_types = ['GaAs' , 'AlAs' , 'GaAs' , ]
thicknesses = [3.70213, 2.59647, 2.37132, ]
Eg = [1.519, 3.06, 1.519, ]
X = [4.57, 3.5, 4.57, ]
fitness = [-24.4243, -1.25594, -1.11694, -0.973422, -0.966245, -0.966245, -0.966245, -0.964621, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, -0.963943, ]
runtimes = [189.488, 117.752, 73.2291, 44.4876, 38.0274, 34.2221, 44.0479, 34.0676, 29.9423, 35.037, 33.1892, 37.9527, 32.5589, 30.4711, 39.5808, 30.3958, 30.5415, 32.3202, 35.1393, 33.4673, 30.7098, 29.433, 26.543, 27.5113, 23.5263, 33.2303, 29.7179, 30.2161, 33.3641, 31.1425, 41.297, 33.4202, 31.5396, 31.4555, 37.4864, 36.0741, 31.7628, 29.4743, 32.1995, 36.1784, 32.0016, 36.8641, 37.0042, 26.4609, 34.7647, 32.4574, 29.2739, 33.7213, 37.0296, 30.5141, 38.6359, 26.7846, 32.3032, 27.7531, 41.3637, 34.2614, 29.5631, 27.6567, 35.0647, 35.0504, 27.1016, 30.1942, 34.7948, 29.8068, 34.6904, 32.8501, 28.8746, 37.5617, 28.7945, 30.4293, 29.8735, 27.322, 36.5847, 34.7878, 30.1455, 26.1931, 31.3761, 33.3908, 29.9799, 23.5114, 36.2805, 30.2241, 32.254, 31.4968, 30.6514, 38.1574, 31.2432, 30.3578, 30.1847, 31.732, 30.5078, 33.69, 30.9094, 24.7233, 40.2356, 41.4153, 28.6765, 27.5532, 30.0469, 32.3436, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.117752, 0.190982, 0.235469, 0.273497, 0.307719, 0.351767, 0.385834, 0.415776, 0.450814, 0.484003, 0.521955, 0.554514, 0.584985, 0.624566, 0.654962, 0.685504, 0.717824, 0.752963, 0.78643, 0.81714, 0.846573, 0.873116, 0.900627, 0.924154, 0.957384, 0.987102, 1.01732, 1.05068, 1.08182, 1.12312, 1.15654, 1.18808, 1.21954, 1.25702, 1.2931, 1.32486, 1.35433, 1.38653, 1.42271, 1.45471, 1.49158, 1.52858, 1.55504, 1.58981, 1.62227, 1.65154, 1.68526, 1.72229, 1.7528, 1.79144, 1.81822, 1.85053, 1.87828, 1.91964, 1.95391, 1.98347, 2.01113, 2.04619, 2.08124, 2.10834, 2.13854, 2.17333, 2.20314, 2.23783, 2.27068, 2.29955, 2.33712, 2.36591, 2.39634, 2.42621, 2.45353, 2.49012, 2.52491, 2.55505, 2.58125, 2.61262, 2.64601, 2.67599, 2.6995, 2.73578, 2.76601, 2.79826, 2.82976, 2.86041, 2.89857, 2.92981, 2.96017, 2.99035, 3.02209, 3.05259, 3.08628, 3.11719, 3.14192, 3.18215, 3.22357, 3.25224, 3.2798, 3.30984, 3.34219, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.15334,0.138378,0.0990509,0.18858,0.0741611,], [0.0037477,0.0130002,0.00638795,0.00364542,0.0635269,], [9.799e-05,0.0474865,0.0541897,0.0976887,0.0206625,], ]
sum_error = 0.9639435
rel_error_matrix = [[0.092792,0.0807241,0.0541651,0.0987776,0.0362497,], [0.00185041,0.00630216,0.00296101,0.00157313,0.0263952,], [3.85532e-05,0.0186879,0.0199384,0.0357054,0.007183,], ]
thermal_error_matrix = [[5.89768,5.32224,3.80965,7.25308,2.85235,], [0.144142,0.50001,0.24569,0.140208,2.44334,], [0.00376885,1.82641,2.08422,3.75726,0.794713,], ]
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