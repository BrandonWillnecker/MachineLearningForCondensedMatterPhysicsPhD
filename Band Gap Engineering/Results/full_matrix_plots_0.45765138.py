import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.65108,1.70353,1.78992,1.90813,2.05153,], [1.99972,2.05216,2.13855,2.25676,2.40016,], [2.56139,2.61383,2.70022,2.81843,2.96183,], ]
electron_energies = [-4.45549, -4.10686, -3.54519, ]
hole_energies = [-6.10658, -6.15902, -6.24541, -6.36362, -6.50702, ]
layer_types = ['AlAs' , 'GaAs' , ]
thicknesses = [19.6712, 5.85517, ]
Eg = [3.06, 1.519, ]
X = [3.5, 4.57, ]
fitness = [-24.9022, -13.9041, -13.5754, -13.2232, -13.0377, -13.0374, -12.646, -12.2245, -12.2245, -12.0026, -1.53406, -1.03055, -0.766049, -0.766049, -0.457934, -0.457934, -0.457934, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, -0.457651, ]
runtimes = [233.85, 190.358, 166.018, 230.792, 204.846, 203.446, 239.797, 208.964, 214.401, 204.383, 229.442, 225.817, 252.934, 215.14, 222.576, 200.096, 209.322, 200.008, 203.987, 198.943, 186.97, 204.066, 202.107, 194.453, 200.629, 213.759, 194.049, 186.086, 198.87, 221.1, 197.247, 197.238, 208.524, 204.919, 219.067, 193.938, 217.873, 210.015, 238.26, 202.381, 221.82, 189.684, 207.09, 207.658, 203.19, 191.847, 233.126, 194.644, 197.265, 191.964, 196.262, 201.722, 212.955, 194.671, 189.168, 212.243, 213.656, 219.728, 213.184, 207.8, 191.923, 206.308, 216.975, 203.107, 207.312, 194.747, 190.01, 214.752, 191.436, 202.984, 210.873, 206.553, 215.574, 223.49, 200.752, 211.148, 218.282, 213.369, 220.457, 201.194, 201.84, 214.16, 205.876, 179.159, 207.65, 208.176, 215.021, 200.637, 193.785, 203.972, 210.077, 213.327, 202.678, 193.978, 190.777, 203.091, 191.93, 209.859, 205.16, 198.83, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.190358, 0.356377, 0.587169, 0.792015, 0.995461, 1.23526, 1.44422, 1.65862, 1.86301, 2.09245, 2.31826, 2.5712, 2.78634, 3.00892, 3.20901, 3.41833, 3.61834, 3.82233, 4.02127, 4.20824, 4.41231, 4.61441, 4.80887, 5.0095, 5.22326, 5.4173, 5.60339, 5.80226, 6.02336, 6.22061, 6.41784, 6.62637, 6.83129, 7.05035, 7.24429, 7.46216, 7.67218, 7.91044, 8.11282, 8.33464, 8.52433, 8.73142, 8.93907, 9.14226, 9.33411, 9.56724, 9.76188, 9.95915, 10.1511, 10.3474, 10.5491, 10.762, 10.9567, 11.1459, 11.3581, 11.5718, 11.7915, 12.0047, 12.2125, 12.4044, 12.6107, 12.8277, 13.0308, 13.2381, 13.4329, 13.6229, 13.8376, 14.0291, 14.2321, 14.4429, 14.6495, 14.8651, 15.0885, 15.2893, 15.5004, 15.7187, 15.9321, 16.1525, 16.3537, 16.5556, 16.7697, 16.9756, 17.1548, 17.3624, 17.5706, 17.7856, 17.9863, 18.18, 18.384, 18.5941, 18.8074, 19.0101, 19.2041, 19.3949, 19.5979, 19.7899, 19.9997, 20.2049, 20.4037, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00142407,0.0106869,0.038766,0.00101221,0.00569105,], [0.0256159,0.0106647,0.0188048,0.0605469,0.0065968,], [0.0197062,0.0727935,0.0176346,0.0824683,0.0852394,], ]
sum_error = 0.45765138
rel_error_matrix = [[0.000861765,0.00623428,0.0211989,0.00053019,0.00278177,], [0.0126477,0.00516995,0.00871659,0.0261281,0.00274095,], [0.00775323,0.0286472,0.00648844,0.0301423,0.0296321,], ]
thermal_error_matrix = [[0.0547721,0.411034,1.491,0.038931,0.218887,], [0.985228,0.410181,0.723261,2.32873,0.253723,], [0.757933,2.79975,0.678255,3.17186,3.27844,], ]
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
plt.title('Absolute Errors for Tansition Energies\nAlAs / GaAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nAlAs / GaAs')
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
plt.title('Quantum Well\nAlAs / GaAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()