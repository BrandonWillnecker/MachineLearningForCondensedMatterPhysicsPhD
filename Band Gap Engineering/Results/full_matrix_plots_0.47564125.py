import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.64791,1.70943,1.80915,1.94079,2.08204,], [1.98201,2.04352,2.14324,2.27488,2.41613,], [2.51711,2.57862,2.67834,2.80998,2.95123,], ]
electron_energies = [-4.46186, -4.12777, -3.59267, ]
hole_energies = [-6.10978, -6.1713, -6.27101, -6.40266, -6.5439, ]
layer_types = ['AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [15.8642, 5.1383, 6.6096, ]
Eg = [3.06, 1.519, 3.06, ]
X = [3.5, 4.57, 3.5, ]
fitness = [-32.0674, -30.8624, -0.760551, -0.756941, -0.756941, -0.504469, -0.502944, -0.490372, -0.481931, -0.477328, -0.477328, -0.477202, -0.47692, -0.47692, -0.476817, -0.476605, -0.476524, -0.47651, -0.47651, -0.476444, -0.476217, -0.476164, -0.476129, -0.476129, -0.476084, -0.476084, -0.476084, -0.475933, -0.475933, -0.475933, -0.475915, -0.475915, -0.475915, -0.475915, -0.475915, -0.475915, -0.475915, -0.475899, -0.475899, -0.475822, -0.475786, -0.475724, -0.475724, -0.475724, -0.475695, -0.47568, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, -0.475641, ]
runtimes = [175.202, 115.045, 110.57, 142.132, 163.698, 158.863, 157.546, 169.494, 169.498, 177.443, 185.441, 169.425, 172.909, 184.946, 185.721, 180.101, 187.471, 179.891, 157.085, 181.714, 179.851, 184.707, 164.028, 185.576, 180.146, 213.985, 180.322, 183.036, 180.577, 212.209, 199.909, 192.934, 187.497, 175.371, 195.186, 183.001, 184.802, 185.933, 199.227, 197.22, 197.714, 188.315, 212.632, 212.598, 192.495, 191.831, 190.294, 197.831, 212.436, 220.192, 201.18, 213.785, 203.414, 205.246, 209.973, 224.528, 199.986, 198.849, 195.88, 210.711, 209.182, 202.221, 208.973, 202.059, 182.761, 204.558, 207.55, 193.702, 202.852, 192.997, 197.729, 208.583, 191.902, 178.108, 191.663, 200.174, 208.243, 187.808, 214.447, 202.973, 196.83, 186.094, 203.445, 203.385, 205.67, 200.396, 198.148, 194.271, 202.441, 203.877, 207.184, 191.56, 204.302, 208.515, 213.136, 202.127, 208.86, 205.757, 208.666, 190.185, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.115045, 0.225615, 0.367746, 0.531444, 0.690307, 0.847852, 1.01735, 1.18685, 1.36429, 1.54973, 1.71916, 1.89206, 2.07701, 2.26273, 2.44283, 2.6303, 2.81019, 2.96728, 3.14899, 3.32884, 3.51355, 3.67758, 3.86316, 4.0433, 4.25729, 4.43761, 4.62064, 4.80122, 5.01343, 5.21334, 5.40627, 5.59377, 5.76914, 5.96433, 6.14733, 6.33213, 6.51806, 6.71729, 6.91451, 7.11223, 7.30054, 7.51317, 7.72577, 7.91827, 8.1101, 8.30039, 8.49822, 8.71066, 8.93085, 9.13203, 9.34582, 9.54923, 9.75448, 9.96445, 10.189, 10.389, 10.5878, 10.7837, 10.9944, 11.2036, 11.4058, 11.6148, 11.8168, 11.9996, 12.2042, 12.4117, 12.6054, 12.8083, 13.0013, 13.199, 13.4076, 13.5995, 13.7776, 13.9692, 14.1694, 14.3777, 14.5655, 14.7799, 14.9829, 15.1797, 15.3658, 15.5693, 15.7726, 15.9783, 16.1787, 16.3769, 16.5711, 16.7736, 16.9774, 17.1846, 17.3762, 17.5805, 17.789, 18.0021, 18.2043, 18.4131, 18.6189, 18.8276, 19.0177, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00459409,0.00478077,0.0195361,0.0316516,0.0361991,], [0.043329,0.0193017,0.014118,0.0424261,0.00936818,], [0.0245748,0.0375886,0.0395157,0.0740211,0.0746365,], ]
sum_error = 0.47564125
rel_error_matrix = [[0.00278007,0.0027889,0.0106832,0.016579,0.017694,], [0.0213935,0.0093569,0.0065441,0.0183084,0.00389245,], [0.0096687,0.0147926,0.0145393,0.0270549,0.0259461,], ]
thermal_error_matrix = [[0.176696,0.183876,0.75139,1.21737,1.39227,], [1.6665,0.742371,0.542998,1.63177,0.360315,], [0.945183,1.44572,1.51984,2.84697,2.87063,], ]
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