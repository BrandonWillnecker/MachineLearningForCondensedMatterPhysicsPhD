import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.65121,1.70364,1.79003,1.90825,2.05164,], [1.99987,2.0523,2.1387,2.25692,2.40031,], [2.56152,2.61395,2.70034,2.81856,2.96195,], ]
electron_energies = [-4.45551, -4.10684, -3.5452, ]
hole_energies = [-6.10671, -6.15914, -6.24554, -6.36376, -6.50715, ]
layer_types = ['GaAs' , 'AlAs' , ]
thicknesses = [5.92989, 18.8539, ]
Eg = [1.519, 3.06, ]
X = [4.57, 3.5, ]
fitness = [-20.8193, -0.765416, -0.763382, -0.457357, -0.457099, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, -0.456933, ]
runtimes = [234.757, 167.547, 147.629, 135.951, 161.001, 174.165, 175.474, 172.958, 185.075, 192.003, 164.083, 174.403, 168.617, 188.047, 178.102, 200.97, 160.197, 158.701, 171.608, 175.855, 168.261, 182.504, 172.422, 170.297, 171.063, 159.453, 175.179, 158.982, 162.164, 181.674, 164.889, 166.872, 178.718, 171.196, 173.978, 190.599, 168.257, 197.052, 170.908, 186.864, 164.637, 163.858, 176.4, 173.899, 171.85, 169.131, 217.448, 172.165, 178.526, 171.518, 177.844, 177.021, 162.094, 202.238, 188.746, 166.551, 170.935, 162.957, 174.809, 170.264, 169.858, 182.307, 168.602, 160.015, 163.073, 172.32, 167.329, 167.244, 178.07, 172.848, 162.157, 177.179, 162.593, 168.878, 175.372, 184.287, 173.181, 182.315, 164.461, 170.11, 220.674, 203.742, 188.252, 167.06, 175.247, 166.48, 166.258, 170.936, 175.005, 166.547, 202.376, 195.457, 192.393, 168.785, 170.308, 169.599, 168.134, 161.152, 169.771, 158.748, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.167547, 0.315176, 0.451127, 0.612128, 0.786294, 0.961768, 1.13473, 1.3198, 1.5118, 1.67589, 1.85029, 2.01891, 2.20695, 2.38506, 2.58603, 2.74622, 2.90492, 3.07653, 3.25239, 3.42065, 3.60315, 3.77557, 3.94587, 4.11693, 4.27639, 4.45156, 4.61055, 4.77271, 4.95439, 5.11927, 5.28615, 5.46486, 5.63606, 5.81004, 6.00064, 6.16889, 6.36595, 6.53686, 6.72372, 6.88836, 7.05221, 7.22861, 7.40251, 7.57436, 7.74349, 7.96094, 8.13311, 8.31163, 8.48315, 8.66099, 8.83801, 9.00011, 9.20235, 9.39109, 9.55764, 9.72858, 9.89154, 10.0663, 10.2366, 10.4065, 10.5888, 10.7574, 10.9174, 11.0805, 11.2528, 11.4201, 11.5874, 11.7654, 11.9383, 12.1004, 12.2776, 12.4402, 12.6091, 12.7845, 12.9687, 13.1419, 13.3242, 13.4887, 13.6588, 13.8795, 14.0832, 14.2715, 14.4385, 14.6138, 14.7803, 14.9465, 15.1175, 15.2925, 15.459, 15.6614, 15.8568, 16.0492, 16.218, 16.3883, 16.5579, 16.7261, 16.8872, 17.057, 17.2157, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00130296,0.0105762,0.0386497,0.000885844,0.00580645,], [0.0254653,0.0105245,0.0186589,0.0603909,0.00645185,], [0.0198343,0.072911,0.0175114,0.0826015,0.0853617,], ]
sum_error = 0.45693254
rel_error_matrix = [[0.000788472,0.00616974,0.0211353,0.000464002,0.00283818,], [0.0125733,0.00510199,0.00864895,0.0260608,0.00268072,], [0.0078036,0.0286934,0.00644308,0.030191,0.0296746,], ]
thermal_error_matrix = [[0.0501137,0.406779,1.48653,0.0340709,0.223325,], [0.979433,0.404789,0.717649,2.32273,0.248148,], [0.762857,2.80427,0.673514,3.17698,3.28314,], ]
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
plt.title('Absolute Errors for Tansition Energies\nGaAs / AlAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nGaAs / AlAs')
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
plt.title('Quantum Well\nGaAs / AlAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()