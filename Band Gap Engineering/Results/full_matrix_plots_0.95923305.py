import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.79999,1.82882,1.95217,2.0603,2.1625,], [2.01488,2.04371,2.16706,2.27519,2.37739,], [2.48764,2.51648,2.63982,2.74796,2.85015,], ]
electron_energies = [-4.34259, -4.1277, -3.65494, ]
hole_energies = [-6.14258, -6.17141, -6.29476, -6.40289, -6.50509, ]
layer_types = ['GaAs' , 'AlAs' , 'GaAs' , 'AlAs' , ]
thicknesses = [2.47345, 12.9281, 2.91851, 10.6788, ]
Eg = [1.519, 3.06, 1.519, 3.06, ]
X = [4.57, 3.5, 4.57, 3.5, ]
fitness = [-22.383, -22.383, -15.936, -15.936, -2.25644, -2.25628, -2.17367, -1.9323, -1.70906, -1.58649, -1.35697, -1.12839, -0.96082, -0.960786, -0.959831, -0.959331, -0.959331, -0.959291, -0.959291, -0.959291, -0.959291, -0.959291, -0.959291, -0.959291, -0.959291, -0.959291, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959251, -0.959233, -0.959233, -0.959233, -0.959233, -0.959233, -0.959233, -0.959233, -0.959233, -0.959233, -0.959233, -0.959233, -0.959233, -0.959233, -0.959233, -0.959233, -0.959233, -0.959233, -0.959233, ]
runtimes = [205.678, 118.621, 139.729, 157.474, 140.974, 209.215, 224.624, 227.878, 196.558, 218.763, 220.309, 232.54, 239.945, 191.906, 222.988, 229.262, 214.618, 219.188, 208.893, 186.561, 212.505, 180.595, 204.202, 182.176, 209.688, 189.539, 188.068, 202.058, 198.068, 189.985, 182.738, 200.518, 180.076, 196.059, 183.033, 211.249, 200.551, 182.754, 179.886, 177.035, 193.128, 185.759, 177.925, 206.598, 202.744, 172.486, 176.548, 192.54, 180.871, 183.638, 180.093, 198.578, 172.646, 204.778, 193.107, 193.389, 204.961, 177.613, 198.581, 185.15, 206.755, 188.29, 185.153, 180.781, 189.909, 203.458, 189.745, 167.042, 197.071, 177.892, 194.602, 182.395, 183.574, 179.735, 164.344, 179.643, 182.215, 182.986, 182.12, 195.088, 174.827, 174.675, 201.643, 208.795, 197.8, 178.135, 167.174, 193.311, 199.808, 188.674, 189.941, 206.681, 213.897, 208.61, 193.003, 196.947, 177.84, 185.326, 181.664, 187.874, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.118621, 0.258351, 0.415825, 0.556799, 0.766014, 0.990638, 1.21852, 1.41507, 1.63384, 1.85415, 2.08669, 2.32663, 2.51854, 2.74153, 2.97079, 3.18541, 3.40459, 3.61349, 3.80005, 4.01255, 4.19315, 4.39735, 4.57952, 4.78921, 4.97875, 5.16682, 5.36888, 5.56695, 5.75693, 5.93967, 6.14019, 6.32026, 6.51632, 6.69935, 6.9106, 7.11116, 7.29391, 7.47379, 7.65083, 7.84396, 8.02972, 8.20764, 8.41424, 8.61698, 8.78947, 8.96602, 9.15856, 9.33943, 9.52307, 9.70316, 9.90174, 10.0744, 10.2792, 10.4723, 10.6657, 10.8706, 11.0482, 11.2468, 11.432, 11.6387, 11.827, 12.0122, 12.1929, 12.3828, 12.5863, 12.7761, 12.9431, 13.1402, 13.3181, 13.5127, 13.6951, 13.8786, 14.0584, 14.2227, 14.4023, 14.5846, 14.7676, 14.9497, 15.1448, 15.3196, 15.4943, 15.6959, 15.9047, 16.1025, 16.2806, 16.4478, 16.6411, 16.8409, 17.0296, 17.2195, 17.4262, 17.6401, 17.8487, 18.0417, 18.2387, 18.4165, 18.6018, 18.7835, 18.9714, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.147478,0.114613,0.123486,0.151166,0.116662,], [0.0104597,0.0191114,0.00970149,0.0421152,0.0293725,], [0.0540419,0.0245576,0.0780327,0.0119956,0.0264406,], ]
sum_error = 0.95923305
rel_error_matrix = [[0.0892451,0.0668602,0.0675275,0.07918,0.0570239,], [0.00516441,0.00926467,0.00449693,0.0181742,0.0122041,], [0.0212622,0.00966441,0.0287111,0.0043844,0.00919165,], ]
thermal_error_matrix = [[5.67224,4.40818,4.74948,5.81406,4.48698,], [0.402295,0.735054,0.373134,1.61982,1.12971,], [2.07853,0.944523,3.00126,0.461367,1.01695,], ]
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
plt.title('Absolute Errors for Tansition Energies\nGaAs / AlAs / GaAs / AlAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nGaAs / AlAs / GaAs / AlAs')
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
plt.title('Quantum Well\nGaAs / AlAs / GaAs / AlAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()