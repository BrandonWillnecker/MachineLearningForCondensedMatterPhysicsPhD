import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.65135,1.70382,1.79025,1.90843,2.05183,], [2.00004,2.05251,2.13893,2.25712,2.40052,], [2.56164,2.61411,2.70053,2.81872,2.96212,], ]
electron_energies = [-4.45549, -4.10681, -3.54521, ]
hole_energies = [-6.10685, -6.15932, -6.24574, -6.36393, -6.50733, ]
layer_types = ['GaAs' , 'GaAs' , 'AlAs' , 'AlAs' , ]
thicknesses = [3.93239, 1.99751, 18.109, 17.14, ]
Eg = [1.519, 1.519, 3.06, 3.06, ]
X = [4.57, 4.57, 3.5, 3.5, ]
fitness = [-17.208, -21.2449, -21.2449, -3.03048, -0.764225, -0.764225, -0.502506, -0.500559, -0.45735, -0.500883, -0.456, -0.456, -0.455602, -0.454909, -0.454909, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.454895, -0.456001, -0.456001, -0.456001, -0.456001, -0.456001, -0.455806, -0.455806, -0.455806, -0.455806, -0.455806, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, -0.455787, ]
runtimes = [195.212, 89.2658, 50.3915, 44.3807, 54.2295, 38.1901, 32.2802, 46.3665, 85.966, 83.7901, 182.207, 292.142, 445.751, 606.124, 745.365, 766.251, 755.826, 734.498, 710.04, 701.892, 744.95, 722.467, 717.89, 722.25, 728.521, 730.082, 708.152, 740.041, 717.785, 752.76, 753.074, 741.51, 714.482, 745.399, 762.381, 702.577, 711.545, 740.804, 705.336, 695.167, 704.369, 719.73, 732.913, 733.609, 756.505, 744.052, 738.666, 703.773, 710.444, 692.669, 681.822, 706.245, 694.08, 703.557, 696.835, 683.862, 654.822, 665.941, 700.295, 677.527, 728.393, 700.156, 681.228, 660.243, 720.866, 717.501, 695.698, 696.958, 746.578, 757.31, 690.601, 731.565, 712.986, 698.821, 726.066, 735.025, 700.833, 672.432, 714.191, 711.44, 725.496, 674.851, 716.091, 723.895, 710.92, 721.664, 711.008, 653.913, 747.534, 714.449, 657.694, 683.337, 663.271, 695.576, 671.473, 710.713, 696.605, 717.068, 728.09, 728.188, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.0892658, 0.139657, 0.184038, 0.238267, 0.276458, 0.308738, 0.355104, 0.44107, 0.52486, 0.707067, 0.999209, 1.44496, 2.05108, 2.79645, 3.5627, 4.31853, 5.05302, 5.76306, 6.46496, 7.20991, 7.93237, 8.65026, 9.37251, 10.101, 10.8311, 11.5393, 12.2793, 12.9971, 13.7499, 14.5029, 15.2444, 15.9589, 16.7043, 17.4667, 18.1693, 18.8808, 19.6216, 20.327, 21.0221, 21.7265, 22.4462, 23.1791, 23.9127, 24.6693, 25.4133, 26.152, 26.8557, 27.5662, 28.2589, 28.9407, 29.6469, 30.341, 31.0446, 31.7414, 32.4253, 33.0801, 33.746, 34.4463, 35.1238, 35.8522, 36.5524, 37.2336, 37.8939, 38.6147, 39.3322, 40.0279, 40.7249, 41.4715, 42.2288, 42.9194, 43.6509, 44.3639, 45.0628, 45.7888, 46.5238, 47.2247, 47.8971, 48.6113, 49.3227, 50.0482, 50.7231, 51.4392, 52.1631, 52.874, 53.5957, 54.3067, 54.9606, 55.7081, 56.4226, 57.0803, 57.7636, 58.4269, 59.1224, 59.7939, 60.5046, 61.2012, 61.9183, 62.6464, 63.3746, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00115848,0.0103874,0.0384375,0.000704646,0.0059967,], [0.0252979,0.0103128,0.0184238,0.0601869,0.0062387,], [0.0199554,0.0730765,0.0173225,0.0827594,0.0855286,], ]
sum_error = 0.45578718
rel_error_matrix = [[0.000701041,0.00605959,0.0210192,0.000369091,0.00293117,], [0.0124907,0.00499936,0.00853998,0.0259727,0.00259216,], [0.00785126,0.0287586,0.00637361,0.0302487,0.0297326,], ]
thermal_error_matrix = [[0.0445568,0.399516,1.47836,0.0271018,0.230642,], [0.972995,0.396646,0.708607,2.31488,0.23995,], [0.767515,2.81063,0.666252,3.18305,3.28956,], ]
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
plt.title('Absolute Errors for Tansition Energies\nGaAs / GaAs / AlAs / AlAs')
plt.imshow(abs_error_matrix)
plt.colorbar()
plt.figure(5)
x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']
y_labels = ['$e_1$', '$e_2$', '$e_3$']
plt.xticks(ticks=range(len(x_labels)), labels=x_labels)
plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
plt.title('Relative Errors for Transition Energies\nGaAs / GaAs / AlAs / AlAs')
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
plt.title('Quantum Well\nGaAs / GaAs / AlAs / AlAs')
plt.xlabel('Height (nm)')
plt.ylabel('Energy (eV)')
plt.xlim(0,z)
plt.show()