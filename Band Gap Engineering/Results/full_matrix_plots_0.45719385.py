import numpy as np
import matplotlib.pyplot as plt
ROWS = 3
COLS = 5
MAX_GENERATIONS = 100
energy_transition_matrix = [[1.65251,1.71421,1.82868,1.90914,2.04584,], [2.02534,2.06282,2.15736,2.31731,2.40676,], [2.54168,2.54103,2.71785,2.73596,2.87659,], ]
energy_transition_matrix_found = [[1.65116,1.7036,1.79001,1.90822,2.05162,], [1.99983,2.05227,2.13868,2.25689,2.40028,], [2.56152,2.61396,2.70037,2.81858,2.96197,], ]
electron_energies = [-4.45554, -4.10687, -3.54518, ]
hole_energies = [-6.1067, -6.15914, -6.24555, -6.36376, -6.50715, ]
layer_types = ['GaAs' , 'AlAs' , ]
thicknesses = [5.90932, 20, ]
Eg = [1.519, 3.06, ]
X = [4.57, 3.5, ]
fitness = [-19.3144, -14.7968, -14.7968, -14.7968, -14.7968, -14.7968, -14.7968, -14.7968, -14.7968, -14.7968, -14.7968, -14.7968, -14.7968, -14.7968, -14.7968, -14.7968, -14.7968, -14.7968, -14.7968, -14.7968, -12.8107, -12.8107, -12.8107, -12.8107, -12.8107, -12.8107, -12.8107, -12.8107, -12.8107, -12.2247, -12.2247, -12.2247, -12.2247, -12.1294, -12.1294, -12.1294, -11.9992, -2.32256, -1.36522, -1.36522, -1.36427, -0.463145, -0.463145, -0.463145, -0.463145, -0.463145, -0.463145, -0.463145, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, -0.457194, ]
runtimes = [399.391, 426.896, 413.793, 473.72, 416.66, 505.844, 460.349, 486.29, 461.064, 432.328, 470.063, 462.095, 394.71, 429.902, 468.615, 370.39, 426.746, 432.322, 510.187, 379, 476.461, 481.34, 420.109, 502.599, 466.56, 519.848, 491.501, 476.878, 540.72, 585.925, 602.009, 646.947, 586.218, 504.76, 493.863, 286.485, 58.2972, 33.8414, 29.8869, 37.489, 59.0043, 155.3, 165.714, 124.566, 229.381, 145.193, 162.472, 173.661, 246.226, 235.986, 315.66, 442.429, 302.991, 387.376, 330.419, 415.774, 326.992, 415.413, 487.507, 520.953, 648.34, 573.05, 649.987, 609.86, 511.535, 528.669, 648.162, 462.839, 559.881, 589.755, 626.905, 674.476, 721.555, 644.256, 537.52, 619.567, 686.701, 572.288, 528.685, 669.909, 591.009, 529.189, 609.332, 567.456, 624.641, 728.626, 579.978, 688.956, 635.656, 584.289, 549.693, 607.762, 624.279, 613.921, 566.343, 522.186, 581.609, 584.357, 638.985, 535.982, ]
ave_runtime = np.mean(runtimes)
cumulative_runtimes = [0, 0.426896, 0.840689, 1.31441, 1.73107, 2.23691, 2.69726, 3.18355, 3.64462, 4.07695, 4.54701, 5.0091, 5.40381, 5.83372, 6.30233, 6.67272, 7.09947, 7.53179, 8.04198, 8.42097, 8.89744, 9.37878, 9.79888, 10.3015, 10.768, 11.2879, 11.7794, 12.2563, 12.797, 13.3829, 13.9849, 14.6319, 15.2181, 15.7229, 16.2167, 16.5032, 16.5615, 16.5953, 16.6252, 16.6627, 16.7217, 16.877, 17.0427, 17.1673, 17.3967, 17.5419, 17.7043, 17.878, 18.1242, 18.3602, 18.6759, 19.1183, 19.4213, 19.8087, 20.1391, 20.5549, 20.8819, 21.2973, 21.7848, 22.3057, 22.9541, 23.5271, 24.1771, 24.787, 25.2985, 25.8272, 26.4753, 26.9382, 27.4981, 28.0878, 28.7147, 29.3892, 30.1107, 30.755, 31.2925, 31.9121, 32.5988, 33.1711, 33.6998, 34.3697, 34.9607, 35.4899, 36.0992, 36.6667, 37.2913, 38.0199, 38.5999, 39.2889, 39.9245, 40.5088, 41.0585, 41.6663, 42.2906, 42.9045, 43.4708, 43.993, 44.5746, 45.159, 45.798, 46.3339, ]
x_values = np.arange(0,MAX_GENERATIONS)
abs_error_matrix = [[0.00134778,0.0106091,0.0386683,0.000914931,0.00577974,], [0.0255077,0.010555,0.0186751,0.0604177,0.00647616,], [0.0198352,0.0729239,0.0174842,0.0826182,0.0853808,], ]
sum_error = 0.45719385
rel_error_matrix = [[0.000815596,0.00618894,0.0211454,0.000479238,0.00282512,], [0.0125943,0.00511678,0.00865647,0.0260723,0.00269082,], [0.00780398,0.0286985,0.00643308,0.0301971,0.0296812,], ]
thermal_error_matrix = [[0.0518377,0.408044,1.48724,0.0351897,0.222298,], [0.981065,0.405963,0.718273,2.32376,0.249083,], [0.762894,2.80477,0.672469,3.17762,3.28388,], ]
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