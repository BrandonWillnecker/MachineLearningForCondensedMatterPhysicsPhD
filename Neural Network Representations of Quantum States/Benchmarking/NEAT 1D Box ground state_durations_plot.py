import numpy as np
import matplotlib.pyplot as plt
generations = 100
x_values = np.arange(1,generations+1,1)
y_values = [25, 29, 33, 35, 32, 40, 32, 30, 30, 33, 29, 29, 29, 27, 27, 27, 28, 28, 28, 26, 28, 29, 30, 37, 39, 38, 38, 34, 41, 39, 34, 37, 37, 38, 40, 43, 31, 42, 37, 34, 40, 32, 40, 34, 39, 44, 39, 50, 49, 46, 45, 44, 41, 40, 37, 42, 45, 34, 41, 42, 36, 47, 47, 43, 40, 59, 49, 50, 47, 43, 32, 57, 53, 32, 47, 35, 48, 42, 45, 40, 33, 47, 47, 43, 58, 48, 49, 40, 45, 47, 45, 48, 43, 45, 40, 38, 38, 48, 44, 48, ]
y_cum_values = [0, 25, 54, 87, 122, 154, 194, 226, 256, 286, 319, 348, 377, 406, 433, 460, 487, 515, 543, 571, 597, 625, 654, 684, 721, 760, 798, 836, 870, 911, 950, 984, 1021, 1058, 1096, 1136, 1179, 1210, 1252, 1289, 1323, 1363, 1395, 1435, 1469, 1508, 1552, 1591, 1641, 1690, 1736, 1781, 1825, 1866, 1906, 1943, 1985, 2030, 2064, 2105, 2147, 2183, 2230, 2277, 2320, 2360, 2419, 2468, 2518, 2565, 2608, 2640, 2697, 2750, 2782, 2829, 2864, 2912, 2954, 2999, 3039, 3072, 3119, 3166, 3209, 3267, 3315, 3364, 3404, 3449, 3496, 3541, 3589, 3632, 3677, 3717, 3755, 3793, 3841, 3885, ]
plt.figure(1)
plt.plot(x_values,y_values,color='Black')
plt.title('Runtime Per Generation')
plt.ylabel('Runtime (ms)')
plt.xlabel('Generation')
plt.xlim(1,generations)
plt.figure(2)
plt.plot(x_values,y_cum_values,color='Black')
plt.title('Cumulative Runtime Per Generation')
plt.ylabel('Cumulative Runtime (ms)')
plt.xlabel('Generation')
plt.xlim(1,generations)
plt.ylim(0,y_cum_values[-1])
plt.show()