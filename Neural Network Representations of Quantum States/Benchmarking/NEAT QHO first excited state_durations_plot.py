import numpy as np
import matplotlib.pyplot as plt
generations = 100
x_values = np.arange(1,generations+1,1)
y_values = [33, 23, 26, 28, 25, 29, 30, 39, 31, 31, 32, 31, 31, 33, 34, 32, 35, 34, 35, 37, 35, 36, 35, 34, 34, 42, 34, 33, 35, 34, 36, 37, 35, 36, 35, 34, 39, 31, 35, 33, 35, 36, 34, 34, 36, 36, 35, 40, 42, 35, 34, 36, 35, 34, 37, 37, 36, 37, 36, 35, 46, 34, 34, 34, 37, 37, 39, 38, 38, 36, 36, 35, 36, 36, 37, 38, 37, 40, 41, 40, 42, 38, 37, 39, 40, 42, 43, 42, 42, 44, 43, 43, 42, 43, 42, 42, 48, 42, 42, 42, ]
y_cum_values = [0, 33, 56, 82, 110, 135, 164, 194, 233, 264, 295, 327, 358, 389, 422, 456, 488, 523, 557, 592, 629, 664, 700, 735, 769, 803, 845, 879, 912, 947, 981, 1017, 1054, 1089, 1125, 1160, 1194, 1233, 1264, 1299, 1332, 1367, 1403, 1437, 1471, 1507, 1543, 1578, 1618, 1660, 1695, 1729, 1765, 1800, 1834, 1871, 1908, 1944, 1981, 2017, 2052, 2098, 2132, 2166, 2200, 2237, 2274, 2313, 2351, 2389, 2425, 2461, 2496, 2532, 2568, 2605, 2643, 2680, 2720, 2761, 2801, 2843, 2881, 2918, 2957, 2997, 3039, 3082, 3124, 3166, 3210, 3253, 3296, 3338, 3381, 3423, 3465, 3513, 3555, 3597, ]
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