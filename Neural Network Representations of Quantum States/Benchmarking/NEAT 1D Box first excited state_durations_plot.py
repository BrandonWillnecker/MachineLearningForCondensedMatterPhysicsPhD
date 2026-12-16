import numpy as np
import matplotlib.pyplot as plt
generations = 100
x_values = np.arange(1,generations+1,1)
y_values = [25, 27, 30, 31, 32, 32, 35, 31, 35, 40, 39, 38, 31, 32, 32, 33, 36, 36, 38, 51, 60, 42, 59, 58, 51, 61, 52, 49, 57, 51, 53, 52, 47, 58, 48, 59, 49, 58, 62, 52, 62, 67, 52, 72, 60, 55, 57, 73, 53, 68, 64, 81, 70, 65, 59, 57, 56, 68, 61, 64, 62, 72, 57, 63, 67, 71, 69, 67, 72, 71, 71, 75, 66, 72, 67, 80, 68, 65, 72, 82, 75, 84, 87, 71, 75, 92, 93, 81, 80, 67, 79, 72, 66, 74, 94, 92, 83, 87, 88, 62, ]
y_cum_values = [0, 25, 52, 82, 113, 145, 177, 212, 243, 278, 318, 357, 395, 426, 458, 490, 523, 559, 595, 633, 684, 744, 786, 845, 903, 954, 1015, 1067, 1116, 1173, 1224, 1277, 1329, 1376, 1434, 1482, 1541, 1590, 1648, 1710, 1762, 1824, 1891, 1943, 2015, 2075, 2130, 2187, 2260, 2313, 2381, 2445, 2526, 2596, 2661, 2720, 2777, 2833, 2901, 2962, 3026, 3088, 3160, 3217, 3280, 3347, 3418, 3487, 3554, 3626, 3697, 3768, 3843, 3909, 3981, 4048, 4128, 4196, 4261, 4333, 4415, 4490, 4574, 4661, 4732, 4807, 4899, 4992, 5073, 5153, 5220, 5299, 5371, 5437, 5511, 5605, 5697, 5780, 5867, 5955, ]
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