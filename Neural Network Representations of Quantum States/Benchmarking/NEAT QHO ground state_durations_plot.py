import numpy as np
import matplotlib.pyplot as plt
generations = 100
x_values = np.arange(1,generations+1,1)
y_values = [26, 27, 26, 29, 33, 27, 38, 33, 30, 46, 38, 37, 31, 27, 28, 29, 30, 31, 32, 32, 34, 40, 31, 37, 40, 48, 52, 48, 66, 48, 59, 56, 55, 48, 49, 68, 61, 54, 51, 51, 51, 45, 46, 55, 55, 56, 65, 53, 59, 54, 58, 67, 57, 64, 66, 61, 57, 70, 72, 62, 46, 60, 50, 68, 65, 55, 57, 64, 55, 58, 45, 59, 48, 42, 59, 67, 48, 51, 48, 58, 42, 43, 41, 45, 48, 66, 69, 61, 56, 67, 61, 61, 63, 77, 70, 73, 74, 69, 59, 54, ]
y_cum_values = [0, 26, 53, 79, 108, 141, 168, 206, 239, 269, 315, 353, 390, 421, 448, 476, 505, 535, 566, 598, 630, 664, 704, 735, 772, 812, 860, 912, 960, 1026, 1074, 1133, 1189, 1244, 1292, 1341, 1409, 1470, 1524, 1575, 1626, 1677, 1722, 1768, 1823, 1878, 1934, 1999, 2052, 2111, 2165, 2223, 2290, 2347, 2411, 2477, 2538, 2595, 2665, 2737, 2799, 2845, 2905, 2955, 3023, 3088, 3143, 3200, 3264, 3319, 3377, 3422, 3481, 3529, 3571, 3630, 3697, 3745, 3796, 3844, 3902, 3944, 3987, 4028, 4073, 4121, 4187, 4256, 4317, 4373, 4440, 4501, 4562, 4625, 4702, 4772, 4845, 4919, 4988, 5047, ]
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