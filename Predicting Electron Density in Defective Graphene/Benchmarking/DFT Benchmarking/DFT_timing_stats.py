import numpy as np
import matplotlib.pyplot as plt
durations = [18207.4, 18065.7, 18033.3, 18142, 17936.1, 17945.2, 17848.6, 17913.9, 18096.6, 18111.8, 18110, 17804.3, 17931.7, 18401.2, 18153.3, 18220.8, 18200.9, 18040, 17815.9, 17994.5, 17955.9, 18177, 18791.6, 18945.1, 17922.2, 17901, 17804.2, 18067.4, 18234.1, 18189.8, 18189, 17757.2, 17910.8, 17979.3, 18141.8, 18191.3, 18155.2, 17996.5, 17868.3, 18432.5, 17949.5, 18243.8, 18180.8, 18157.5, 17944.8, 17962, 17806.2, 18096.2, 18263.5, 18147.1, 18089.2, 17891.1, 17949, 17819.6, 18126.2, 18142, 17879.7, 18078.6, 17843.5, 17995.2, 17964.2, 18176, 18103.7, 18258.5, 17979.8, 17900.8, 17910.2, 18066.9, 18250, 18039.9, 18071.2, 17887.3, 17957.9, 17862.3, 18143.3, 18148, 17977.4, 17936.6, 17946.9, 17942, 17765.6, 18242.2, 18164.9, 18157.4, 17880.3, 17873.6, 17918.9, 18034, 18035.1, 18125.5, 18086.9, 17925.9, 17960.7, 17949.4, 18140.6, 18166.7, 18170.1, 17966.1, 17978.7, 17926.7, ]
durations = [dur/1000.0 for dur in durations] #Convert to seconds becuase of the magnitude
dur_ave = np.mean(durations)
dur_med = np.median(durations)
dur_std = np.std(durations)
dur_min = np.min(durations)
dur_max = np.max(durations)
dur_q1, dur_q3 = np.quantile(durations, [0.25, 0.75])
print('Ave=',dur_ave,', Med=',dur_med,', Std=',dur_std,', Min=',dur_min,', Max=',dur_max,', Q1=',dur_q1,', Q3=',dur_q3)
plt.hist(durations,bins=50)
plt.title('DFT runtimes for 100 iterations')
plt.xlabel('Runtime (s)')
plt.ylabel('Frequency')
plt.show()