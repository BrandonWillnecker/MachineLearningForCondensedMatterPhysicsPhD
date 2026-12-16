import numpy as np
import matplotlib.pyplot as plt

a4 =  [0.245086, 0.261778, 0.323322, 0.380655, 1       , 1       , 1       , 1        ,1]
a8 =  [0.16445 , 0.175574, 0.216153, 0.372695, 0.397495, 0.495629, 1       , 1        ,1]
a16 = [0.265324, 0.282798, 0.287443, 0.297012, 0.488826, 0.509143, 0.522998, 0.9981881,1]
a32 = [0.136191, 0.258607, 0.336917, 0.650852, 0.947466, 0.952086, 0.960806, 0.959231 ,1]


plt.xlabel("Size of training set")
plt.ylabel("Accuracy")
plt.xticks(np.arange(9),["$10^0$","$10^1$","$10^2$","$10^3$","$10^4$","$10^5$","$10^6$","$10^7$","$10^8$"])
plt.yticks(np.arange(0.0,1.1,0.1))
plt.plot(np.arange(9),a4,color="Green",label="4$\\times$4 lattice")
plt.plot(np.arange(9),a8,color="Orange",label="8$\\times$8 lattice")
plt.plot(np.arange(9),a16,color="Red", label="16$\\times$16 lattice")
plt.plot(np.arange(9),a32,color="Blue", label="32$\\times$32 lattice")
plt.legend()
plt.show()