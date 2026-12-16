import numpy as np
import matplotlib.pyplot as plt

T = [1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2.0,2.1,2.2,2.3,2.4,2.5,2.6,2.7,2.8,2.9,3.0]

E = [-1.996, -1.990, -1.986, -1.980, -1.968, -1.952, -1.928, -1.899, -1.861, -1.810, -1.748, -1.663, -1.549, -1.368, -1.205, -1.107, -1.026, -0.963, -0.903, -0.860, -0.817]
dE = [0.0100,0.0142,0.0211,0.0277,0.0361,0.0459,0.0552,0.0671,0.0788,0.0944,0.1159,0.1380,0.1697,0.1874,0.1883,0.1776,0.1508,0.1459,0.1345,0.1313,0.1276]
M = [0.997, 0.996, 0.995, 0.994, 0.991, 0.985, 0.978, 0.967, 0.954, 0.940, 0.913, 0.871, 0.789, 0.528, 0.082, 0.005, 0.009, 0.012, 0.009, 0.006, 0.008]
dM = [0.0026,0.0038,0.0056,0.0076,0.0105,0.0140,0.0181,0.0228,0.0295,0.0409,0.0605,0.0922,0.1510,0.2052,0.2419,0.2343,0.2045,0.1857,0.1660,0.1467,0.1314]
Cv = [0.029, 0.046, 0.070, 0.103, 0.150, 0.198, 0.260, 0.334, 0.449, 0.579, 0.723, 0.952, 1.472, 2.057, 0.996, 0.849, 0.706, 0.595, 0.523, 0.450, 0.401]
dCv = [0.0000841, 0.0002116, 0.00049, 0.0010609, 0.00225, 0.0039204, 0.00676, 0.0111556, 0.0201601, 0.0335241, 0.0522729, 0.0906304, 0.2166784, 0.4231249, 0.0992016, 0.0720801, 0.0498436, 0.0354025, 0.0273529, 0.02025, 0.0160801]

E_upscale = [-1.996, -1.991, -1.986, -1.979, -1.966, -1.947, -1.925, -1.899, -1.864, -1.805, -1.747, -1.671, -1.556, -1.425, -1.238, -1.127, -1.031, -0.969, -0.922, -0.865, -0.819]
dE_upscale = [0.0171,0.0101,0.0074,0.0120,0.0147,0.0149,0.0146,0.0154,0.0132,0.0167,0.0121,0.01467,0.01210,0.01430,0.01352,0.01223,0.01002,0.0912,0.0911,0.0919,0.0845]
M_upscale = [0.998, 0.997, 0.996, 0.994, 0.992, 0.988, 0.982, 0.974, 0.963, 0.938, 0.911, 0.876, 0.796, 0.702, 0.304, 0.161, 0.096, 0.041, 0.068, 0.009, 0.020]
dM_upscale = [0.0043,0.0030,0.0020,0.0083,0.0126,0.0150,0.0203,0.0143,0.0196,0.0294,0.0478,0.01376,0.01447,0.02047,0.02331,0.02205,0.01852,0.1599,0.01483,0.01332,0.01143]
Cv_upscale = [0.029, 0.046, 0.069, 0.103, 0.141, 0.222, 0.274, 0.344, 0.395, 0.596, 0.692, 0.887, 1.141, 1.551, 2.511, 2.146, 1.861, 0.916, 0.898, 0.563, 0.479]
dCv_upscale = [0.0000841, 0.0002116, 0.0004761, 0.0010609, 0.0019881, 0.0049284, 0.0075076, 0.0118336, 0.0156025, 0.0355216, 0.0478864, 0.0786769, 0.1301881, 0.2405601, 0.6305121, 0.4605316, 0.3463321, 0.0839056, 0.0806404, 0.0316969, 0.0229441]

E_err = [abs(E[i] - E_upscale[i]) for i in range(len(T))]
M_err = [abs(M[i] - M_upscale[i])for i in range(len(T))]
Cv_err = [abs(Cv[i] - Cv_upscale[i]) for i in range(len(T))]

RRMSE_E = np.sqrt(np.sum([(E[i] - E_upscale[i])**2 for i in range(len(T))])/np.sum([E[i]**2 for i in range(len(T))]))
RRMSE_M = np.sqrt(np.sum([(M[i] - M_upscale[i])**2 for i in range(len(T))])/np.sum([M[i]**2 for i in range(len(T))]))
RRMSE_Cv = np.sqrt(np.sum([(Cv[i] - Cv_upscale[i])**2 for i in range(len(T))])/np.sum([Cv[i]**2 for i in range(len(T))]))

print("RRMSE E",RRMSE_E)
print("RRMSE M",RRMSE_M)
print("RRMSE Cv",RRMSE_Cv)

WIDTH = 640
HEIGHT = 480
DPI = 100
FIG_WIDTH = WIDTH / DPI
FIG_HEIGHT = HEIGHT / DPI

plt.figure(1,figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)
plt.title("Average energy per spin vs. Temperature for " + r'$30\times30$' + " lattice")
plt.ylabel(r"<E>/NJ")
plt.xlabel(r"$k_BT/J$")
plt.ylim((-2,-0.8))
plt.xlim((1.0,3.0))
plt.scatter(T,E,color='Black')
plt.errorbar(T,E,yerr=dE,fmt='none')
plt.savefig('figs/Energy_errorbars.png', dpi=DPI)

plt.figure(2,figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)
plt.title("Average magnetization per spin vs. Temperature for " + r'$30\times30$' + " lattice")
plt.ylabel(r"<M>/N")
plt.xlabel(r"$k_BT/J$")
plt.ylim((0.0,1.0))
plt.xlim((1.0,3.0))
plt.scatter(T,M,color='Black')
plt.errorbar(T,M,yerr=dM,fmt='none')
plt.savefig('figs/Magnetization_errorbars.png', dpi=DPI)

plt.figure(3,figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)
plt.title("Heat capacity per spin vs. Temperature for " + r'$30\times30$' + " lattice")
plt.ylabel(r"C/$k_B$N")
plt.xlabel(r"$k_BT/J$")
plt.ylim((0.0,3.0))
plt.xlim((1.0,3.0))
plt.scatter(T,Cv,color='Black')
plt.errorbar(T,Cv,yerr=dCv,fmt='none')
plt.savefig('figs/HeatCapacity_errorbars.png', pad_inches=0)

plt.figure(4,figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)
plt.title("Average energy per spin vs. Temperature for " + r'$30\times30$' + " upscaled lattice")
plt.ylabel(r"<E>/NJ")
plt.xlabel(r"$k_BT/J$")
plt.ylim((-2,-0.8))
plt.xlim((1.0,3.0))
plt.scatter(T,E_upscale,color='Black')
plt.errorbar(T,E_upscale,yerr=dE_upscale,fmt='none')
plt.savefig('figs/Energy_upscale_errorbars.png', dpi=DPI)

plt.figure(5,figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)
plt.title("Average magnetization per spin vs. Temperature for " + r'$30\times30$' + " upscaled lattice")
plt.ylabel(r"<M>/N")
plt.xlabel(r"$k_BT/J$")
plt.ylim((0.0,1.0))
plt.xlim((1.0,3.0))
plt.scatter(T,M_upscale,color='Black')
plt.errorbar(T,M_upscale,yerr=dE_upscale,fmt='none')
plt.savefig('figs/Magnetization_upscale_errorbars.png',dpi=DPI)

plt.figure(6,figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)
plt.title("Heat capacity per spin vs. Temperature for " + r'$30\times30$' + " upscaled lattice")
plt.ylabel(r"C/$k_B$N")
plt.xlabel(r"$k_BT/J$")
plt.ylim((0.0,3.0))
plt.xlim((1.0,3.0))
plt.scatter(T,Cv_upscale,color='Black')
plt.errorbar(T,Cv_upscale,yerr=dCv_upscale,fmt='none')
plt.savefig('figs/HeatCapacity_upscale_errorbars.png', dpi=DPI)

plt.figure(7,figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)
plt.plot(T,E_err,color="Black")
plt.xlim((1.0,3.0))
plt.ylabel("Absolute Error")
plt.title("Absolute Error for Average Energy")
plt.xlabel(r"$k_BT/J$")

plt.figure(8,figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)
plt.plot(T,M_err,color="Black")
plt.xlim((1.0,3.0))
plt.ylabel("Absolute Error")
plt.xlabel(r"$k_BT/J$")
plt.title("Absolute Error for Average Magnetization")

plt.figure(9,figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)
plt.plot(T,Cv_err,color="Black")
plt.xlim((1.0,3.0))
plt.ylabel("Absolute Error")
plt.xlabel(r"$k_BT/J$")
plt.title("Absolute Error for Heat Capacity")

plt.show()