# MachineLearningForCondensedMatterPhysicsPhD\
Code repository for my PhD work on Machine Learning for Condensed Matter Physics\
\
[1] Neural Network Versions\
I have 5 versions of the neural network architecture based on what was done by Michael Nielson. There were a few adjustments per update. The latest version (Version 5) is currently in development. The header file, which also contains the implementation, is available per project.
\
[2] Neural Evolution of Augmenting Topologies\
I have 4 implemented versions of the NEAT algorithm. The latest version (Version 4) is currently in development. Version 3 was used for the NEAT quantum states.\
\
[3] Classification of Magnetism via a Neural Network\
[3.1] Ising lattice state generation using MCMC\
[3.2] Ising lattice classification using a neural network. The file of all the training data was too large to update but there is a function to regenerate the files.\
[3.3] Determining the critical temperature. I have included the py file which does the sigmoid fitting and plotting\
[3.4] I have done benchmarking on the MCMC method for generation and classification and the neural network classification approach. The py files that generate the runtime plots for both methhods can be found in Benchmarking.\
\
[4] System UpScaling with the Ising Model\
[4.1] MCMC was used to generate the "ground truth" plots of Energy, Magnetization and Heat Capacity. There is a py file to generate the plots of these, the error bars and the table of statistical fluctuations.\
[4.2] The code for the upscaling pipeline is given in Neural Network Training and Upscaling. The files for the training data were too large to upload but there is a function to regenerate the training data file.\
[4.3] The code to generate the plots of Energy, Magnetization and Heat Capacity is provided in Upscaling Results. The error plots and tables of statistical fluctuations are also generated with the same py file.\
[4.4] The MCMC and Neural network benchmarking has been split into two folders. There is MCMC Benchmarking containing the py files for the 4, 8, 16 and 32 size cases. There is Neural Network Benchmarking containing the py files for the 8, 16 and 32 size cases. The runtime scaling for both is also included.\
\
[5] State Generation with the XY Model\
[5.1] The MCMC code for generating the XY model states can be found in MCMC XY Model State Generation.\
[5.2] The code for training and inference and be found in Autoencoder Training and State Generation. The training data file is quite large to upload but there is a function to regenerate all training data files.\
[5.3] The analysis of the latent space in terms of correlations and covariance can be found in Latent Space Correlations and Covariance. The py file and latent space vectors are also provided to calculate the covariance matrix for a given temperature. The T=0.6 file is given as that was the example provided in the thesis but any temperature can be analyzed by generating the latent space vectors file using the code given.\
[5.4] The pyfile to generate the graph of A(T) for each size case and the statistical fluctuation table is given in Results.\
[5.5] The benchmarking code and plots can be found in Inference Benchmarking, Training Benchmarking and MCMC Benchmarking.\
\
[6] Predicting Electron Density in Defective Graphene\
[6.1] The DFT code used to generate the "ground truth" electron densities is provided in Density Functional Theory DFT. There is a py file that generates the lattice potential for the given lattice structure. The default is the pristine lattice but that can be changed easily. There are also py files that generate some example electron densities for pristine graphene, Stone-Wales defect graphene and graphene with a vacancy. The DFT_graphene code can generate the electron density given the lattice structure. The code then generates the py file that does the plotting.\
[6.2] The autoencoder code can be found in Electron Density on Graphene. The training data files are quite large too upload but there is a function that will regenerate the training data files. There is a py file convert_lattice_coords_to_lattice_convolutions that implements the convolution stage of the autoencoder computational pipeline. There is a "save to image" function that lets you see the result of the convolution. It uses a CMYK (Cyan, Magenta, Yellow, K/Black) channel splitting to represent the different kernels uses. The pyfile has some comments to explain how to interpret the images. There's also some example images which shows the results.\
[6.3] The benchmarking for the two methods can be found in DFT Benchmarking and Autoencoder benchmarking. There are some py files that do the runtime plotting and the statistics.\
\
[7] Neural Network Representations of Quantum States\
[7.1] Particle in a Box\
The wave function plots, runtime data and the NEAT graph structure for the ground state and first excited state can be found in NEAT Particle in A Box\
[7.2] Quantum Harmonic Oscillator\
The wave function plots, runtime data and the NEAT graph structure for the ground state and first excited state can be found in NEAT QHO
[7.3] Electron on Graphene\
The wave function plots, runtime data and the NEAT graph structure can be found in NEAT Electron On Graphene\
[7.4] Electrons on Atomic Chain\
The wave function plots, runtime data and the NEAT graph structure for the ground state and first excited state can be found in NEAT Electrons On Atomic Chain. The wave function plots are for the single particle states are provided. The interacting case can be found in NEAT Interacting Electrons on Atomic Chain.\
[7.5] The benchmarking for all the quantum states found is under Benchmarking. There is a py file for each case that will generate the required plots.\
[7.6] The accuracy of the wave functions for the exactly solvable cases was analyzed using wave function overlap (standard inner product). The py file wave_function_overlap does all the required calculations and prints out the results for each case.\
\
[8] Band Gap Engineering\
[8.1] The full implementation of the genetic algorithm is provided in Genetic Algorithm. This also includes the materials properties table which can easily be edited to add/remove entries or add additional material properties. You will need to change the MaterialProps struct and the load_material_properties() function if you are adding/removing properties.\
[8.2] All the obtained results for partially complete and fully complete energy transition matrices are given under Results. Each py file generates the quantum well potential with energy states, the absolute error relative error and thermal error matrices, the runtime data which includes runtime per generation and cumulative runtime per generation, and the fitness vs. generation plot. The py file also calculates the averaged summed error and the average runtime.\
[8.3] The benchmarking analysis includes the convergence behaviour and the runtime data. The convergence behviour analysis looks at the proportion of converged GA runs, i.e. an estimate to how likely a given run will converge.
