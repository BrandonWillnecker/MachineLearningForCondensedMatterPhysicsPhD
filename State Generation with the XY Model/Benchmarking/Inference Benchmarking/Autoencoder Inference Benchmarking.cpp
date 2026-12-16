#include <iostream>
#include <vector>
#include <fstream>
#include <random>
#include <format>

#include "NeuralNetwork.h"

constexpr uint32_t BENCHMARK_STEPS = 1000;
constexpr uint32_t GEN_STEPS = 1000;
constexpr uint32_t FIELD_SIZE = 32;

constexpr float mean[] = { 0.16f,0.14f,0.14f,0.14f,0.12f,0.18f,0.09f,0.19f,0.08f,0.09f,0.09f,0.11f,0.16f,0.17f,0.12f,0.14f,0.14f,0.15f,0.15f,0.19f,0.12f,0.20f,0.14f,0.15f,0.12f,0.16f,0.14f,0.17f,0.16f,0.17f,0.17f,0.19f,0.09f,0.15f,0.18f,0.13f,0.11f,0.14f,0.12f,0.18f,0.16f,0.19f,0.11f,0.14f,0.14f,0.15f,0.18f,0.18f,0.17f,0.09f,0.08f,0.21f,0.17f,0.15f,0.20f,0.13f,0.10f,0.09f,0.09f,0.17f };
constexpr float std_dev[] = {0.19f,0.17f,0.18f,0.17f,0.18f,0.19f,0.16f,0.20f,0.16f,0.16f,0.15f,0.16f,0.19f,0.20f,0.18f,0.18f,0.17f,0.19f,0.19f,0.20f,0.17f,0.20f,0.17f,0.18f,0.18f,0.18f,0.18f,0.19f,0.20f,0.20f,0.19f,0.20f,0.15f,0.19f,0.20f,0.17f,0.16f,0.18f,0.17f,0.20f,0.18f,0.19f,0.16f,0.18f,0.18f,0.19f,0.19f,0.20f,0.19f,0.14f,0.20f,0.20f,0.19f,0.18f,0.21f,0.16f,0.16f,0.16f,0.16f,0.20f };

int main()
{
    std::vector<uint32_t> layer_sizes = { 60,125, 250,500,750,1024 };
    NeuralNetwork net("XY_autoencoder", layer_sizes);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> p_dist(0.0f, 1.0f);

    vecf A_field(FIELD_SIZE * FIELD_SIZE);

    std::vector<float> durations(BENCHMARK_STEPS, 0.0f);
    for (uint32_t step = 0; step < BENCHMARK_STEPS; step++) {
        float duration = 0.0f;
        {
            Timer timer(&duration);

            vecf latent_space_vec(60);
            for (uint32_t i = 0; i < 60; i++) {
                latent_space_vec[i] = mean[i] + std_dev[i] * p_dist(gen);
            }

            for (uint32_t gen_step = 0; gen_step < GEN_STEPS; gen_step++) {     
                net.feedforward(latent_space_vec, A_field);
            }
            
        }
        durations[step] = duration;
        std::cout << step << " " << duration << "\n";
    }

    std::ofstream timer_plot_py("xy_model_mcmc_runtime.py");
    timer_plot_py << "import numpy as np\n";
    timer_plot_py << "import matplotlib.pyplot as plt\n";
    timer_plot_py << "durations = [";
    for (float dur : durations) timer_plot_py << dur << ", ";
    timer_plot_py << "]\n";
    timer_plot_py << "dur_ave = np.mean(durations)\n";
    timer_plot_py << "dur_med = np.median(durations)\n";
    timer_plot_py << "dur_std = np.std(durations)\n";
    timer_plot_py << "dur_min = np.min(durations)\n";
    timer_plot_py << "dur_max = np.max(durations)\n";
    timer_plot_py << "dur_q1, dur_q3 = np.quantile(durations, [0.25, 0.75])\n";
    timer_plot_py << "print('Ave=', dur_ave, 'Std=', dur_std, 'Min=', dur_min, 'Q1=', dur_q1, 'Med=', dur_med, 'Q3=', dur_q3, 'Max=', dur_max)\n";
    timer_plot_py << "plt.hist(durations,bins=100)\n";
    timer_plot_py << std::format("plt.title('NN inference times for 10K iterations on ' + r'${}\\times{}$' + ' lattices')\n", FIELD_SIZE, FIELD_SIZE);
    timer_plot_py << "plt.xlabel('Runtime (ms)')\n";
    timer_plot_py << "plt.ylabel('Frequency')\n";
    timer_plot_py << "plt.show()";
    timer_plot_py.close();
}
