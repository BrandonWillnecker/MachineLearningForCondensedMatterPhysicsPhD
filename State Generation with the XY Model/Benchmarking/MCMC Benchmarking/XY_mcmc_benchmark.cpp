#include <iostream>
#include <chrono>
#include <vector>
#include <format>
#include <string>
#include <fstream>

constexpr uint32_t WARMUP_STEPS = 100;
constexpr uint32_t MCMC_STEPS = 1000;
constexpr uint32_t BENCHMARK_STEPS = 1000;
constexpr uint32_t n = 32;
constexpr double T = 0.6;
constexpr float PI = 3.14159265359f;
float theta[n][n]{};

class Random
{
public:
    //Default constructs the RNG with current time as the seed
    Random() :
        m_seed((uint32_t)std::chrono::system_clock::now().time_since_epoch().count())
    {
    }

    //Constructs the RNG with the given seed
    Random(uint32_t seed) :
        m_seed(seed)
    {
    }

    //Generates a random float in [0,1]
    float next_ufloat() {
        m_seed = pcg_hash(m_seed);
        return (float)m_seed / (float)UINT32_MAX;
    }

    //Generates a random float in [-1,1]
    float next_float() {
        return 2.0f * next_ufloat() - 1.0f;
    }

    //Generates a random float from the Standard Cauchy Distribution clamed to [-1,+1]
    float next_clamped_cauchy_dist() {
        float u = 0.25f + 0.5f * next_ufloat();
        return tanf(3.14159f * (u - 0.5f));
    }

    //Generates a random uint32
    uint32_t next_uint() {
        m_seed = pcg_hash(m_seed);
        return m_seed;
    }

    //Sets the seed of the RNG
    void seed(uint32_t seed) {
        m_seed = seed;
    }

    //Shuffle given generic vector
    template<typename T>
    void shuffle(std::vector<T>& arr) {
        if (arr.size() < 2)
            return;
        for (size_t i = arr.size() - 1; i > 0; --i) {
            std::swap(arr[i], arr[next_uint() % (i + 1)]);
        }
    }

private:
    uint32_t m_seed = 0;

    uint32_t pcg_hash(uint32_t input) {
        uint32_t state = input * 747796405u + 2891336453u;
        uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (word >> 22u) ^ word;
    }
};

class Timer
{
public:
    Timer(float* duration) {
        this->duration = duration;
        start_time_point = std::chrono::high_resolution_clock::now();
    }

    ~Timer() {
        stop();
    }

    void stop() {
        using namespace std::chrono;
        auto end_time_point = high_resolution_clock::now();
        auto duration = std::chrono::duration<float, std::milli>(end_time_point - start_time_point).count();
        *(this->duration) = duration;
    }

private:
    std::chrono::time_point<std::chrono::high_resolution_clock> start_time_point;
    float* duration;

};

Random random;

void mcmc(float& E) {
    for (uint32_t sweep = 0; sweep < n * n; sweep++) {
        uint32_t i = random.next_uint() % n;
        uint32_t j = random.next_uint() % n;

        uint32_t i_plus = i + 1; if (i_plus == n) i_plus = 0;
        uint32_t i_minus = i - 1; if (i == 0) i_minus = n - 1;
        uint32_t j_plus = j + 1; if (j_plus == n) j_plus = 0;
        uint32_t j_minus = j - 1; if (j == 0) j_minus = n - 1;

        float theta_prev = theta[i][j];
        float theta_new = theta[i][j] + random.next_float() * 0.1f;

        float dE = -cosf(theta_new - theta[i_minus][j]) - cosf(theta_new - theta[i_plus][j])
                   - cosf(theta_new - theta[i][j_minus]) - cosf(theta_new - theta[i][j_plus])
                   + cosf(theta_prev - theta[i_minus][j]) + cosf(theta_prev - theta[i_plus][j])
                   + cosf(theta_prev - theta[i][j_minus]) + cosf(theta_prev - theta[i][j_plus]);

        if (dE <= 0.0f || random.next_ufloat() <= exp(-dE / T)) {
            theta[i][j] = fmodf(theta_new + 2 * PI, 2 * PI);
            E += dE;
        }
                    
    }
}

int main()
{

    std::cout << "Start\n";
    std::vector<float> durations(BENCHMARK_STEPS,0.0f);
    for (uint32_t step = 0; step < BENCHMARK_STEPS; step++) {
        float duration = 0.0f;
        {
            Timer timer(&duration);

            for (uint32_t gen_step = 0; gen_step < MCMC_STEPS; gen_step++) 
            {
                //Init
                for (uint32_t i = 0; i < n; i++) {
                    for (uint32_t j = 0; j < n; j++) {
                        theta[i][j] = random.next_ufloat() * 2.0f * PI;
                    }
                }

                //Calculate initial energy
                float E = 0.0f;
                for (uint32_t i = 0; i < n; i++) {
                    for (uint32_t j = 0; j < n; j++) {
                        uint32_t i_plus = i + 1; if (i_plus == n) i_plus = 0;
                        uint32_t j_plus = j + 1; if (j_plus == n) j_plus = 0;
                        E += -cosf(theta[i][j] - theta[i_plus][j]) - cosf(theta[i][j] - theta[i][j_plus]);
                    }
                }

                //Warm Up
                for (uint32_t warmup_step = 0; warmup_step < WARMUP_STEPS; warmup_step++) {
                    mcmc(E);
                }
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
    timer_plot_py << std::format("plt.title('MCMC runtimes for 10K iterations on ' + r'${}\\times{}$' + ' lattices')\n", n, n);
    timer_plot_py << "plt.xlabel('Runtime (ms)')\n";
    timer_plot_py << "plt.ylabel('Frequency')\n";
    timer_plot_py << "plt.show()";
    timer_plot_py.close();
}
