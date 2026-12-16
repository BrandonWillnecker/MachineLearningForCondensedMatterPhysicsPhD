#include <iostream>
#include <array>
#include <vector>
#include <chrono>
#include <fstream>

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
        size_t size = arr.size();
        for (size_t i = size - 1; i > 0; i--) {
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
        auto duration =std::chrono::duration<float, std::milli>(end_time_point - start_time_point).count();
        *(this->duration) = duration;
    }

private:
    std::chrono::time_point<std::chrono::high_resolution_clock> start_time_point;
    float* duration;

};

constexpr uint32_t BENCHMARK_STEPS = 10000;
constexpr uint32_t WARMUP_STEPS = 1000;
constexpr uint32_t L = 16;
Random random;

void mcmc(std::array<int, L* L>& lat, double T, int& E) {
    for (uint32_t n = 0; n < L * L; n++) {
        int row = random.next_uint() % L; 
        int col = random.next_uint() % L;
        int row_plus = row + 1;
        int row_minus = row - 1;
        int col_plus = col + 1;
        int col_minus = col - 1;
        if (row_plus == L) row_plus = 0;
        if (col_plus == L) col_plus = 0;
        if (row_minus < 0) row_minus = L - 1;
        if (col_minus < 0) col_minus = L - 1;

        int s = lat[row * L + col];
        int dE = 2 * s * (lat[row_plus * L + col] + lat[row_minus * L + col] + lat[row * L + col_plus] + lat[row * L + col_minus]);

        if (dE <= 0) {
            lat[row * L + col] = -s;
            E += dE;
        }
        else if (random.next_ufloat() < std::exp(-(double)dE / T)) {
            lat[row * L + col] = -s;
            E += dE;
        }
    }
}

void warmup(std::array<int, L* L>& lat, double T, int& E) {
    for (uint32_t i = 0; i < L * L; i++)
        lat[i] = 2 * (random.next_uint() % 2) - 1;

    E = 0;
    for (uint32_t row = 0; row < L; row++) {
        for (uint32_t col = 0; col < L; col++) {
            uint32_t row_plus = row + 1;
            uint32_t col_plus = col + 1;
            if (row_plus == L) row_plus = 0;
            if (col_plus == L) col_plus = 0;
            E -= lat[row * L + col] * (lat[row_plus * L + col] + lat[row * L + col_plus]);
        }
    }

    for (uint32_t step = 0; step < WARMUP_STEPS; step++)
        mcmc(lat, T, E);
}

double calc_mag_per_spin(const std::array<int, L* L>& lat) {
    double M = 0.0;;
    for (uint32_t i = 0; i < L * L; i++) {
        M += lat[i];
    }
    return std::abs(M)/(L*L);
}

int main()
{
    std::array<int, L* L> lat = {};
    int E = 0;
    double T = 1.0;

    std::vector<float> durations(1000, 0.0f);

    for (uint32_t n = 0; n < 1000; n++) {
        float duration = 0.0f;
        {
            Timer timer(&duration);
            warmup(lat, T, E);
            for (uint32_t step = 0; step < BENCHMARK_STEPS; step++) {
                mcmc(lat, T, E);
            }
        }
        durations[n] = duration;
    }

    std::string filename = std::format("gen_{}_runtime_mcmc_plot.py",L);

    std::ofstream timer_plot_py(filename);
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
    timer_plot_py << "print('Ave=',dur_ave,', Med=',dur_med,', Std=',dur_std,', Min=',dur_min,', Max=',dur_max,', Q1=',dur_q1,', Q3=',dur_q3)\n";
    timer_plot_py << "plt.hist(durations,bins=100)\n";
    timer_plot_py << std::format("plt.title('MCMC runtimes for 10K iterations on ' + r'${}\\times{}$' + ' lattices')\n",L,L);
    timer_plot_py << "plt.xlabel('Runtime (ms)')\n";
    timer_plot_py << "plt.ylabel('Frequency')\n";
    timer_plot_py << "plt.show()";
    timer_plot_py.close();

    system(filename.c_str());
}
