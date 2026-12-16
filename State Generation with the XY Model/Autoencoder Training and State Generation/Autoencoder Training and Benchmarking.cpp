#include <iostream>
#include <vector>
#include <format>
#include "NeuralNetwork.h"

constexpr uint32_t n = 32;
constexpr uint32_t TRAINING_SIZE = 1000;
constexpr uint32_t WARMUP_STEPS = 100;

constexpr float T = 0.6f;
constexpr float sigma = 0.5f;
constexpr float dx = 0.1f;
constexpr float dy = 0.1f;
constexpr float PI = 3.14159265359f;
constexpr float SQRT_8_PI = 5.01325654926f;

Random random;

float theta[n][n]{};

void mcmc() {
    for (uint32_t sweep_step = 0; sweep_step < n * n; sweep_step++) {
        uint32_t i = random.next_uint() % n;
        uint32_t j = random.next_uint() % n;
        uint32_t i_plus = i + 1; if (i_plus == n) i_plus = 0;
        uint32_t j_plus = j + 1; if (j_plus == n) j_plus = 0;
        uint32_t i_minus = i - 1; if (i == 0) i_minus = n - 1;
        uint32_t j_minus = j - 1; if (j == 0) j_minus = n - 1;

        float theta_prev = theta[i][j];
        float theta_new = theta_prev + random.next_float() * 0.1f;

        float E_prev = -cosf(theta_prev - theta[i_minus][j]) - cosf(theta_prev - theta[i_plus][j])
            - cosf(theta_prev - theta[i][j_minus]) - cosf(theta_prev - theta[i][j_plus]);
        float E_new = -cosf(theta_new - theta[i_minus][j]) - cosf(theta_new - theta[i_plus][j])
            - cosf(theta_new - theta[i][j_minus]) - cosf(theta_new - theta[i][j_plus]);
        float dE = E_new - E_prev;

        if (dE <= 0 || random.next_ufloat() < expf(-dE / T)) {
            theta[i][j] = fmod(theta_new + 2.0f * PI, 2.0f * PI);
        }
    }
}

vecf get_A_field() {
    constexpr float N = dx * dy / (16.0f * sigma * SQRT_8_PI);
    constexpr float K[3][3] = { {1.f * N, 2.f * N, 1.f * N}, {2.f * N, 4.f * N, 2.f * N}, {1.f * N, 2.f * N, 1.f * N} };
    
    vecf A(n * n);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float theta_value = theta[i][j];
            float A_sum = 0.0f;
            for (int u = 0; u < 3; u++) {
                for (int v = 0; v < 3; v++) {
                    int x = (i - u - 1 + n) % n;
                    int y = (j - v - 1 + n) % n;
                    A_sum += K[u][v] * (1.0f - cosf(theta_value - theta[x][y]));
                }
            }
            A[i * n + j] = A_sum;
        }
    }

    return A;
}

int main()
{
    std::vector<uint32_t> layer_sizes = { 1024, 750, 500, 250, 125, 60, 125, 250,500, 750, 1024 };
    NeuralNetwork net("XY_field_gen_AE", layer_sizes);

    std::cout << "Generate training data...\n";
    std::cout << "Init\n";
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t j = 0; j < n; j++) {
            theta[i][j] = random.next_ufloat() * 2 * PI;
        }
    }

    std::cout << "Warm up\n";
    for (uint32_t step = 0; step < WARMUP_STEPS; step++) {
        mcmc();
    }

    std::cout << "Collection\n";
    std::vector<vecf> inputs;
    std::vector<vecf> expected_outputs;
    inputs.reserve(TRAINING_SIZE);
    expected_outputs.reserve(TRAINING_SIZE);

    for (uint32_t i = 0; i < TRAINING_SIZE; i++) {
        mcmc();
        vecf A_field = get_A_field();
        inputs.push_back(A_field);
        expected_outputs.push_back(A_field);
    }

    std::cout << "Training\n";
    TrainingInfo training_info;
    training_info.batch_size = 100;
    training_info.epochs = 2000;
    training_info.inputs = &inputs;
    training_info.expected_outputs = &expected_outputs;
    training_info.learning_rate = 0.01f;

    net.train(training_info);
}
