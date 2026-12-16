#include <iostream>
#include <fstream>
#include "NeuralNetwork.h"

constexpr uint32_t L = 16;
constexpr uint32_t WARMUP_STEPS = 1000;
constexpr uint32_t TRAINING_SIZE = 1000;
constexpr uint32_t TESTING_SIZE = 10000;
constexpr uint32_t BENCHMARK_STEPS = 1000;
float T = 2.0f;
Random random;

int lat[L * L]{};

void mcmc(int& E) {
	for (uint32_t step = 0; step < L * L; step++) {
		uint32_t i = random.next_uint() % L;
		uint32_t j = random.next_uint() % L;
		uint32_t im = i - 1; if (i == 0) im = L - 1;
		uint32_t ip = i + 1; if (i == L - 1) ip = 0;
		uint32_t jm = j - 1; if (j == 0) jm = L - 1;
		uint32_t jp = j + 1; if (j == L - 1) jp = 0;

		int dE = 2 * lat[i * L + j] * (lat[i * L + jp] + lat[i * L + jm] +
			lat[ip * L + j] + lat[im * L + j]);

		if (dE <= 0) {
			lat[i * L + j] *= -1;
			E += dE;
		}
		else if (random.next_ufloat() < std::exp(-(double)dE / T)) {
			lat[i * L + j] *= -1;
			E += dE;
		}
	}
}

void train(NeuralNetwork& net) {
	std::vector<vecf> inputs;
	std::vector<vecf> expected_outputs;

	inputs.reserve(TRAINING_SIZE);
	expected_outputs.reserve(TRAINING_SIZE);

	for (uint32_t i = 0; i < L * L; i++)
		lat[i] = 1;

	int E = 0;
	for (uint32_t i = 0; i < L; i++) {
		for (uint32_t j = 0; j < L; j++) {
			uint32_t ip = i + 1; if (i == L - 1) ip = 0;
			uint32_t jp = j + 1; if (j == L - 1) jp = 0;
			E -= lat[i * L + j] * (lat[ip * L + j] + lat[i * L + jp]);
		}
	}

	for (uint32_t step = 0; step < WARMUP_STEPS; step++) 
		mcmc(E);

	for (uint32_t n = 0; n < TRAINING_SIZE; n++) {
		mcmc(E);

		vecf input(L * L);
		vecf expected_output(2);

		float M = 0.0f;

		for (uint32_t i = 0; i < L * L; i++) {
			float s = (float)lat[i];
			input[i] = s;
			M += s;
		}
		
		if (M > 0.0f) {
			expected_output[0] = 1.0f;
			expected_output[1] = 0.0f;
		}
		else {
			expected_output[0] = 0.0f;
			expected_output[1] = 1.0f;
		}

		inputs.push_back(input);
		expected_outputs.push_back(expected_output);
	}

	TrainingInfo training_info;
	training_info.batch_size = 100;
	training_info.epochs = 2000;
	training_info.inputs = &inputs;
	training_info.expected_outputs = &expected_outputs;
	training_info.learning_rate = 0.01f;

	net.train(training_info);
}

void test(NeuralNetwork& net) {
	for (uint32_t i = 0; i < L * L; i++)
		lat[i] = 1;

	int E = 0;
	for (uint32_t i = 0; i < L; i++) {
		for (uint32_t j = 0; j < L; j++) {
			uint32_t ip = i + 1; if (i == L - 1) ip = 0;
			uint32_t jp = j + 1; if (j == L - 1) jp = 0;
			E -= lat[i * L + j] * (lat[ip * L + j] + lat[i * L + jp]);
		}
	}

	for (uint32_t step = 0; step < WARMUP_STEPS; step++)
		mcmc(E);

	std::vector<float> duration_values(BENCHMARK_STEPS, 0.0f);
	for (uint32_t step = 0; step < BENCHMARK_STEPS; step++) {
		float duration = 0.0f;
		{
			Timer timer(&duration);
			//Time the 10K iterations
			for (uint32_t n = 0; n < TESTING_SIZE; n++) {		
				mcmc(E);

				vecf input(L * L);
				vecf output(2);

				for (uint32_t i = 0; i < L * L; i++) {
					input[i] = (float)lat[i];
				}

				net.feedforward(input, output);
			}
		}
		duration_values[step] = duration;
		std::cout << duration << '\n';
	}
	

	std::ofstream py_file("ising_classification_inference_times.py");
	py_file << "import numpy as np\n";
	py_file << "import matplotlib.pyplot as plt\n";
	py_file << "durations = [";
	for (float dur : duration_values) py_file << dur << ", ";
	py_file << "]\n";
	py_file << "dur_ave = np.mean(durations)\n";
	py_file << "dur_med = np.median(durations)\n";
	py_file << "dur_std = np.std(durations)\n";
	py_file << "dur_min = np.min(durations)\n";
	py_file << "dur_max = np.max(durations)\n";
	py_file << "dur_q1, dur_q3 = np.quantile(durations, [0.25, 0.75])\n";
	py_file << "print('Ave=', dur_ave, ', Med=', dur_med, ', Std=', dur_std, ', Min=', dur_min, ', Max=', dur_max, ', Q1=', dur_q1, ', Q3=', dur_q3)\n";
	py_file << "plt.hist(durations, bins = 100)\n";
	py_file << "plt.title('Runtimes of NN inference for 10K iterations')\n";
	py_file << "plt.xlabel('Runtime (ms)')\n";
	py_file << "plt.ylabel('Frequency')\n";
	py_file << "plt.show()";
	py_file.close();
}

int main()
{
	constexpr uint32_t N = L * L;
	std::vector<uint32_t> layer_sizes = { N, 3 * N / 4, N / 2, N / 4, 2 };
	NeuralNetwork net("ising_classification", layer_sizes);

	//train(net);
	test(net);
}