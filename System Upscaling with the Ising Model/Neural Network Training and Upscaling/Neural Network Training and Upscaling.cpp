#include <iostream>
#include <cstring>
#include <thread>

#include "NeuralNetwork.h"
#include <barrier>

constexpr uint32_t L_SMALL = 15;
constexpr uint32_t L_LARGE = L_SMALL << 1;
constexpr uint32_t L_SMALL_PAD = L_SMALL + 1;

constexpr uint32_t WINDOW_WIDTH = 5;
constexpr uint32_t SUB_WINDOW_WIDTH = WINDOW_WIDTH - 1;
constexpr uint32_t WINDOW_SIZE = WINDOW_WIDTH * WINDOW_WIDTH;
constexpr uint32_t SUB_WINDOW_SIZE = SUB_WINDOW_WIDTH * SUB_WINDOW_WIDTH;

constexpr uint32_t WARMUP_STEPS = 1000; 
constexpr uint32_t TRAINING_SIZE = 100;
constexpr uint32_t TESTING_SIZE = 1000;
constexpr uint32_t BENCHMARK_SIZE = 10000;

constexpr float T = 2.0f;
Random random;

int8_t lat_small[L_SMALL * L_SMALL]{};
int8_t lat_small_pad[(L_SMALL + 1) * (L_SMALL + 1)]{};

void mcmc(int& E) {
	for (uint32_t step = 0; step < L_SMALL * L_SMALL; step++) {
		uint32_t i = random.next_uint() % L_SMALL;
		uint32_t j = random.next_uint() % L_SMALL;
		uint32_t im = i - 1; if (i == 0) im = L_SMALL - 1;
		uint32_t ip = i + 1; if (i == L_SMALL-1) ip = 0;
		uint32_t jm = j - 1; if (j == 0) jm = L_SMALL - 1;
		uint32_t jp = j + 1; if (j == L_SMALL-1) jp = 0;

		int8_t dE = 2 * lat_small[i*L_SMALL + j] * (lat_small[i * L_SMALL + jp] + lat_small[i * L_SMALL + jm] +
			                                 lat_small[ip * L_SMALL + j] + lat_small[im * L_SMALL + j]);
		if (dE <= 0) {
			lat_small[i*L_SMALL + j] *=-1;
			E += dE;
		}
		else if (random.next_ufloat() < std::exp(-(double)dE / T)) {
			lat_small[i*L_SMALL + j] *=-1;
			E += dE;
		}
	}
}

void mcmc(int& E, vecf& lat) {
	for (uint32_t step = 0; step < L_LARGE * L_LARGE; step++) {
		uint32_t i = random.next_uint() % L_LARGE;
		uint32_t j = random.next_uint() % L_LARGE;
		uint32_t im = i - 1; if (i == 0) im = L_LARGE - 1;
		uint32_t ip = i + 1; if (i == L_LARGE -1) ip = 0;
		uint32_t jm = j - 1; if (j == 0) jm = L_LARGE - 1;
		uint32_t jp = j + 1; if (j == L_LARGE -1) jp = 0;

		int dE = 2 * (int)(lat[i * L_LARGE + j] * (lat[i * L_LARGE + jp] + lat[i * L_LARGE + jm] +
			lat[ip * L_LARGE + j] + lat[im * L_LARGE + j]));

		if (dE <= 0) {
			lat[i * L_LARGE + j] *= -1;
			E += dE;
		}
		else if (random.next_ufloat() < std::exp(-(double)dE / T)) {
			lat[i * L_LARGE + j] *= -1;
			E += dE;
		}
	}
}

static std::vector<uint32_t> next_idx(L_SMALL);

void lat_padding() {
	constexpr uint32_t L_SMALL_PAD = L_SMALL + 1;
	for (uint32_t i = 0; i < L_SMALL; i++) {
		uint32_t src_row = i * L_SMALL;
		uint32_t dest_row = i * L_SMALL_PAD;
		std::memcpy(&lat_small_pad[dest_row], &lat_small[src_row], L_SMALL);
		lat_small_pad[dest_row + L_SMALL] = lat_small[src_row];
	}
	std::memcpy(&lat_small_pad[L_SMALL * L_SMALL_PAD], &lat_small_pad[0], L_SMALL_PAD);
}

vecf window = vecf(WINDOW_SIZE);
std::vector<float> window_rand(WINDOW_SIZE, 0.0f);

constexpr float interp_LUT[64] = {
	-1.0f, -1.0f, -1.0f, -1.0f,
	 1.0f,  0.0f,  0.0f, -0.5f,
	-1.0f,  0.0f, -1.0f, -0.5f,
	 1.0f,  1.0f,  0.0f,  0.0f,
	-1.0f, -1.0f,  0.0f, -0.5f,
	 1.0f,  0.0f,  1.0f,  0.0f,
	-1.0f,  0.0f,  0.0f,  0.0f,
	 1.0f,  1.0f,  1.0f,  0.5f,
	-1.0f, -1.0f, -1.0f, -0.5f,
	 1.0f,  0.0f,  0.0f,  0.0f,
	-1.0f,  0.0f, -1.0f,  0.0f,
	 1.0f,  1.0f,  0.0f,  0.5f,
	-1.0f, -1.0f,  0.0f,  0.0f,
	 1.0f,  0.0f,  1.0f,  0.5f,
	-1.0f,  0.0f,  0.0f,  0.5f,
	 1.0f,  1.0f,  1.0f,  1.0f 
};

void upscale(NeuralNetwork& net, vecf& lat_large) {
	constexpr uint32_t L_SMALL_PAD = L_SMALL + 1;
	lat_padding();

	for (uint32_t i = 0; i < L_LARGE; i += WINDOW_WIDTH) {
		for (uint32_t j = 0; j < L_LARGE; j += WINDOW_WIDTH) {

			for (uint32_t w_row = 0; w_row < WINDOW_WIDTH; w_row += 2) {
				uint32_t row = (i + w_row) >> 1;

				int8_t* row_0 = lat_small_pad + row * L_SMALL_PAD;
				int8_t* row_1 = row_0 + L_SMALL_PAD;

				float* window_row_0 = window.data() + w_row * WINDOW_WIDTH;
				float* window_row_1 = window_row_0 + WINDOW_WIDTH;

				for (uint32_t w_col = 0; w_col < WINDOW_WIDTH; w_col+= 2) {	
					uint32_t col = (j + w_col) >> 1;

					int8_t s0 = (row_0[col] + 1) >> 1; int8_t s1 = (row_0[col + 1] + 1) >> 1;
					int8_t s2 = (row_1[col] + 1) >> 1; int8_t s3 = (row_1[col + 1] + 1) >> 1;
					uint32_t key = (s0 | (s1 << 1) | (s2 << 2) | (s3 << 3)) << 2;

					window_row_0[w_col]   = interp_LUT[key];
					window_row_0[w_col+1] = interp_LUT[key+1];
					window_row_1[w_col]   = interp_LUT[key+2];
					window_row_1[w_col+1] = interp_LUT[key+3];
				}
			}

			net.feedforward(window, window);

			uint32_t index = 0;
			for (uint32_t w_row = 0; w_row < WINDOW_WIDTH; w_row++) {
				uint32_t row_offset = (i + w_row) * L_LARGE;
				for (uint32_t w_col = 0; w_col < WINDOW_WIDTH; w_col++) {	
					uint32_t col = j + w_col;
					float u = (0.5f * (window[index] + 1.0f)) < random.next_ufloat(); // 0.0 or 1.0
					index++;
					lat_large[row_offset + col] = 2.0f * u - 1.0f;
				}
			}
			
		}
	}
}

void train(NeuralNetwork& net) {
	std::vector<vecf> inputs;
	std::vector<vecf> expected_outputs;

	inputs.reserve(TRAINING_SIZE * L_LARGE * L_LARGE / WINDOW_SIZE);
	expected_outputs.reserve(TRAINING_SIZE * L_LARGE * L_LARGE / WINDOW_SIZE);

	for (uint32_t k = 0; k < TRAINING_SIZE; k++) {
		vecf lat(L_LARGE * L_LARGE);

		for (uint32_t i = 0; i < L_LARGE * L_LARGE; i++) lat[i] = 1;

		int E = 0;
		for (uint32_t i = 0; i < L_LARGE; i++) {
			for (uint32_t j = 0; j < L_LARGE; j++) {
				uint32_t ip = i + 1; if (i == L_LARGE -1) ip = 0;
				uint32_t jp = j + 1; if (j == L_LARGE -1) jp = 0;
				E -= (int)(lat[i * L_LARGE + j] * (lat[i * L_LARGE + jp] + lat[ip * L_LARGE + j]));
			}
		}

		for (uint32_t step = 0; step < WARMUP_STEPS; step++) {
			mcmc(E, lat);
		}

		for (uint32_t row = 0; row < L_LARGE - WINDOW_WIDTH; row++) {
			for (uint32_t col = 0; col < L_LARGE - WINDOW_WIDTH; col++) {

				//Get window
				vecf lat_window(WINDOW_WIDTH * WINDOW_WIDTH);
				for (uint32_t i = 0; i < WINDOW_WIDTH; i++) {
					for (uint32_t j = 0; j < WINDOW_WIDTH; j++) {
						lat_window[i * WINDOW_WIDTH + j] = lat[(row + i) * L_LARGE + (col + j)];
					}
				}

				//Downscale with 2x2 averaging convolution
				vecf lat_downscale(SUB_WINDOW_WIDTH * SUB_WINDOW_WIDTH);
				for (uint32_t i = 0; i < SUB_WINDOW_WIDTH; i++) {
					for (uint32_t j = 0; j < SUB_WINDOW_WIDTH; j++) {
						lat_downscale[i * SUB_WINDOW_WIDTH + j] = 0.25f * (lat_window[i * WINDOW_WIDTH + j] + lat_window[i * WINDOW_WIDTH + j + 1]
							+ lat_window[(i + 1) * WINDOW_WIDTH + j] + lat_window[(i + 1) * WINDOW_WIDTH + j + 1]);
					}
				}

				//Upscale with 2x2 diffusion
				vecf lat_upscale(WINDOW_WIDTH * WINDOW_WIDTH);
				for (uint32_t i = 0; i < SUB_WINDOW_WIDTH; i++) {
					for (uint32_t j = 0; j < SUB_WINDOW_WIDTH; j++) {
						float s = 0.25f * lat_downscale[i * SUB_WINDOW_WIDTH + j];
						lat_upscale[i * WINDOW_WIDTH + j] += s;
						lat_upscale[i * WINDOW_WIDTH + j + 1] += s;
						lat_upscale[(i + 1) * WINDOW_WIDTH + j] += s;
						lat_upscale[(i + 1) * WINDOW_WIDTH + (j + 1)] += s;
					}
				}
				//Handle edge accumulation
				for (uint32_t i = 0; i < WINDOW_WIDTH; i++) {
					lat_upscale[i * WINDOW_WIDTH + 0] *= 2.0f; //first col
					lat_upscale[i * WINDOW_WIDTH + (WINDOW_WIDTH - 1)] *= 2.0f; //last col
					lat_upscale[0 * WINDOW_WIDTH + i] *= 2.0f; //first row
					lat_upscale[(WINDOW_WIDTH - 1) * WINDOW_WIDTH + i] *= 2.0f; //last row
				}

				inputs.push_back(lat_upscale);
				expected_outputs.push_back(lat_window);
			}
		}
		
	}

	TrainingInfo training_info;
	training_info.batch_size = 100;
	training_info.epochs = 2000;
	training_info.inputs = &inputs;
	training_info.expected_outputs = &expected_outputs;
	training_info.learning_rate = 0.01f;

	net.train(training_info);
}

void benchmark_upscale(NeuralNetwork& net) {

	for (uint32_t i = 0; i < L_SMALL * L_SMALL; i++) {
		lat_small[i] = 1;
	}

	int E = 0;
	for (uint32_t i = 0; i < L_SMALL; i++) {
		for (uint32_t j = 0; j < L_SMALL; j++) {
			uint32_t ip = i + 1; if (i == L_SMALL - 1) ip = 0;
			uint32_t jp = j + 1; if (j == L_SMALL - 1) jp = 0;
			E -= lat_small[i * L_SMALL + j] * (lat_small[i * L_SMALL + jp] + lat_small[ip * L_SMALL + j]);
		}
	}

	for (uint32_t step = 0; step < WARMUP_STEPS; step++) {
		mcmc(E);
	}

	vecf lat_large(L_LARGE * L_LARGE);

	std::vector<float> durations(1000, 0.0f);

	for (uint32_t n = 0; n < 1000; n++) {
		float duration = 0.0f;
		{
			Timer timer(&duration);
			for (uint32_t k = 0; k < BENCHMARK_SIZE; k++) {
				upscale(net, lat_large);
			}
		}
		durations[n] = duration;
		std::cout << n << ' ' << duration << '\n';
	}

	std::ofstream timer_plot_py(std::format("upscale_nn_inference_{}.py",L_LARGE));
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
	timer_plot_py << std::format("plt.title('NN inference time for 10K iterations on ' + r'${}\\times{}$' + ' lattices')\n",L_LARGE,L_LARGE);
	timer_plot_py << "plt.xlabel('Runtime (ms)')\n";
	timer_plot_py << "plt.ylabel('Frequency')\n";
	timer_plot_py << "plt.show()";
	timer_plot_py.close();	
}

void upscale_multithread(uint32_t thread_index, 
	NeuralNetwork& net, uint32_t window_i, uint32_t window_j, vecf& lat_large) 
{
	vecf window(WINDOW_SIZE);
	for (uint32_t w_row = 0; w_row < WINDOW_WIDTH; w_row += 2) {
		uint32_t row = (window_i + w_row) >> 1;

		int8_t* row_0 = lat_small_pad + row * L_SMALL_PAD;
		int8_t* row_1 = row_0 + L_SMALL_PAD;

		float* window_row_0 = window.data() + w_row * WINDOW_WIDTH;
		float* window_row_1 = window_row_0 + WINDOW_WIDTH;

		for (uint32_t w_col = 0; w_col < WINDOW_WIDTH; w_col += 2) {
			uint32_t col = (window_j + w_col) >> 1;

			int8_t s0 = (row_0[col] + 1) >> 1; int8_t s1 = (row_0[col + 1] + 1) >> 1;
			int8_t s2 = (row_1[col] + 1) >> 1; int8_t s3 = (row_1[col + 1] + 1) >> 1;
			uint32_t key = (s0 | (s1 << 1) | (s2 << 2) | (s3 << 3)) << 2;

			window_row_0[w_col] = interp_LUT[key];
			window_row_0[w_col + 1] = interp_LUT[key + 1];
			window_row_1[w_col] = interp_LUT[key + 2];
			window_row_1[w_col + 1] = interp_LUT[key + 3];
		}
	}

	net.feedforward(window, window);

	uint32_t index = 0;
	for (uint32_t w_row = 0; w_row < WINDOW_WIDTH; w_row++) {
		uint32_t row_offset = (window_i + w_row) * L_LARGE;
		for (uint32_t w_col = 0; w_col < WINDOW_WIDTH; w_col++) {
			uint32_t col = window_j + w_col;
			float u = (0.5f * (window[index] + 1.0f)) < random.next_ufloat(); // 0.0 or 1.0
			index++;
			lat_large[row_offset + col] = 2.0f * u - 1.0f;
		}
	}

}

void benchmark_upscale_multithread(NeuralNetwork& net) {
	uint32_t n_threads = L_LARGE * L_LARGE / WINDOW_SIZE;

	std::vector<std::jthread> threads;
	threads.reserve(n_threads);

	std::vector<NeuralNetwork> nets(n_threads, net);

	for (uint32_t i = 0; i < L_SMALL * L_SMALL; i++)
		lat_small[i] = 1;

	int E = 0;
	for (uint32_t i = 0; i < L_SMALL; i++) {
		for (uint32_t j = 0; j < L_SMALL; j++) {
			uint32_t ip = i + 1; if (i == L_SMALL - 1) ip = 0;
			uint32_t jp = j + 1; if (j == L_SMALL - 1) jp = 0;
			E -= lat_small[i * L_SMALL + j] * (lat_small[i * L_SMALL + jp] + lat_small[ip * L_SMALL + j]);
		}
	}

	for (uint32_t step = 0; step < WARMUP_STEPS; step++)
		mcmc(E);

	lat_padding();


	vecf lat_large(L_LARGE * L_LARGE);

	std::vector<std::pair<uint32_t, uint32_t>> coords;
	for (uint32_t i = 0; i < L_LARGE; i += WINDOW_WIDTH)
		for (uint32_t j = 0; j < L_LARGE; j += WINDOW_WIDTH)
			coords.emplace_back(i, j);

	std::atomic<bool> stop{ false };
	std::barrier start_sync(n_threads + 1);
	std::barrier done_sync(n_threads + 1);

	std::vector<std::jthread> workers;
	for (uint32_t t = 0; t < n_threads; t++) {
		workers.emplace_back([&, t] {
			vecf window(WINDOW_SIZE);
			while (true) {
				start_sync.arrive_and_wait();
				if (stop.load()) return;
				upscale_multithread(t, nets[t], coords[t].first, coords[t].second, lat_large);
				done_sync.arrive_and_wait();
			}
			});
	}

	for (uint32_t n = 0; n < 1000; n++) {
		float duration = 0.0f;
		{
			Timer timer(&duration);
			for (uint32_t step = 0; step < BENCHMARK_SIZE; step++) {
				start_sync.arrive_and_wait();
				done_sync.arrive_and_wait();
			}
		}
		std::cout << n << ' ' << duration << '\n';
	}

	stop = true;
	start_sync.arrive_and_wait(); // release workers to exit

}

int main()
{
	std::vector<uint32_t> layer_sizes = { WINDOW_SIZE, WINDOW_SIZE / 2, WINDOW_SIZE };
	NeuralNetwork net("upscale", layer_sizes);
	//train(net);
	benchmark_upscale_multithread(net);
}
