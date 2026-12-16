#pragma once
#include <algorithm>
#include <random>
#include <functional>
#include <vector>
#include <cassert>

#include "Utils.h"

enum class ACTIVATION_FUNCTION
{
	ID = 0,
	SIGMOID,
	TANH,
	RELU,
	ARCTAN,
	PRELU,
	ELU,
	SOFT_PLUS,
	BINARY_STEP,
	SWISH
};

//ACTIVATION FUNCTIONS

#define SIGMOID(x) 1.0f / (1.0f + expf(-x))

#define RELU(x) (x < 0) ? 0.0f : x

#define PRELU(x,param) (x < 0) ? param * x : x

#define ELU(x,param) (x < 0) ? param * expf(x) - param : x

#define SOFT_PLUS(x) logf(1.0f + expf(x))

#define BINARY_STEP(x) (x < 0) ? 0.0f : 1.0f

#define SWISH(x) x/(1.0f + expf(-x))

//ACTIVATION FUNCTION DERIVATIES

#define ARCTAN_DERIV(x) 1.0f / (1.0f + x * x)

#define RELU_DERIV(x) (x < 0) ? 0.0f : 1.0f

#define PRELU_DERIV(x,param) (x < 0) ? param : 1.0f

#define SOFT_PLUS_DERIV(x) 1.0f / (1.0f + expf(-x))


enum class COST_FUNCTION
{
	QUADRATIC = 0,
	CROSS_ENTROPY,
	EXPONENTIAL,
	HELINGER
};

//COST FUNCTIONS

inline float QUADRATIC_COST(const std::vector<float>& outputs, const std::vector<float>& expected_outputs)
{
	float cost = 0.0f;
	for (size_t row = 0; row < outputs.size(); row++) {
		float diff = outputs[row] - expected_outputs[row];
		cost += diff * diff;
	}
	return 0.5f * cost;
}

inline float CROSS_ENTROPY_COST(const std::vector<float>& outputs, const std::vector<float>& expected_outputs)
{
	float cost = 0.0f;
	for (size_t row = 0; row < outputs.size(); row++) {
		cost -= expected_outputs[row] * logf(outputs[row] + 
			   (1.0f - expected_outputs[row]) * logf(1.0f - outputs[row]));
	}
	return cost;
}

inline float EXPONENTIAL_COST(const std::vector<float>& outputs, const std::vector<float>& expected_outputs, float param = 1.0f)
{
	float cost = 0.0f;
	for (size_t row = 0; row < outputs.size(); row++) {
		float diff = outputs[row] - expected_outputs[row];
		cost += diff * diff;
	}
	return param * expf(cost/param);
}

inline float HELINGER_COST(const std::vector<float>& outputs, const std::vector<float>& expected_outputs)
{
	float cost = 0.0f;
	for (size_t row = 0; row < outputs.size(); row++) {
		float diff = sqrtf(outputs[row]) - sqrtf(expected_outputs[row]);
		cost += diff * diff;
	}
	return 0.5f * cost;
}


//COST FUNCTIONS DERIVATIVES

inline std::vector<float> QUADRATIC_COST_DERIV(const std::vector<float>& outputs, const std::vector<float>& expected_outputs)
{
	std::vector<float> cost_deriv(outputs.size(),0.0f);
	for (size_t row = 0; row < outputs.size(); row++) {
		cost_deriv[row] = outputs[row] - expected_outputs[row];
	}
	return cost_deriv;
}

inline std::vector<float> CROSS_ENTROPY_COST_DERIV(const std::vector<float>& outputs, const std::vector<float>& expected_outputs)
{
	std::vector<float> cost_deriv(outputs.size(),0.0f);
	for (size_t row = 0; row < outputs.size(); row++) {
		float a = outputs[row];
		float e = expected_outputs[row];
		cost_deriv[row] = (a-e)/(a - a*a);
	}
	return cost_deriv;
}

inline std::vector<float> EXPONENTIAL_COST_DERIV(const std::vector<float>& outputs, const std::vector<float>& expected_outputs, float param = 1.0f)
{
	std::vector<float> cost_deriv(outputs.size(),0.0f);
	float cost = 0.0f;
	for (size_t row = 0; row < outputs.size(); row++) {
		float diff = outputs[row] - expected_outputs[row];
		cost_deriv[row] = diff;
		cost += diff * diff;
	}
	for (size_t row = 0; row < outputs.size(); row++) {
		cost_deriv[row] *= cost;
	}
	return cost_deriv;
}

inline std::vector<float> HELINGER_COST_DERIV(const std::vector<float>& outputs, const std::vector<float>& expected_outputs)
{
	std::vector<float> cost_deriv(outputs.size(),0.0f);
	for (size_t row = 0; row < outputs.size(); row++) {
		cost_deriv[row] = 1.0f - sqrt(expected_outputs[row]/outputs[row]);
	}
	return cost_deriv;
}

float cost(const std::vector<float>& outputs, const std::vector<float>& expected_outputs, COST_FUNCTION cost_func, float param)
{
	switch (cost_func)
	{
	case COST_FUNCTION::QUADRATIC:     return QUADRATIC_COST(outputs, expected_outputs);
	case COST_FUNCTION::CROSS_ENTROPY: return CROSS_ENTROPY_COST(outputs, expected_outputs);
	case COST_FUNCTION::HELINGER:      return HELINGER_COST(outputs, expected_outputs);
	case COST_FUNCTION::EXPONENTIAL:   return EXPONENTIAL_COST(outputs, expected_outputs, param);
	default:                           return FLT_MAX;
	}
}

std::vector<float> cost_derivative(const std::vector<float>& outputs, const std::vector<float>& expected_outputs, COST_FUNCTION cost_func, float param)
{
	switch (cost_func)
	{
	case COST_FUNCTION::QUADRATIC:     return QUADRATIC_COST_DERIV(outputs, expected_outputs);
	case COST_FUNCTION::CROSS_ENTROPY: return CROSS_ENTROPY_COST_DERIV(outputs, expected_outputs);
	case COST_FUNCTION::HELINGER:      return HELINGER_COST_DERIV(outputs, expected_outputs);
	case COST_FUNCTION::EXPONENTIAL:   return EXPONENTIAL_COST_DERIV(outputs, expected_outputs, param);
	default:                           return std::vector<float>(outputs.size(),0.0f);
	}
}


struct TRAINING_INFO
{
	uint32_t max_epochs         = 1000;
	uint32_t batch_size         = 10;
	uint32_t epochs_per_save    = 100;
	float    min_cost_threshold = 0.1f;
	float    learning_rate      = 0.001f;
};

class NeuralNetwork
{
public:
	NeuralNetwork(const std::vector<size_t>& layer_sizes, const std::string& filename) :
		m_filename(filename), m_layer_sizes(layer_sizes)
	{
		m_activation_functions_params = std::vector<float>(layer_sizes.size(), 1.0f);
		m_activation_functions = std::vector<ACTIVATION_FUNCTION>(layer_sizes.size(), ACTIVATION_FUNCTION::SIGMOID);
		m_activations.reserve(layer_sizes.size());
		m_activations_derivatives.reserve(layer_sizes.size());

		for (size_t layer_index = 0; layer_index < layer_sizes.size(); layer_index++)
		{
			m_activations.emplace_back(layer_sizes[layer_index], 0.0f);
			m_activations_derivatives.emplace_back(layer_sizes[layer_index], 0.0f);
		}

		m_weights.reserve(layer_sizes.size() - 1);
		m_biases.reserve(layer_sizes.size() - 1);

		Random random;
		for (size_t layer_index = 0; layer_index < layer_sizes.size() - 1; layer_index++) {
			size_t weights_cols = layer_sizes[layer_index];
			size_t weights_rows = layer_sizes[layer_index + 1];
			m_biases.emplace_back(weights_rows, 0.0f);
			m_weights.emplace_back(weights_rows * weights_cols, 0.0f);
			for (size_t weights_index = 0; weights_index < weights_rows * weights_cols; weights_index++) {
				m_weights[layer_index][weights_index] =  0.01f * (random.next_float() - 0.5f);
			}
		}
	}

	std::vector<float> calculate_outputs(const std::vector<float>& inputs)
	{
		std::memcpy(m_activations[0].data(), inputs.data(), inputs.size() * sizeof(float));

		for (size_t layer_index = 1; layer_index < m_layer_sizes.size(); layer_index++)
		{
			size_t weights_rows = m_layer_sizes[layer_index];
			size_t weights_cols = m_layer_sizes[layer_index - 1];

			float* weighted_inputs = new float[weights_rows];
			std::memcpy(weighted_inputs, m_biases[layer_index - 1].data(), weights_rows * sizeof(float));

			for (size_t weights_index = 0; weights_index < weights_rows * weights_cols; weights_index++) {
				size_t col = weights_index % weights_cols;
				size_t row = weights_index / weights_cols;
				weighted_inputs[row] += m_weights[layer_index - 1][weights_index] * m_activations[layer_index - 1][col];
			}

			float param = m_activation_functions_params[layer_index];

			switch (m_activation_functions[layer_index])
			{
			case ACTIVATION_FUNCTION::ID:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					m_activations[layer_index][row] = weighted_inputs[row];
					m_activations_derivatives[layer_index][row] = 1.0f;
				}
				break;
			}

			case ACTIVATION_FUNCTION::SIGMOID:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					float f = SIGMOID(weighted_inputs[row]);
					m_activations[layer_index][row] = f;
					m_activations_derivatives[layer_index][row] = f * (1.0f - f);
				}
				break;
			}
			case ACTIVATION_FUNCTION::TANH:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					float f = tanhf(weighted_inputs[row]);
					m_activations[layer_index][row] = f;
					m_activations_derivatives[layer_index][row] = 1.0f - f * f;
				}
				break;
			}
			case ACTIVATION_FUNCTION::RELU:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					m_activations[layer_index][row] = RELU(weighted_inputs[row]);
					m_activations_derivatives[layer_index][row] = RELU_DERIV(weighted_inputs[row]);
				}
				break;
			}
			case ACTIVATION_FUNCTION::ARCTAN:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					m_activations[layer_index][row] = atanf(weighted_inputs[row]);
					m_activations_derivatives[layer_index][row] = ARCTAN_DERIV(weighted_inputs[row]);
				}
				break;
			}
			case ACTIVATION_FUNCTION::PRELU:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					m_activations[layer_index][row] = PRELU(weighted_inputs[row], param);
					m_activations_derivatives[layer_index][row] = PRELU_DERIV(weighted_inputs[row], param);
				}
				break;
			}
			case ACTIVATION_FUNCTION::ELU:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					float f = ELU(weighted_inputs[row], param);
					m_activations[layer_index][row] = ELU(weighted_inputs[row], param);
					m_activations_derivatives[layer_index][row] = (weighted_inputs[row] < 0) ? f + param : 1.0f;
				}
				break;
			}
			case ACTIVATION_FUNCTION::SOFT_PLUS:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					m_activations[layer_index][row] = SOFT_PLUS(weighted_inputs[row]);
					m_activations_derivatives[layer_index][row] = SOFT_PLUS_DERIV(weighted_inputs[row]);
				}
				break;
			}
			case ACTIVATION_FUNCTION::BINARY_STEP:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					m_activations[layer_index][row] = BINARY_STEP(weighted_inputs[row]);
					m_activations_derivatives[layer_index][row] = 0.0f;
				}
				break;
			}
			default:
				break;
			}
			delete[] weighted_inputs;
		}
		return m_activations[m_layer_sizes.size() - 1];
	}

	void calculate_outputs_no_ret(const std::vector<float>& inputs)
	{
		std::memcpy(m_activations[0].data(), inputs.data(), inputs.size() * sizeof(float));

		for (size_t layer_index = 1; layer_index < m_layer_sizes.size(); layer_index++)
		{
			size_t weights_rows = m_layer_sizes[layer_index];
			size_t weights_cols = m_layer_sizes[layer_index - 1];

			float* weights = m_weights[layer_index - 1].data();
			float* prev_activations = m_activations[layer_index - 1].data();
			float* activations = m_activations[layer_index].data();
			float* activations_derivatives = m_activations_derivatives[layer_index].data();
			float* weighted_inputs = new float[weights_rows];

			std::memcpy(weighted_inputs, m_biases[layer_index - 1].data(), weights_rows * sizeof(float));

			for (size_t weights_index = 0; weights_index < weights_rows * weights_cols; weights_index++) {
				size_t col = weights_index % weights_cols;
				size_t row = weights_index / weights_cols;
				weighted_inputs[row] += weights[weights_index] * prev_activations[col];
			}

			float param = m_activation_functions_params[layer_index];

			switch (m_activation_functions[layer_index])
			{
			case ACTIVATION_FUNCTION::ID:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					activations[row] = weighted_inputs[row];
					activations_derivatives[row] = 1.0f;
				}
				break;
			}

			case ACTIVATION_FUNCTION::SIGMOID:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					float f = SIGMOID(weighted_inputs[row]);
					activations[row] = f;
					activations_derivatives[row] = f*(1.0f - f);
				}
				break;
			}
			case ACTIVATION_FUNCTION::TANH:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					float f = tanhf(weighted_inputs[row]);
					activations[row] = f;
					activations_derivatives[row] = 1.0f - f * f;
				}
				break;
			}
			case ACTIVATION_FUNCTION::RELU:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					activations[row] = RELU(weighted_inputs[row]);
					activations_derivatives[row] = RELU_DERIV(weighted_inputs[row]);
				}
				break;
			}
			case ACTIVATION_FUNCTION::ARCTAN:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					activations[row] = atanf(weighted_inputs[row]);
					activations_derivatives[row] = ARCTAN_DERIV(weighted_inputs[row]);
				}
				break;
			}
			case ACTIVATION_FUNCTION::PRELU:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					activations[row] = PRELU(weighted_inputs[row], param);
					activations_derivatives[row] = PRELU_DERIV(weighted_inputs[row], param);
				}
				break;
			}
			case ACTIVATION_FUNCTION::ELU:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					float f = ELU(weighted_inputs[row], param);
					activations[row] = ELU(weighted_inputs[row], param);
					activations_derivatives[row] = (weighted_inputs[row] < 0) ? f + param : 1.0f;
				}
				break;
			}
			case ACTIVATION_FUNCTION::SOFT_PLUS:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					activations[row] = SOFT_PLUS_DERIV(weighted_inputs[row]);
					activations_derivatives[row] = SOFT_PLUS(weighted_inputs[row]);
				}
				break;
			}
			case ACTIVATION_FUNCTION::BINARY_STEP:
			{
				for (uint32_t row = 0; row < weights_rows; row++) {
					activations[row] = BINARY_STEP(weighted_inputs[row]);
					activations_derivatives[row] = 0.0f;
				}
				break;
			}
			default:
				break;
			}
			delete[] weighted_inputs;
		}
	}


	void train(const std::vector<std::vector<float>>& training_inputs,
		       const std::vector<std::vector<float>>& training_outputs,
		       const TRAINING_INFO& training_info = TRAINING_INFO())
	{
		assert(training_inputs.size() == training_outputs.size());

		uint32_t max_epochs = training_info.max_epochs;
		uint32_t batch_size = training_info.batch_size;
		while (batch_size * ((float)training_inputs.size() / (float)batch_size) != training_inputs.size()) batch_size++;
		uint32_t epochs_per_save = training_info.epochs_per_save;
		float min_cost_threshold = training_info.min_cost_threshold;
		float learning_rate = training_info.learning_rate / (float)batch_size;

		auto rng = std::default_random_engine{};
		std::vector<size_t> random_indecies(training_inputs.size(), 0);
		for (size_t i = 0; i < training_inputs.size(); i++) random_indecies[i] = i;

		std::vector<std::vector<float>> cost_gradients_weights;
		std::vector<std::vector<float>> cost_gradients_biases;
		std::vector<std::vector<float>> deltas;

		cost_gradients_weights.reserve(m_layer_sizes.size() - 1);
		cost_gradients_biases.reserve(m_layer_sizes.size() - 1);
		deltas.reserve(m_layer_sizes.size() - 1);

		for (size_t layer_index = 0; layer_index < m_layer_sizes.size() - 1; layer_index++)
		{
			size_t weights_cols = m_layer_sizes[layer_index];
			size_t weights_rows = m_layer_sizes[layer_index + 1];
			cost_gradients_weights.emplace_back(weights_rows * weights_cols, 0.0f);
			cost_gradients_biases.emplace_back(weights_rows, 0.0f);
			deltas.emplace_back(weights_rows, 0.0f);
		}

		uint32_t current_epoch = 0u;
		float current_cost = FLT_MAX;
		double current_duration = 0.0f;

		while (current_epoch<max_epochs && current_cost > min_cost_threshold)
		{
			std::shuffle(random_indecies.begin(), random_indecies.end(), rng);
			current_duration = 0.0f;
			current_cost = 0.0f;
			{
				Timer timer(&current_duration);
			
				for (size_t sample_index = 0; sample_index < training_inputs.size(); sample_index++)
				{
					size_t training_index = random_indecies[sample_index];

					calculate_outputs_no_ret(training_inputs[training_index]);

					current_cost += cost(m_activations[m_layer_sizes.size()-1], training_outputs[training_index], m_cost_function, m_cost_function_param);

					//
					//	Backpropagation
					//

					//Last Layer
					size_t L = m_layer_sizes.size() - 1;

					std::vector<float> cost_function_derivative = cost_derivative(m_activations[m_layer_sizes.size() - 1], training_outputs[training_index], m_cost_function, m_cost_function_param);
					size_t curr_weights_cols = m_layer_sizes[L - 1];
					size_t curr_weights_rows = m_layer_sizes[L];

					float* last_layer_delta = deltas[L - 1].data();
					float* curr_activations_derivatives = m_activations_derivatives[L].data();
					float* prev_activations = m_activations[L - 1].data();
					float* curr_cost_grad_weights = cost_gradients_weights[L - 1].data();
					float* curr_cost_grad_biases = cost_gradients_biases[L - 1].data();

					//Check for size matching
					assert(deltas[L - 1].size() == cost_gradients_biases[L - 1].size());
					assert(m_activations_derivatives[L].size() == cost_function_derivative.size());
					assert(curr_weights_rows == deltas[L - 1].size());
					assert(curr_weights_cols == m_activations[L - 1].size());

					for (size_t weight_index = 0; weight_index < curr_weights_cols * curr_weights_rows; weight_index++)
					{
						size_t row = weight_index / curr_weights_cols;
						size_t col = weight_index % curr_weights_cols;
						last_layer_delta[row] = cost_function_derivative[row] * curr_activations_derivatives[row];
						curr_cost_grad_biases[row] += last_layer_delta[row];
						curr_cost_grad_weights[weight_index] += last_layer_delta[row] * prev_activations[col];
					}


					for (size_t layer_index = L - 1; layer_index > 0; layer_index--)
					{
						size_t curr_weights_cols = m_layer_sizes[layer_index - 1];
						size_t curr_weights_rows = m_layer_sizes[layer_index];
						size_t next_weights_cols = m_layer_sizes[layer_index];
						size_t next_weights_rows = m_layer_sizes[layer_index + 1];

						float* next_weights = m_weights[layer_index].data();
						float* next_delta = deltas[layer_index].data();
						float* curr_delta = deltas[(size_t)layer_index - 1].data();
						float* curr_activations_derivatives = m_activations_derivatives[layer_index].data();
						float* curr_cost_grad_biases = cost_gradients_biases[(size_t)layer_index - 1].data();
						float* curr_cost_grad_weights = cost_gradients_weights[(size_t)layer_index - 1].data();
						float* prev_activations = m_activations[(size_t)layer_index - 1].data();

						assert(next_weights_rows == deltas[layer_index].size());
						assert(next_weights_cols == m_activations_derivatives[layer_index].size());
						assert(curr_weights_cols == m_activations[(size_t)layer_index - 1].size());
						assert(curr_weights_rows == deltas[(size_t)layer_index - 1].size());

						/*size_t next_weight_index = 0;
						for (size_t row = 0; row < next_weights_rows; row++) {
							float s = 0.0f;
							for (size_t col = 0; col < next_weights_cols; col++) {
								s += next_weights[next_weight_index] * next_delta[col];
								next_weight_index++;
							}
							curr_delta[row] = s * curr_activations_derivatives[row];
						}*/

						for (int row = 0; row < next_weights_rows; row++) {
							for (int col = 0; col < next_weights_cols; col++) {
								curr_delta[row] += next_weights[col*]
							}
						}

						for (size_t next_weight_index = 0; next_weight_index < next_weights_cols * next_weights_rows; next_weight_index++) {
							size_t row = next_weight_index % next_weights_cols;
							size_t col = next_weight_index / next_weights_cols;
							curr_delta[row] += next_weights[next_weight_index] * next_delta[col];
						}			

						for (size_t row = 0; row < curr_weights_rows; row++) {
							curr_delta[row] *= curr_activations_derivatives[row];
							curr_cost_grad_biases[row] += curr_delta[row];
							for (size_t col = 0; col < curr_weights_cols; col++) {
								curr_cost_grad_weights[row * curr_weights_cols + col] += curr_delta[row] * prev_activations[col];
							}
						}

					}

					if (sample_index % ((size_t)batch_size - 1) == 0 && sample_index > 0)
					{
						//Apply gradients
						for (size_t layer_index = 0; layer_index < m_layer_sizes.size() - 1; layer_index++)
						{
							size_t curr_weights_cols = m_layer_sizes[layer_index];
							size_t curr_weights_rows = m_layer_sizes[layer_index + 1];

							float* curr_weights = m_weights[layer_index].data();
							float* curr_biases = m_biases[layer_index].data();
							float* curr_cost_grad_weights = cost_gradients_weights[layer_index].data();
							float* curr_cost_grad_biases = cost_gradients_biases[layer_index].data();

							for (size_t row = 0; row < curr_weights_rows; row++) {
								curr_biases[row] -= learning_rate * curr_cost_grad_biases[row];
								curr_cost_grad_biases[row] = 0.0f;
								for (size_t col = 0; col < curr_weights_cols; col++) {
									size_t index = row * curr_weights_cols + col;
									curr_weights[index] -= learning_rate * curr_cost_grad_weights[index];
									curr_cost_grad_weights[index] = 0.0f;
								}
							}
						}
						//__debugbreak();
					}

				}
			}//end of timing
			std::cout << "EPOCH = " << current_epoch << ", COST = " << current_cost << ", DURATION = " << current_duration << "\n";
			current_epoch++;
		}
	}

	void set_activation_function(size_t layer_index, ACTIVATION_FUNCTION activation_function)
	{
		m_activation_functions[layer_index] = activation_function;
	}

	void set_all_activation_functions(ACTIVATION_FUNCTION activation_function)
	{
		for (size_t layer_index = 0; layer_index < m_layer_sizes.size(); layer_index++) {
			m_activation_functions[layer_index] = activation_function;
		}
	}

	void set_cost_function(COST_FUNCTION cost_function)
	{
		m_cost_function = cost_function;
	}

private:
	std::string m_filename = "neural_network";
	std::vector<size_t> m_layer_sizes;
	std::vector<std::vector<float>> m_weights;
	std::vector<std::vector<float>> m_biases;
	std::vector<std::vector<float>> m_activations;
	std::vector<std::vector<float>> m_activations_derivatives;
	std::vector<ACTIVATION_FUNCTION> m_activation_functions;
	std::vector<float> m_activation_functions_params;
	COST_FUNCTION m_cost_function = COST_FUNCTION::QUADRATIC;
	float m_cost_function_param = 1.0f;
};