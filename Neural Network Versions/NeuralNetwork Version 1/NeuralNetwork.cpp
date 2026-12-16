#include <iostream>
#include <chrono>
#include <random>
#include <fstream>
#include "Eigen/Dense"
#include <string>
#include <functional>
#include <stdlib.h>
#include <fstream>
#include <iomanip>

namespace NeuralNetwork
{
    class Timer
    {
	public:
		Timer(double* duration){
			this->duration = duration;
			start_time_point = std::chrono::high_resolution_clock::now();
		}

		~Timer(){
			stop();
		}

		void stop(){
			using namespace std::chrono;
			auto end_time_point = high_resolution_clock::now();
			auto start = std::chrono::time_point_cast<std::chrono::milliseconds>(start_time_point).time_since_epoch().count();
			auto end = std::chrono::time_point_cast<std::chrono::milliseconds>(end_time_point).time_since_epoch().count();
			auto duration = (double)(end - start);
			*(this->duration) = duration;
		}

	private:
		std::chrono::time_point<std::chrono::high_resolution_clock> start_time_point;
		double* duration;

    };

    class NeuralNetwork
    {
	public:
		NeuralNetwork(const std::vector<size_t> layer_sizes, std::string filename)
		{
			m_filename = filename;
			m_layer_sizes = layer_sizes;
			m_num_layers = layer_sizes.size();

			m_activations.reserve(m_num_layers);
			m_activations_derivative.reserve(m_num_layers);
			m_weighted_inputs.reserve(m_num_layers);

			m_weights.reserve(m_num_layers-1);
			m_biases.reserve(m_num_layers-1);

			//Set layers
			for (size_t layer_index = 0; layer_index < layer_sizes.size(); layer_index++) {
				m_weighted_inputs.emplace_back(layer_sizes[layer_index]);
				m_activations.emplace_back(layer_sizes[layer_index]);
				m_activations_derivative.emplace_back(layer_sizes[layer_index]);
			}

			unsigned int seed = (uint32_t)std::chrono::system_clock::now().time_since_epoch().count();
			std::default_random_engine generator(seed);
			std::normal_distribution<float> normal_dist(0.0f, 1.0f);

			//Set Weights and Biases
			for (size_t layer_index = 0; layer_index < layer_sizes.size() - 1; layer_index++) {
				m_weights.emplace_back(layer_sizes[layer_index + 1], layer_sizes[layer_index]);
				for (size_t row = 0; row < m_weights[layer_index].rows(); row++) {
					for (size_t col = 0; col < m_weights[layer_index].cols(); col++) {
						m_weights[layer_index](row, col) = normal_dist(generator);
					}			
				}
				m_biases.emplace_back(layer_sizes[layer_index + 1]);
				m_biases[layer_index].setZero();
			}
		}

		NeuralNetwork(const std::string& filename)
		{
			m_filename = filename;
			std::ifstream data_file(filename);

			//Layers
			data_file >> m_num_layers;
			m_layer_sizes.reserve(m_num_layers);
			for (size_t i = 0; i < m_num_layers; i++){
				size_t layer_size = 0;
				data_file >> layer_size;
				m_layer_sizes.push_back(layer_size);
				m_activations.push_back(Eigen::VectorXf::Zero(layer_size));
				m_activations_derivative.push_back(Eigen::VectorXf::Zero(layer_size));
				m_weighted_inputs.push_back(Eigen::VectorXf::Zero(layer_size));
			}

			//Weights and biases
			size_t num_weights = 0;
			data_file >> num_weights;
			m_weights.reserve(num_weights);
			m_biases.reserve(num_weights);
			for (size_t i = 0; i < num_weights; i++) {
				size_t weights_rows = 0;
				size_t weights_cols = 0;
				data_file >> weights_rows;
				data_file >> weights_cols;
				m_weights.emplace_back(weights_rows, weights_cols);
				for (size_t row = 0; row < weights_rows; row++)
					for (size_t col = 0; col < weights_cols; col++)
						data_file >> m_weights[i](row, col);
				size_t bias_rows = 0;
				data_file >> bias_rows;
				m_biases.emplace_back(bias_rows);
				for (size_t row = 0; row < bias_rows; row++)
					data_file >> m_biases[i](row);
			}

			data_file.close();
		}

		void calculate_outputs_no_ret(const Eigen::VectorXf& inputs)
		{
			m_activations[0] = inputs;
			for (size_t layer_index = 1; layer_index < m_num_layers; layer_index++) {
				m_weighted_inputs[layer_index] = m_weights[layer_index-1] * m_activations[layer_index - 1] + m_biases[layer_index-1];
				m_activations[layer_index] = m_weighted_inputs[layer_index].unaryExpr(std::function<float(float)>(activation_function));
				m_activations_derivative[layer_index] = m_weighted_inputs[layer_index].unaryExpr(std::function<float(float)>(activation_function_derivative));
			}
		}

		Eigen::VectorXf calculate_outputs_from_layer(const Eigen::VectorXf& inputs, size_t from_layer_index)
		{
			m_activations[from_layer_index] = inputs;
			for (size_t layer_index = from_layer_index + 1; layer_index < m_num_layers; layer_index++) {
				m_weighted_inputs[layer_index] = m_weights[layer_index] * m_activations[layer_index - 1] + m_biases[layer_index];
				m_activations[layer_index] = m_weighted_inputs[layer_index].unaryExpr(std::function<float(float)>(activation_function));
			}
			return m_activations[m_activations.size()-1];
		}

		Eigen::VectorXf calculate_outputs(const Eigen::VectorXf& inputs)
		{
			m_activations[0] = inputs;
			for (size_t layer_index = 1; layer_index < m_num_layers; layer_index++) {
				m_weighted_inputs[layer_index] = m_weights[layer_index - 1] * m_activations[layer_index - 1] + m_biases[layer_index - 1];
				m_activations[layer_index] = m_weighted_inputs[layer_index].unaryExpr(std::function<float(float)>(activation_function));
				m_activations_derivative[layer_index] = m_weighted_inputs[layer_index].unaryExpr(std::function<float(float)>(activation_function_derivative));
			}
			return m_activations[m_num_layers - 1];
		}

		void train_until_cost_threshhold(const std::vector<Eigen::VectorXf>& training_inputs,
									     const std::vector<Eigen::VectorXf>& training_expected_outputs,
			                             float cost_threshhold,
			                             size_t num_batches,
			                             size_t epochs_per_save,
			                             float learning_rate){
			unsigned int seed = (uint32_t)std::chrono::system_clock::now().time_since_epoch().count();
			srand(seed);
			size_t batch_size = training_inputs.size() / num_batches;

			//The cost gradients are stored and then applied per layer of the NN
			std::vector<Eigen::MatrixXf> cost_gradients_w;
			std::vector<Eigen::VectorXf> cost_gradients_b;
			std::vector<Eigen::VectorXf> deltas;

			//Set the cost gradients to zero to begin with
			for (size_t i = 0; i < m_num_layers - 1; i++)
			{
				cost_gradients_w.emplace_back(m_weights[i].rows(), m_weights[i].cols());
				cost_gradients_b.emplace_back(m_biases[i].rows());
				deltas.emplace_back(m_biases[i].rows());
				cost_gradients_w[i].setZero();
				cost_gradients_b[i].setZero();
				deltas[i].setZero();
			}

			float prev_total_cost = FLT_MAX;
			size_t epoch = 0;

			while(prev_total_cost> cost_threshhold)
			{
				if (epoch % epochs_per_save == 0) {
					save_to_file(m_filename + "_tmp");
					learning_rate *= 0.9f;
				}
					
				float total_cost = 0.0f;
				for (size_t batch_index = 0; batch_index < num_batches; batch_index++)
				{
					//Calculate gradient for batch
					for (size_t i = 0; i < batch_size; i++)
					{
						//size_t rnd_index = rand() % training_inputs.size();
						size_t rnd_index = batch_index * batch_size + i;
						Eigen::VectorXf inputs = training_inputs[rnd_index];
						Eigen::VectorXf expected_outputs = training_expected_outputs[rnd_index];

						calculate_outputs_no_ret(inputs);

						Eigen::VectorXf cost_derivative = m_activations[m_num_layers - 1] - expected_outputs;
						for (float c : cost_derivative) total_cost += 0.5f * c * c;
						size_t L = m_num_layers - 1;
						deltas[L - 1] = cost_derivative.array() * m_activations_derivative[L].array();
						cost_gradients_b[L - 1] += deltas[L - 1];
						cost_gradients_w[L - 1] += deltas[L - 1] * m_activations[L - 1].transpose();
						for (size_t l = L - 1; l > 0; l--) {
							deltas[l - 1] = (m_weights[l + 1 - 1].transpose() * deltas[l]).array() * m_activations[l].array();
							cost_gradients_b[l - 1] += deltas[l - 1];
							cost_gradients_w[l - 1] += deltas[l - 1] * m_activations[l - 1].transpose();
						}

					}

					//Apply gradients
					for (size_t layer_index = 0; layer_index < m_weights.size(); layer_index++) {
						m_weights[layer_index] -= (learning_rate / (float)(batch_size)) * cost_gradients_w[layer_index];
						m_biases[layer_index] -= (learning_rate / (float)(batch_size)) * cost_gradients_b[layer_index];
						cost_gradients_w[layer_index].setZero();
						cost_gradients_b[layer_index].setZero();
					}
				}
				std::cout << "EPOCH = " << epoch << "\tCOST = " << total_cost << "\n";
				prev_total_cost = total_cost;
				epoch++;
			}
			save_to_file();
		}

		void train_debug (const std::vector<Eigen::VectorXf>& training_inputs,
			              const std::vector<Eigen::VectorXf>& training_expected_outputs,
			              size_t num_epochs,
			              size_t num_batches,
			              float learning_rate){
			unsigned int seed = (uint32_t)std::chrono::system_clock::now().time_since_epoch().count();
			srand(seed);
			size_t batch_size = training_inputs.size() / num_batches;

			std::cout << "\nTraining paramters\n";
			std::cout << "Number of batches = " << num_batches << "\n";
			std::cout << "Batch size = " << batch_size << "\n\n";

			//The cost gradients are stored and then applied per layer of the NN
			std::vector<Eigen::MatrixXf> cost_gradients_w;
			std::vector<Eigen::VectorXf> cost_gradients_b;
			std::vector<Eigen::VectorXf> deltas;

			//Set the cost gradients to zero to begin with
			for (size_t i = 0; i < m_num_layers-1; i++)
			{
				cost_gradients_w.emplace_back(m_weights[i].rows(), m_weights[i].cols());
				cost_gradients_b.emplace_back(m_biases[i].rows());
				deltas.emplace_back(m_biases[i].rows());
				cost_gradients_w[i].setZero();
				cost_gradients_b[i].setZero();
				deltas[i].setZero();
			}

			std::cout << "Layer sizes : ";
			for (size_t i = 0; i < m_num_layers; i++) std::cout << m_layer_sizes[i] << ", ";
			std::cout << "\nWeights : ";
			for (size_t i = 0; i < m_num_layers - 1; i++) std::cout << m_weights[i].rows() << "x" << m_weights[i].cols() << ", ";
			std::cout << "\nBiases : ";
			for (size_t i = 0; i < m_num_layers - 1; i++) std::cout << m_biases[i].rows() << ", ";
			std::cout << "\nDeltas : ";
			for (size_t i = 0; i < m_num_layers - 1; i++) std::cout << deltas[i].rows() << ", ";
			std::cout << "\nPress any key to continue...";
			std::cin.get();

			float prev_total_cost = FLT_MAX;
			int count_of_cost_increase = 0;

			for (size_t epoch = 0; epoch < num_epochs; epoch++)
			{
				std::cout << "EPOCH = " << epoch;

				float total_cost = 0.0f;
				double total_time_feedforward = 0.0;
				double total_time_backpropagation = 0.0;

				for (size_t batch_index = 0; batch_index < num_batches; batch_index++) 
				{
					//std::cout << "\tBATCH = " << batch_index << "\n";
					//Calculate gradient for batch
					for (size_t i = 0; i < batch_size; i++) 
					{
						//size_t rnd_index = rand() % training_inputs.size();
						size_t rnd_index = batch_index * batch_size + i;
						Eigen::VectorXf inputs = training_inputs[rnd_index];
						Eigen::VectorXf expected_outputs = training_expected_outputs[rnd_index];

						double time_feedforward = 0.0;
						{
							Timer timer_ff(&time_feedforward);
							calculate_outputs_no_ret(inputs);
						}
						total_time_feedforward += time_feedforward;

						double time_calc_gradients = 0.0;
						{
							Timer timer_cg(&time_calc_gradients);
							Eigen::VectorXf cost_derivative =  m_activations[m_num_layers-1] - expected_outputs;					
							for (float c : cost_derivative) total_cost += 0.5f * c * c;
							size_t L = m_num_layers - 1;
							deltas[L-1] = cost_derivative.array() * m_activations_derivative[L].array();
							cost_gradients_b[L - 1] += deltas[L-1];
							cost_gradients_w[L-1] += deltas[L-1] * m_activations[L-1].transpose();	
							for (size_t l = L-1; l > 0; l--) {
								deltas[l-1] = (m_weights[l + 1 - 1].transpose() * deltas[l]).array() * m_activations[l].array();
								cost_gradients_b[l-1] += deltas[l-1];
								cost_gradients_w[l-1] += deltas[l-1] * m_activations[l-1].transpose();
							}
						}
						total_time_backpropagation += time_calc_gradients;
						
					}

					double time_apply_gradients = 0.0;
					{
						Timer timer_ag(&time_apply_gradients);
						//Apply gradients
						for (size_t layer_index = 0; layer_index < m_weights.size(); layer_index++) {
							m_weights[layer_index] -= (learning_rate/(float)(batch_size)) * cost_gradients_w[layer_index];
							m_biases[layer_index] -= (learning_rate/(float)(batch_size)) * cost_gradients_b[layer_index];
							cost_gradients_w[layer_index].setZero();
							cost_gradients_b[layer_index].setZero();
						}
					}
					total_time_backpropagation += time_apply_gradients;
					
				}		
				std::cout << "\tCost = " << total_cost <<
					"\tPrev Cost = " << prev_total_cost <<
					"\tFF Time = " << total_time_feedforward <<
					"\tBP Time = " << total_time_backpropagation <<
					"\tCCI = " << count_of_cost_increase << "\n";

				if (total_cost > prev_total_cost)
					count_of_cost_increase++;
				else
					count_of_cost_increase = 0;

				//if (count_of_cost_increase > 200) reset_weights();

				prev_total_cost = total_cost;
			}
		}

		void save_to_file(const std::string& filename) const{
			std::ofstream data_file(filename);
			data_file << std::setprecision(15);

			//Write the layer sizes
			data_file << m_layer_sizes.size() << '\n';
			for (size_t i = 0; i < m_layer_sizes.size(); i++)
				data_file << m_layer_sizes[i] << '\n';
			
			//Write each layer
			data_file << m_weights.size() << '\n';
			for (size_t i = 0; i < m_weights.size(); i++) {
				//Write the weights
				data_file << m_weights[i].rows() << '\n' << m_weights[i].cols() << '\n';
				for (size_t row = 0; row < m_weights[i].rows(); row++)
					for (size_t col = 0; col < m_weights[i].cols(); col++)
						data_file << m_weights[i](row, col) << '\n';
				//Write the biases
				data_file << m_biases[i].rows() << '\n';
				for (size_t row = 0; row < m_biases[i].rows(); row++)
					data_file << m_biases[i](row) << '\n';
			}

			data_file.close();
		}

		inline void save_to_file() const{
			save_to_file(m_filename);
		}

	private:
		size_t m_num_layers = 0;
		std::vector<size_t> m_layer_sizes;
		std::vector<Eigen::MatrixXf> m_weights;
		std::vector<Eigen::VectorXf> m_biases;
		std::vector<Eigen::VectorXf> m_weighted_inputs;
		std::vector<Eigen::VectorXf> m_activations;
		std::vector<Eigen::VectorXf> m_activations_derivative;
		std::string m_filename;

		std::function<float(float)> activation_function = [](float x) {
			return cos(x); 
		};

		std::function<float(float)> activation_function_derivative = [](float x) {
			return -sin(x);
		};

		void reset_weights()
		{
			for (size_t i = 0; i < m_weights.size(); i++) {
				m_weights[i].setRandom();
				m_biases[i].setZero();
			}		
		}
		
    };
}

int main()
{
	srand((unsigned int)(time(NULL)));

	//XOR test
	std::vector<size_t> layer_sizes = { 2,5,1 };
	size_t TRAINING_DATA_SIZE = 200;
	std::vector<Eigen::VectorXf> training_data_inputs;
	std::vector<Eigen::VectorXf> training_data_expected_outputs;
	for (size_t step = 0; step < TRAINING_DATA_SIZE; step++) 
	{
		int x = rand() % 2;
		int y = rand() % 2;
		int z = x ^ y;
		std::cout << x << " " << y << " " << z << "\n";
		Eigen::VectorXf inputs(2);
		inputs << (float)x, (float)y;
		Eigen::VectorXf expected_outputs(1);
		expected_outputs << (float)z;

		training_data_inputs.push_back(inputs);
		training_data_expected_outputs.push_back(expected_outputs);
	}

	NeuralNetwork::NeuralNetwork nn(layer_sizes,"test_xor");
	//nn.train_debug(training_data_inputs, training_data_expected_outputs, 10000, 10, 0.01f);
	nn.train_until_cost_threshhold(training_data_inputs, training_data_expected_outputs, 0.01f, 10, 100, 0.01f);

	for (size_t i = 0; i < TRAINING_DATA_SIZE; i++) {
		Eigen::VectorXf outputs = nn.calculate_outputs(training_data_inputs[i]);
		std::cout << training_data_inputs[i](0) << " " << training_data_inputs[i](1) << " " << training_data_expected_outputs[i](0) << " " << outputs(0) << "\n";
	}
}
