#include <fstream>
#include <iostream>
#include <chrono>
#include <vector>
#include <cassert>

struct Random
{
public:
	Random() :
		m_seed((uint32_t)std::chrono::system_clock::now().time_since_epoch().count())
	{
	}
	Random(uint32_t seed) :
		m_seed(seed)
	{}

	float next_float() {
		m_seed = pcg_hash(m_seed);
		return (float)m_seed / (float)UINT32_MAX;
	}

	uint32_t next_uint() {
		m_seed = pcg_hash(m_seed);
		return m_seed;
	}

	void seed(uint32_t seed) {
		m_seed = seed;
	}

private:
	uint32_t m_seed = 0;

	uint32_t pcg_hash(uint32_t input) {
		uint32_t state = input * 747796405u + 2891336453u;
		uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
		return (word >> 22u) ^ word;
	}
};

struct Vector
{
public:
	Vector(uint32_t rows):
		rows(rows)
	{
		values = new float[rows];
		memset(values, 0, size());
	}
	
	Vector(uint32_t rows, Random& random):
		Vector(rows)
	{
		randomize(random);
	}

	Vector(const Vector& vec) :
		rows(vec.rows)
	{
		values = new float[rows];
		memcpy(values, vec.values, size());
	}

	Vector& operator =(const Vector& vec) {
		if (rows != vec.rows) {
			delete[] values;
			rows = vec.rows;
			values = new float[rows];
		}
		memcpy(values, vec.values,size());
		return *this;
	}

	~Vector() {
		delete[] values;
	}

	void randomize(Random& random) {
		for (uint32_t i = 0; i < rows; i++)
			values[i] = random.next_float();
	}

	void add_row() {
		rows++;
		float* values_new = new float[rows];
		memcpy(values_new, values, size());
		values_new[rows - 1] = 0.0f;

		delete[] values;
		values = values_new;
	}

public:
	uint32_t rows = 0;
	float* values = nullptr;

private:
	inline uint32_t size() const {
		return rows * sizeof(float);
	}
};

struct Matrix
{
public:
	Matrix(uint32_t rows, uint32_t cols) :
		rows(rows), cols(cols), values(new float[rows * cols])
	{
		std::memset(values, 0, size());
	}

	Matrix(uint32_t rows, uint32_t cols, Random& random) :
		Matrix(rows, cols)
	{
		randomize(random);
	}

	//Copy Constructor
	Matrix(const Matrix& matrix) :
		rows(matrix.rows), cols(matrix.cols), values(new float[rows*cols])
	{
		std::memcpy(values, matrix.values, size());
	}

	//Move constructor
	Matrix(Matrix&& other) noexcept
		: rows(other.rows), cols(other.cols), values(std::exchange(other.values,nullptr))
	{
	}

	//Copy Assignment
	Matrix& operator=(const Matrix& other) 
	{
		if (this == &other)
			return *this;
		Matrix temp(other);
		std::swap(values, temp.values);
		return *this;
	}

	//Move Assignment
	Matrix& operator=(Matrix&& other) noexcept
	{
		Matrix temp(std::move(other));
		std::swap(values, temp.values);
		return *this;
	}

	~Matrix()
	{
		delete[] values;
	}

	void print() const {
		uint32_t offset = 0;
		for (uint32_t row = 0; row < rows; row++) {
			for (uint32_t col = 0; col < cols; col++) {
				std::cout << values[offset + col] << ", ";
			}
			std::cout << "\n";
			offset += cols;
		}
	}

	void add_col() {
		add_col(cols - 1);
	}

	void add_row() {
		add_row(rows - 1);
	}

	void add_col(uint32_t insert_at) {
		float* values_new = new float[rows * cols + rows];
		for (uint32_t row = 0; row < rows; row++) {
			memcpy(values_new + row * (cols + 1), values + row * cols, (1+insert_at) * sizeof(float));
			values_new[row * (cols + 1) + insert_at] = 0.0f;
			memcpy(values_new + row * (cols + 1) + insert_at + 1, values + row * cols + insert_at, (cols - insert_at) * sizeof(float));
		}
		delete[] values;
		values = values_new;
		cols++;
	}

	void add_row(uint32_t insert_at) {
		float* values_new = new float[rows * cols + cols];
		memcpy(values_new, values, insert_at * cols * sizeof(float));
		memset(values_new + insert_at * cols, 0, cols * sizeof(float));
		for (uint32_t i = insert_at * cols; i < insert_at * cols + cols; i++) {
			values_new[i] = 0.0f;
		}
		memcpy(values_new + (insert_at + 1) * cols, values, (rows - insert_at) * cols * sizeof(float));
		delete[] values;
		values = values_new;
		rows++;
	}

	void randomize(Random& random) {
		for (uint32_t i = 0; i < rows*cols; i++)
			values[i] = random.next_float();
	}

	Matrix resize(uint32_t rows_new, uint32_t cols_new) const {
		Matrix matrix_resized(rows_new, cols_new);
		uint32_t rows_min = std::min(rows, rows_new);
		uint32_t cols_min = std::min(cols, cols_new);
		for (uint32_t row = 0; row < rows_min; row++) {
			for (uint32_t col = 0; col < cols_min; col++) {
				matrix_resized.values[row * cols_new + col] = values[row * cols + col];
			}
		}
		return matrix_resized;
	}

public:
	uint32_t rows = 0;
	uint32_t cols = 0;
	float* values = nullptr;

private:
	inline uint32_t size() const {
		return rows * cols * sizeof(float);
	}
};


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

#define SIGMOID(x) 1.0f / (1.0f + expf(-x))

#define RELU(x) (x < 0) ? 0.0f : x

#define PRELU(x,param) (x < 0) ? param * x : x

#define ELU(x,param) (x < 0) ? param * expf(x) - param : x

#define SOFT_PLUS(x) logf(1.0f + expf(x))

#define BINARY_STEP(x) (x < 0) ? 0.0f : 1.0f

#define SWISH(x) x/(1.0f + expf(-x))


class NeuralNetwork
{
public:
	NeuralNetwork(){}

	NeuralNetwork(uint32_t inputs_count, uint32_t outputs_count) :
		m_inputs_count(inputs_count), m_outputs_count(outputs_count)
	{
		uint32_t hidden_layer = (inputs_count + outputs_count) / 2;
		m_layer_sizes = { inputs_count,hidden_layer , outputs_count};
		m_weights = { Matrix(hidden_layer,inputs_count, random), Matrix(outputs_count,hidden_layer,random) };
		m_biases = { Vector(hidden_layer,random), Vector(outputs_count,random) };
		m_activation_functions = std::vector<ACTIVATION_FUNCTION>(m_layer_sizes.size()-1, ACTIVATION_FUNCTION::SIGMOID);
		m_activation_functions_params = std::vector<float>(m_layer_sizes.size() - 1, 1.0f);
	}

	Vector outputs(const Vector& inputs) {
		Vector outputs = activation(m_weights[0], inputs, m_biases[0],m_activation_functions[0], m_activation_functions_params[0]);
		for (int i = 1; i < m_weights.size(); i++) {
			outputs = activation(m_weights[i], outputs, m_biases[i], m_activation_functions[i], m_activation_functions_params[i]);
		}
		assert(outputs.rows == m_outputs_count);
		return outputs;
	}

	void mutate()
	{	
		uint32_t u = random.next_uint() % 3;
		if (u == 0)
		{
			//Add in a new layer
			uint32_t layer_index = random.next_uint() % m_layer_sizes.size();
			Matrix w(m_layer_sizes[layer_index], m_layer_sizes[layer_index], random);
			Vector b(m_layer_sizes[layer_index], random);
			m_weights.insert(m_weights.begin() + layer_index, w);
			m_biases.insert(m_biases.begin() + layer_index, b);
			m_layer_sizes.insert(m_layer_sizes.begin() + layer_index, m_layer_sizes[layer_index]);
		}
		else if (u == 1)
		{
			//Add in a node to end of layer
			uint32_t layer_index = 1 + random.next_uint() % (m_layer_sizes.size() - 2);
			m_weights[layer_index - 1].add_row();
			m_weights[layer_index].add_col();
			m_biases[layer_index - 1].add_row();
			m_layer_sizes[layer_index]++;
		}
		else if (u == 2)
		{
			//Change or add connection + bias
			uint32_t layer_index_w = random.next_uint() % m_weights.size();
			uint32_t index_w = random.next_uint() % m_weights[layer_index_w].rows * m_weights[layer_index_w].cols;
			m_weights[layer_index_w].values[index_w] += 2.0f * random.next_float() - 1.0f;
			uint32_t layer_index_b = random.next_uint() % m_biases.size();
			uint32_t row_b = random.next_uint() % m_biases[layer_index_b].rows;
			m_biases[layer_index_b].values[row_b] += 2.0f * random.next_float() - 1.0f;
		}
	}

	void print() const {
		for (uint32_t size : m_layer_sizes)
			std::cout << size << ", ";
		std::cout << "\n";
		for (const Matrix& m : m_weights)
			std::cout << m.rows << "x" << m.cols << ", ";
		std::cout << "\n";
		for (const Vector& v : m_biases)
			std::cout << v.rows << ", ";
		std::cout << "\n\n";
	}

	static NeuralNetwork crossover(const NeuralNetwork& parent1, const NeuralNetwork& parent2) {
		if (parent1.fitness > parent2.fitness)
			return parent1;
		return parent2;
	}

	static NeuralNetwork crossover(const NeuralNetwork& parent1, const NeuralNetwork& parent2)
	{
		uint32_t min_depth = std::min(parent1.m_layer_sizes.size(), parent2.m_layer_sizes.size());

		NeuralNetwork child;
		child.m_inputs_count = parent1.m_inputs_count;
		child.m_outputs_count = parent1.m_outputs_count;
		child.m_layer_sizes.reserve(min_depth);
		child.m_biases.reserve(min_depth - 1);
		child.m_weights.reserve(min_depth - 1);
		child.m_activation_functions.reserve(min_depth - 1);
		child.m_activation_functions_params.reserve(min_depth - 1);

		//Input Layer
		child.m_layer_sizes.push_back(child.m_inputs_count);
		//Hidden Layers
		for (uint32_t layer_index = 1; layer_index < min_depth - 1; layer_index++) {
			//Go through the hidden layers up to the smaller depth
			//Pick a parent to take connections
			//add layer and resize weights and biases
			// weights.cols = prev layer size
			// weights.rows = curr layer size
			// bias.rows = curr layer size

			const NeuralNetwork* parent = nullptr;
			if (child.random.next_uint() % 2 == 0)
				parent = &parent1;
			else
				parent = &parent2;

			child.m_layer_sizes.push_back(parent->m_layer_sizes[layer_index]);
			child.m_biases.push_back(parent->m_biases[layer_index - 1]);
			uint32_t cols = child.m_layer_sizes[layer_index - 1];
			uint32_t rows = child.m_layer_sizes[layer_index];
			child.m_weights.push_back(parent->m_weights[layer_index - 1].resize(rows, cols));
			child.m_activation_functions.push_back(parent->m_activation_functions[layer_index-1]);
			child.m_activation_functions_params.push_back(parent->m_activation_functions_params[layer_index-1]);
		}
		//Output Layer
		const NeuralNetwork* parent = nullptr;
		if (child.random.next_uint() % 2 == 0)
			parent = &parent1;
		else
			parent = &parent2;

		child.m_layer_sizes.push_back(child.m_outputs_count);
		child.m_biases.push_back(parent->m_biases[parent->m_biases.size() - 1]);
		uint32_t cols = child.m_outputs_count;
		uint32_t rows = child.m_layer_sizes[child.m_layer_sizes.size()-2];
		child.m_weights.push_back(parent->m_weights[parent->m_weights.size() - 1].resize(rows, cols));
		child.m_activation_functions.push_back(parent->m_activation_functions[parent->m_activation_functions.size()-1]);
		child.m_activation_functions_params.push_back(parent->m_activation_functions_params[parent->m_activation_functions_params.size()-1]);

		return child;
	}

	void set_fitness() {
		//User-Defined Fitness Function
	}

public:
	float fitness = -FLT_MAX;
private:
	Vector activation(const Matrix& weights, const Vector& inputs, const Vector& biases, ACTIVATION_FUNCTION activation_function, float activation_function_param)
	{
		assert(weights.cols == inputs.rows);
		if (weights.rows != biases.rows)
			__debugbreak();

		Vector outputs = biases;
		uint32_t index = 0;
		for (uint32_t row = 0; row < weights.rows; row++) {
			for (uint32_t col = 0; col < weights.cols; col++) {
				outputs.values[row] += weights.values[index] * inputs.values[col];
				index++;
			}
		}
		float param = activation_function_param;

		switch (activation_function)
		{
		case ACTIVATION_FUNCTION::ID:
		{
			break;
		}

		case ACTIVATION_FUNCTION::SIGMOID:
		{
			for (uint32_t row = 0; row < outputs.rows; row++) {
				outputs.values[row] = SIGMOID(outputs.values[row]);
			}
			break;
		}
		case ACTIVATION_FUNCTION::TANH:
		{
			for (uint32_t row = 0; row < outputs.rows; row++) {
				outputs.values[row] = tanhf(outputs.values[row]);
			}
			break;
		}
		case ACTIVATION_FUNCTION::RELU:
		{
			for (uint32_t row = 0; row < outputs.rows; row++) {
				outputs.values[row] = RELU(outputs.values[row]);
			}
			break;
		}
		case ACTIVATION_FUNCTION::ARCTAN:
		{
			for (uint32_t row = 0; row < outputs.rows; row++) {
				outputs.values[row] = atanf(outputs.values[row]);
			}
			break;
		}
		case ACTIVATION_FUNCTION::PRELU:
		{
			for (uint32_t row = 0; row < outputs.rows; row++) {
				outputs.values[row] = PRELU(outputs.values[row], param);
			}
			break;
		}
		case ACTIVATION_FUNCTION::ELU:
		{
			for (uint32_t row = 0; row < outputs.rows; row++) {
				outputs.values[row] = ELU(outputs.values[row], param);
			}
			break;
		}
		case ACTIVATION_FUNCTION::SOFT_PLUS:
		{
			for (uint32_t row = 0; row < outputs.rows; row++) {
				outputs.values[row] = SOFT_PLUS(outputs.values[row]);
			}
			break;
		}
		case ACTIVATION_FUNCTION::BINARY_STEP:
		{
			for (uint32_t row = 0; row < outputs.rows; row++) {
				outputs.values[row] = BINARY_STEP(outputs.values[row]);
			}
			break;
		}
		default:
			break;
		}

		return outputs;
	}

private:
	uint32_t m_inputs_count = 0;
	uint32_t m_outputs_count = 0;
	std::vector<uint32_t> m_layer_sizes;
	std::vector<Matrix> m_weights;
	std::vector<Vector> m_biases;
	std::vector<ACTIVATION_FUNCTION> m_activation_functions;
	std::vector<float> m_activation_functions_params;
	
	Random random;
};