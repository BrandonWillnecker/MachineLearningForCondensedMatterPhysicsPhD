#pragma once
#include <filesystem>
#include <iostream>
#include <fstream>
#include <cstring>
#include <string>
#include <sstream>
#include <format>
#include <chrono>
#include <vector>
#include <span>
#include <algorithm>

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

    void next_ufloat_vec(std::vector<float>& vec) {
        for (uint32_t i = 0; i < vec.size(); i++) {
            m_seed = pcg_hash(m_seed);
            vec[i] = m_seed / (float)UINT32_MAX;
        }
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

inline bool is_valid_filename(const std::string& filename) {
    if (filename.empty()) return false;
    std::filesystem::path p(filename);
    std::filesystem::path dir = p.parent_path().empty() ? "." : p.parent_path();
    auto perms = std::filesystem::status(dir).permissions();
    return (perms & std::filesystem::perms::owner_write) != std::filesystem::perms::none;
}

struct vecf {
private:
    float* m_data = nullptr;
    uint32_t m_size = 0;

public:
    vecf() :
        m_size(0), m_data(nullptr)
    {}

    vecf(uint32_t size) : m_size(size)
    {
        if (m_size > 0) {
            m_data = new float[m_size];
            std::memset(m_data, 0, m_size * sizeof(float));
        }
    }

    vecf(const float* data, uint32_t size) : m_size(size)
    {
        if (size > 0 && data) {
            m_data = new float[m_size];
            std::memcpy(m_data, data, m_size * sizeof(float));
        }
    }

    vecf(const std::initializer_list<float>& init_list) :
        vecf(init_list.begin(), (uint32_t)init_list.size())
    {
    }

    vecf(const std::span<const float>& init_span) :
        vecf(init_span.data(), (uint32_t)init_span.size())
    {
    }

    vecf(const vecf& other) : m_size(other.m_size)
    {
        float* new_data = nullptr;
        if (other.m_size > 0) {
            new_data = new float[other.m_size];
            std::memcpy(new_data, other.m_data, other.m_size * sizeof(float));
        }
        m_data = new_data;
        m_size = other.m_size;
    }

    vecf(vecf&& other) noexcept : m_data(other.m_data), m_size(other.m_size) {
        other.m_data = nullptr;
        other.m_size = 0;
    }


    ~vecf() {
        delete[] m_data;
        m_size = 0;
    }


    vecf& operator=(const vecf& other) {
        if (this != &other) {
            vecf temp(other);
            std::swap(m_data, temp.m_data);
            std::swap(m_size, temp.m_size);
        }
        return *this;
    }

    vecf& operator=(vecf&& other) noexcept {
        if (this != &other) {
            delete[] m_data;
            m_data = other.m_data;
            m_size = other.m_size;
            other.m_data = nullptr;
            other.m_size = 0;
        }
        return *this;
    }

    const float& operator[](uint32_t index) const {
        return m_data[index];
    }

    float& operator[](uint32_t index) { //non-const
        return m_data[index];
    }

    const float* data() const {
        return m_data;
    }

    float* data() { //non-const
        return m_data;
    }

    uint32_t size() const {
        return m_size;
    }

    std::string str() const {
        std::stringstream s;
        s << '[';
        for (uint32_t i = 0; i < m_size; i++)
            s << std::format("{:.3f}", m_data[i]) << ' ';
        s << ']';
        return s.str();
    }
};

struct TrainingInfo {
    std::vector<vecf>* inputs = nullptr;
    std::vector<vecf>* expected_outputs = nullptr;
    uint32_t batch_size = 1;
    uint32_t epochs = 1;
    float learning_rate = 0.01f;
};

struct Layer{
    uint32_t inputs_size = 0;
    uint32_t outputs_size = 0;
    float* inputs_ptr = nullptr;
    float* weights_ptr = nullptr;
    float* biases_ptr = nullptr;
    float* outputs_ptr = nullptr;  
};

struct BackpropLayer {
    float* outputs_grad_ptr = nullptr;
    float* biases_grad_ptr = nullptr;
    float* weights_grad_ptr = nullptr;
    float* delta_ptr = nullptr;
};

class NeuralNetwork {
private:
    std::string m_filename;
    std::vector<uint32_t> m_layer_sizes;
    std::vector<Layer> m_layers;
    std::vector<BackpropLayer> m_backprop_layers;
    std::vector<float> m_mem_arena;
    std::vector<float> m_mem_arena_backprop;

    void m_activation(uint32_t layer_index) {
        auto& [inputs_size, outputs_size, inputs, weights, biases, outputs] = m_layers[layer_index];
        uint32_t weights_index = 0;
        std::memcpy(outputs, biases, outputs_size * sizeof(float));
        for (uint32_t i = 0; i < outputs_size; i++) {
            for (uint32_t j = 0; j < inputs_size; j++) {
                outputs[i] += weights[weights_index++] * inputs[j];
            }
            outputs[i] = tanhf(outputs[i]);
        }
    }

    void m_activation_with_grads(uint32_t layer_index) {
        auto& [inputs_size, outputs_size, inputs, weights, biases, outputs] = m_layers[layer_index];
        float* outputs_grad = m_backprop_layers[layer_index].outputs_grad_ptr;

        uint32_t weights_index = 0;

        std::memcpy(outputs, biases, outputs_size * sizeof(float));
        for (uint32_t i = 0; i < outputs_size; i++) {
            for (uint32_t j = 0; j < inputs_size; j++) {
                outputs[i] += weights[weights_index++] * inputs[j];
            }
            float t = tanhf(outputs[i]);
            outputs[i] = t;
            outputs_grad[i] = 1.0f - t * t;
        }
    }

    void m_feedforward_with_grads(const vecf& input, vecf& output) {
        std::memcpy(m_mem_arena.data(), input.data(), input.size() * sizeof(float));
        for (uint32_t layer_index = 0; layer_index < m_layer_sizes.size() - 1; layer_index++) {
            m_activation_with_grads(layer_index);
        }
        std::memcpy(output.data(), m_layers.back().outputs_ptr, output.size() * sizeof(float));
    }

    void m_build_mem_regions() {
        m_layers.clear();
        m_backprop_layers.clear();

        m_layers.reserve(m_layer_sizes.size());
        m_backprop_layers.reserve(m_layer_sizes.size());

        //Calculate arena sizes
        uint32_t mem_arena_size = 0;
        uint32_t mem_arena_backprop_size = 0;

        for (uint32_t i = 0; i < m_layer_sizes.size() - 1; i++) {
            uint32_t inputs_size = m_layer_sizes[i];
            uint32_t outputs_size = m_layer_sizes[i+1];
            
            mem_arena_size += inputs_size;                //Inputs
            mem_arena_size += outputs_size;               //Biases
            mem_arena_size += outputs_size * inputs_size; //Weights
            //Outputs = next inputs;

            mem_arena_backprop_size += outputs_size; //outputs grad
            mem_arena_backprop_size += outputs_size; //biases grad
            mem_arena_backprop_size += outputs_size * inputs_size; //Weights grad
            mem_arena_backprop_size += outputs_size; //Delta
        }
        mem_arena_size += m_layer_sizes.back(); //Final outputs

        //Init ptrs
        m_mem_arena.resize(mem_arena_size, 0.0f);
        m_mem_arena_backprop.resize(mem_arena_backprop_size, 0.0f);

        float* mem_ptr = m_mem_arena.data();
        float* mem_backprop_ptr = m_mem_arena_backprop.data();

        for (uint32_t i = 0; i < m_layer_sizes.size() - 1; i++) {
            uint32_t inputs_size = m_layer_sizes[i];
            uint32_t outputs_size = m_layer_sizes[i + 1];

            float* inputs_ptr = mem_ptr; mem_ptr += inputs_size;
            float* biases_ptr = mem_ptr; mem_ptr += outputs_size;
            float* weights_ptr = mem_ptr; mem_ptr += outputs_size * inputs_size;
            float* outputs_ptr = mem_ptr;  if (i == m_layer_sizes.size() - 2) mem_ptr += outputs_size;

            m_layers.push_back({ 
                .inputs_size = inputs_size,
                .outputs_size = outputs_size,
                .inputs_ptr = inputs_ptr,
                .weights_ptr = weights_ptr,
                .biases_ptr = biases_ptr,   
                .outputs_ptr = outputs_ptr 
            });

            float* outputs_grad_ptr = mem_backprop_ptr; mem_backprop_ptr += outputs_size;
            float* biases_grad_ptr = mem_backprop_ptr; mem_backprop_ptr += outputs_size;
            float* weights_grad_ptr = mem_backprop_ptr; mem_backprop_ptr += outputs_size * inputs_size;
            float* delta_ptr = mem_backprop_ptr; mem_backprop_ptr += outputs_size;

            m_backprop_layers.push_back({
                .outputs_grad_ptr = outputs_grad_ptr,
                .biases_grad_ptr = biases_grad_ptr,
                .weights_grad_ptr = weights_grad_ptr,
                .delta_ptr = delta_ptr
            });

        }
    }


public:
    NeuralNetwork(const std::string& filename, const std::span<const uint32_t>& layer_sizes) :
        m_filename(filename), m_layer_sizes(layer_sizes.begin(), layer_sizes.end())
    {
        if (!is_valid_filename(filename + ".BIN")) {
            std::cerr << std::format("Invalid filename - {}.BIN\n", filename);
            exit(-1);
        }

        if (layer_sizes.size() < 2) {
            std::cerr << std::format("Need atleast two layers (input, output). Only {} provided\n", layer_sizes.size());
            exit(-1);
        }

        //Build mem arena regions
        m_build_mem_regions();

        //Init weights and biases
        Random random;

        for (uint32_t i = 0; i < m_layer_sizes.size() - 1; i++) {
            auto& [inputs_size, outputs_size, inputs, weights, biases, outputs] = m_layers[i];
            
            float std_dev = 1.0f / sqrtf((float)inputs_size);

            for (uint32_t j = 0; j < outputs_size; j++)
                biases[j] = random.next_clamped_cauchy_dist() * std_dev;

            for (uint32_t j = 0; j < outputs_size * inputs_size; j++)
                weights[j] = random.next_clamped_cauchy_dist() * std_dev;
        }
    }

    NeuralNetwork(const std::string& filename, std::initializer_list<uint32_t> layer_sizes) :
        NeuralNetwork(filename, std::span<const uint32_t>(layer_sizes.begin(), layer_sizes.end()))
    {
    }

    NeuralNetwork(const std::string& filename) :
        m_filename(filename)
    {
        std::ifstream file(filename + ".BIN", std::ios::binary);

        if (file) {
            //Number of Layers
            uint32_t layer_sizes_size = 0;
            file.read((char*)(&layer_sizes_size), sizeof(uint32_t));
            if (file.fail()) {
                std::cerr << std::format("Unable to read from {}.BIN", filename);
                exit(-1);
            }
            m_layer_sizes.resize(layer_sizes_size);

            //Layers
            file.read((char*)m_layer_sizes.data(), m_layer_sizes.size() * sizeof(uint32_t));
            if (file.fail()) {
                std::cerr << std::format("Unable to read from {}.BIN", filename);
                exit(-1);
            }

            //Mem arena
            m_build_mem_regions();

            file.read((char*)m_mem_arena.data(), m_mem_arena.size() * sizeof(float));
            if (file.fail()) {
                std::cerr << std::format("Unable to read from {}.BIN", filename);
                exit(-1);
            }

            file.close();
        }
        else {
            std::cerr << std::format("Unable to open file - {}.BIN\n", m_filename);
            exit(-1);
        }

    }

    void feedforward(const vecf& input, vecf& output) {
        std::memcpy(m_mem_arena.data(), input.data(), input.size() * sizeof(float));
        for (uint32_t layer_index = 0; layer_index < m_layer_sizes.size() - 1; layer_index++) {
            m_activation(layer_index);
        }
        std::memcpy(output.data(), m_layers.back().outputs_ptr, output.size() * sizeof(float));
    }

	void feedforward_from_layer(uint32_t layer_index, const vecf& input, vecf& output){
		auto& [inputs_size, outputs_size, inputs, weights, biases, outputs] = m_layers[layer_index];
		std::memcpy(inputs, input.data(), input.size() * sizeof(float));
		for (; layer_index < m_layer_sizes.size() - 1; layer_index++) {
            m_activation(layer_index);
        }
		std::memcpy(output.data(), m_layers.back().outputs_ptr, output.size() * sizeof(float));
	}
	
    void train(const TrainingInfo& training_info) {
        // Safety verification
        if (training_info.inputs->size() != training_info.expected_outputs->size()) {
            std::cerr << std::format("Inputs vector size, {}, should match expected outputs vector size, {}\n",
                training_info.inputs->size(), training_info.expected_outputs->size());
            exit(-1);
        }
        if (training_info.batch_size == 0) {
            std::cerr << "Batch size has been set to zero!\n";
            exit(-1);
        }

        Random random;
        std::vector<uint32_t> indices(training_info.inputs->size(), 0);
        for (uint32_t index = 0; index < indices.size(); index++) indices[index] = index;

        uint32_t batch_size = training_info.batch_size;
        while (training_info.inputs->size() % batch_size != 0) batch_size++;

        float learning_rate = training_info.learning_rate / batch_size;
        vecf output(m_layer_sizes.back());
        float duration = 0.0f;

        for (uint32_t epoch_count = 1; epoch_count <= training_info.epochs; epoch_count++) {
            float cost = 0.0f;
            {
                Timer timer(&duration);
                random.shuffle(indices);

                // Process every mini-batch
                for (uint32_t batch_index = 0; batch_index < training_info.inputs->size(); batch_index += batch_size) {
                    // Reset gradients for the current mini-batch
                    std::memset(m_mem_arena_backprop.data(), 0, m_mem_arena_backprop.size() * sizeof(float));

                    // Accumulate gradients over the mini-batch
                    for (uint32_t mini_batch_index = batch_index; mini_batch_index < batch_index + batch_size; mini_batch_index++) {
                        uint32_t rand_index = indices[mini_batch_index];

                        //Forward Pass
                        m_feedforward_with_grads((*training_info.inputs)[rand_index], output);
                        const vecf& expected_output = (*training_info.expected_outputs)[rand_index];

                        //Backward Pass - Output Layer
                        int L = static_cast<int>(m_layers.size()) - 1;
                        {
                            auto& [outputs_grad, biases_grad, weights_grad, delta] = m_backprop_layers[L];
                            auto& [inputs_size, outputs_size, inputs, weights, biases, outputs] = m_layers[L];

                            for (uint32_t i = 0; i < outputs_size; i++) {
                                float cost_grad = output[i] - expected_output[i];
                                cost += 0.5f * cost_grad * cost_grad;

                                delta[i] = cost_grad * outputs_grad[i];
                                biases_grad[i] += delta[i];

                                uint32_t row_offset = i * inputs_size;
                                for (uint32_t j = 0; j < inputs_size; j++) {
                                    weights_grad[row_offset + j] += inputs[j] * delta[i];
                                }
                            }
                        }

                        //Backward Pass - Hidden Layers
                        for (int layer_index = L - 1; layer_index >= 0; layer_index--) {
                            auto& [outputs_grad, biases_grad, weights_grad, delta] = m_backprop_layers[layer_index];
                            auto& [inputs_size, outputs_size, inputs, weights, biases, outputs] = m_layers[layer_index];

                            float* next_weights = m_layers[layer_index + 1].weights_ptr;
                            float* next_delta = m_backprop_layers[layer_index + 1].delta_ptr;
                            uint32_t next_layer_outputs_size = m_layers[layer_index + 1].outputs_size;

                            //Delta
                            for (uint32_t i = 0; i < outputs_size; i++) {
                                float err_sum = 0.0f;
                                for (uint32_t k = 0; k < next_layer_outputs_size; k++) {
                                    err_sum += next_weights[k * outputs_size + i] * next_delta[k];
                                }
                                float current_delta = err_sum * outputs_grad[i];
                                delta[i] = current_delta;
                                biases_grad[i] += current_delta;
                                uint32_t row_offset = i * inputs_size;
                                for (uint32_t j = 0; j < inputs_size; j++) {
                                    weights_grad[row_offset + j] += inputs[j] * current_delta;
                                }
                            }
                        }
                    } // End of mini-batch accumulation

                    //Gradient Descent Optimization Step
                    for (uint32_t i = 0; i < m_layer_sizes.size() - 1; i++) {
                        auto& [inputs_size, outputs_size, inputs, weights, biases, outputs] = m_layers[i];
                        auto& [outputs_grad, biases_grad, weights_grad, delta] = m_backprop_layers[i];

                        for (uint32_t w = 0; w < outputs_size * inputs_size; w++) {
                            weights[w] -= learning_rate * weights_grad[w];
                        }
                        for (uint32_t b = 0; b < outputs_size; b++) {
                            biases[b] -= learning_rate * biases_grad[b];
                        }
                    }
                }
            }
            std::cout << std::format("Epoch {}/{} with cost {} in {}ms\n", epoch_count, training_info.epochs, cost, duration);
        }
    }

    void save_to_file() const {
        std::ofstream file(m_filename + ".BIN", std::ios::binary);
        if (file) {
            //Number of Layers
            uint32_t layer_sizes_size = (uint32_t)m_layer_sizes.size();
            file.write((const char*)(&layer_sizes_size), sizeof(uint32_t));
            //Layers
            file.write((const char*)m_layer_sizes.data(), m_layer_sizes.size() * sizeof(uint32_t));
            //Mem arena
            file.write((const char*)m_mem_arena.data(), m_mem_arena.size() * sizeof(float));
            file.close();
        }
        else {
            std::cerr << std::format("Unable to open file - {}.BIN\n", m_filename);
            exit(-1);
        }
    }

	vecf activation(uint32_t layer_index){
		auto& [inputs_size, outputs_size, inputs, weights, biases, outputs] = m_layers[layer_index];
		vecf activation(outputs_size);
        std::memcpy(activation.data(),outputs,, outputs_size * sizeof(float));
		return activation;
	}
};