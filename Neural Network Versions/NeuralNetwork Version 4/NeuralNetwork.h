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
        this->m_duration = duration;
        m_start_time_point = std::chrono::high_resolution_clock::now();
    }

    ~Timer() {
        m_stop();
    }

private:
    std::chrono::time_point<std::chrono::high_resolution_clock> m_start_time_point;
    float* m_duration;

    void m_stop() {
        using namespace std::chrono;
        auto end_time_point = high_resolution_clock::now();
        auto ms = duration_cast<milliseconds>(end_time_point - m_start_time_point);
        *(m_duration) = static_cast<float>(ms.count());
    }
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
        vecf(init_list.begin(),init_list.size())
    {}

    vecf(const std::span<const float>& init_span) :
        vecf(init_span.data(), init_span.size())
    {}

    vecf(const vecf& other) : m_size(other.m_size)
    {
        if (this != &other) {
            float* new_data = nullptr;
            if (other.m_size > 0) {
                new_data = new float[other.m_size];
                std::memcpy(new_data, other.m_data, other.m_size * sizeof(float));
            }
            m_data = new_data;
            m_size = other.m_size;
        }
    }

    vecf(vecf&& other) noexcept : m_data(other.m_data), m_size(other.m_size) {
        other.m_data = nullptr;
        other.m_size = 0;
    }


    ~vecf() {
        delete[] m_data;
        m_size = 0;
    }

    vecf& operator=(const vecf& other){
        if (other.m_data != m_data) {
            delete[] m_data;
            m_size = other.m_size;
            m_data = new float[m_size];
            std::memcpy(m_data, other.m_data, m_size * sizeof(float));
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
        for (uint32_t i = 0; i < m_size;i++)
            s << std::format("{:.3f}", m_data[i]) << ' ';
        s << ']';
        return s.str();
    }
};

struct TrainingInfo {
    std::vector<vecf>* inputs;
    std::vector<vecf>* expected_outputs;
    uint32_t batch_size = 1;
    uint32_t epochs = 1;
    float learning_rate = 0.01f;
};

class NeuralNetwork {
private:
    std::string m_filename;
    std::vector<uint32_t> m_layer_sizes;

    std::vector<uint32_t> m_activations_ptr_offsets;
    std::vector<uint32_t> m_biases_ptr_offsets;
    std::vector<uint32_t> m_weights_ptr_offsets;
    std::vector<float> m_mem_arena;

    std::vector<uint32_t> m_activations_grads_ptr_offsets;
    std::vector<uint32_t> m_biases_grads_ptr_offsets;
    std::vector<uint32_t> m_weights_grads_ptr_offsets;
    std::vector<uint32_t> m_deltas_ptr_offsets;
    std::vector<float> m_mem_arena_backprop;

    void m_activation(uint32_t layer_index) {
        float* inputs = m_mem_arena.data() + m_activations_ptr_offsets[layer_index - 1];
        float* outputs = m_mem_arena.data() + m_activations_ptr_offsets[layer_index];
        float* biases = m_mem_arena.data() + m_biases_ptr_offsets[layer_index - 1];
        float* weights = m_mem_arena.data() + m_weights_ptr_offsets[layer_index - 1];

        uint32_t rows = m_layer_sizes[layer_index];
        uint32_t cols = m_layer_sizes[layer_index - 1];
        uint32_t weights_index = 0;

        std::memcpy(outputs, biases, rows *sizeof(float));

        for (uint32_t row = 0; row < rows; row++) {
            for (uint32_t col = 0; col < cols; col++) {
                outputs[row] += weights[weights_index++] * inputs[col];
            }
            outputs[row] = tanhf(outputs[row]);
        }
    }

    void m_activation_with_grads(uint32_t layer_index) {
        float* inputs = m_mem_arena.data() + m_activations_ptr_offsets[layer_index - 1];
        float* outputs = m_mem_arena.data() + m_activations_ptr_offsets[layer_index];
        float* outputs_grads = m_mem_arena_backprop.data() + m_activations_grads_ptr_offsets[layer_index];
        float* biases = m_mem_arena.data() + m_biases_ptr_offsets[layer_index - 1];
        float* weights = m_mem_arena.data() + m_weights_ptr_offsets[layer_index - 1];

        uint32_t rows = m_layer_sizes[layer_index];
        uint32_t cols = m_layer_sizes[layer_index - 1];
        uint32_t weights_index = 0;

        std::memcpy(outputs, biases, rows * sizeof(float));

        for (uint32_t row = 0; row < rows; row++) {
            for (uint32_t col = 0; col < cols; col++) {
                outputs[row] += weights[weights_index++] * inputs[col];
            }
            float t = tanhf(outputs[row]);
            outputs[row] = t;
            outputs_grads[row] = 1.0f - t * t;
        }
    }

    void m_feedforward_with_grads(const vecf& input, vecf& output) {
        if (input.size() != m_layer_sizes.front()) {
            std::cerr << std::format("Invalid inputs size. Expected {} and received {}\n", m_layer_sizes.front(), input.size());
            exit(-1);
        }
        if (output.size() != m_layer_sizes.back()) {
            std::cerr << std::format("Invalid outputs size. Expected {} and received {}\n", m_layer_sizes.back(), output.size());
            exit(-1);
        }

        std::memcpy(m_mem_arena.data(), input.data(), input.size() * sizeof(float));

        for (uint32_t layer_index = 1; layer_index < m_layer_sizes.size(); layer_index++) {
            m_activation_with_grads(layer_index);
        }

        std::memcpy(output.data(), m_mem_arena.data() + m_activations_ptr_offsets.back(), output.size() * sizeof(float));
    }

    uint32_t m_build_mem_regions() {
        m_activations_ptr_offsets.clear();
        m_activations_ptr_offsets.reserve(m_layer_sizes.size());

        m_biases_ptr_offsets.clear();
        m_biases_ptr_offsets.reserve(m_layer_sizes.size() - 1);

        m_weights_ptr_offsets.clear();
        m_weights_ptr_offsets.reserve(m_layer_sizes.size() - 1);

        uint32_t mem_arena_size = 0;

        m_activations_ptr_offsets.push_back(mem_arena_size);
        mem_arena_size += m_layer_sizes[0]; //inputs

        for (uint32_t i = 1; i < m_layer_sizes.size(); i++) {
            uint32_t rows = m_layer_sizes[i];
            uint32_t cols = m_layer_sizes[i - 1];
            m_biases_ptr_offsets.push_back(mem_arena_size); //biases
            mem_arena_size += rows;
            m_weights_ptr_offsets.push_back(mem_arena_size); //weights
            mem_arena_size += rows * cols;
            m_activations_ptr_offsets.push_back(mem_arena_size); //outputs
            mem_arena_size += rows;
        }

        return mem_arena_size;
    }

    uint32_t m_build_mem_backprop_regions() {
        m_deltas_ptr_offsets.clear();
        m_deltas_ptr_offsets.reserve(m_layer_sizes.size());

        m_activations_grads_ptr_offsets.clear();
        m_activations_grads_ptr_offsets.reserve(m_layer_sizes.size());

        m_weights_grads_ptr_offsets.clear();
        m_weights_grads_ptr_offsets.reserve(m_layer_sizes.size() - 1);

        m_biases_grads_ptr_offsets.clear();
        m_biases_grads_ptr_offsets.reserve(m_layer_sizes.size() - 1);

        uint32_t mem_arena_size = 0;

        m_activations_grads_ptr_offsets.push_back(mem_arena_size);//inputs grads
        mem_arena_size += m_layer_sizes[0];
        m_deltas_ptr_offsets.push_back(mem_arena_size); //deltas
        mem_arena_size += m_layer_sizes[0];

        for (uint32_t i = 1; i < m_layer_sizes.size(); i++) {
            uint32_t rows = m_layer_sizes[i];
            uint32_t cols = m_layer_sizes[i - 1];

            m_biases_grads_ptr_offsets.push_back(mem_arena_size); //biases grads
            mem_arena_size += rows;
            m_weights_grads_ptr_offsets.push_back(mem_arena_size); //weights grads
            mem_arena_size += rows * cols;
            m_activations_grads_ptr_offsets.push_back(mem_arena_size); //output grads
            mem_arena_size += rows;
            m_deltas_ptr_offsets.push_back(mem_arena_size); //deltas
            mem_arena_size += rows;
        }

        return mem_arena_size;
    }

public:
    NeuralNetwork(const std::string& filename, const std::span<const uint32_t>& layer_sizes):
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
        uint32_t mem_arena_size = m_build_mem_regions();

        //Init weights and biases
        Random random;
        m_mem_arena.resize(mem_arena_size, 0.0f);
        for (uint32_t i = 0; i < m_layer_sizes.size() - 1; i++) {
            float* biases = m_mem_arena.data() + m_biases_ptr_offsets[i];
            float* weights = m_mem_arena.data() + m_weights_ptr_offsets[i];

            uint32_t rows = m_layer_sizes[i+1];
            uint32_t cols = m_layer_sizes[i];

            float std_dev = 1.0f / sqrtf((float)cols);

            for (uint32_t j = 0; j < rows; j++)
                biases[j] = random.next_clamped_cauchy_dist() * std_dev;
            for (uint32_t j = 0; j < rows * cols; j++)
                weights[j] = random.next_clamped_cauchy_dist() * std_dev;
        }
    }

    NeuralNetwork(const std::string& filename, std::initializer_list<uint32_t> layer_sizes) :
        NeuralNetwork(filename, std::span<const uint32_t>(layer_sizes.begin(), layer_sizes.end()))
    {}

    NeuralNetwork(const std::string& filename):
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
            uint32_t mem_arena_size = m_build_mem_regions();
            m_mem_arena.resize(mem_arena_size); 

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
        if (input.size() != m_layer_sizes.front()) {
            std::cerr << std::format("Invalid inputs size. Expected {} and received {}\n", m_layer_sizes.front(), input.size());
            exit(-1);
        }
        if (output.size() != m_layer_sizes.back()) {
            std::cerr << std::format("Invalid outputs size. Expected {} and received {}\n", m_layer_sizes.back(), output.size());
            exit(-1);
        }

        std::memcpy(m_mem_arena.data(), input.data(), input.size() * sizeof(float));

        for (uint32_t layer_index = 1; layer_index < m_layer_sizes.size(); layer_index++) {
            m_activation(layer_index);
        }

        std::memcpy(output.data(), m_mem_arena.data() + m_activations_ptr_offsets.back(), output.size() * sizeof(float));     
    }

    void train(const TrainingInfo& training_info) {
        //Error catch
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

        uint32_t mem_arena_backprop_size = m_build_mem_backprop_regions();
        m_mem_arena_backprop.resize(mem_arena_backprop_size, 0.0f);

        std::vector<uint32_t> indices(training_info.inputs->size(),0);
        for (uint32_t index = 0; index < indices.size(); index++) indices[index] = index;

        uint32_t batch_size = training_info.batch_size;
        while (training_info.inputs->size() % batch_size != 0) batch_size++;

        float learning_rate = training_info.learning_rate / batch_size;

        vecf output(m_layer_sizes.back());

        float duration = 0.0f;

        for (uint32_t epoch_count = 1; epoch_count < training_info.epochs + 1; epoch_count++) {
            float cost = 0.0f;
            {
                Timer timer(&duration);
                //Shuffle Indecies
                random.shuffle(indices);

                float* prev_activations = nullptr;
                float* activations_grads = nullptr;
                float* weights = nullptr;
                float* biases = nullptr;
                float* biases_grads = nullptr;
                float* weights_grads = nullptr;
                float* delta = nullptr;
                float* delta_next = nullptr;

                //Go through each batch and update weights and biases
                for (uint32_t batch_index = 0; batch_index < training_info.inputs->size(); batch_index += batch_size) {
                    //Clear memory
                    std::memset(m_mem_arena_backprop.data(), 0, m_mem_arena_backprop.size() * sizeof(float));

                    //Get gradients
                    for (uint32_t mini_batch_index = batch_index; mini_batch_index < batch_index + batch_size; mini_batch_index++) {
                        uint32_t rand_index = indices[mini_batch_index];
                        m_feedforward_with_grads((*training_info.inputs)[rand_index], output);
                        const vecf& expected_output = (*training_info.expected_outputs)[rand_index];

                        //Last layer delta
                        int L = m_layer_sizes.size() - 1;
                        biases_grads = m_mem_arena_backprop.data() + m_biases_grads_ptr_offsets[L - 1];
                        weights_grads = m_mem_arena_backprop.data() + m_weights_grads_ptr_offsets[L - 1];
                        activations_grads = m_mem_arena_backprop.data() + m_activations_grads_ptr_offsets[L];
                        prev_activations = m_mem_arena.data() + m_activations_ptr_offsets[L - 1];
                        delta = m_mem_arena_backprop.data() + m_deltas_ptr_offsets[L];

                        uint32_t curr_layer_size = m_layer_sizes[L];
                        uint32_t prev_layer_size = m_layer_sizes[L - 1];

                        for (uint32_t i = 0; i < curr_layer_size; i++) {
                            float cost_grad = output[i] - expected_output[i];
                            delta[i] = cost_grad * activations_grads[i];
                            biases_grads[i] += delta[i];
                            cost += 0.5f * cost_grad * cost_grad;

                            uint32_t row_offset = i * prev_layer_size;
                            for (uint32_t j = 0; j < prev_layer_size; j++) {
                                weights_grads[row_offset + j] += prev_activations[j] * delta[i];
                            }
                        }

                        delta_next = delta;

                        //Hidden layers delta
                        for (int layer_index = L - 1; layer_index > 0; layer_index--) {
                            biases_grads = m_mem_arena_backprop.data() + m_biases_grads_ptr_offsets[layer_index - 1];
                            weights_grads = m_mem_arena_backprop.data() + m_weights_grads_ptr_offsets[layer_index - 1];
                            activations_grads = m_mem_arena_backprop.data() + m_activations_grads_ptr_offsets[layer_index];
                            prev_activations = m_mem_arena.data() + m_activations_ptr_offsets[layer_index - 1];
                            weights = m_mem_arena.data() + m_weights_ptr_offsets[layer_index];
                            delta = m_mem_arena_backprop.data() + m_deltas_ptr_offsets[layer_index];

                            uint32_t curr_layer_size = m_layer_sizes[layer_index];
                            uint32_t next_layer_size = m_layer_sizes[layer_index + 1];
                            uint32_t prev_layer_size = m_layer_sizes[layer_index - 1];

                            for (uint32_t j = 0; j < curr_layer_size; j++) {
                                float err_sum = 0.0f;
                                for (uint32_t k = 0; k < next_layer_size; k++) {
                                    err_sum += weights[k * curr_layer_size + j] * delta_next[k];
                                }
                                delta[j] = err_sum * activations_grads[j];
                            }

                            for (uint32_t i = 0; i < curr_layer_size; i++) {
                                biases_grads[i] += delta[i];
                                uint32_t row_offset = i * prev_layer_size;
                                for (uint32_t j = 0; j < prev_layer_size; j++) {
                                    weights_grads[row_offset + j] += prev_activations[j] * delta[i];
                                }
                            }

                            delta_next = delta;
                        }
                    }//end of mini-batch gradient calculations


                    //Adjust weights and biases for each layer
                    for (uint32_t i = 0; i < m_layer_sizes.size() - 1; i++) {
                        biases_grads = m_mem_arena_backprop.data() + m_biases_grads_ptr_offsets[i];
                        weights_grads = m_mem_arena_backprop.data() + m_weights_grads_ptr_offsets[i];
                        biases = m_mem_arena.data() + m_biases_ptr_offsets[i];
                        weights = m_mem_arena.data() + m_weights_ptr_offsets[i];

                        uint32_t rows = m_layer_sizes[i + 1];
                        uint32_t cols = m_layer_sizes[i];

                        for (uint32_t w = 0; w < rows * cols; w++) {
                            weights[w] -= learning_rate * weights_grads[w];
                        }
                        for (uint32_t b = 0; b < rows; b++) {
                            biases[b] -= learning_rate * biases_grads[b];
                        }
                    }

                }
            }  
            //std::cout << std::format("Epoch {}/{} with cost {} in {}ms\n", epoch_count, training_info.epochs, cost, duration);
        }
    }

    void save_to_file() const {
        std::ofstream file(m_filename + ".BIN", std::ios::binary);
        if (file) {
            //Number of Layers
            uint32_t layer_sizes_size = m_layer_sizes.size();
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
};