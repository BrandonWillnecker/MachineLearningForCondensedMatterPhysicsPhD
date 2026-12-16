#pragma once

#include <vector>
#include <cstdint>
#include <cassert>
#include <chrono>
#include <string>
#include <sstream>

struct pt {
    float x = 0.0f;
    float y = 0.0f;
    bool is_flagged = false;
};

float get_r_sqr(pt p1, pt p2) {
    float dx = p1.x - p2.x;
    float dy = p1.y - p2.y;
    return dx * dx + dy * dy;
}

float get_r(pt p1, pt p2) {
    float dx = p1.x - p2.x;
    float dy = p1.y - p2.y;
    return sqrtf(dx * dx + dy * dy);
}

struct array2 {
private:
    std::vector<float> m_data;
    size_t m_size = 0;

public:
    array2(size_t size) : m_size(size) {
        m_data.resize(size * size, 0.0f);
    }

    float& operator()(size_t i, size_t j) {
        assert(i < m_size && j < m_size && "Index out of bounds!");
        return m_data[i * m_size + j];
    }

    const float& operator()(size_t i, size_t j) const {
        assert(i < m_size && j < m_size && "Index out of bounds!");
        return m_data[i * m_size + j];
    }

    size_t size() const { return m_size; }

    std::string str() const {
        std::stringstream ss;
        ss << "[";
        for (uint32_t i = 0; i < m_size; i++) {
            ss << "[";
            for (uint32_t j = 0; j < m_size; j++) {
                ss << m_data[i * m_size + j] << ",";
            }
            ss << "], ";
        }
        ss << "]";
        return ss.str();
    }
};

struct array4 {
private:
    std::vector<float> m_data;
    size_t m_size = 0;
    size_t m_size2 = 0;
    size_t m_size3 = 0;

public:
    array4(size_t size) : m_size(size) {
        m_size2 = size * size;
        m_size3 = m_size2 * size;
        m_data.resize(m_size2 * m_size2, 0.0f);
    }

    float& operator()(size_t i, size_t j, size_t k, size_t l) {
        assert(i < m_size && j < m_size && k < m_size && l < m_size && "Index out of bounds!");
        return m_data[i * m_size3 + j * m_size2 + k * m_size + l];
    }

    const float& operator()(size_t i, size_t j, size_t k, size_t l) const {
        assert(i < m_size && j < m_size && k < m_size && l < m_size && "Index out of bounds!");
        return m_data[i * m_size3 + j * m_size2 + k * m_size + l];
    }

    size_t size() const { return m_size; }
};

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
        *(m_duration) = std::chrono::duration<float, std::milli>(end_time_point - m_start_time_point).count();
    }
};
