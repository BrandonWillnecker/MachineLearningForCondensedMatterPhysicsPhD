#pragma once
#include <cstring>
#include <cstdint>
#include <chrono>
#include <cassert>

struct Random
{
public:
	Random():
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

class Timer
{
public:
	Timer(double* duration) {
		this->duration = duration;
		start_time_point = std::chrono::high_resolution_clock::now();
	}

	~Timer() {
		stop();
	}

	void stop() {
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
