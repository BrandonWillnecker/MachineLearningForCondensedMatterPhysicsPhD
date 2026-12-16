// NEAT.cpp : This file contains the 'main' function. Program execution begins and ends there.
//

#include <iostream>
#include "NeuralNetwork.h"
#include <algorithm>

int main()
{
	//Set parameters for the Genetic Algorithm
	constexpr uint32_t GENERATION_SIZE = 1000; //Size of the population of candidate solutions
	constexpr uint32_t ELITISM_SIZE    = 10;   //Size of the sub-population that is moved to the next generation
	constexpr uint32_t MAX_GENERATIONS = 1000; //Maximum number of iterations for the Genetic Algorithm
	constexpr float    MUTATION_RATE   = 0.8f; //Rate of mutation applied from one generation to the next

	Random random;

	//Initialize the starting generation
	std::vector<NeuralNetwork> generation;
	generation.reserve(GENERATION_SIZE);
	for (uint32_t i = 0; i < GENERATION_SIZE; i++) {
		generation.emplace_back(NeuralNetwork());
	}

	//Repeat crossover and mutation 
	for (uint32_t gen_step = 0; gen_step < MAX_GENERATIONS; gen_step++) {

		//Set all fitness values used in the selection process
		for (NeuralNetwork& n : generation) n.set_fitness();

		//Sort the generation based on the fitness
		std::sort(generation.begin(), generation.end(),
			[](const NeuralNetwork& n1, const NeuralNetwork& n2) {
				return n1.fitness > n2.fitness;
			}
		);

		std::cout << generation[0].fitness << "\n";

		//Create an empty new generation
		std::vector<NeuralNetwork> new_generation;
		new_generation.reserve(GENERATION_SIZE);

		//Add the fittest individuals from the previous generation to the new generation
		for (uint32_t i = 0; i < ELITISM_SIZE; i++)
			new_generation.push_back(generation[i]);

		//Apply crossover and mutation to fill the new generation
		while (new_generation.size() < GENERATION_SIZE) {
			uint32_t parent1_index = random.next_uint() % GENERATION_SIZE;
			uint32_t parent2_index = random.next_uint() % GENERATION_SIZE;
			NeuralNetwork child = NeuralNetwork::crossover(generation[parent1_index], generation[parent2_index]);
			if (random.next_float() < MUTATION_RATE)
				child.mutate();
			new_generation.push_back(child);
		}
		generation = new_generation;	
	}
}
