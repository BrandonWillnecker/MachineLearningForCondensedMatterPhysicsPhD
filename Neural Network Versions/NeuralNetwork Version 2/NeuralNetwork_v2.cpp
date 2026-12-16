// NeuralNetwork_v2.cpp : This file contains the 'main' function. Program execution begins and ends there.
//

#include <iostream>
#include "NeuralNetwork.h"
#include "Utils.h"

int main()
{
	srand(std::chrono::system_clock::now().time_since_epoch().count());

	NeuralNetwork nn({ 2,2,1 }, "test");
	nn.set_activation_function(2, ACTIVATION_FUNCTION::SOFT_PLUS);

	std::vector<std::vector<float>> training_inputs;
	std::vector<std::vector<float>> training_outputs;

	for (int i = 0; i < 500; i++) {
		int a = rand() % 2;
		int b = rand() % 2;
		int c = a ^ b;
		
		std::vector<float> inputs = { (float)a,(float)b };
		std::vector<float> outputs = { (float)(c) };
		//std::cout << a << " " << b << " " << c << "\n";

		training_inputs.push_back(inputs);
		training_outputs.push_back(outputs);
	}
	//std::cin.get();

	TRAINING_INFO training_info;
	training_info.max_epochs = 1000000;
	training_info.batch_size = 100;
	training_info.epochs_per_save = 10000;
	training_info.min_cost_threshold = 0.001f;
	training_info.learning_rate = 1.5f;

	nn.train(training_inputs, training_outputs, training_info);

	for (size_t i = 0; i < training_inputs.size(); i++) {
		float a = training_inputs[i][0];
		float b = training_inputs[i][1];
		float c = nn.calculate_outputs(training_inputs[i])[0];
		std::cout << a << " " << b << " " << c << "\n";
	}

}
