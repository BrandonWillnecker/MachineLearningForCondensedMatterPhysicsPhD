#include <iostream>
#include "NeuralNetwork.h"

int main()
{
    Random random;

    NeuralNetwork net("my_net", { 2,3,1 });

    std::vector<vecf> inputs;
    std::vector<vecf> expected_outputs;

    inputs.reserve(100);
    expected_outputs.reserve(100);

    for (uint32_t i = 0; i < 100; i++) {
        uint32_t x = random.next_uint() % 2;
        uint32_t y = random.next_uint() % 2;
        uint32_t z = x ^ y;
        inputs.push_back({ (float)x, (float)y });
        expected_outputs.push_back({ (float)z });
    }

    TrainingInfo info;
    info.learning_rate = 0.01f;
    info.batch_size = 5;
    info.epochs = 3000;
    info.inputs = &inputs;
    info.expected_outputs = &expected_outputs;

    net.train(info);


    for (uint32_t i = 0; i < 100; i++) {
        vecf input = { (float)(random.next_uint() % 2), (float)(random.next_uint() % 2) };
        vecf output(1);
        net.feedforward(input, output);
        std::cout << std::format("{} {} {}\n", input[0], input[1], output.str());
        
    }

}
