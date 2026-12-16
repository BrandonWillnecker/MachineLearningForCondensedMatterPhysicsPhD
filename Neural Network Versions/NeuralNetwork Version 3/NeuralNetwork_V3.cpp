#include "NeuralNetwork.h"


//A derived subclass of NeuralNetwork that includes mutate, crossover and fitness for use in the NEAT algorithm
class Chromosome : public NeuralNetwork
{
public:
	using NeuralNetwork::NeuralNetwork;

	//Non-Trivial mutate operator that makes one of five possible alterations to the Chromoome
	void mutate() {
		//(0) add new layer
		//(1) add node to existing layer
		//(2) remove a connection (weight) between existing nodes
		//(3) change an existing connection (weight)
		//(4) adjust a bias for an existing node

		uint32_t u = m_random.next_uint() % 5;
		switch (u)
		{
		case 0: //add a new layer
		{
			uint32_t layer_index = m_random.next_uint() % (num_layers() - 1);
			Layer* curr = input_layer();
			for (uint32_t i = 0; i < layer_index; i++) curr = curr->next;
			size_t inserted_layer_size = (curr->rows + curr->next->rows) / 2;
			Layer* inserted_layer = new Layer(inserted_layer_size, curr->rows, m_random);
			curr->next->weights = Matrix(curr->next->rows, inserted_layer_size, m_random);
			inserted_layer->prev = curr;
			inserted_layer->next = curr->next;
			curr->next = inserted_layer;
			break;
		}
		case 1: //add node to existing layer
		{
			uint32_t layer_index = 1 + m_random.next_uint() % (num_layers() - 2);
			Layer* curr = input_layer();
			for (uint32_t i = 0; i < layer_index; i++) curr = curr->next;
			curr->add_node();
			break;
		}
		case 2: //remove a connection(weight) between existing nodes
		{
			uint32_t layer_index = 1 + m_random.next_uint() % (num_layers() - 1);
			Layer* curr = input_layer();
			for (uint32_t i = 0; i < layer_index; i++) curr = curr->next;
			size_t row = m_random.next_uint() % curr->weights.rows; // to
			size_t col = m_random.next_uint() % curr->weights.cols; // from
			curr->weights.value(row, col) = 0.0f;
			break;
		}
		case 3:
		{
			uint32_t layer_index = 1 + m_random.next_uint() % (num_layers() - 1);
			Layer* curr = input_layer();
			for (uint32_t i = 0; i < layer_index; i++) curr = curr->next;
			size_t row = m_random.next_uint() % curr->weights.rows; // to
			size_t col = m_random.next_uint() % curr->weights.cols; // from
			curr->weights.value(row, col) += 0.01f * m_random.next_ufloat();
			break;
		}
		case 4:
		{
			uint32_t layer_index = 1 + m_random.next_uint() % (num_layers() - 1);
			Layer* curr = input_layer();
			for (uint32_t i = 0; i < layer_index; i++) curr = curr->next;
			size_t row = m_random.next_uint() % curr->biases.rows;
			curr->biases.values[row] += 0.01f * m_random.next_ufloat();
			break;
		}
		default:
			break;
		}

	}
	
	//Trivial crossover that takes the better of the two parents as the child
	static Chromosome crossover(const Chromosome& parent1, const Chromosome& parent2) {
		if (parent1.fitness > parent2.fitness) {
			return Chromosome(parent1);
		}
		return Chromosome(parent2);
	}

	void set_fitness() {
		//set the fitness based on some problem dependent conditions 
	}

public:
	float fitness = -FLT_MAX;
private:
	Random m_random;
};


int main()
{
	Random random;
	size_t N = 10000;

	std::vector<Vector> inputs;
	std::vector<Vector> outputs;

	inputs.reserve(N);
	outputs.reserve(N);

	for (size_t i = 0; i < N; i++) {
		uint32_t x = random.next_uint() % 2;
		uint32_t y = random.next_uint() % 2;
		Vector in = { (float)x,(float)y };
		Vector out = { (float)(x ^ y) };
		inputs.push_back(in);
		outputs.push_back(out);
	}

	NeuralNetwork::TrainingInfo train_info;
	train_info.inputs = &inputs;
	train_info.expected_outputs = &outputs;
	train_info.beta_1 = 0.25f;
	train_info.beta_2 = 0.25f;
	train_info.step_size = 0.1f;
	train_info.max_steps = 10000;

	std::vector<NeuralNetwork::Layer::LayerInfo> layers = { {2},{3},{1} };
	NeuralNetwork nn(layers, "test");

	nn.train_adam(train_info);

	nn.feedforward({ 0.0f,0.0f }).print();
	nn.feedforward({ 1.0f,1.0f }).print();
	nn.feedforward({ 0.0f,1.0f }).print();
	nn.feedforward({ 1.0f,0.0f }).print();	
}
