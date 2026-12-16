#include <iostream>
#include <vector>
#include <chrono>
#include <cassert>
#include <queue>
#include <fstream>
#include <sstream>
#include <random>
#include <functional>
#include <algorithm>
#include <unordered_set>

constexpr float PI = 3.14159f;
constexpr float x_min = -4.0f;
constexpr float x_max = 4.0f;
constexpr float w = 1.0f;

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
	float next_float() {
		m_seed = pcg_hash(m_seed);
		return (float)m_seed / (float)UINT32_MAX;
	}

	//Generates a random float in [-1,1]
	float next_ufloat() {
		return 2.0f * next_float() - 1.0f;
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
		size_t size = arr.size();
		for (size_t i = 0; i < size; i++) {
			std::swap(arr[i], arr[next_uint() % size]);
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


namespace NEAT {

	uint32_t g_innovation_number = 0;

	enum class Activation : uint32_t {
		ID = 0,
		TANH,
		RELU,
		LEAKY_RELU,
		SIGMOID,
		ELU,
		SWISH
	};

	struct ActivationResults {
		float y = 0.0f;
		float dydx = 0.0f;
		float d2ydx2 = 0.0f;
	};

	ActivationResults apply_activation(Activation activation_function, float activation_function_param, float x) {
		float y = 0.0f;
		float dydx = 0.0f;
		float d2ydx2 = 0.0f;

		switch (activation_function) {
		case Activation::ID: {
			y = x;
			break;
		}
		case Activation::TANH: {
			y = tanh(x);
			dydx = 1.0f - y * y;
			d2ydx2 = -2.0f * y * dydx;
			break;
		}
		case Activation::RELU: {
			if (x > 0.0) {
				y = x;
				dydx = 1.0f;
				d2ydx2 = 0.0f;
			}
			break;
		}
		case Activation::LEAKY_RELU: {
			if (x < 0.0f) {
				y = 0.1f * x;
				dydx = 0.1f;
				d2ydx2 = 0.0f;
			}
			else {
				y = x;
				dydx = 1.0f;
				d2ydx2 = 0.0f;
			}
			break;
		}
		case Activation::SIGMOID: {
			y = 1.0f / (1.0f + expf(-x));
			dydx = y * (1.0f - y);
			d2ydx2 = dydx * (1.0f - 2.0f * y);
			break;
		}
		case Activation::ELU: {
			if (x < 0.0f) {
				y = activation_function_param * (expf(x) - 1);
				dydx = y + activation_function_param;
				d2ydx2 = dydx;
			}
			else {
				y = x;
				dydx = 1.0f;
				d2ydx2 = 0.0f;
			}
			break;
		}
		case Activation::SWISH: {
			float s = 1.0f / (1.0f + expf(-x));
			float s_p = s * (1.0f - s);
			y = x * s;
			dydx = s * (1.0f + x - s);
			d2ydx2 = s_p * (2.0f + x - 2.0f * y);
			break;
		}
		}
		return{ .y = y, .dydx = dydx, .d2ydx2 = d2ydx2 };
	}


	enum class Node_t : uint32_t { INPUT = 0, HIDDEN, OUTPUT };

	struct Node {
		Node_t type = Node_t::INPUT;
		uint32_t id = 0;
		uint32_t layer_index = 0;
		bool active = true;
		uint32_t innovation_number = 0;

		Activation activation_function = Activation::TANH;
		float activation_function_param = 1.0f;

		float bias = 0.0f;
		float weighted_sum = 0.0f;

		float value = 0.0f;
		float grad = 0.0f;
		float grad2 = 0.0f;
		float laplacian = 0.0f;

		std::vector<uint32_t> in_edges;
		std::vector<uint32_t> out_edges;

		Node() {}

		Node(Node_t type, uint32_t id, uint32_t layer_index, uint32_t innovation_number) :
			type(type), id(id), layer_index(layer_index), innovation_number(innovation_number)
		{
		}

		Node(std::istream& stream) {
			parse(stream);
		}

		Node(const std::string& str) {
			std::stringstream ss(str);
			parse(ss);
		}

		void parse(std::istream& stream) {
			uint32_t node_type = 2;
			stream >> node_type;
			type = (Node_t)(node_type);
			stream >> id;
			stream >> layer_index;
			stream >> active;
			stream >> innovation_number;

			uint32_t activation_func = 0;
			stream >> activation_func;
			activation_function = (Activation)(activation_func);
			stream >> activation_function_param;

			stream >> bias;

			uint32_t in_edges_count = 0;
			stream >> in_edges_count;
			in_edges.resize(in_edges_count);
			for (uint32_t i = 0; i < in_edges_count; i++) stream >> in_edges[i];

			uint32_t out_edges_count = 0;
			stream >> out_edges_count;
			out_edges.resize(out_edges_count);
			for (uint32_t i = 0; i < out_edges_count; i++) stream >> out_edges[i];
		}

		std::string str() const {
			std::stringstream ss;
			ss << std::to_string((uint32_t)type) << ' ';
			ss << std::to_string(id) << ' ';
			ss << std::to_string(layer_index) << ' ';
			ss << std::to_string((uint32_t)active) << ' ';
			ss << std::to_string(innovation_number) << ' ';
			ss << std::to_string((uint32_t)activation_function) << ' ';
			ss << std::to_string(activation_function_param) << ' ';
			ss << std::to_string(bias) << ' ';
			ss << std::to_string(in_edges.size()) << ' ';
			for (uint32_t edge_id : in_edges) ss << std::to_string(edge_id) << ' ';
			ss << std::to_string(out_edges.size()) << ' ';
			for (uint32_t edge_id : out_edges) ss << std::to_string(edge_id) << ' ';
			return ss.str();
		}
	};

	struct Edge {
		uint32_t from = 0;
		uint32_t to = 0;
		float weight = 0.0f;
		bool active = true;
		uint32_t innovation_number = 0;

		Edge(){}

		Edge(uint32_t from, uint32_t to, float weight, uint32_t innovation_number) :
			from(from), to(to), weight(weight), innovation_number(innovation_number)
		{}

		Edge(const std::string& str) {
			std::stringstream ss(str);
			parse(ss);
		}

		Edge(std::istream& stream) {
			parse(stream);
		}

		void parse(std::istream& stream) {
			stream >> from;
			stream >> to;
			stream >> weight;
			stream >> active;
			stream >> innovation_number;
		}

		std::string str() const {
			std::stringstream ss;
			ss << std::to_string(from) << ' ';
			ss << std::to_string(to) << ' ';
			ss << std::to_string(weight) << ' ';
			ss << std::to_string((uint32_t)active) << ' ';
			ss << std::to_string(innovation_number);
			return ss.str();
		}
	};


	struct EvalResults {
		std::vector<float> outputs;
		std::vector<std::vector<float>> gradients;
		std::vector<float> laplacians;

		EvalResults(){}

		EvalResults(uint32_t input_size, uint32_t output_size) {
			outputs.resize(output_size);
			laplacians.resize(output_size);
			for (uint32_t row = 0; row < output_size; row++) {
				gradients.push_back(std::vector<float>(input_size, 0.0f));
			}
		}
	};


	struct Network {
		std::vector<Node> nodes;
		std::vector<Edge> edges;
		std::vector<uint32_t> input_nodes;
		std::vector<uint32_t> output_nodes;
		uint32_t max_layer_index = 0;
		std::vector<uint32_t> topo_ordering;


		Network(){}

		Network(uint32_t input_count, uint32_t output_count)
		{
			input_nodes.reserve(input_count);
			output_nodes.reserve(output_count);
			for (uint32_t i = 0; i < input_count; i++) {
				uint32_t node_id = add_node(Node_t::INPUT, 0);
				input_nodes.push_back(node_id);
			}
			for (uint32_t i = 0; i < output_count; i++) {
				uint32_t node_id = add_node(Node_t::OUTPUT, UINT32_MAX);
				output_nodes.push_back(node_id);
			}
		}

		Network(const std::string& str) {
			std::stringstream ss(str);
			parse(ss);
		}

		Network(std::istream& stream) {
			parse(stream);
		}


		uint32_t add_node(Node_t type, uint32_t layer_index) {
			if (layer_index < UINT32_MAX && layer_index > max_layer_index)
				max_layer_index = layer_index;

			uint32_t node_id = nodes.size();
			if (type == Node_t::HIDDEN) {
				nodes.emplace_back(type, node_id, layer_index, ++g_innovation_number);
			}
			else {
				nodes.emplace_back(type, node_id, layer_index, 0);
			}
			
			return node_id;
		}

		bool add_edge(uint32_t from, uint32_t to, float weight) {
			uint32_t edge_id = edges.size();
			if (nodes[from].layer_index >= nodes[to].layer_index) return false;
			edges.emplace_back(from, to, weight, ++g_innovation_number);
			nodes[to].in_edges.push_back(edge_id);
			nodes[from].out_edges.push_back(edge_id);
			return true;
		}

		void build_topo_ordering() {
			topo_ordering.clear();
			topo_ordering.reserve(nodes.size());
			std::vector<uint32_t> indegree(nodes.size(), 0);

			for (uint32_t i = 0; i < nodes.size(); i++) {
				if (!nodes[i].active) continue;
				for (uint32_t edge_id : nodes[i].in_edges) {
					const Edge& e = edges[edge_id];
					if (!e.active) continue;
					if (!nodes[e.from].active) continue;
					indegree[i]++;
				}
			}

			std::queue<uint32_t> queue;
			for (uint32_t n = 0; n < nodes.size(); n++) {
				if (!nodes[n].active) continue;
				if (indegree[n] == 0)
					queue.push(n);
			}

			while (!queue.empty()) {
				uint32_t n = queue.front();
				queue.pop();
				topo_ordering.push_back(n);
				for (uint32_t edge_id : nodes[n].out_edges) {
					const Edge& e = edges[edge_id];
					if (!e.active) continue;
					if (!nodes[e.to].active) continue;
					indegree[e.to]--;
					if (indegree[e.to] == 0)
						queue.push(e.to);
				}
			}
		}

		void print_topo_ordering() {
			for (uint32_t i = 0; i < input_nodes.size(); i++) {
				std::vector<uint32_t> path;
				std::vector<uint32_t> node_stack;
				std::vector<uint32_t> child_stack;

				node_stack.push_back(i);
				child_stack.push_back(0);

				while (!node_stack.empty()) {
					uint32_t& node_index = node_stack.back();
					uint32_t& child_index = child_stack.back();

					if (child_index == 0)
						path.push_back(node_index);

					if (nodes[node_index].out_edges.empty()) {
						for (size_t i = 0; i < path.size(); i++) {
							Node& node = nodes[path[i]];
							std::cout << node.id;
							if (i + 1 < path.size()) std::cout << " -> ";
						}
						std::cout << "\n";

						node_stack.pop_back();
						child_stack.pop_back();
						path.pop_back();
						continue;
					}

					if (child_index < nodes[node_index].out_edges.size()) {
						uint32_t edge_index = nodes[node_index].out_edges[child_index++];
						node_stack.push_back(edges[edge_index].to);
						child_stack.push_back(0);
					}
					else {
						node_stack.pop_back();
						child_stack.pop_back();
						path.pop_back();
					}
				}
			}
		}

		EvalResults eval(const std::vector<float>& inputs) {
			for (uint32_t i = 0; i < input_nodes.size(); i++) {
				nodes[input_nodes[i]].value = inputs[i];
			}
			for (uint32_t j : topo_ordering) {
				Node& node = nodes[j];
				if (node.type == Node_t::INPUT) continue;
				float weighted_sum = node.bias;
				for (uint32_t edge_id : node.in_edges) {
					Edge& edge = edges[edge_id];
					Node& parent = nodes[edge.from];
					weighted_sum += parent.value * edge.weight;
				}
				ActivationResults res = apply_activation(node.activation_function, node.activation_function_param, weighted_sum);
				node.weighted_sum = weighted_sum;
				node.value = res.y;
			}
			EvalResults eval_results(input_nodes.size(), output_nodes.size());
			for (uint32_t i = 0; i < output_nodes.size(); i++) {
				eval_results.outputs[i] = nodes[output_nodes[i]].value;
			}
			return eval_results;
		}

		EvalResults eval_with_grad(const std::vector<float>& inputs) {
			assert(inputs.size() == input_nodes.size());
			EvalResults eval_results(input_nodes.size(), output_nodes.size());

			for (uint32_t i = 0; i < input_nodes.size(); i++) {

				for (uint32_t k = 0; k < input_nodes.size(); k++) {
					Node& input_node = nodes[input_nodes[k]];
					input_node.value = inputs[k];
					input_node.grad = 0.0f;
					input_node.grad2 = 0.0f;
				}
				nodes[input_nodes[i]].grad = 1.0f;

				for (uint32_t j : topo_ordering) {
					Node& node = nodes[j];
					if (node.type == Node_t::INPUT) continue;

					float weighted_sum = node.bias;
					float z_dot = 0.0f;
					float z_ddot = 0.0f;

					for (uint32_t edge_id : node.in_edges) {
						Edge& edge = edges[edge_id];
						Node& parent = nodes[edge.from];
						weighted_sum += parent.value * edge.weight;
						z_dot += edge.weight * parent.grad;
						z_ddot += edge.weight * parent.grad2;
					}

					ActivationResults res = apply_activation(node.activation_function, node.activation_function_param, weighted_sum);

					node.weighted_sum = weighted_sum;
					node.grad = res.dydx * z_dot;
					node.grad2 = (res.dydx * z_ddot) + res.d2ydx2 * z_dot * z_dot;
					node.value = res.y;
				}

				//Collect Outputs, Gradients and Laplacians
				for (uint32_t n = 0; n < output_nodes.size(); n++) {
					eval_results.outputs[n] = nodes[output_nodes[n]].value;
					eval_results.laplacians[n] += nodes[output_nodes[n]].grad2;
					eval_results.gradients[n][i] = nodes[output_nodes[n]].grad;
				}
			}
			return eval_results;
		}

		void parse(std::istream& stream) {
			uint32_t nodes_count = 0;
			stream >> nodes_count;
			for (uint32_t i = 0; i < nodes_count; i++) {
				nodes.emplace_back(stream);
			}

			uint32_t edges_count = 0;
			stream >> edges_count;
			for (uint32_t i = 0; i < edges_count; i++) {
				edges.emplace_back(stream);
			}

			uint32_t input_nodes_count = 0;
			stream >> input_nodes_count;
			for (uint32_t i = 0; i < input_nodes_count; i++) {
				uint32_t node_id = 0;
				stream >> node_id;
				input_nodes.push_back(node_id);
			}

			uint32_t output_nodes_count = 0;
			stream >> output_nodes_count;
			for (uint32_t i = 0; i < output_nodes_count; i++) {
				uint32_t node_id = 0;
				stream >> node_id;
				output_nodes.push_back(node_id);
			}

			stream >> max_layer_index;
		}

		std::string str() const {
			std::stringstream ss;
			ss << std::to_string(nodes.size()) << '\n';
			for (const Node& node : nodes) ss << node.str() << '\n';
			ss << std::to_string(edges.size()) << '\n';
			for (const Edge& edge : edges) ss << edge.str() << '\n';
			ss << std::to_string(input_nodes.size()) << '\n';
			for (uint32_t node_id : input_nodes) ss << std::to_string(node_id) << ' ';
			ss << '\n';
			ss << std::to_string(output_nodes.size()) << '\n';
			for (uint32_t node_id : output_nodes) ss << std::to_string(node_id) << ' ';
			ss << '\n';
			ss << std::to_string(max_layer_index) << '\n';
			return ss.str();
		}
	};


	Network crossover(Network& p1, float f1, Network& p2, float f2, Random& rand)
	{
		Network child;

		// Copy IO structure (assumed identical across population)
		child.input_nodes = p1.input_nodes;
		child.output_nodes = p1.output_nodes;

		bool p1_better = (f1 >= f2);

		// -------------------------
		// NODE CROSSOVER (MERGE)
		// -------------------------
		size_t i = 0, j = 0;

		while (i < p1.nodes.size() && j < p2.nodes.size())
		{
			Node& n1 = p1.nodes[i];
			Node& n2 = p2.nodes[j];

			if (n1.innovation_number == n2.innovation_number)
			{
				child.nodes.push_back(rand.next_uint() % 2 ? n1 : n2);
				i++; j++;
			}
			else if (n1.innovation_number < n2.innovation_number)
			{
				if (p1_better)
					child.nodes.push_back(n1);
				i++;
			}
			else
			{
				if (!p1_better)
					child.nodes.push_back(n2);
				j++;
			}
		}

		while (i < p1.nodes.size())
		{
			if (p1_better)
				child.nodes.push_back(p1.nodes[i]);
			i++;
		}

		while (j < p2.nodes.size())
		{
			if (!p1_better)
				child.nodes.push_back(p2.nodes[j]);
			j++;
		}

		// -------------------------
		// EDGE CROSSOVER (MERGE)
		// -------------------------
		i = j = 0;

		while (i < p1.edges.size() && j < p2.edges.size())
		{
			Edge& e1 = p1.edges[i];
			Edge& e2 = p2.edges[j];

			if (e1.innovation_number == e2.innovation_number)
			{
				child.edges.push_back(rand.next_uint() % 2 ? e1 : e2);
				i++; j++;
			}
			else if (e1.innovation_number < e2.innovation_number)
			{
				if (p1_better)
					child.edges.push_back(e1);
				i++;
			}
			else
			{
				if (!p1_better)
					child.edges.push_back(e2);
				j++;
			}
		}

		while (i < p1.edges.size())
		{
			if (p1_better)
				child.edges.push_back(p1.edges[i]);
			i++;
		}

		while (j < p2.edges.size())
		{
			if (!p1_better)
				child.edges.push_back(p2.edges[j]);
			j++;
		}

		// -------------------------
		// VALIDITY FILTER (CRITICAL)
		// -------------------------
		std::unordered_set<uint32_t> valid_nodes;
		valid_nodes.reserve(child.nodes.size());

		for (auto& n : child.nodes)
			valid_nodes.insert(n.innovation_number);

		std::vector<Edge> filtered_edges;
		filtered_edges.reserve(child.edges.size());

		for (auto& e : child.edges)
		{
			if (valid_nodes.count(e.from) &&
				valid_nodes.count(e.to))
			{
				filtered_edges.push_back(e);
			}
		}

		child.edges = std::move(filtered_edges);

		return child;
	}

	void mutate(Network& child) {

	}


	float local_energy(Network& net, float x) {
		EvalResults res = net.eval_with_grad({ x });
		return -0.5f * res.laplacians[0] / res.outputs[0];
	}

	float integrate_energy(Network& net, uint32_t sample_count) {
		Random rand;
		float num = 0.0f;
		float den = 0.0f;

		for (uint32_t i = 0; i < sample_count; i++) {
			float x = x_min + rand.next_float() * (x_max - x_min);
			float psi = net.eval({ x }).outputs[0];
			float psi_sqr = psi * psi;
			float E_L = local_energy(net, x);
			num += psi_sqr * E_L;
			den += psi_sqr;
		}

		return num / den;
	}

	float fitness(Network& net, uint32_t sample_count) {
		return -integrate_energy(net,sample_count);
	}


	float smooth_step(float x) {
		float x2 = x * x;
		float x4 = x2 * x2;
		return 6.0f * x4 * x - 15.0f * x4 + 10.0f * x2 * x;
	}

	float smooth_step_grad(float x) {
		float x2 = x * x;
		return 30.0f * x2 * (x2 - 2.0f * x + 1.0f);
	}

	float smooth_step_grad2(float x) {
		return 60.0f * x * (2.0f * x * x - 3.0f * x + 1.0f);
	}

	EvalResults modulated_eval(Network& net, float x) {
		EvalResults res = net.eval_with_grad({ x });
		float y = res.outputs[0];
		float dydx = res.gradients[0][0];
		float d2ydx2 = res.laplacians[0];

		if (x < x_min) {
			y = 0.0f;
			dydx = 0.0f;
			d2ydx2 = 0.0f;
		}
		else if (x_min < x && x < x_min + w) {
			float z = (x - x_min) / w;
			float m = smooth_step(z);
			float dmdx = smooth_step_grad(z);
			float d2mdx2 = smooth_step_grad2(z);
			y =  y * m;
			dydx = dydx * m + y * dmdx;
			d2ydx2 = d2ydx2 * m + 2.0f * dydx * dmdx + y * d2mdx2;
		}
		else if (x_min + w < x  && x < x_max - w) {
			//Do nothing since m = 1
		}
		else if (x_max - w < x && x < x_max) {
			float z = (x_max - x) / w;
			float m = smooth_step(z);
			float dmdx = -smooth_step_grad(z);
			float d2mdx2 = smooth_step_grad2(z);
			y = y * m;
			dydx = dydx * m + y * dmdx;
			d2ydx2 = d2ydx2 * m + 2.0f * dydx * dmdx + y * d2mdx2;
		}
		else {
			y = 0.0f;
			dydx = 0.0f;
			d2ydx2 = 0.0f;
		}

		EvalResults mod_res;
		mod_res.outputs.push_back(y);
		mod_res.gradients.push_back({ dydx });
		mod_res.laplacians.push_back(d2ydx2);

		return mod_res;
	}

}


int main()
{
	Random rand;

	using namespace NEAT;

	Network net(1, 1);
	uint32_t h1 = net.add_node(Node_t::HIDDEN, 1);
	uint32_t h2 = net.add_node(Node_t::HIDDEN, 1);

	net.add_edge(0, h1, 1.0f);
	net.add_edge(0, h2, 1.0f);
	net.add_edge(h1, 1, 1.0f);
	net.add_edge(h2, 1, 1.0f);

	net.nodes[1].bias = 0.0f;

	net.build_topo_ordering();

	constexpr uint32_t N = 300;
	constexpr float dx = (x_max - x_min) / N;

	std::vector<float> x_values;
	std::vector<float> y_values;
	std::vector<float> y_prime_values;
	std::vector<float> y_prime_prime_values;

	for (uint32_t i = 0; i < N; i++) {
		float x = x_min + i * dx;
		EvalResults eval = modulated_eval(net,x);
		float y = eval.outputs[0];
		float y_prime = eval.gradients[0][0];
		float y_prime_prime = eval.laplacians[0];
		x_values.push_back(x);
		y_values.push_back(y);
		y_prime_values.push_back(y_prime);
		y_prime_prime_values.push_back(y_prime_prime);
	}

	std::ofstream file("plot_eval.py");
	file << "import numpy as np\nimport matplotlib.pyplot as plt\nx_values = [";
	for (float x : x_values) file << x << ", ";
	file << "]\ny_values = [";
	for (float y : y_values) file << y << ", ";
	file << "]\ny_prime_values = [";
	for (float y_prime : y_prime_values) file << y_prime << ", ";
	file << "]\ny_prime_prime_values = [";
	for (float y_prime_prime : y_prime_prime_values) file << y_prime_prime << ", ";
	file << "]\nplt.plot(x_values,y_values,color='Red')\nplt.plot(x_values,y_prime_values,color='Blue')\nplt.plot(x_values,y_prime_prime_values,color='Green')\nplt.show()";
	file.close();
	system("plot_eval.py");

}
