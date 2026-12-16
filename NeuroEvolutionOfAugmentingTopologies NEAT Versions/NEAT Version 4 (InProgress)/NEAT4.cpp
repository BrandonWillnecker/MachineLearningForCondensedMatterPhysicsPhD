#include <unordered_map>
#include <array>
#include <vector>
#include <queue>
#include <chrono>
#include <algorithm>
#include <iostream>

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
        for (size_t i = size - 1; i > 0; i--) {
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
        auto start = std::chrono::time_point_cast<std::chrono::milliseconds>(start_time_point).time_since_epoch().count();
        auto end = std::chrono::time_point_cast<std::chrono::milliseconds>(end_time_point).time_since_epoch().count();
        auto duration = (float)(end - start);
        *(this->duration) = duration;
    }

private:
    std::chrono::time_point<std::chrono::high_resolution_clock> start_time_point;
    float* duration;

};

struct pair_hash {
    std::size_t operator () (const std::pair<uint32_t, uint32_t>& p) const {
        auto h1 = std::hash<uint32_t>{}(p.first);
        auto h2 = std::hash<uint32_t>{}(p.second);
        return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
    }
};

constexpr uint16_t INPUTS_SIZE = 3;
constexpr uint16_t OUTPUTS_SIZE = 1;
constexpr uint16_t MAX_COLS = 5;
constexpr uint16_t MAX_ROWS = 5;
constexpr uint16_t MAX_NODE_EDGES = 5;

constexpr uint8_t NODE_TYPE_INPUT = 0;
constexpr uint8_t NODE_TYPE_OUTPUT = 1;
constexpr uint8_t NODE_TYPE_HIDDEN = 2;
std::string NODE_TYPE_TO_STR[] = { "INPUT","OUTPUT","HIDDEN" };


constexpr uint8_t ACTIVATION_TYPE_ID = 0;
constexpr uint8_t ACTIVATION_TYPE_TANH = 1;
constexpr uint8_t ACTIVATION_TYPE_RELU = 2;
constexpr uint8_t ACTIVATION_TYPE_LEAKY_RELY = 3;
constexpr uint8_t ACTIVATION_TYPE_SIGMOID = 4;
constexpr uint8_t ACTIVATION_TYPE_ELU = 5;
constexpr uint8_t ACTIVATION_TYPE_SWISH = 6;
constexpr uint8_t ACTIVATION_TYPE_SOFT_PLUS = 7;
std::string ACTIVATION_TYPE_TO_STR[] = { "ID","TANH","RELU","LEAKY RELU","SIGMOID","ELU","SWISH", "SOFT_PLUS" };
 
uint8_t SMOOTH_ACTIVATION_TYPES[] = { ACTIVATION_TYPE_ID,ACTIVATION_TYPE_TANH,ACTIVATION_TYPE_SIGMOID,ACTIVATION_TYPE_SWISH, ACTIVATION_TYPE_SOFT_PLUS };
constexpr uint8_t SMOOTH_ACTIVATION_TYPES_LEN = 5;

struct node {
    uint8_t type = NODE_TYPE_HIDDEN;
    uint32_t id = 0;
    uint32_t innov_num = 0;
    uint16_t row = 0;
    uint16_t col = 0;

    uint8_t activation_type = ACTIVATION_TYPE_ID;
    float activation_param = 1.0f;

    float y = 0.0f;
    float dydx = 0.0f;
    float bias = 0.0f;

    std::vector<std::pair<uint32_t, float>> parents;
    std::vector<uint32_t> children;

    void add_parent(uint32_t parent_id, float weight) {
        parents.push_back({ parent_id, weight });
    }

    void add_child(uint32_t child_id) {
        children.push_back(child_id);
    }

    void remove_parent(uint32_t parent_id) {
        for (uint32_t i = 0; i < parents.size(); i++) {
            if (parents[i].first == parent_id) {
                parents[i] = parents.back();
                break;
            }
        }
        parents.pop_back();
    }

    void remove_child(uint32_t child_id) {
        for (uint32_t i = 0; i < children.size(); i++) {
            if (children[i] == child_id) {
                children[i] = children.back();
                break;
            }
        }
        children.pop_back();
    }
};

void apply_activation(node& node, float weighted_sum) {
    switch (node.activation_type) {
    case ACTIVATION_TYPE_ID: {
        node.y = weighted_sum;
        node.dydx = 1.0f;
        //d2ydx2 = 0.0f;
        return;
    }
    case ACTIVATION_TYPE_TANH: {
        node.y = tanhf(weighted_sum);
        node.dydx = 1.0f - node.y * node.y;
        //d2ydx2 = -2.0f * node.y * dydx;
        return;
    }
    case ACTIVATION_TYPE_RELU: {
        node.y = weighted_sum < 0.0f ? 0.0f : weighted_sum;
        node.dydx = (weighted_sum < 0.0f) ? 0.0f : 1.0f;
        //d2ydx2 = 0.0f;
        return;
    }
    case ACTIVATION_TYPE_LEAKY_RELY: {
        node.y = weighted_sum < 0.0f ? 0.1f * weighted_sum : weighted_sum;
        node.dydx = weighted_sum < 0.0f ? 0.1f : 1.0f;
        //d2ydx2 = 0.0f;
        return;
    }
    case ACTIVATION_TYPE_SIGMOID: {
        node.y = 1.0f / (1.0f + expf(-weighted_sum));
        node.dydx = node.y * (1.0f - node.y);
        //d2ydx2 = dydx * (1.0f - 2.0f * node.y);
        return;
    }
    case ACTIVATION_TYPE_ELU: {
        if (weighted_sum < 0.0f) {
            node.y = node.activation_param * (expf(weighted_sum) - 1.0f);
            node.dydx = node.activation_param * expf(weighted_sum);
            //d2ydx2 = dydx;
        }
        else {
            node.y = weighted_sum;
            node.dydx = 1.0f;
            //d2ydx2 = 0.0f;
        }
        return;
    }
    case ACTIVATION_TYPE_SWISH: {
        float s = 1.0f / (1.0f + expf(-weighted_sum));
        float s_prime = s * (1.0f - s);
        node.y = weighted_sum * s;
        node.dydx = s + weighted_sum * s_prime;
        //d2ydx2 = s_prime * (1.0f + weighted_sum - s) + s * (1 - s_prime);
        return;
    }
    case ACTIVATION_TYPE_SOFT_PLUS: {
        node.y = logf(1.0f + expf(weighted_sum));
        float s_prime = 1.0f / (1.0f + expf(-weighted_sum));
        node.dydx = s_prime;
        //d2ydx2 = s_prime * (1.0f - s_prime);
        return;
    }
    }
}


uint32_t global_innov_num = INPUTS_SIZE + OUTPUTS_SIZE;
std::unordered_map<uint32_t, uint32_t> map_node_to_innov;
std::unordered_map<std::pair<uint32_t, uint32_t>, uint32_t, pair_hash> map_edge_to_innov;

uint32_t get_innov_num(const node& node) {
    if (node.type == NODE_TYPE_INPUT || node.type == NODE_TYPE_OUTPUT)
        return node.id;

    uint32_t key = node.col * MAX_ROWS + node.row;
    if (!map_node_to_innov.contains(key))
        map_node_to_innov[key] = global_innov_num++;

    return map_node_to_innov[key];
}

uint32_t get_innov_num(const node& from, const node& to) {
    std::pair<uint32_t, uint32_t> key = { get_innov_num(from), get_innov_num(to) };
    if (!map_edge_to_innov.contains(key))
        map_edge_to_innov[key] = global_innov_num++;
    return map_edge_to_innov[key];
}

struct network {
    std::vector<node> nodes;
    std::vector<uint32_t> id_to_index;
    std::vector<uint32_t> topo_order;
    std::array<uint16_t, MAX_COLS> row_counts{};
    uint32_t curr_node_id = 0;

    network(Random& rand) {
        nodes.reserve(MAX_ROWS * MAX_COLS);
        for (uint32_t i = 0; i < INPUTS_SIZE; i++) {
            node input_node;
            input_node.type = NODE_TYPE_INPUT;
            input_node.id = curr_node_id++;
            input_node.innov_num = get_innov_num(input_node);
            nodes.push_back(input_node);
            id_to_index.push_back(input_node.id);
        }
        for (uint32_t i = 0; i < OUTPUTS_SIZE; i++) {
            node output_node;
            output_node.type = NODE_TYPE_OUTPUT;
            output_node.id = curr_node_id++;
            output_node.innov_num = get_innov_num(output_node);
            output_node.bias = 1.0f;
            nodes.push_back(output_node);
            id_to_index.push_back(output_node.id);
        }
        for (uint32_t i = 0; i < INPUTS_SIZE; i++) {
            for (uint32_t j = 0; j < OUTPUTS_SIZE; j++) {
                node& input_node = nodes[i];
                node& output_node = nodes[INPUTS_SIZE + j];
                input_node.add_child(output_node.id);
                output_node.add_parent(input_node.id, 1.0f);
            }
        }
    }

    uint32_t add_hidden_node(uint16_t col, float bias) {
        if (row_counts[col] == MAX_ROWS) 
            return UINT32_MAX;
        node node;
        node.type = NODE_TYPE_HIDDEN;
        node.id = curr_node_id++;
        node.bias = bias;
        node.col = col;
        node.row = row_counts[col]++;
        node.innov_num = get_innov_num(node);
        nodes.push_back(node);
        id_to_index.push_back(node.id);
        return node.id;
    }

    void remove_hidden_node(node* node) {
        for (const auto& [parent_id,weight] : node->parents) {
            nodes[id_to_index[parent_id]].remove_child(node->id);
        }
        for (uint32_t child_id : node->children) {
            nodes[id_to_index[child_id]].remove_parent(node->id);
        }
        for (uint32_t i = 0; i < nodes.size(); i++) {
            if (nodes[i].id == node->id) {
                nodes[i] = nodes.back();
                id_to_index.back() = i;
                break;
            }
        }
        nodes.pop_back();
    }

    void add_edge(uint32_t from_id, uint32_t to_id, float weight) {
        node& from =  nodes[id_to_index[from_id]];
        node& to = nodes[id_to_index[to_id]];

        if (to.col >= from.col) {
            if (to.type != NODE_TYPE_OUTPUT && from.type != NODE_TYPE_INPUT) {
                return;
            }
        }

        if (from.children.size() >= MAX_NODE_EDGES || to.parents.size() >= MAX_NODE_EDGES)
            return;

        from.add_child(to_id);
        to.add_parent(from_id, weight);
    }

    void remove_edge(uint32_t from_id, uint32_t to_id) {
        nodes[id_to_index[from_id]].remove_child(to_id);
        nodes[id_to_index[to_id]].remove_parent(from_id);
    }

    void set_topo_order() {
        topo_order.clear();
        topo_order.reserve(nodes.size());

        std::vector<uint16_t> in_degree(nodes.size(), 0);
        for (uint32_t i = 0; i < nodes.size(); i++)
            in_degree[i] = nodes[i].parents.size();

        std::queue<uint32_t> queue;
        for (uint32_t i = 0; i < INPUTS_SIZE; i++) {
            queue.push(nodes[i].id);
        }

        while (!queue.empty()) {
            uint32_t node_id = queue.front();
            queue.pop();
            topo_order.push_back(node_id);
            for (uint32_t child_id : nodes[id_to_index[node_id]].children) {
                in_degree[id_to_index[child_id]]--;
                if (in_degree[id_to_index[child_id]] == 0) {
                    queue.push(child_id);
                }
            }
        }
    }

    void eval(float* inputs, float* outputs) {
        for (uint32_t i = 0; i < INPUTS_SIZE; i++) {
            nodes[i].y = inputs[i];
        }
        for (uint32_t node_id : topo_order) {
            node& node = nodes[id_to_index[node_id]];
            if (node.type == NODE_TYPE_INPUT) continue;
            float weighted_sum = node.bias;
            for (const auto& [parent_id, weight] : node.parents) {
                weighted_sum += nodes[id_to_index[parent_id]].y * weight;
            }
            apply_activation(node, weighted_sum);
        }
        for (uint32_t i = 0; i < OUTPUTS_SIZE; i++) {
            outputs[i] = nodes[INPUTS_SIZE + i].y;
        }
    }

    void eval_grad(float* inputs, float* outputs, float* jacobian) {
        for (uint32_t i = 0; i < INPUTS_SIZE; i++) {
            nodes[i].y = inputs[i];
        }
        for (uint32_t node_id : topo_order) {
            node& node = nodes[id_to_index[node_id]];
            if (node.type == NODE_TYPE_INPUT) continue;
            float weighted_sum = node.bias;
            for (const auto& [parent_id, weight] : node.parents) {
                weighted_sum += nodes[id_to_index[parent_id]].y * weight;
            }
            apply_activation(node, weighted_sum);
        }

        //Need jacobian
    }

};



int main()
{
    Random rand;
    network net(rand);
    net.set_topo_order();

    float inputs[INPUTS_SIZE] = {1.0f, 1.0f,1.0f};
    float outputs[OUTPUTS_SIZE] = {};

    net.eval(inputs, outputs);
}
