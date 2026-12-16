#include <iostream>
#include <vector>
#include <cassert>
#include <queue>
#include <chrono>
#include <algorithm>
#include <execution>
#include <functional>
#include <unordered_map>
#include <string>
#include <format>
#include <fstream>
#include <array>
#include <windows.h>

constexpr uint32_t MAX_GENERATIONS = 500;   //Maximum number of generations that the NEAT algorithm runs for
constexpr uint32_t GENERATION_SIZE = 200;     //Number of individuals in a generation
constexpr float    ELITISM_FACTOR = 0.1f;   //Percentage of individuals that are moved from one generation to the next
constexpr float    MUTATION_RATE = 0.9f;  //Chance that a child from crossover gets mutated before moving to the next generation
constexpr uint32_t ELITISM_SIZE = (uint32_t)(GENERATION_SIZE * ELITISM_FACTOR); //You can specify a proportion for the elitism (ELITISM_FACTOR) or specify the actual number

constexpr uint32_t MAX_NODES = 4096;
constexpr uint32_t MAX_EDGES = MAX_NODES * MAX_NODES;

//Wave function input space discretization
constexpr uint32_t N = 500;
constexpr float x_min = -2.0f;
constexpr float x_max = 2.0f;
constexpr float dx = (x_max - x_min) / (float)N;
constexpr float PI = 3.14159f;
constexpr float MU_INV = 0.0528f;

float V_graphene[N * N] = { 0.0f };

/*
    The wave function output calculation pipeline is as follows :
    1. x                             = The input or inputs to the wave function
    2. F(x)                          = The Fourier feature vector. This is optional.
    3. f(F(x))                       = The network output
    4. y(x) = f(F(x))*m(x)           = The network output modulated by an enveloping function m(x)

    5.1. psi(x) = y(x)                 = The wave function output
    5.2. psi_even(x) = (y(x) + y(-x))/2 = The symmetrized wave function output for an even wave function. Usefull for symmetric potentials.
    5.3. psi_odd(x)  = (y(x) - y(-x))/2 = The anti-symmetrized wave function output for an odd wave function. Useful for symmetric potentials.
*/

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


namespace NEAT {
    //The NEAT graph structure consists of input nodes, hidden nodes and output 'Nodes' connected by 'Edges'
    //You need to specify the number of input nodes (m) and the number of output nodes (n) then the network models the function
    // f : R^m --> R^n
    //You also have access to gradients and laplacians

    constexpr uint8_t NODE_TYPE_INPUT = 0;
    constexpr uint8_t NODE_TYPE_HIDDEN = 1;
    constexpr uint8_t NODE_TYPE_OUTPUT = 2;
    std::string NODE_TYPE_TO_STR[] = { "INPUT","HIDDEN","OUTPUT" };

    constexpr uint8_t ACTIVATION_TYPE_ID = 0;
    constexpr uint8_t ACTIVATION_TYPE_TANH = 1;
    constexpr uint8_t ACTIVATION_TYPE_RELU = 2;
    constexpr uint8_t ACTIVATION_TYPE_LEAKY_RELY = 3;
    constexpr uint8_t ACTIVATION_TYPE_SIGMOID = 4;
    constexpr uint8_t ACTIVATION_TYPE_ELU = 5;
    constexpr uint8_t ACTIVATION_TYPE_SWISH = 6;
    constexpr uint8_t ACTIVATION_TYPE_SOFT_PLUS = 7;
    constexpr uint8_t ACTIVATION_TYPE_SIN_SQR = 8;

    std::string ACTIVATION_TYPE_TO_STR[] = { "ID","TANH","RELU","LEAKY RELU","SIGMOID","ELU","SWISH", "SOFT_PLUS", "SIN_SQR"};

    //All of the above activation functions can be used in practice but we restrict to a subset of smooth activation functions for the
    //wave function neaural networks. 
    uint8_t SMOOTH_ACTIVATION_TYPES[] = { ACTIVATION_TYPE_ID,
                                          ACTIVATION_TYPE_TANH,
                                          ACTIVATION_TYPE_SIGMOID,
                                          ACTIVATION_TYPE_SWISH, 
                                          ACTIVATION_TYPE_SOFT_PLUS, 
                                          ACTIVATION_TYPE_SIN_SQR };

    constexpr uint8_t SMOOTH_ACTIVATION_TYPES_LEN = 6;

    struct Node {
        //Default construction of the Node struct
        uint8_t type = NODE_TYPE_HIDDEN;
        uint32_t id = 0;                                    //Nodes are referenced by ID in the network internals
        uint16_t layer_index = 0;                           //Nodes are assigned a layer index based on their ordering in the computational graph
        uint32_t layer_row = 0;                             //This just numbers the Nodes that are at the same level/step in the computational graph
        uint32_t innovation_number = 0;                     //Each new structure developed in a mutation is given a unique global ID to keep track
        bool is_active : 1 = true;                          //Nodes can be turned on or off during the NEAT cycles
        uint8_t activation_type = ACTIVATION_TYPE_TANH;  //Default is sigmoid but this is adjusted during mutation
        float activation_param = 1.0f;                      //Some activation functions require a parameter. You could also modify the existing functions to use a parameter
        float bias = 0.0f;                                  //Each node has a bias which is used in y = activation( weight * input + ... + bias)
        float y = 0.0f;                                     //Node value after activation
        float dydx = 0.0f;                                  //Derivative with respect to node input dydx = activation'(...)
        float d2ydx2 = 0.0f;                                //Second derivative with respect to node input d2ydx2 = activation''(...)
        std::vector<uint32_t> in_edges_ids;                 //List of edges going into the node (inputs)   -->[Node]
        std::vector<uint32_t> out_edges_ids;                //List of edges going out of the node (outputs)   [Node]-->
    };

    //A structural signature for a given Node
    //Two networks can have the same node even though the internal IDs dont match
    //This is used when assigning innovation numbers to new structural developments
    //Unique structural developments are given unique innovation numbers
    struct NodeSign {
        uint32_t layer_index = 0;
        uint32_t layer_row = 0;

        NodeSign(const Node& node) :
            layer_index(node.layer_index), layer_row(node.layer_row)
        {
        }

        bool operator==(const NodeSign& node_sign) const {
            return (layer_index == node_sign.layer_index) && (layer_row == node_sign.layer_row);
        }
    };

    //Overloaded activation functions
    //One for evaluation WITH OUT gradient calculation and one WITH gradient calculations
    //There's no harm in always calculating the gradients as well but you may need more performance
    // weighted_sum = weight * input + ... + bias
    // y = activation(weighted_sum)
    void apply_activation(Node& node, float weighted_sum) {
        switch (node.activation_type) {
        case ACTIVATION_TYPE_ID: {
            node.y = weighted_sum;
            return;
        }
        case ACTIVATION_TYPE_TANH: {
            node.y = tanhf(weighted_sum);
            return;
        }
        case ACTIVATION_TYPE_RELU: {
            node.y = weighted_sum < 0.0f ? 0.0f : weighted_sum;
            return;
        }
        case ACTIVATION_TYPE_LEAKY_RELY: {
            node.y = weighted_sum < 0.0f ? 0.1f * weighted_sum : weighted_sum;
            return;
        }
        case ACTIVATION_TYPE_SIGMOID: {
            node.y = 1.0f / (1.0f + expf(-weighted_sum));
            return;
        }
        case ACTIVATION_TYPE_ELU: {
            node.y = weighted_sum < 0 ? node.activation_param * (expf(weighted_sum) - 1.0f) : weighted_sum;
            return;
        }
        case ACTIVATION_TYPE_SWISH: {
            node.y = weighted_sum / (1.0f + expf(-weighted_sum));
            return;
        }
        case ACTIVATION_TYPE_SOFT_PLUS: {
            node.y = logf(1.0f + exp(weighted_sum));
            return;
        }
        case ACTIVATION_TYPE_SIN_SQR: {
            float s = sinf(weighted_sum);
            node.y = s * s;
            return;
        }
        }
    }

    void apply_activation(Node& node, float weighted_sum, float& dydx, float& d2ydx2) {
        switch (node.activation_type) {
        case ACTIVATION_TYPE_ID: {
            node.y = weighted_sum;
            dydx = 1.0f;
            d2ydx2 = 0.0f;
            return;
        }
        case ACTIVATION_TYPE_TANH: {
            node.y = tanhf(weighted_sum);
            dydx = 1.0f - node.y * node.y;
            d2ydx2 = -2.0f * node.y * dydx;
            return;
        }
        case ACTIVATION_TYPE_RELU: {
            node.y = weighted_sum < 0.0f ? 0.0f : weighted_sum;
            dydx = (weighted_sum < 0.0f) ? 0.0f : 1.0f;
            d2ydx2 = 0.0f;
            return;
        }
        case ACTIVATION_TYPE_LEAKY_RELY: {
            node.y = weighted_sum < 0.0f ? 0.1f * weighted_sum : weighted_sum;
            dydx = weighted_sum < 0.0f ? 0.1f : 1.0f;
            d2ydx2 = 0.0f;
            return;
        }
        case ACTIVATION_TYPE_SIGMOID: {
            node.y = 1.0f / (1.0f + expf(-weighted_sum));
            dydx = node.y * (1.0f - node.y);
            d2ydx2 = dydx * (1.0f - 2.0f * node.y);
            return;
        }
        case ACTIVATION_TYPE_ELU: {
            if (weighted_sum < 0.0f) {
                node.y = node.activation_param * (expf(weighted_sum) - 1.0f);
                dydx = node.activation_param * expf(weighted_sum);
                d2ydx2 = dydx;
            }
            else {
                node.y = weighted_sum;
                dydx = 1.0f;
                d2ydx2 = 0.0f;
            }
            return;
        }
        case ACTIVATION_TYPE_SWISH: {
            float s = 1.0f / (1.0f + expf(-weighted_sum));
            float s_prime = s * (1.0f - s);
            node.y = weighted_sum * s;
            dydx = s + weighted_sum * s_prime;
            d2ydx2 = s_prime * (1.0f + weighted_sum - s) + s * (1 - s_prime);
            return;
        }
        case ACTIVATION_TYPE_SOFT_PLUS: {
            node.y = logf(1.0f + expf(weighted_sum));
            float s_prime = 1.0f / (1.0f + expf(-weighted_sum));
            dydx = s_prime;
            d2ydx2 = s_prime * (1.0f - s_prime);
            return;
        }
        case ACTIVATION_TYPE_SIN_SQR: {
            float s = sinf(weighted_sum);
            node.y = s * s;
            dydx = sinf(2.0f * weighted_sum);
            d2ydx2 = 2.0f - 4.0f * node.y;
            return;
        }
        }
    }


    struct Edge {
        //Default construction for the Edge struct
        uint32_t id = 0;                   //Edges are referenced by ID in the network internals
        uint32_t innovation_number = 0;    //Each new structure developed in a mutation is given a unique global ID to keep track
        bool is_active = true;             //Edges can be turned on or off during the NEAT cycles
        float weight = 0.0f;               //Each edge has a weight which is used in y = activation( weight * input + ... + bias)
        uint32_t from_id = 0;              // [Node from] --> [Node to] (input comes from ...)
        uint32_t to_id = 0;                // [Node from] --> [Node to] (output/activation goes to ...)
    };


    //A structural signature for a given Edge
    //Two networks can have the same node even though the internal IDs dont match
    //This is used when assigning innovation numbers to new structural developments
    //Unique structural developments are given unique innovation numbers
    struct EdgeSign {
        uint32_t from_layer_index = 0;
        uint32_t from_layer_row = 0;
        uint32_t to_layer_index = 0;
        uint32_t to_layer_row = 0;

        EdgeSign(const Edge& edge, const std::unordered_map<uint32_t, Node>& nodes) :
            from_layer_index(nodes.at(edge.from_id).layer_index), from_layer_row(nodes.at(edge.from_id).layer_row),
            to_layer_index(nodes.at(edge.to_id).layer_index), to_layer_row(nodes.at(edge.to_id).layer_row)
        {
        }

        bool operator==(const EdgeSign& edge_sign) const {
            return (from_layer_index == edge_sign.from_layer_index) &&
                (from_layer_row == edge_sign.from_layer_row) &&
                (to_layer_index == edge_sign.to_layer_index) &&
                (to_layer_row == edge_sign.to_layer_row);
        }
    };

}

//Hashes are needed for the std::unordered_maps that keep track of innovations
//These can be adjusted as needed but they work fine as hashes
//I have done no looking into rates of collisions using these hashes as that's too much side-work for what I wanted to achieve
namespace std {
    // Hash for NodeSign
    template <>
    struct hash<NEAT::NodeSign> {
        size_t operator()(const NEAT::NodeSign& ns) const {
            size_t h1 = hash<uint32_t>{}(ns.layer_index);
            size_t h2 = hash<uint32_t>{}(ns.layer_row);
            // Combining hashes
            return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
        }
    };

    // Hash for EdgeSign
    template <>
    struct hash<NEAT::EdgeSign> {
        size_t operator()(const NEAT::EdgeSign& es) const {
            auto hash_combine = [](size_t seed, uint32_t v) {
                seed ^= hash<uint32_t>{}(v)+0x9e3779b9 + (seed << 6) + (seed >> 2);
                return seed;
                };
            size_t seed = 0;
            seed = hash_combine(seed, es.from_layer_index);
            seed = hash_combine(seed, es.from_layer_row);
            seed = hash_combine(seed, es.to_layer_index);
            seed = hash_combine(seed, es.to_layer_row);
            return seed;
        }
    };
}


namespace NEAT {
    uint32_t g_innovation_id = 0; //Globally tracked innovation ID

    //Here we keep track of the 'innovations' (structure signatures) and their unique ID
    std::unordered_map<NodeSign, uint32_t> map_node_sign_to_innovation;
    std::unordered_map<EdgeSign, uint32_t> map_edge_sign_to_innovation;

    uint32_t get_node_innovation(const Node& node) {
        NodeSign node_sign(node);
        if (!map_node_sign_to_innovation.contains(node_sign)) {
            map_node_sign_to_innovation[node_sign] = ++g_innovation_id;
        }
        return map_node_sign_to_innovation[node_sign];
    }

    uint32_t get_edge_innovation(const Edge& edge, const std::unordered_map<uint32_t, Node>& nodes) {
        EdgeSign edge_sign(edge, nodes);
        if (!map_edge_sign_to_innovation.contains(edge_sign)) {
            map_edge_sign_to_innovation[edge_sign] = ++g_innovation_id;
        }
        return map_edge_sign_to_innovation[edge_sign];
    }


    //The Network struct is used to instantiate an Directed Acyclic Graph (DAG) that does the computation
    struct Network {
        uint16_t MAX_DEPTH = 4096;                    //The current layer counting system requires a hard limit on the total number of layers (levels of function composition)
        std::unordered_map<uint32_t, Node> nodes;    //Maps Node IDs to the Node
        std::unordered_map<uint32_t, Edge> edges;    //Maps Edge IDs to the Edge  (DONT DO RAW INDEXING - Node ordering can change)
        std::vector<uint32_t> input_nodes_ids;       //List of input nodes IDs. Only for iteration NOT changing. This could be a safe iterator but I wanted to avoid bloat. Maybe in a later version.
        std::vector<uint32_t> output_nodes_ids;      //List of output nodes IDs. Only for iteration NOT changing
        std::vector<uint32_t> all_nodes_ids;         //List of all nodes IDs. Only for iteration.
        std::vector<uint32_t> all_edges_ids;         //List of all edges IDs. Only for iteration.
        std::vector<uint32_t> topo_ordering_ids;     //"Topolological" ordering of the network. Think of it as order of compositions. Need to do inner most first then outter most : y = d(c( 3*a(x) + 2*b(x)) -> a,b,c,d
        std::vector<Node> nodes_innovation_ordering; //List of nodes in order of their innovation numbers (innovation history of the network)
        std::vector<Edge> edges_innovation_ordering; //List of edges in order of their innovation numbers (innovation history of the network)
        std::vector<uint32_t> layer_nodes_count;     //Number of nodes at that level of computation (level of composition)
        //y = d(c( 3*a(x) + 2*b(x)) a,b at same level then c then d
        uint32_t next_component_id = 0;              //Keeps track of the ID assignment for Nodes and Edges

        float fitness = 0.0f;                        //Fitness value of the Network as assigned by get_fitness() method

        Network() {}

        Network(uint32_t input_nodes_count, uint32_t output_nodes_count) {
            layer_nodes_count.resize(MAX_DEPTH + 1, 0);

            //Add in the Inout nodes
            for (uint32_t i = 0; i < input_nodes_count; i++) {
                uint32_t input_node_id = add_node({ 
                    .type = NODE_TYPE_INPUT,
                    .layer_index = 0
                    });
                input_nodes_ids.push_back(input_node_id);
            }
            layer_nodes_count[0] = input_nodes_count;

            //Add in the Output nodes
            for (uint32_t i = 0; i < output_nodes_count; i++) {
                uint32_t output_node_id = add_node({ 
                    .type = NODE_TYPE_OUTPUT,
                     .layer_index = MAX_DEPTH ,
                    .activation_type = ACTIVATION_TYPE_SIGMOID});
                output_nodes_ids.push_back(output_node_id);
            }
            layer_nodes_count[MAX_DEPTH] = output_nodes_count;
        }

        //The default initial configuration is for all input nodes to be connected to all output nodes
        //Change as needed
        void set_init_config(Random& rand) {
            for (uint32_t input_node_id : input_nodes_ids) {
                nodes[input_node_id].bias = 0.1f * rand.next_float();
                for (uint32_t output_node_id : output_nodes_ids) {
                    nodes[output_node_id].bias = 0.1f * rand.next_float();
                    add_edge({ .weight = 0.1f * rand.next_float(),
                               .from_id = input_node_id,
                               .to_id = output_node_id });
                }
            }
            build_topo_ordering(); //Build the list of nodes in order of evaluation. For now its just input nodes then output nodes
        }

        //Copy node from Parent to Child from crossover
        //Need to set new ID for child's internal use
        uint32_t add_node_from_parent(const Node& parent_node) {
            assert(parent_node.type == NODE_TYPE_HIDDEN);
            Node hidden_node = { .type = parent_node.type,
                                 .id = next_component_id++,
                                 .layer_index = parent_node.layer_index,
                                 .layer_row = parent_node.layer_row,
                                 .innovation_number = parent_node.innovation_number,
                                 .is_active = parent_node.is_active,
                                 .activation_type = parent_node.activation_type,
                                 .activation_param = parent_node.activation_param,
                                 .bias = parent_node.bias };
            nodes[hidden_node.id] = hidden_node;
            all_nodes_ids.push_back(hidden_node.id);
            return hidden_node.id;
        }

        //Copy edge from Parent to Child from crossover
        //Need to set new ID for child's internal use
        uint32_t add_edge_from_parent(const Edge& parent_edge, uint32_t child_node_from, uint32_t child_node_to) {
            assert(nodes[child_node_to].layer_index > nodes[child_node_from].layer_index);
            Edge edge = { .id = next_component_id++,
                         .innovation_number = parent_edge.innovation_number,
                         .is_active = parent_edge.is_active,
                         .weight = parent_edge.weight,
                         .from_id = child_node_from,
                         .to_id = child_node_to };
            edges[edge.id] = edge;
            nodes[edge.from_id].out_edges_ids.push_back(edge.id);
            nodes[edge.to_id].in_edges_ids.push_back(edge.id);
            all_edges_ids.push_back(edge.id);
            return edge.id;
        }

        //Add a node to the network
        uint32_t add_node(const Node& node) {
            Node new_node = { .type = node.type,
                            .id = next_component_id++,
                            .layer_index = node.layer_index,
                            .is_active = node.is_active,
                            .activation_type = node.activation_type,
                            .activation_param = node.activation_param,
                            .bias = node.bias };

            new_node.layer_row = layer_nodes_count[new_node.layer_index]++;
            new_node.innovation_number = get_node_innovation(new_node);

            nodes[new_node.id] = new_node;
            all_nodes_ids.push_back(new_node.id);
            return new_node.id;
        }

        //Add an edge to the network
        uint32_t add_edge(const Edge& edge) {
            assert(nodes[edge.to_id].layer_index > nodes[edge.from_id].layer_index);
            Edge new_edge = { .id = next_component_id++,
                              .is_active = edge.is_active,
                              .weight = edge.weight,
                              .from_id = edge.from_id,
                              .to_id = edge.to_id };

            new_edge.innovation_number = get_edge_innovation(new_edge, nodes);

            edges[new_edge.id] = new_edge;
            nodes[new_edge.from_id].out_edges_ids.push_back(new_edge.id);
            nodes[new_edge.to_id].in_edges_ids.push_back(new_edge.id);
            all_edges_ids.push_back(new_edge.id);
            return new_edge.id;
        }

        //Currently we dont "delete" nodes and edges. We just deactivate them since we might want to restore them later and we cant undo a deletion
        //Node and Edge deletion could be added later but there's not much use for those methods

        //Construct the evaluation order of the nodes
        //Eg. y = d(c( 3*a(x) + 2*b(x)) a,b at same level then c then d
        void build_topo_ordering() {
            topo_ordering_ids.clear();
            topo_ordering_ids.reserve(nodes.size());

            std::unordered_map<uint32_t, uint32_t> indegree;

            uint32_t node_index = 0;
            for (const auto& [node_id, node] : nodes) {
                if (!node.is_active) continue;
                indegree[node_id] = 0;
                for (uint32_t edge_id : node.in_edges_ids) {
                    const Edge& e = edges[edge_id];
                    if (!e.is_active) continue;
                    if (!nodes[e.from_id].is_active) continue;
                    indegree[node_id]++;
                }
            }

            std::queue<uint32_t> queue;
            for (const auto& [node_id, node] : nodes) {
                if (!node.is_active) continue;
                if (indegree[node_id] == 0)
                    queue.push(node_id);
            }

            while (!queue.empty()) {
                uint32_t node_id = queue.front();
                queue.pop();
                topo_ordering_ids.push_back(node_id);
                for (uint32_t edge_id : nodes[node_id].out_edges_ids) {
                    const Edge& e = edges[edge_id];
                    if (!e.is_active) continue;
                    if (!nodes[e.to_id].is_active) continue;
                    indegree[e.to_id]--;
                    if (indegree[e.to_id] == 0)
                        queue.push(e.to_id);
                }
            }
        }

        //Sorts the nodes and edges by their developmental history
        void build_innovation_ordering() {
            nodes_innovation_ordering.clear();
            for (const auto& [node_id, node] : nodes) {
                nodes_innovation_ordering.push_back(node);
            }

            std::sort(nodes_innovation_ordering.begin(), nodes_innovation_ordering.end(),
                [](Node& a, Node& b) {
                    return a.innovation_number < b.innovation_number;
                });

            edges_innovation_ordering.clear();
            for (const auto& [edge_id, edge] : edges) {
                edges_innovation_ordering.push_back(edge);
            }

            std::sort(edges_innovation_ordering.begin(), edges_innovation_ordering.end(),
                [](Edge& a, Edge& b) {
                    return a.innovation_number < b.innovation_number;
                });
        }

        //Overloaded eval() to get outputs given inputs

        //Evaluates the outputs given the inputs (No gradients are calculated. Any gradient values will be old)
        void eval(const std::vector<float>& inputs, std::vector<float>& outputs) {
            if (inputs.size() != input_nodes_ids.size()) {
                std::cout << "Invalid input size\n";
                exit(-1);
            }

            //Set input nodes values based on the given inputs vector
            for (uint32_t i = 0; i < input_nodes_ids.size(); i++) {
                nodes[input_nodes_ids[i]].y = inputs[i];
            }
            //Init the outputs vector
            outputs.resize(output_nodes_ids.size(), 0.0f);

            for (uint32_t node_id : topo_ordering_ids) {
                Node& node = nodes[node_id];
                if (node.type == NODE_TYPE_INPUT) continue; //Inputs are already set

                float weighted_sum = node.bias;               //weighted_sum = bias + w1*x1 + .... + wn*xn
                for (uint32_t edge_id : node.in_edges_ids) {
                    Edge& edge = edges[edge_id];
                    if (!edge.is_active) continue; //Skip deactivated edges 
                    Node& parent = nodes[edge.from_id];
                    weighted_sum += parent.y * edge.weight;
                }

                //node.y = activation(node.bias + w1*x1 + ... + wn*xn)
                apply_activation(node, weighted_sum);
            }

            //Set the outputs from the output nodes
            for (uint32_t i = 0; i < output_nodes_ids.size(); i++) {
                outputs[i] = nodes[output_nodes_ids[i]].y;
            }
        }

        //Evaluates the outputs yi, gradients (Jacobian) dyi/dxj and Laplacians d2yi/dxj2
        void eval(const std::vector<float>& inputs, std::vector<float>& outputs, std::vector<std::vector<float>>& gradients, std::vector<float>& laplacians) {
            if (inputs.size() != input_nodes_ids.size()) {
                std::cout << "Invalid input size\n";
                exit(-1);
            }

            //Init the outputs, gradients dy_i/dx_j and laplacians grad^2(y_i) = sum_j(d2y_i/dx_j2)
            outputs.resize(output_nodes_ids.size(), 0.0f);
            gradients.resize(output_nodes_ids.size(), std::vector<float>(input_nodes_ids.size(), 0.0f));
            laplacians.resize(output_nodes_ids.size(), 0.0f);


            for (uint32_t i = 0; i < input_nodes_ids.size(); i++) {

                //Reset each input and its gradient for this calculation pass through
                for (uint32_t k = 0; k < input_nodes_ids.size(); k++) {
                    Node& input_node = nodes[input_nodes_ids[k]];
                    input_node.y = inputs[k];
                    input_node.dydx = 0.0f;
                    input_node.d2ydx2 = 0.0f;
                }
                nodes[input_nodes_ids[i]].dydx = 1.0f; //We are calculating the gradients, laplacians for the ith input

                //Now we need to keep track of activations, derivatives of activations and second derivatives of activations
                // Example of the chain rule system
                // Let y(z(x)) = activation(b + w*z)   z(x) = activation(c + u*x)
                // dydx = (dydz)*(dzdx)
                //      = activation'(b + w*z) * w * activation'(c + u*x) * u
                // This would be summed over since its a weighted sum of inputs not just z and x

                for (uint32_t node_id : topo_ordering_ids) {
                    Node& node = nodes[node_id];
                    if (node.type == NODE_TYPE_INPUT) continue;

                    float weighted_sum = node.bias;
                    float dzdx = 0.0f;
                    float d2zdx2 = 0.0f;

                    for (uint32_t edge_id : node.in_edges_ids) {
                        Edge& edge = edges[edge_id];
                        if (!edge.is_active) continue;
                        Node& parent = nodes[edge.from_id];
                        weighted_sum += parent.y * edge.weight;
                        dzdx += edge.weight * parent.dydx;    //Sum over the weight * derivative of activation function of parent for each parent
                        d2zdx2 += edge.weight * parent.d2ydx2; //Similarly for the second derivative
                    }

                    float dadz = 0.0f;
                    float d2adz2 = 0.0f;
                    apply_activation(node, weighted_sum, dadz, d2adz2);

                    //Let y = a(z(x)) be the composition of the argument, z, and the activation function, a, for input x
                    node.dydx = dadz * dzdx;                                  // Chain rule [d/dx a(x(x)) = a'(z(x)*z'(x)] for activation function
                    node.d2ydx2 = (d2adz2 * dzdx * dzdx) + (dadz * d2zdx2);  // a''(g(x))*z'(x)^2 + a'(z(x))*z''(x)
                }

                //Collect Outputs, Gradients and Laplacians
                for (uint32_t n = 0; n < output_nodes_ids.size(); n++) {
                    outputs[n] = nodes[output_nodes_ids[n]].y;
                    laplacians[n] += nodes[output_nodes_ids[n]].d2ydx2;
                    gradients[n][i] = nodes[output_nodes_ids[n]].dydx;
                }
            }
        }

        //Evaluates the outputs yi, gradients (Jacobian) dyi/dxj and Hessian d2yi/dxjdxk
        //More expensive to run if you have many inputs since there's the double for loop for the H matrix !!

        //If you just need the Laplacians (Trace of Hessian) then just use the other eval() 
        void eval_hessian(const std::vector<float>& inputs,
            std::vector<float>& outputs,
            std::vector<std::vector<float>>& gradients,
            std::vector<std::vector<std::vector<float>>>& hessian) {

            if (inputs.size() != input_nodes_ids.size()) {
                std::cout << "Invalid input size\n";
                exit(-1);
            }

            uint32_t n_in = (uint32_t)input_nodes_ids.size();
            uint32_t n_out = (uint32_t)output_nodes_ids.size();

            outputs.assign(n_out, 0.0f);
            gradients.assign(n_out, std::vector<float>(n_in, 0.0f));
            hessian.assign(n_out, std::vector<std::vector<float>>(n_in, std::vector<float>(n_in, 0.0f)));

            //Calculating the mixed derivative dy/dxidxj
            //We keep trcak of the ith direction using the node and the jth direction using a map dydx_j

            // Pass for each (i, j) pair
            for (uint32_t i = 0; i < n_in; i++) {
                for (uint32_t j = i; j < n_in; j++) {
                    // Seed input gradients: dydx for direction i, secondary for j
                    for (uint32_t k = 0; k < n_in; k++) {
                        Node& nd = nodes[input_nodes_ids[k]];
                        nd.y = inputs[k];
                        nd.dydx = (k == i) ? 1.0f : 0.0f; //ith one is set to 1 and others are 0
                        nd.d2ydx2 = 0.0f;
                    }
                    // Seed the jth direction in a second derivative slot
                    std::unordered_map<uint32_t, float> dydx_j;
                    for (uint32_t k = 0; k < n_in; k++) {
                        dydx_j[input_nodes_ids[k]] = (k == j) ? 1.0f : 0.0f; //jth one is set to 1 and others are 0
                    }

                    for (uint32_t node_id : topo_ordering_ids) {
                        Node& node = nodes[node_id];
                        if (node.type == NODE_TYPE_INPUT) continue;

                        float z = node.bias; //weighted sum y(x) = activation(z(x)) with z(x) = bias + weight * x
                        float dzdx_i = 0.0f;
                        float dzdx_j = 0.0f;
                        float d2zdxij = 0.0f;

                        for (uint32_t edge_id : node.in_edges_ids) {
                            Edge& edge = edges[edge_id];
                            if (!edge.is_active) continue;
                            Node& parent = nodes[edge.from_id];
                            z += parent.y * edge.weight;
                            dzdx_i += edge.weight * parent.dydx;
                            dzdx_j += edge.weight * dydx_j[parent.id];
                            d2zdxij += edge.weight * parent.d2ydx2;
                        }

                        float dadz, d2adz2;
                        apply_activation(node, z, dadz, d2adz2);

                        // Chain rule for mixed derivative y(x) = a(z(..,xi,..xj,...))
                        node.d2ydx2 = d2adz2 * dzdx_i * dzdx_j + dadz * d2zdxij;
                        node.dydx = dadz * dzdx_i;
                        dydx_j[node_id] = dadz * dzdx_j;
                    }

                    for (uint32_t n = 0; n < n_out; n++) {
                        uint32_t out_id = output_nodes_ids[n];
                        outputs[n] = nodes[out_id].y;
                        gradients[n][i] = nodes[out_id].dydx;
                        hessian[n][i][j] = nodes[out_id].d2ydx2;
                        hessian[n][j][i] = nodes[out_id].d2ydx2;  //<-- Schwartz theorem
                    }
                }
            }
        }

        //Prints the graph structure including details about the Nodes and Edges
        void print() {
            //Prints the computational path ways of the DAG from each input to the output
            //
            //    A                        A --> D --> F
            //      \                      B --> D --> F
            //        D --> F              B --> E --> G
            //      /                      C --> E --> G
            //    B                 ==>
            //      \
            //        E --> G
            //     /
            //   C

            //Notation [Node ID](Bias, Weight) --> [Node ID](Bias, Weight)
            //Bias* means that Node is not active
            //Weight* means that Edge is not active

            //The algorithm is a simple DFS that keeps track of the current path (Node -> Edge -> Node .....) in a node stack and an edge stack
            for (uint32_t input_id : input_nodes_ids) {
                std::vector<std::pair<uint32_t, uint32_t>> traversal_stack;
                std::vector<uint32_t> current_node_path;
                std::vector<uint32_t> current_edge_path;
                traversal_stack.push_back({ input_id, 0 });
                current_node_path.push_back(input_id);

                while (!traversal_stack.empty()) {
                    uint32_t& curr_node_id = traversal_stack.back().first;
                    uint32_t& next_neighbor_idx = traversal_stack.back().second;

                    std::vector<uint32_t>& out_edges = nodes[curr_node_id].out_edges_ids;

                    if (next_neighbor_idx >= out_edges.size()) {
                        if (nodes[curr_node_id].type == NODE_TYPE_OUTPUT) {
                            //Print the path
                            for (size_t i = 0; i < current_node_path.size(); i++) {
                                Node& path_node = nodes[current_node_path[i]];
                                if (i == current_node_path.size() - 1) {
                                    //Last node
                                    std::cout << std::format("[{}]({}{})",
                                        path_node.id,
                                        path_node.bias,
                                        path_node.is_active ? "" : "*");
                                }
                                else {
                                    //Middle node
                                    Edge& edge = edges[current_edge_path[i]];
                                    std::cout << std::format("[{}]({}{}, {}{}) --> ",
                                        path_node.id,
                                        path_node.bias,
                                        path_node.is_active ? "" : "*",
                                        edge.weight,
                                        edge.is_active ? "" : "*");
                                }
                            }
                            std::cout << std::endl;
                            current_edge_path.clear();
                        }

                        traversal_stack.pop_back();
                        current_node_path.pop_back();
                    }
                    else {
                        //Add next one to visit to the stack
                        uint32_t edge_id = out_edges[next_neighbor_idx];
                        uint32_t neighbor_id = edges[edge_id].to_id;
                        current_edge_path.push_back(edge_id);
                        next_neighbor_idx++;
                        traversal_stack.push_back({ neighbor_id, 0 });
                        current_node_path.push_back(neighbor_id);
                    }
                }
            }
        }

        //Saves the Network graph structure to a file in human readable format
        //The full graph can be reconstructed from the Nodes list and the Edge list for connectivity
        //It's simple enough to convert between Adjaceny List, Adjacency Matrix, etc for ones needs
        void save_to_file(const std::string& filename) {
            std::ofstream file(filename);
            file << "#Graph Network for " << filename << "\n";
            file << "#Nodes\n";
            for (uint32_t node_id : all_nodes_ids) {
                Node& node = nodes[node_id];
                file << "Node ID = " << node.id << "\n";
                file << "Node Type = " << NODE_TYPE_TO_STR[node.type] << "\n";
                file << "Node Active = " << (node.is_active ? "TRUE\n" : "FALSE\n");
                file << "Node Bias = " << node.bias << "\n";
                file << "Node Avtivation = " << ACTIVATION_TYPE_TO_STR[node.activation_type] << "\n";
                file << "Node Activation Parameter = " << node.activation_param << "\n";
                file << "Node Layer Index = " << node.layer_index << "\n";
                file << "Node In-Edge IDs = [";
                for (uint32_t in_edge_id : node.in_edges_ids) file << in_edge_id << ", ";
                file << "]\n";
                file << "Node Out-Edge IDs = [";
                for (uint32_t out_edge_id : node.out_edges_ids) file << out_edge_id << ", ";
                file << "]\n\n";
            }

            file << "#Edges\n";
            for (uint32_t edge_id : all_edges_ids) {
                Edge& edge = edges[edge_id];
                file << "Edge ID = " << edge_id << "\n";
                file << "Edge Active = " << (edge.is_active ? "TRUE\n" : "FALSE\n");
                file << "Edge Weight = " << edge.weight << "\n";
                file << "From Node ID = " << edge.from_id << "\n";
                file << "To Node ID = " << edge.to_id << "\n\n";
            }

            file.close();
        }
    };


    //Parent selection methods. They each have some quirks that make some more useful than others in different situations.
    //Some experimenting is required.

    uint32_t roulette_selection(const std::vector<Network>& generation, const std::vector<float>& fitness_values, Random& rand) {
        float u = rand.next_float();
        float cummulative = 0.0f;
        float total_fitness = 0.0f;
        for (float fitness : fitness_values) total_fitness += fitness;
        //Probability of being selected is proportial to the fitness value
        uint32_t index = 0;
        while (cummulative < u) { //stop when cummulative probability is >= u
            cummulative += fitness_values[index] / total_fitness;
            index++;
        }
        return index;
    }

    uint32_t rank_selection(const std::vector<Network>& generation, Random& rand) {
        float u = rand.next_float();
        float cummulative = 0.0f;
        std::vector<float> probs(generation.size(), 0.0f);
        float n = (float)generation.size();
        float norm = 0.0f;
        for (uint32_t i = 0; i < generation.size(); i++) {
            probs[i] = 2 * (n - i - 1) / (n * n - n);
            norm += probs[i];
        }
        //Probability of being selected is proportial to the rank
        uint32_t index = 0;
        while (cummulative < u) { //stop when cummulative probability is >= u
            cummulative += probs[index] / norm;
            index++;
        }
        return index;
    }

    uint32_t tournement_selection(const std::vector<Network>& generation, const std::vector<float> fitness_values, uint32_t n, Random& rand) {
        uint32_t best_index = rand.next_uint() % GENERATION_SIZE;
        float best_fitness = fitness_values[best_index];
        //Choose a group of n individuals from the generation
        //Take the best one
        for (uint32_t i = 0; i < n; i++) {
            uint32_t index = rand.next_uint() % generation.size();
            if (fitness_values[index] > best_fitness) {
                best_fitness = fitness_values[index];
                best_index = index;
            }
        }
        return best_index;
    }

    uint32_t boltzmann_selection(const std::vector<Network>& generation, const std::vector<float> fitness_values, float T, Random& rand) {
        std::vector<float> weights(generation.size(), 0.0f);
        float weight_sum = 0.0f;
        for (uint32_t i = 0; i < generation.size(); i++) {
            weights[i] = expf((fitness_values[i] - fitness_values[0]) / T);
            weight_sum += weights[i];
        }
        float u = rand.next_float();
        float cummulative = 0.0f;
        //Probability of being selected is proportial to the weight value
        uint32_t index = 0;
        while (cummulative < u) { //stop when cummulative probability is >= u
            cummulative += weights[index] / weight_sum;
            index++;
        }
        return index;
    }


    //Crossover - Two parents are selected using the chosen selection method and are combined to form a child network
    Network crossover(Network& p1, float f1, Network& p2, float f2, Random& rand) {
        if (f2 > f1)
            return crossover(p2, f2, p1, f1, rand); //We can assume that Parent 1 is the fitter parent from now on

        //Create a child with no node connections
        Network child((uint32_t)p1.input_nodes_ids.size(), (uint32_t)p1.output_nodes_ids.size());

        //The parent's structures are mapped to the child's structures by the global unique innovation number
        std::unordered_map<uint32_t, uint32_t> map_innovation_to_child_node_id;
        std::unordered_map<uint32_t, uint32_t> map_innovation_to_child_edge_id;

        //Build the child's "skeleton structure" from Parent 1
        //This gaurentees a base fitter structure from which the child can inherit from either parent
        for (uint32_t k = 0; k < (uint32_t)p1.input_nodes_ids.size(); k++) {
            uint32_t p1_id = p1.input_nodes_ids[k];
            uint32_t child_id = child.input_nodes_ids[k];
            map_innovation_to_child_node_id[p1.nodes[p1_id].innovation_number] = child_id;
        }

        for (uint32_t k = 0; k < (uint32_t)p1.output_nodes_ids.size(); k++) {
            uint32_t p1_id = p1.output_nodes_ids[k];
            uint32_t child_id = child.output_nodes_ids[k];
            map_innovation_to_child_node_id[p1.nodes[p1_id].innovation_number] = child_id;
        }

        for (const auto& [node_id, node] : p1.nodes) {
            if (node.type != NODE_TYPE_HIDDEN) continue;
            uint32_t child_node_id = child.add_node_from_parent(node);
            map_innovation_to_child_node_id[node.innovation_number] = child_node_id;
        }

        for (const auto& [edge_id, edge] : p1.edges) {
            uint32_t parent_from_id = edge.from_id;
            uint32_t parent_to_id = edge.to_id;
            uint32_t child_from_id = map_innovation_to_child_node_id[p1.nodes[parent_from_id].innovation_number];
            uint32_t child_to_id = map_innovation_to_child_node_id[p1.nodes[parent_to_id].innovation_number];
            uint32_t child_edge_id = child.add_edge_from_parent(edge, child_from_id, child_to_id);
            map_innovation_to_child_edge_id[edge.innovation_number] = child_edge_id;
        }

        // Go through each structure of both parents then
        // 1) If both parents have the same structure then pick the "internals" (weights, biases, etc) from one of the parents
        // 2) If there is a mismatch then move parent 1's index if that gene is older (lower innovation number)
        // 3) otherwise if parent 2 has the older gene then advance parent 2's index
        uint32_t i = 0;
        uint32_t j = 0;

        while (i < p1.nodes_innovation_ordering.size() && j < p2.nodes_innovation_ordering.size()) {
            if (p1.nodes_innovation_ordering[i].innovation_number == p2.nodes_innovation_ordering[j].innovation_number) {
                if (rand.next_uint() % 2) {
                    uint32_t child_node_id = map_innovation_to_child_node_id[p2.nodes_innovation_ordering[j].innovation_number];
                    child.nodes[child_node_id].bias = p2.nodes_innovation_ordering[j].bias;
                    child.nodes[child_node_id].activation_type = p2.nodes_innovation_ordering[j].activation_type;
                    child.nodes[child_node_id].activation_param = p2.nodes_innovation_ordering[j].activation_param;
                }
                i++;
                j++;
            }
            else if (p1.nodes_innovation_ordering[i].innovation_number < p2.nodes_innovation_ordering[j].innovation_number) {
                i++;
            }
            else if (p1.nodes_innovation_ordering[i].innovation_number > p2.nodes_innovation_ordering[j].innovation_number) {
                j++;
            }
        }

        i = 0;
        j = 0;
        while (i < p1.edges_innovation_ordering.size() && j < p2.edges_innovation_ordering.size()) {
            if (p1.edges_innovation_ordering[i].innovation_number == p2.edges_innovation_ordering[j].innovation_number) {
                if (rand.next_uint() % 2) {
                    uint32_t child_edge_id = map_innovation_to_child_edge_id[p2.edges_innovation_ordering[j].innovation_number];
                    child.edges[child_edge_id].weight = p2.edges_innovation_ordering[j].weight;
                }
                i++;
                j++;
            }
            else if (p1.edges_innovation_ordering[i].innovation_number < p2.edges_innovation_ordering[j].innovation_number) {
                i++;
            }
            else if (p1.edges_innovation_ordering[i].innovation_number > p2.edges_innovation_ordering[j].innovation_number) {
                j++;
            }
        }

        child.build_topo_ordering();
        return child;
    }

    //Mutate - Once the two parents produce a child there will be a chance that the child gets mutated
    void mutate(Network& child, Random& rand) {
        //We create a roullete wheel of possible mutations to do to the child
        //We spin the wheel and apply that mutation. The relative proportions of each mutation are listed here
        //The weightings are the list can be changed to suit one's needs

        //Mutation Options            Roullete weighting
        // 1. Change weight           4                    Pick Random u
        // 2. Change bias             4                                \/
        // 3. Split edge              3                    [1---|2---|3--|4-|5-|6]
        // 4. Disable or Enable node  2
        // 5. Disable or Enable edge  2                    >>> "Split a randomly selected Edge"
        // 6. Add edge                1
        //                            16

        uint32_t u = rand.next_uint() % 16;

        if (u == 0) {
            //Add and edge
            if (child.edges.size() + 1 > MAX_EDGES) return;

            uint32_t node_from_id = child.all_nodes_ids[rand.next_uint() % child.all_nodes_ids.size()];
            uint32_t node_to_id = child.all_nodes_ids[rand.next_uint() % child.all_nodes_ids.size()];

            if (child.nodes[node_from_id].layer_index >= child.nodes[node_to_id].layer_index)
                return;

            Edge edge = { .weight = rand.next_float(),
                         .from_id = node_from_id,
                         .to_id = node_to_id };

            child.add_edge(edge);
        }
        else if (u == 1) {
            if (child.edges.size() + 2 > MAX_EDGES) return;
            if (child.nodes.size() + 1 > MAX_NODES) return;

            uint32_t edge_id = child.all_edges_ids[rand.next_uint() % child.all_edges_ids.size()];
            Edge& edge = child.edges[edge_id];
            edge.is_active = false;

            Node& from_node = child.nodes[edge.from_id];
            Node& to_node = child.nodes[edge.to_id];
            if (from_node.layer_index % 2 == 1 || to_node.layer_index % 2 == 1) return;

            Node new_node = { .layer_index = (from_node.layer_index + to_node.layer_index) / 2u,
                             .activation_type = from_node.activation_type,
                             .activation_param = from_node.activation_param,
                             .bias = rand.next_float() };
            uint32_t new_node_id = child.add_node(new_node);


            Edge edge_1 = { .weight = rand.next_float(),
                            .from_id = from_node.id,
                           .to_id = new_node_id };

            Edge edge_2 = { .weight = rand.next_float(),
                            .from_id = new_node_id,
                            .to_id = to_node.id };

            child.add_edge(edge_1);
            child.add_edge(edge_2);
        }
        else if (u == 2) {
            //Disable or Enable an edge
            uint32_t edge_id = child.all_edges_ids[rand.next_uint() % child.all_edges_ids.size()];
            child.edges[edge_id].is_active = !child.edges[edge_id].is_active;
        }
        else if (3 <= u && u <= 4) {
            //Disable or Enable a node
            uint32_t node_id = child.all_nodes_ids[rand.next_uint() % child.all_nodes_ids.size()];
            if (child.nodes[node_id].type == NODE_TYPE_INPUT || child.nodes[node_id].type == NODE_TYPE_OUTPUT) return;
            child.nodes[node_id].is_active = !child.nodes[node_id].is_active;
        }
        else if (5 <= u && u <= 10) {
            //Change bias
            uint32_t node_id = child.all_nodes_ids[rand.next_uint() % child.all_nodes_ids.size()];
            child.nodes[node_id].bias += 0.1f * rand.next_float();

            if (rand.next_ufloat() < 0.2f) {
                //Change the activation function as well
                if (child.nodes[node_id].type != NODE_TYPE_OUTPUT) {
                  child.nodes[node_id].activation_type = SMOOTH_ACTIVATION_TYPES[rand.next_uint() % SMOOTH_ACTIVATION_TYPES_LEN];
                }         
            }
        }
        else {
            //Change weight
            uint32_t edge_id = child.all_edges_ids[rand.next_uint() % child.all_edges_ids.size()];
            child.edges[edge_id].weight += 0.1f * rand.next_float();
        }
    }


    void modulation_dirichlet_pauli(float x1, float x2, float x3, float& m, float& dmdx1, float& dmdx2, float& dmdx3) {
        float p1 = (x1 - x_min) * (x_max - x1);
        float p2 = (x2 - x_min) * (x_max - x2);
        float p3 = (x3 - x_min) * (x_max - x3);
        float p4 = (x2 - x1);

        m = p1 * p2 * p3 * p4;
        dmdx1 = -2.0f * x1 * p2 * p3 * p4 - p1 * p2 * p3;
        dmdx2 = -2.0f * p1 * x2 * p3 * p4 + p1 * p2 * p3;
        dmdx3 = -2.0f * p1 * p2 * x3 * p4;
    }

    void modulation_2d_exp_decay(float x1, float x2, float& m, float& dmdx1, float& dmdx2) {
        constexpr float a = -1.5f;
        constexpr float b = 1.5f;
        constexpr float k = 1.5f;

        std::function<float(float)> modulate = [a,b,k](float t)->float 
        {
                if (t < a)
                    return expf(k * (t - a));
                else if (t > b)
                    return expf(-k * (t - b));
                else
                    return 1.0f;
        };

        std::function<float(float)> modulate_prime = [a, b, k](float t)->float
            {
                if (t < a)
                    return k * expf(k * (t - a));
                else if (t > b)
                    return -k*expf(-k * (t - b));
                else
                    return 0.0f;
        };

        float m1 = modulate(x1);
        float m2 = modulate(x2);

        m = m1 * m2;
        dmdx1 = m2 * modulate_prime(x1);
        dmdx2 = m1 * modulate_prime(x2);
    }

    void modulated_eval(Network& net, float x1, float x2, float x3, float& y, float& dydx1, float& dydx2, float& dydx3) {
        std::vector<float> f;
        std::vector<std::vector<float>> dfdx;
        std::vector<float> d2fdx2;

        net.eval({ x1,x2,x3 }, f, dfdx, d2fdx2);

        float m = 1.0f, dmdx1 = 0.0f, dmdx2 = 0.0f, dmdx3 = 0.0f;
        modulation_dirichlet_pauli(x1, x2, x3, m, dmdx1, dmdx2, dmdx3);

        y = f[0] * m;
        dydx1 = m * dfdx[0][0] + f[0] * dmdx1;
        dydx2 = m * dfdx[0][1] + f[0] * dmdx2;
        dydx3 = m * dfdx[0][2] + f[0] * dmdx3;
    }

    void modulated_eval(Network& net, float x1, float x2, float& y, float& dydx1, float& dydx2) {
        std::vector<float> f;
        std::vector<std::vector<float>> dfdx;
        std::vector<float> d2fdx2;

        net.eval({ x1,x2}, f, dfdx, d2fdx2);

        float m = 1.0f, dmdx1 = 0.0f, dmdx2 = 0.0f;
        modulation_2d_exp_decay(x1, x2, m, dmdx1, dmdx2);

        y = f[0] * m;
        dydx1 = m * dfdx[0][0] + f[0] * dmdx1;
        dydx2 = m * dfdx[0][1] + f[0] * dmdx2;
    }

    float get_energy(Network& net) {
        float E = 0.0f;
        float norm_sqr = 0.0f;

        for (uint32_t i = 0; i < N; i++) {
            for (uint32_t j = 0; j < N; j++) {
                float x1 = x_min + j * dx;
                float x2 = x_min + i * dx;
                float theta = std::atan2f(x2, x1);

                if (PI/6.0f < theta && theta < PI / 2.0f) {
                    std::vector<float> f, g, h, k;
                    std::vector<std::vector<float>> dfdx, dgdx, dhdx, dkdx;
                    std::vector<float> d2fdx2;

                    net.eval({ x1,x2 }, f, dfdx, d2fdx2);
                    float y = (f[0]);
                    float dydx1 = dfdx[0][0];
                    float dydx2 = dfdx[0][1];

                    norm_sqr += y * y;
                    E += MU_INV * (dydx1 * dydx1 + dydx2 * dydx2) + y * (V_graphene[i * N + j]) * y;
                }
               
            }
        }

        if (norm_sqr < 1e-6f) return FLT_MAX;
        return E / norm_sqr;
    }

    //calculate the fitness of the network. The base fitness is the energy but various penalties/rewards can be added if needed
    float get_fitness(Network& net) {
        //We want to minimize E (maximize -E)
        return -get_energy(net); // -  (penalty terms) + (reward terms) if you need to push the evolution into a certain direction or away from something 
    }
}

using namespace NEAT;



//Drawing
HWND hwnd;
HDC hdc;
BITMAPINFO bmi = {};
constexpr int IMG_WIDTH = N;
constexpr int IMG_HEIGHT = N;
float y_buf[IMG_WIDTH * IMG_HEIGHT] = { 0 };
uint32_t buf[IMG_WIDTH * IMG_HEIGHT] = {0};

void draw_init() {
    hwnd = GetConsoleWindow();
    if (!hwnd) {
        std::cerr << "Failed to find console window.\n";
    }
    hdc = GetDC(NULL);


    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = IMG_WIDTH;

    // Negative height flips the coordinate system so (0,0) is the top-left corner
    bmi.bmiHeader.biHeight = -IMG_HEIGHT;
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32; // 32 bits = 8 bits each for B, G, R, and a filler byte
    bmi.bmiHeader.biCompression = BI_RGB;
}

void draw_psi(Network& net) {
    float y_max = 0.0f;

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float x1 = x_min + j * dx;
            float x2 = x_min + i * dx;
            float r = std::hypot(x1, x2);
            float theta = std::atan2f(x2, x1);

            while (theta > PI / 6.0f) theta -= PI / 3.0f;
            while (theta < PI / 6.0f) theta += PI / 3.0f;

            x1 = r * cos(theta);
            x2 = r * sin(theta);

            std::vector<float> f;
            std::vector<std::vector<float>> dfdx, dgdx, dhdx, dkdx;
            std::vector<float> d2fdx2;

            net.eval({x1, x2 }, f, dfdx, d2fdx2);

            float y = (f[0]);
            if (y > y_max) y_max = y;
            y_buf[i * IMG_WIDTH + j] = y;    
        }
    }

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float x1 = x_min + j * dx;
            float x2 = x_min + i * dx;
            float theta = std::atan2f(x2, x1);

            if (-PI / 6.0f < theta && theta < PI / 6.0f) {
                uint8_t v = (uint8_t)(y_buf[i * IMG_WIDTH + j] * 255.0f / y_max);
                buf[i * IMG_WIDTH + j] = RGB(v, 0, 0);
            }
            else {
                uint8_t v = (uint8_t)(y_buf[i * IMG_WIDTH + j] * 255.0f / y_max);
                buf[i * IMG_WIDTH + j] = RGB(0, 0, v);
            }
            
        }
    }

    StretchDIBits(
        hdc,
        0, 0,       // Destination coordinates on the console screen (X, Y in pixels)
        IMG_WIDTH, IMG_HEIGHT, // Destination width and height
        0, 0,          // Source coordinates inside your buffer
        IMG_WIDTH, IMG_HEIGHT, // Source width and height
        buf,
        &bmi,
        DIB_RGB_COLORS,
        SRCCOPY
    );
}



void save_psi_values(Network& net) {
    std::ofstream py_file("plot_psi_values.py");
    py_file << "import numpy as np\n";
    py_file << "import matplotlib.pyplot as plt\n";
    py_file << "psi = [";
    for (uint32_t i = 0; i < N; i++) {
        py_file << "[";
        for (uint32_t j = 0; j < N; j++) {
            float x1 = x_min + j * dx;
            float x2 = x_min + i * dx;
			
            std::vector<float> f;
            std::vector<std::vector<float>> dfdx;
            std::vector<float> d2fdx2;

            net.eval({ x1,x2 }, f, dfdx, d2fdx2);

            float y =(f[0]);
            py_file << y << ", ";
        }
        py_file << "], ";
    }
    py_file << "]\n";
    py_file << std::format("plt.imshow(psi,origin='lower',extent=({},{},{},{}))\n", x_min, x_max, x_min, x_max);
    py_file << "plt.show()";
    py_file.close();
}

void save_NEAT(Network& net, std::vector<float>& fitness_progression, const std::string& filename) {
    //save the fitness over generations 
    std::ofstream fitness_track_file(filename + "_fitness_track.py");
    fitness_track_file << "import numpy as np\n";
    fitness_track_file << "import matplotlib.pyplot as plt\n";
    fitness_track_file << "generations = " << MAX_GENERATIONS << "\n";
    fitness_track_file << "x_values = np.arange(1," << MAX_GENERATIONS + 1 << ",1)\n";
    fitness_track_file << "y_values = [";
    for (float f : fitness_progression) fitness_track_file << f << ", ";
    fitness_track_file << "]\n";
    fitness_track_file << "plt.plot(x_values,y_values,color='Black')\n";
    fitness_track_file << "plt.title('" << filename << "')\n";
    fitness_track_file << "plt.ylabel('Top Fitness Value')\n";
    fitness_track_file << "plt.xlabel('Generation')\n";
    fitness_track_file << "plt.xlim(1," << MAX_GENERATIONS << ")\n";
    fitness_track_file << "plt.show()";
    fitness_track_file.close();

    //save the graph structure
    net.save_to_file(filename + "_graph_structure.txt");

    //save the psi values
    save_psi_values(net);
}

Network run_NEAT(std::vector<float>& fitness_progression, const std::string& filename) {
    Random rand;

    std::vector<Network> generation;
    std::vector<Network> new_generation;
    std::vector<float> fitness_values(GENERATION_SIZE, 0.0f); //Fitness values list for the current generation

    generation.reserve(GENERATION_SIZE);
    new_generation.reserve(GENERATION_SIZE);

    for (uint32_t i = 0; i < GENERATION_SIZE; i++) { //Init the generation with base networks
        Network net(2, 1);
        net.set_init_config(rand);
        generation.push_back(net);
        std::cout << i << "\t" << get_energy(net) << "\n";
    }

    for (uint32_t gen_step = 0; gen_step < MAX_GENERATIONS; gen_step++) {
        //Set fitness

        float duration = 0.0f;
        {
            Timer timer(&duration);

            std::for_each(std::execution::par, generation.begin(), generation.end(),
                [](Network& net) {
                    net.build_topo_ordering();
                    net.fitness = get_fitness(net);
                    net.build_innovation_ordering();
                }
            );

            //Sort
            std::sort(generation.begin(), generation.end(),
                [](Network& a, Network& b) {
                    return b.fitness < a.fitness;
                });

            //New generation

            //Ellitism
            for (uint32_t i = 0; i < ELITISM_SIZE; i++) {
                new_generation.push_back(generation[i]);
            }

            //Get list of fitness values
            for (uint32_t i = 0; i < GENERATION_SIZE; i++)
                fitness_values[i] = generation[i].fitness;
            fitness_progression[gen_step] = fitness_values[0];

            while (new_generation.size() < GENERATION_SIZE) {
                //Crossover               Change the selection here
                uint32_t parent_1_index = tournement_selection(generation, fitness_values, 20, rand);
                uint32_t parent_2_index = tournement_selection(generation, fitness_values, 20, rand);
                Network child = crossover(generation[parent_1_index], generation[parent_1_index].fitness,
                    generation[parent_2_index], generation[parent_2_index].fitness,
                    rand);

                //Mutation
                if (rand.next_ufloat() < MUTATION_RATE)
                    mutate(child, rand);
                new_generation.push_back(child);
            }

            generation = std::move(new_generation);
            new_generation.clear();
        }
        std::cout << "E=" << get_energy(generation[0]) << '\t' << "Duration=" << duration << '\n';
        draw_psi(generation[0]);
        save_NEAT(generation[0], fitness_progression, filename + "_tmp_");

    }

    return generation[0];
}


int main()
{
    //draw
    draw_init();

    constexpr float atom_pos[6][2] = { {-1.0f, 0.0f}, {-0.5f, 0.87f}, {0.5f, 0.87f}, {1.0f, 0.0f}, {0.5f, -0.87f}, {-0.5f, -0.87f} };
    constexpr float electric_field_strength = 0.0f;
    const float r_min = sqrtf(2.0f) * dx;

    for (uint32_t i = 0; i < N; i++) {
        for (uint32_t j = 0; j < N; j++) {
            float x = x_min + j * dx;
            float y = x_min + i * dx;
            for (uint32_t k = 0; k < 6; k++) {
                float delta_x = x - atom_pos[k][0];
                float delta_y = y - atom_pos[k][1];
                float r = sqrtf(delta_x * delta_x + delta_y * delta_y);
                if (r > r_min) {
                    V_graphene[i * N + j] += -1.0f / r;
                }
                else {
                    V_graphene[i * N + j] += -1.0f / r_min;
                }       
            }

            V_graphene[i * N + j] +=  electric_field_strength * x;

            if ((abs(x) > 1.75f || abs(y) > 1.75f)){
                V_graphene[i * N + j] = 5.0f;
            }
            if ((abs(x) < 0.25f && abs(y) < 0.25f)) {
                V_graphene[i * N + j] = 5.0f;
            }

        }
    }

    std::ofstream py_file("plot_graphene_potential.py");
    py_file << "import numpy as np\n";
    py_file << "import matplotlib.pyplot as plt\n";
    py_file << "V = [";
    for (uint32_t i = 0; i < N; i++) {
        py_file << "[";
        for (uint32_t j = 0; j < N; j++) {
            py_file << V_graphene[i * N + j] << ", ";
        }
        py_file << "], ";
    }
    py_file << "]\n";
    py_file << std::format("plt.imshow(V,origin='lower',extent=({},{},{},{}))\n",x_min,x_max,x_min,x_max);
    py_file << "plt.show()";
    py_file.close();

    std::string filename = std::format("Electron On Graphene eta {}",electric_field_strength);
    std::vector<float> fitness_progression(MAX_GENERATIONS, 0.0f);

    run_NEAT(fitness_progression, filename);
}