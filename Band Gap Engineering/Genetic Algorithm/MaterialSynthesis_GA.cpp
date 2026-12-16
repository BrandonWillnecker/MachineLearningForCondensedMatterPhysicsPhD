#define _SILENCE_ALL_CXX23_DEPRECATION_WARNINGS
#include <iostream>
#include <fstream>
#include <string>
#include <format>
#include <functional>
#include <algorithm>
#include <unordered_map>
#include <chrono>
#include "Eigen/Dense"
#include "Eigen/Eigenvalues"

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

    uint32_t seed() const {
        return m_seed;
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
        start_time_point = std::chrono::steady_clock::now();
    }

    ~Timer() {
        stop();
    }

    void stop() {
        auto end_time_point = std::chrono::steady_clock::now();
        std::chrono::duration<float, std::milli> elapsed = end_time_point - start_time_point;
        *duration = elapsed.count();
    }

private:
    std::chrono::time_point<std::chrono::high_resolution_clock> start_time_point;
    float* duration;

};

//Bechmarking
std::vector<float> benchmark_stack_heights;
std::vector<float> benchmark_matrix_runtimes;


//ENERGY TRANSITION MATRIX
#define SET_COST set_cost //OR set_cost_partial to use the partial energy transition matrix

constexpr uint32_t ENERGY_TRANSITION_MATRIX_ROWS = 3;
constexpr uint32_t ENERGY_TRANSITION_MATRIX_COLS = 5;

constexpr float energy_transition_matrix[ENERGY_TRANSITION_MATRIX_ROWS][ENERGY_TRANSITION_MATRIX_COLS] = 
{
    {1.652509f, 1.714212f, 1.828683f, 1.909139f, 2.045837f},
    {2.025336f, 2.062825f, 2.157357f, 2.317309f, 2.406760f},
    {2.541682f, 2.541035f, 2.717855f, 2.735962f, 2.876592f}
};

constexpr float energy_transition_matrix_partial[ENERGY_TRANSITION_MATRIX_ROWS][ENERGY_TRANSITION_MATRIX_COLS] =
{
    {1.652509f, -1.0f     , 1.828683f, -1.0f     , -1.0f     },
    {-1.0f     , 2.062825f, -1.0f     , 2.317309f, 2.406760f},
    {2.541682f, -1.0f     , 2.717855f, -1.0f     , -1.0f     }
};

//GA PARAMETERS
constexpr uint32_t MAX_GENERATIONS = 100;  //Maximum number of generations that the NEAT algorithm runs for
constexpr uint32_t GENERATION_SIZE = 100;  //Number of indivisuals in a generation
constexpr float    ELITISM_FACTOR  = 0.1f; //Percentage of individuals that are moved from one generation to the next
constexpr float    MUTATION_RATE   = 0.9f; //Chance that a child from crossover gets mutated before moving to the next generation
constexpr uint32_t ELITISM_SIZE    = (uint32_t)(GENERATION_SIZE * ELITISM_FACTOR); //You can specify a proportion for the elitism (ELITISM_FACTOR) or specify the actual number
constexpr uint32_t TOURNEMENT_SIZE = 10;
constexpr float    TOLERANCE       = 1.0f;

//STACK PARAMETERS AND NATERIAL PROPERTIES
constexpr uint32_t MAX_LAYER_COUNT = 5;
constexpr uint32_t MIN_LAYER_COUNT = 3;
constexpr float MAX_LAYER_SIZE = 20.0f;
constexpr float MIN_LAYER_SIZE = 1.0f;
constexpr float dz = 0.1f;
constexpr float MU = 0.0381f;           //h_bar^2/2m   eV / nm^2
constexpr float MU_DZ2 = MU / (dz * dz);

struct MaterialProps{
    std::string name = "";
    float band_gap_energy = 0.0f;
    float electron_affinity = 0.0f;
    float electron_mass = 0.0f;
    float hole_mass = 0.0f;
};

std::vector<MaterialProps> material_properties;
size_t n_materials = 0;

void load_material_properties(){
    material_properties.clear();
    std::ifstream material_properties_file("material_properties.txt");
    material_properties_file >> n_materials;
    std::cout << "Loading " << n_materials << " materials from file\n";
    std::cout << "Name\tBand gap energy\tElectron affinity\tElectron mass\tHole mass\n";

    for (uint32_t i = 0; i < n_materials; i++) {
        std::string material_name;
        float band_gap_energy    = 0.0f;
        float electron_affinity  = 0.0f;
        float electron_mass      = 0.0f;
        float hole_mass          = 0.0f;

        material_properties_file >> material_name;
        material_properties_file >> band_gap_energy;
        material_properties_file >> electron_affinity;
        material_properties_file >> electron_mass;
        material_properties_file >> hole_mass;

        std::cout << material_name << "\t" 
                  << band_gap_energy << "\t" 
                  << electron_affinity << "\t"
                  << electron_mass << "\t" 
                  << hole_mass << "\n";

        material_properties.push_back({ material_name, band_gap_energy, electron_affinity,electron_mass,hole_mass });
    }
}


struct Stack {
    uint32_t layer_types[MAX_LAYER_COUNT] = {};
    float layer_sizes[MAX_LAYER_COUNT] = {};
    uint32_t layer_count = 0;
    float cost = 0.0f;

    Stack() {}

    Stack(uint32_t layer_count) : 
        layer_count(std::clamp(layer_count,MIN_LAYER_COUNT,MAX_LAYER_COUNT)) 
    {}
};

std::unordered_map<std::string, float> stack_scores;

std::string stack_name(const Stack& stack) {
    std::string name;
    for (uint32_t i = 0; i < stack.layer_count; i++) {
        name += material_properties[stack.layer_types[i]].name;
    }
    return name;
}

std::string stack_details(const Stack& stack) {
    std::string s;
    for (uint32_t i = 0; i < stack.layer_count; i++) {
        s += std::format("{} : {}, ", material_properties[stack.layer_types[i]].name, stack.layer_sizes[i]);
    }
    return s;
}

void set_energy_transition_matrix(Stack& stack, Eigen::MatrixXf& stack_energy_transition_matrix) {
    float runtime = 0.0f;
    {
        //Timer timer(&runtime);

    float total_thickness = 0.0f;
    std::vector<float> cumulative_thickness(stack.layer_count, 0.0f);
    for (uint32_t i = 0; i < stack.layer_count; i++) {
        total_thickness += stack.layer_sizes[i];
        cumulative_thickness[i] = total_thickness;
    }

    const uint32_t N = (uint32_t)std::ceil(total_thickness / dz);

    float V_electron_max = -FLT_MAX;
    float V_hole_min = FLT_MAX;

    std::vector<float> m_e(N), m_h(N), V_e(N), V_h(N);
    uint32_t layer_index = 0;
    for (size_t i = 0; i < N; i++) {
        float z = (i + 0.5f) * dz;
        while (layer_index + 1 < stack.layer_count && z >= cumulative_thickness[layer_index]) {
            layer_index++;
        }

        const MaterialProps& mat = material_properties[stack.layer_types[layer_index]];
        m_e[i] = mat.electron_mass;
        m_h[i] = mat.hole_mass;
        V_e[i] = -mat.electron_affinity;
        V_h[i] = V_e[i] - mat.band_gap_energy;

        V_electron_max = std::max(V_electron_max, V_e[i]);
        V_hole_min = std::min(V_hole_min, V_h[i]);
    }

    if (N < 2) { stack_energy_transition_matrix.resize(0, 0); return; }

    Eigen::VectorXf diag_electrons(N), diag_holes(N), off_diag_electrons(N - 1), off_diag_holes(N - 1);

    for (uint32_t i = 0; i < N; i++) {
        diag_electrons[i] = V_e[i];
        diag_holes[i] = V_h[i];
    }

    for (uint32_t i = 0; i + 1 < N; i++) {
        float t_e = MU_DZ2 * 0.5f * (1.0f / m_e[i] + 1.0f / m_e[i + 1]);
        diag_electrons[i] += t_e;
        diag_electrons[i + 1] += t_e;
        off_diag_electrons[i] = -t_e;

        float t_h = MU_DZ2 * 0.5f * (1.0f / m_h[i] + 1.0f / m_h[i + 1]);
        diag_holes[i] -= t_h;
        diag_holes[i + 1] -= t_h;
        off_diag_holes[i] = t_h;
    }

    diag_electrons[0] += MU_DZ2 / m_e[0];
    diag_electrons[N - 1] += MU_DZ2 / m_e[N - 1];

    diag_holes[0] -= MU_DZ2 / m_h[0];
    diag_holes[N - 1] -= MU_DZ2 / m_h[N - 1];

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> E_electrons, E_holes;
    E_electrons.computeFromTridiagonal(diag_electrons, off_diag_electrons, Eigen::EigenvaluesOnly);
    E_holes.computeFromTridiagonal(diag_holes, off_diag_holes, Eigen::EigenvaluesOnly);

    std::vector<float> E_electrons_vec, E_holes_vec;
    for (uint32_t i = 0; i < N; i++) {
        if (E_electrons.eigenvalues()(i) < V_electron_max) {
            E_electrons_vec.push_back(E_electrons.eigenvalues()(i));
        }
        else {
            break;
        }
    }
    for (uint32_t i = N; i-- > 0; ) {
        if (E_holes.eigenvalues()(i) > V_hole_min) {
            E_holes_vec.push_back(E_holes.eigenvalues()(i));
        }
        else {
            break;
        }
    }

    stack_energy_transition_matrix.resize(E_electrons_vec.size(), E_holes_vec.size());
    for (size_t i = 0; i < E_electrons_vec.size(); i++)
        for (size_t j = 0; j < E_holes_vec.size(); j++)
            stack_energy_transition_matrix(i, j) = E_electrons_vec[i] - E_holes_vec[j];

    }

    //Get stack height
    //float stack_height = 0.0f;
    //for (uint32_t i = 0; i < stack.layer_count; i++)
    //   stack_height += stack.layer_sizes[i];

    //benchmark_stack_heights.push_back(stack_height);
    //benchmark_matrix_runtimes.push_back(runtime);

    //if (benchmark_stack_heights.size() == 1000) {
    //    std::cout << "stack_heights = [";
    //    for (float h : benchmark_stack_heights) std::cout << h << ", ";
    //    std::cout << "]\n";
    //    std::cout << "runtimes = [";
    //    for (float r : benchmark_matrix_runtimes) std::cout << std::setprecision(10) << r << ", ";
    //    std::cout << "]\n";
    //    exit(0);
    //}

}

void set_energy_transition_matrix(Stack& stack, Eigen::MatrixXf& stack_energy_transition_matrix
                                 ,std::vector<float>& electron_eigenvalues, std::vector<float>& hole_eigenvalues) 
{
    float total_thickness = 0.0f;
    std::vector<float> cumulative_thickness(stack.layer_count, 0.0f);
    for (uint32_t i = 0; i < stack.layer_count; i++) {
        total_thickness += stack.layer_sizes[i];
        cumulative_thickness[i] += total_thickness;
    }

    const uint32_t N = (uint32_t)std::ceil(total_thickness / dz);

    Eigen::MatrixXf H_electron = Eigen::MatrixXf::Zero(N, N);
    Eigen::MatrixXf H_hole = Eigen::MatrixXf::Zero(N, N);

    float V_electron_max = -FLT_MAX;
    float V_hole_min = FLT_MAX;

    std::vector<float> m_e(N), m_h(N), V_e(N), V_h(N);
    uint32_t layer_index = 0;
    for (size_t i = 0; i < N; i++) {
        float z = (i + 0.5f) * dz;
        while (layer_index + 1 < stack.layer_count && z >= cumulative_thickness[layer_index]) {
            layer_index++;
        }

        const MaterialProps& mat = material_properties[stack.layer_types[layer_index]];
        m_e[i] = mat.electron_mass;
        m_h[i] = mat.hole_mass;
        V_e[i] = -mat.electron_affinity;
        V_h[i] = V_e[i] - mat.band_gap_energy;

        V_electron_max = std::max(V_electron_max, V_e[i]);
        V_hole_min = std::min(V_hole_min, V_h[i]);
    }

    if (N < 2) { stack_energy_transition_matrix.resize(0, 0); return; }

    Eigen::VectorXf diag_electrons(N), diag_holes(N), off_diag_electrons(N - 1), off_diag_holes(N - 1);

    for (uint32_t i = 0; i < N; i++) {
        diag_electrons[i] = V_e[i];
        diag_holes[i] = V_h[i];
    }

    for (uint32_t i = 0; i + 1 < N; i++) {
        float t_e = MU_DZ2 * 0.5f * (1.0f / m_e[i] + 1.0f / m_e[i + 1]);
        diag_electrons[i] += t_e;
        diag_electrons[i + 1] += t_e;
        off_diag_electrons[i] = -t_e;

        float t_h = MU_DZ2 * 0.5f * (1.0f / m_h[i] + 1.0f / m_h[i + 1]);
        diag_holes[i] -= t_h;
        diag_holes[i + 1] -= t_h;
        off_diag_holes[i] = t_h;
    }

    diag_electrons[0] += MU_DZ2 / m_e[0];
    diag_electrons[N - 1] += MU_DZ2 / m_e[N - 1];

    diag_holes[0] -= MU_DZ2 / m_h[0];
    diag_holes[N - 1] -= MU_DZ2 / m_h[N - 1];

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> E_electrons, E_holes;
    E_electrons.computeFromTridiagonal(diag_electrons, off_diag_electrons, Eigen::EigenvaluesOnly);
    E_holes.computeFromTridiagonal(diag_holes, off_diag_holes, Eigen::EigenvaluesOnly);

    for (uint32_t i = 0; i < N; i++) {
        if (E_electrons.eigenvalues()(i) < V_electron_max) {
            electron_eigenvalues.push_back(E_electrons.eigenvalues()(i));
        }
        else {
            break;
        }
    }
    for (uint32_t i = N; i-- > 0; ) {
        if (E_holes.eigenvalues()(i) > V_hole_min) {
            hole_eigenvalues.push_back(E_holes.eigenvalues()(i));
        }
        else {
            break;
        }
    }

    stack_energy_transition_matrix.resize(electron_eigenvalues.size(), hole_eigenvalues.size());
    for (size_t i = 0; i < electron_eigenvalues.size(); i++)
        for (size_t j = 0; j < hole_eigenvalues.size(); j++)
            stack_energy_transition_matrix(i, j) = electron_eigenvalues[i] - hole_eigenvalues[j];
}

void set_cost(Stack& stack){
    Eigen::MatrixXf stack_energy_transition_matrix;
    set_energy_transition_matrix(stack, stack_energy_transition_matrix);

    stack.cost = 0.0f;
    
    int rows = (int)stack_energy_transition_matrix.rows();
    int cols = (int)stack_energy_transition_matrix.cols();

    uint32_t min_rows = std::min(rows, (int)ENERGY_TRANSITION_MATRIX_ROWS);
    uint32_t min_cols = std::min(cols, (int)ENERGY_TRANSITION_MATRIX_COLS);

    for (size_t row = 0; row < min_rows; row++) {
        for (size_t col = 0; col < min_cols; col++) {
            float diff = stack_energy_transition_matrix(row, col) - energy_transition_matrix[row][col];
            stack.cost += std::abs(diff);
        }
    }  

    if (rows == ENERGY_TRANSITION_MATRIX_ROWS && cols == ENERGY_TRANSITION_MATRIX_COLS) return;
    
    constexpr float MISMATCH_FACTOR = 10.0f;
    stack.cost += MISMATCH_FACTOR * std::abs((int)ENERGY_TRANSITION_MATRIX_ROWS - rows);
    stack.cost += MISMATCH_FACTOR * std::abs((int)ENERGY_TRANSITION_MATRIX_COLS - cols);
}

void set_cost_partial(Stack& stack) {
    for (uint32_t i = 0; i < stack.layer_count - 1; i++) {
        if (stack.layer_types[i] == stack.layer_types[i + 1]) {
            stack.cost = FLT_MAX;
            return;
        }
    }
    Eigen::MatrixXf stack_energy_transition_matrix;
    set_energy_transition_matrix(stack, stack_energy_transition_matrix);
    stack.cost = 0.0f;

    if (stack_energy_transition_matrix.rows() == 0 || stack_energy_transition_matrix.cols() == 0) {
        stack.cost = FLT_MAX;
        return;
    }

    uint32_t min_rows = std::min((uint32_t)stack_energy_transition_matrix.rows(), ENERGY_TRANSITION_MATRIX_ROWS);
    uint32_t min_cols = std::min((uint32_t)stack_energy_transition_matrix.cols(), ENERGY_TRANSITION_MATRIX_COLS);

    for (size_t row = 0; row < min_rows; row++) {
        for (size_t col = 0; col < min_cols; col++) {
            if (energy_transition_matrix_partial[row][col] > 0.0f) {
                float diff = stack_energy_transition_matrix(row, col) - energy_transition_matrix_partial[row][col];
                stack.cost += std::abs(diff);
            }     
        }
    }

    uint32_t rows = (uint32_t)stack_energy_transition_matrix.rows();
    uint32_t cols = (uint32_t)stack_energy_transition_matrix.cols();

    if (rows == ENERGY_TRANSITION_MATRIX_ROWS && cols == ENERGY_TRANSITION_MATRIX_COLS) return;

    constexpr float MISMATCH_FACTOR = 20.0f;
    stack.cost += MISMATCH_FACTOR * std::abs((int)ENERGY_TRANSITION_MATRIX_ROWS - (int)rows);
    stack.cost += MISMATCH_FACTOR * std::abs((int)ENERGY_TRANSITION_MATRIX_COLS - (int)cols);
}

void print_stack(const Stack& stack) {
    for (uint32_t layer_index = 0; layer_index < stack.layer_count; layer_index++) {
        std::cout << "Layer " << layer_index
            << ", Material " << material_properties[stack.layer_types[layer_index]].name
            << ", Thickness " << stack.layer_sizes[layer_index] << "\n";
    }
}

Stack create_stack(Random& random) {
    Stack stack;
    stack.layer_count = MIN_LAYER_COUNT + random.next_uint() % (MAX_LAYER_COUNT - MIN_LAYER_COUNT + 1);

    uint32_t index = 0;

    stack.layer_types[index] = random.next_uint() % n_materials;
    stack.layer_sizes[index] = MIN_LAYER_SIZE + random.next_ufloat() * (MAX_LAYER_SIZE - MIN_LAYER_SIZE);
    index++;

    while (index < stack.layer_count) {
        stack.layer_types[index] = random.next_uint() % n_materials;
        while (stack.layer_types[index] == stack.layer_types[index - 1]) {
            stack.layer_types[index] = random.next_uint() % n_materials;
        }
        stack.layer_sizes[index] = MIN_LAYER_SIZE + random.next_ufloat() * (MAX_LAYER_SIZE - MIN_LAYER_SIZE);
        index++;
    }

    SET_COST(stack);
    return stack;
}


std::pair<uint32_t, uint32_t> make_parent_selection(const std::array<Stack,GENERATION_SIZE>& generation, Random& random){
    //First parent
    uint32_t index1 = 0;
    float cost1 = FLT_MAX;
    for (uint32_t i = 0; i < TOURNEMENT_SIZE; i++) {
        uint32_t index = random.next_uint() % GENERATION_SIZE;
        if (generation[index].cost < cost1) {
            cost1 = generation[index].cost;
            index1 = index;
        }
    }

    //second parent
    uint32_t index2 = 0;
    float cost2 = FLT_MAX;
    for (uint32_t i = 0; i < TOURNEMENT_SIZE; i++) {
        uint32_t index = random.next_uint() % GENERATION_SIZE;
        if (generation[index].cost < cost2) {
            cost2 = generation[index].cost;
            index2 = index;
        }
    }

    return { index1,index2 };
}

Stack crossover(const std::array<Stack, GENERATION_SIZE>& generation, std::pair<uint32_t, uint32_t> index_pair, Random& random) {
    const Stack& a = generation[index_pair.first];
    const Stack& b = generation[index_pair.second];

    const Stack& p1 = a.layer_count < b.layer_count ? a : b;
    const Stack& p2 = a.layer_count < b.layer_count ? b : a;

    Stack child;

    child.layer_count = p1.layer_count + random.next_uint() % (p2.layer_count - p1.layer_count + 1);

    if (child.layer_count < MIN_LAYER_COUNT) return create_stack(random);

    uint32_t layer_index = 0;
    for (; layer_index < p1.layer_count;layer_index++) {
        if (random.next_ufloat() < 0.5f) {
            child.layer_sizes[layer_index] = p1.layer_sizes[layer_index];
            child.layer_types[layer_index] = p1.layer_types[layer_index];
        }
        else {
            child.layer_sizes[layer_index] = p2.layer_sizes[layer_index];
            child.layer_types[layer_index] = p2.layer_types[layer_index];
        }
    }
    for (; layer_index < child.layer_count; layer_index++) {
        child.layer_sizes[layer_index] = p2.layer_sizes[layer_index];
        child.layer_types[layer_index] = p2.layer_types[layer_index];
    }

    //merge layers
    uint32_t i = 0;
    uint32_t current_type = child.layer_types[0];
    float current_size = child.layer_sizes[0];

    for (uint32_t j = 1; j < child.layer_count; j++) {
        if (child.layer_types[j] == current_type) {
            current_size += child.layer_sizes[j];
        }
        else {
            child.layer_types[i] = current_type;
            child.layer_sizes[i++] = std::clamp(current_size, MIN_LAYER_SIZE, MAX_LAYER_SIZE);
            current_type = child.layer_types[j];
            current_size = child.layer_sizes[j];
        }
    }

    child.layer_types[i] = current_type;
    child.layer_sizes[i++] = std::clamp(current_size, MIN_LAYER_SIZE, MAX_LAYER_SIZE);
    child.layer_count = i;

    if (child.layer_count < MIN_LAYER_COUNT) return create_stack(random);

    return child;
}

void mutate(Stack& stack, Random& random){

    //constexpr uint32_t swap_to_type[16][3] = {{13,12,5},{10,6,9},{3,14,12},{14,2,15},{5,0,13},{12,10,13},{1,9,10},{8,15,1},{15,7,1},{1,6,10},{9,1,12},{2,5,10},{13,0,10},{0,12,6},{3,15,8},{8,7,1}};

    float u = random.next_ufloat();
    if (u < 0.5f) {
        //Change the thickness
        uint32_t rand_layer = random.next_uint() % stack.layer_count;
        stack.layer_sizes[rand_layer] *= 1.5f * random.next_ufloat();   
        stack.layer_sizes[rand_layer] = std::clamp(stack.layer_sizes[rand_layer], MIN_LAYER_SIZE, MAX_LAYER_SIZE);
    }
    else if (u < 0.6f) {
        //Change the type
        uint32_t rand_layer = random.next_uint() % stack.layer_count;
        //stack.layer_types[rand_layer] = swap_to_type[stack.layer_types[rand_layer]][random.next_uint() % 3];
        stack.layer_types[rand_layer] = random.next_uint() % n_materials;
    }
    else if(u < 0.8f && stack.layer_count < MAX_LAYER_COUNT){
        //Add a layer
        stack.layer_types[stack.layer_count] = random.next_uint() % n_materials;
        stack.layer_sizes[stack.layer_count] = MIN_LAYER_SIZE + random.next_ufloat() * (MAX_LAYER_SIZE - MIN_LAYER_SIZE);
        stack.layer_count++; 
    }
    else if (stack.layer_count > MIN_LAYER_COUNT) {
        //Remove a layer
        uint32_t rand_layer = random.next_uint() % (stack.layer_count - 1);
        for (uint32_t i = rand_layer + 1; i < stack.layer_count; i++) {
            stack.layer_sizes[i - 1] = stack.layer_sizes[i];
            stack.layer_types[i - 1] = stack.layer_types[i];
        }
        stack.layer_count--;
    }

    //merge layers
    uint32_t i = 0;
    uint32_t current_type = stack.layer_types[0];
    float current_size = stack.layer_sizes[0];

    for (uint32_t j = 1; j < stack.layer_count; j++) {
        if (stack.layer_types[j] == current_type) {
            current_size += stack.layer_sizes[j];
        }
        else {
            stack.layer_types[i] = current_type;
            stack.layer_sizes[i++] = std::clamp(current_size, MIN_LAYER_SIZE, MAX_LAYER_SIZE);
            current_type = stack.layer_types[j];
            current_size = stack.layer_sizes[j];
        }
    }

    stack.layer_types[i] = current_type;
    stack.layer_sizes[i++] = std::clamp(current_size, MIN_LAYER_SIZE, MAX_LAYER_SIZE);
    stack.layer_count = i;

    if (stack.layer_count < MIN_LAYER_COUNT) stack = create_stack(random);
}


float run_ga(std::array<Stack, GENERATION_SIZE>& generation, Random& random, std::vector<float>& costs, std::vector<float>& durs) {
    std::array<Stack, GENERATION_SIZE> new_generation;
   
    float duration = 0.0f;
    for (uint32_t generation_step = 0; generation_step < MAX_GENERATIONS; generation_step++) {
        {
            Timer timer(&duration);
            //Sort the generation...sort only top 10 since we are using tournament selection
            std::partial_sort(generation.begin(), generation.begin() + ELITISM_SIZE, generation.end(),
                [](Stack& stack1, Stack& stack2) {
                    return stack1.cost < stack2.cost; 
                }
            );

            costs[generation_step] = generation[0].cost;

            //New generation
            uint32_t index = 0;

            //Push elites   
            while (index < ELITISM_SIZE) {
                new_generation[index] = generation[index];
                index++;
            }

            while (index < GENERATION_SIZE) {
                //Crossover and Mutation
                std::pair<uint32_t, uint32_t> index_pair = make_parent_selection(generation, random);
                Stack child = crossover(generation, index_pair, random);

                //child mutation
                if (random.next_ufloat() < MUTATION_RATE) 
                    mutate(child, random);

                //add child
                SET_COST(child);         
                new_generation[index] = child;
                index++;
            }

            std::swap(generation, new_generation);
        }

        for (const Stack& stack : generation) {
            std::string name = stack_name(stack);
            if (stack_scores.contains(name)) {
                stack_scores.at(name) = (stack_scores.at(name) + stack.cost) * 0.5f;
            }
            else {
                stack_scores.insert({ name, stack.cost });
            }
        }

        for (uint32_t i = ELITISM_SIZE; i < GENERATION_SIZE; i++) {
            if (stack_scores.at(stack_name(generation[i])) > 10.0f * TOLERANCE) {
                generation[i] = create_stack(random);
            }
        }

        durs[generation_step] = duration;
        std::cout << "[" << generation_step << "] COST = " << generation[0].cost << 
            ", AVE COST = " << generation[0].cost / (ENERGY_TRANSITION_MATRIX_ROWS * ENERGY_TRANSITION_MATRIX_COLS) <<
            ", STACK = " << stack_details(generation[0]) << "\n";
    }

    return generation[0].cost;
}


void benchmark() {
    load_material_properties();

    constexpr uint32_t BENCHMARK_RUNS = 1000;
    std::vector<float> durations(BENCHMARK_RUNS, 0.0f);
    float duration = 0.0f;

    std::array<Stack, GENERATION_SIZE> generation;
    Random random;

    std::vector<float> costs(MAX_GENERATIONS, 0.0f);
    std::vector<float> durs(MAX_GENERATIONS, 0.0f);

    for (uint32_t i = 0; i < BENCHMARK_RUNS; i++) {
        {
            Timer timer(&duration);

            //Init generation
            //std::cout << "Initialising the generation...\n";
            for (uint32_t i = 0; i < GENERATION_SIZE; i++) {
                uint32_t num_layers = MIN_LAYER_COUNT + random.next_uint() % (MAX_LAYER_COUNT - MIN_LAYER_COUNT + 1);
                generation[i].layer_count = num_layers;
                for (uint32_t layer_index = 0; layer_index < num_layers; layer_index++) {
                    generation[i].layer_types[layer_index] = random.next_uint() % n_materials;
                    generation[i].layer_sizes[layer_index] = MIN_LAYER_SIZE + random.next_ufloat() * (MAX_LAYER_SIZE - MIN_LAYER_SIZE);
                }
                SET_COST(generation[i]);
            }

            run_ga(generation, random, costs, durs);
        }
            
        durations[i] = duration;
        std::cout << i << " " << duration << " ms\n";
    }

    //Save runtime data
    std::string filename = "material_synthesis_ga_runtime.py";
    std::ofstream timer_plot_py(filename);
    timer_plot_py << "import numpy as np\n";
    timer_plot_py << "import matplotlib.pyplot as plt\n";
    timer_plot_py << "durations = [";
    for (float dur : durations) timer_plot_py << dur << ", ";
    timer_plot_py << "]\n";
    timer_plot_py << "dur_ave = np.mean(durations)\n";
    timer_plot_py << "dur_med = np.median(durations)\n";
    timer_plot_py << "dur_std = np.std(durations)\n";
    timer_plot_py << "dur_min = np.min(durations)\n";
    timer_plot_py << "dur_max = np.max(durations)\n";
    timer_plot_py << "dur_q1, dur_q3 = np.quantile(durations, [0.25, 0.75])\n";
    timer_plot_py << "print('Ave=',dur_ave,', Med=',dur_med,', Std=',dur_std,', Min=',dur_min,', Max=',dur_max,', Q1=',dur_q1,', Q3=',dur_q3)\n";
    timer_plot_py << "plt.hist(durations,bins=100)\n";
    timer_plot_py << "plt.title('GA runtimes for 1K iterations')\n";
    timer_plot_py << "plt.xlabel('Runtime (ms)')\n";
    timer_plot_py << "plt.ylabel('Frequency')\n";
    timer_plot_py << "plt.show()";
    timer_plot_py.close();

    system(filename.c_str());
}

void convergence_check() {
    load_material_properties();

    constexpr uint32_t CONVERGENCE_RUNS = 1000;

    std::array<Stack, GENERATION_SIZE> generation;
    std::array<Stack, GENERATION_SIZE> new_generation;
    Random random;


    std::vector<float> costs;
    uint32_t counter = 0;

    for (uint32_t run = 0; run < CONVERGENCE_RUNS; run++) {

        //Init generation
        //std::cout << "Initialising the generation...\n";
        for (uint32_t i = 0; i < GENERATION_SIZE; i++) {
            uint32_t num_layers = MIN_LAYER_COUNT + random.next_uint() % (MAX_LAYER_COUNT - MIN_LAYER_COUNT + 1);
            generation[i].layer_count = num_layers;
            for (uint32_t layer_index = 0; layer_index < num_layers; layer_index++) {
                generation[i].layer_types[layer_index] = random.next_uint() % n_materials;
                generation[i].layer_sizes[layer_index] = MIN_LAYER_SIZE + random.next_ufloat() * (MAX_LAYER_SIZE - MIN_LAYER_SIZE);
            }
            SET_COST(generation[i]);
        }

        Stack best_stack;

        for (uint32_t generation_step = 0; generation_step < MAX_GENERATIONS; generation_step++) {

            //Sort the generation...sort only top 10 since we are using tournament selection
            std::partial_sort(generation.begin(), generation.begin() + ELITISM_SIZE, generation.end(),
                [](Stack& stack1, Stack& stack2) {return stack1.cost < stack2.cost; }
            );

            //best so far
            best_stack = generation[0];

            //New generation
            uint32_t index = 0;

            //Push elites   
            while (index < ELITISM_SIZE) {
                new_generation[index] = generation[index];
                index++;
            }

            while (index < GENERATION_SIZE) {
                //Crossover and Mutation
                std::pair<uint32_t, uint32_t> index_pair = make_parent_selection(generation, random);
                Stack child = crossover(generation, index_pair, random);
                //child mutation
                if (random.next_ufloat() < MUTATION_RATE)
                    mutate(child, random);
                //add child
                SET_COST(child);
                new_generation[index] = child;
                index++;
            }        

            std::swap(generation, new_generation);    
        } 

        costs.push_back(best_stack.cost / (float)(ENERGY_TRANSITION_MATRIX_ROWS * ENERGY_TRANSITION_MATRIX_COLS));

        if (best_stack.cost / (float)(ENERGY_TRANSITION_MATRIX_ROWS * ENERGY_TRANSITION_MATRIX_COLS) < TOLERANCE) {
            counter++;
        }

        std::cout << run << " " << best_stack.cost << "  COUNTER = " << counter << " OF " << run + 1 << "\n";
    }

    std::ofstream pyfile("convergence_behaviour.py");
    pyfile << "import numpy as np\n";
    pyfile << "import matplotlib.pyplot as plt\n";

    pyfile << "costs = [";
    for (float cost : costs) pyfile << cost << ", ";
    pyfile << "]\n";

}

void save_to_file(const std::string& filename, Stack stack, const std::vector<float>& costs, const std::vector<float>& runtimes) {
    std::ofstream pyfile(filename);

    std::string quantum_well_name;
    for (uint32_t i = 0; i < stack.layer_count - 1; i++) {
        quantum_well_name += material_properties[stack.layer_types[i]].name + " / ";
    }
    quantum_well_name += material_properties[stack.layer_types[stack.layer_count - 1]].name;

    pyfile << "import numpy as np\n";
    pyfile << "import matplotlib.pyplot as plt\n";

    pyfile << std::format("ROWS = {}\n", ENERGY_TRANSITION_MATRIX_ROWS);
    pyfile << std::format("COLS = {}\n", ENERGY_TRANSITION_MATRIX_COLS);
    pyfile << std::format("MAX_GENERATIONS = {}\n", MAX_GENERATIONS);

    pyfile << "energy_transition_matrix = [";
    for (uint32_t row = 0; row < ENERGY_TRANSITION_MATRIX_ROWS; row++) {
        pyfile << '[';
        for (uint32_t col = 0; col < ENERGY_TRANSITION_MATRIX_COLS; col++) {
            pyfile << energy_transition_matrix[row][col] << ',';
        }
        pyfile << "], ";
    }
    pyfile << "]\n";

    Eigen::MatrixXf stack_energy_transition_matrix;
    std::vector<float> electron_eigenvalues;
    std::vector<float> hole_eigenvalues;
    set_energy_transition_matrix(stack, stack_energy_transition_matrix, electron_eigenvalues, hole_eigenvalues);
    pyfile << "energy_transition_matrix_found = [";
    for (uint32_t row = 0; row < ENERGY_TRANSITION_MATRIX_ROWS; row++) {
        pyfile << '[';
        for (uint32_t col = 0; col < ENERGY_TRANSITION_MATRIX_COLS; col++) {
            pyfile << stack_energy_transition_matrix(row,col) << ',';
        }
        pyfile << "], ";
    }
    pyfile << "]\n";

    pyfile << "electron_energies = [";
    for (float E : electron_eigenvalues) pyfile << E << ", ";
    pyfile << "]\n";

    pyfile << "hole_energies = [";
    for (float E : hole_eigenvalues) pyfile << E << ", ";
    pyfile << "]\n";

    pyfile << "layer_types = [";
    for (uint32_t i = 0; i < stack.layer_count; i++) pyfile << "'" << material_properties[stack.layer_types[i]].name << "' , ";
    pyfile << "]\n";

    pyfile << "thicknesses = [";
    for (uint32_t i = 0; i < stack.layer_count; i++) pyfile << stack.layer_sizes[i] << ", ";
    pyfile << "]\n";

    pyfile << "Eg = [";
    for (uint32_t i = 0; i < stack.layer_count; i++) pyfile << material_properties[stack.layer_types[i]].band_gap_energy << ", ";
    pyfile << "]\n";

    pyfile << "X = [";
    for (uint32_t i = 0; i < stack.layer_count; i++) pyfile << material_properties[stack.layer_types[i]].electron_affinity << ", ";
    pyfile << "]\n";

    pyfile << "fitness = [";
    for (float f : costs) pyfile << -f << ", ";
    pyfile << "]\n";

    std::vector<float> cumulative_runtimes(MAX_GENERATIONS, 0.0f);

    pyfile << "runtimes = [";
    for (uint32_t i = 0; i < MAX_GENERATIONS; i++) {
        if (i > 0) 
            cumulative_runtimes[i] = cumulative_runtimes[i - 1] + runtimes[i]/1000.0f;
        pyfile << runtimes[i] << ", ";
    }
    pyfile << "]\n";

    pyfile << "ave_runtime = np.mean(runtimes)\n";

    pyfile << "cumulative_runtimes = [";
    for (float r : cumulative_runtimes) pyfile << r << ", ";
    pyfile << "]\n";

    pyfile << "x_values = np.arange(0,MAX_GENERATIONS)\n";

    float sum_err = 0.0f;

    pyfile << "abs_error_matrix = [";
    for (uint32_t row = 0; row < ENERGY_TRANSITION_MATRIX_ROWS; row++) {
        pyfile << '[';
        for (uint32_t col = 0; col < ENERGY_TRANSITION_MATRIX_COLS; col++) {
            float err = std::abs(energy_transition_matrix[row][col] - stack_energy_transition_matrix(row, col));
            sum_err += err;
            pyfile << err << ',';
        }
        pyfile << "], ";
    }
    pyfile << "]\n";

    pyfile << std::format("sum_error = {}\n", sum_err);

    pyfile << "rel_error_matrix = [";
    for (uint32_t row = 0; row < ENERGY_TRANSITION_MATRIX_ROWS; row++) {
        pyfile << '[';
        for (uint32_t col = 0; col < ENERGY_TRANSITION_MATRIX_COLS; col++) {
            pyfile << std::abs(energy_transition_matrix[row][col] - stack_energy_transition_matrix(row, col))/energy_transition_matrix[row][col] << ',';
        }
        pyfile << "], ";
    }
    pyfile << "]\n";

    pyfile << "thermal_error_matrix = [";
    for (uint32_t row = 0; row < ENERGY_TRANSITION_MATRIX_ROWS; row++) {
        pyfile << '[';
        for (uint32_t col = 0; col < ENERGY_TRANSITION_MATRIX_COLS; col++) {
            float abs_error = std::abs(energy_transition_matrix[row][col] - stack_energy_transition_matrix(row, col));
            float thermal_error = abs_error / 0.026f;
            pyfile << thermal_error << ',';
        }
        pyfile << "], ";
    }
    pyfile << "]\n";


    pyfile << "print('Layer Types',layer_types)\n";
    pyfile << "print('Thicknesses',thicknesses)\n";
    pyfile << "print('Sum Error',sum_error,'eV')\n";
    pyfile << "print('Ave Sum Error',sum_error/15)\n";
    pyfile << "print('Average Runtime',ave_runtime,'ms')\n";
    pyfile << "print('Abs Error Matrix\\n',np.matrix(abs_error_matrix))\n";
    pyfile << "print('Rel Error Matrix\\n',np.matrix(rel_error_matrix))\n";
    pyfile << "print('Thermal Error Matrix\\n',np.matrix(thermal_error_matrix))\n";
    
    pyfile << "plt.figure(1)\n";;
    pyfile << "plt.plot(x_values,fitness,color='Black')\n";
    pyfile << "plt.title('Fitness vs. Generation')\n";
    pyfile << "plt.ylabel('Top Fitness Value')\n";
    pyfile << "plt.xlabel('Generation')\n";
    pyfile << "plt.ylim(min(fitness),5)\n";
    pyfile << "plt.xlim(0,x_values[-1])\n";

    pyfile << "plt.figure(2)\n";
    pyfile << "plt.plot(x_values,runtimes,color='Black')\n";
    pyfile << "plt.title('Runtime Per Generation')\n";
    pyfile << "plt.ylabel('Runtime (ms)')\n";
    pyfile << "plt.xlabel('Generation')\n";
    pyfile << "plt.xlim(0,x_values[-1])\n";

    pyfile << "plt.figure(3)\n";
    pyfile << "plt.plot(x_values,cumulative_runtimes,color='Black')\n";
    pyfile << "plt.title('Cumulative Runtime Per Generation')\n";
    pyfile << "plt.ylabel('Cumulative Runtime (s)')\n";
    pyfile << "plt.xlabel('Generation')\n";
    pyfile << "plt.ylim(0,cumulative_runtimes[-1])\n";
    pyfile << "plt.xlim(0,x_values[-1])\n";

    pyfile << "plt.figure(4)\n";
    pyfile << "x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']\n";
    pyfile << "y_labels = ['$e_1$', '$e_2$', '$e_3$']\n";
    pyfile << "plt.xticks(ticks=range(len(x_labels)), labels=x_labels)\n";
    pyfile << "plt.yticks(ticks=range(len(y_labels)), labels=y_labels)\n";      
    pyfile << std::format("plt.title('Absolute Errors for Tansition Energies\\n{}')\n", quantum_well_name);
    pyfile << "plt.imshow(abs_error_matrix)\n";
    pyfile << "plt.colorbar()\n";

    pyfile << "plt.figure(5)\n";
    pyfile << "x_labels = ['$h_1$', '$h_2$', '$h_3$', '$h_4$','$h_5$']\n";
    pyfile << "y_labels = ['$e_1$', '$e_2$', '$e_3$']\n";
    pyfile << "plt.xticks(ticks=range(len(x_labels)), labels=x_labels)\n";
    pyfile << "plt.yticks(ticks=range(len(y_labels)), labels=y_labels)\n";
    pyfile << std::format("plt.title('Relative Errors for Transition Energies\\n{}')\n", quantum_well_name);
    pyfile << "plt.imshow(rel_error_matrix)\n";
    pyfile << "plt.colorbar()\n";

    pyfile << "plt.figure(6)\n";
    pyfile << "n = len(thicknesses)\n";
    pyfile << "z = 0\n";
    pyfile << "x1_values = []\n";
    pyfile << "y1_values = []\n";
    pyfile << "for i in range(n):\n";
    pyfile << "    plt.plot([z,z+thicknesses[i]],[-X[i],-X[i]],color='Blue')\n";
    pyfile << "    if i<n-1:\n";
    pyfile << "        plt.plot([z+thicknesses[i],z+thicknesses[i]],[-X[i],-X[i+1]],color='Blue')\n";  
    pyfile << "    plt.plot([z,z+thicknesses[i]],[-X[i]-Eg[i],-X[i]-Eg[i]],color='Red')\n";
    pyfile << "    if i<n-1:\n";
    pyfile << "        plt.plot([z+thicknesses[i],z+thicknesses[i]],[-X[i]-Eg[i],-X[i+1]-Eg[i+1]],color='Red')\n";
    pyfile << "    z += thicknesses[i]\n";
    pyfile << "for row in range(ROWS):\n";
    pyfile << "    plt.plot([0,z],[electron_energies[row],electron_energies[row]],color='Black')\n";
    pyfile << "for col in range(COLS):\n";
    pyfile << "    plt.plot([0,z],[hole_energies[col],hole_energies[col]],color='Black')\n";   
    pyfile << std::format("plt.title('Quantum Well\\n{}')\n",quantum_well_name);
    pyfile << "plt.xlabel('Height (nm)')\n";
    pyfile << "plt.ylabel('Energy (eV)')\n";
    pyfile << "plt.xlim(0,z)\n"; 
    pyfile << "plt.show()";
}

int main()
{
   convergence_check();
   exit(0);

    //benchmark();
    //exit(0);

    load_material_properties();

    std::array<Stack, GENERATION_SIZE> generation;
    Random random;

    float cost = FLT_MAX;

    while (cost > TOLERANCE) {
        //Init generation

        std::cout << "Initialising the generation...\n";
        for (uint32_t i = 0; i < GENERATION_SIZE; i++) {
            generation[i] = create_stack(random);
        }
        
        std::vector<float> costs(MAX_GENERATIONS, 0.0f);
        std::vector<float> runtimes(MAX_GENERATIONS, 0.0f);

        run_ga(generation, random, costs, runtimes);
        cost = generation[0].cost;

        if (cost <= TOLERANCE) {
            save_to_file(std::format("full_matrix_plots_{}.py", cost), generation[0], costs, runtimes);
        }     
    }
    
   
}