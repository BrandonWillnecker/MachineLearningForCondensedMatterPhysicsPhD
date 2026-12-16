#include <numeric>
#include <iostream>
#include <fstream>
#include <format>
#include <vector>
#include "Eigen/Dense"
#include "NeuralNetwork.h"

//Lattice params
constexpr float x_min = -4.5f;
constexpr float x_max = 4.5f;
constexpr float y_min = -3.0f;
constexpr float y_max = 3.0f;
constexpr uint32_t PIXEL_COUNT = 100;
constexpr uint32_t CONV_SIZE = 3;
constexpr uint32_t INPUT_VEC_SIZE = 4 * (PIXEL_COUNT - CONV_SIZE) * (PIXEL_COUNT - CONV_SIZE);
constexpr uint32_t OUTPUT_VEC_SIZE = PIXEL_COUNT * PIXEL_COUNT;
constexpr float dx = (x_max - x_min) / PIXEL_COUNT;
constexpr float dy = (y_max - y_min) / PIXEL_COUNT;
const float dr = sqrtf(dx * dx + dy * dy);

constexpr float r0 = 1.0f;
constexpr float De = 5.0f;
constexpr float a = 1.4f;

constexpr float param_lattice_potential = 7.0f;
constexpr float param_electron_inv_mass = 1e-4f;

//Orbital gaussian basis params
constexpr float PI = 3.14159265359f;
constexpr float g_alpha = 3.5f;
const float g_norm = sqrtf(2.0f * g_alpha / PI);

//Vxc params
const float VXC_NORM = -sqrtf(2.0f) / PI;

//Training info
constexpr uint32_t TRAINING_SIZE = 10;
constexpr uint32_t BATCH_SIZE = 10;
constexpr uint32_t MAX_EPOCHS = 2000;
constexpr float LEARNING_RATE = 0.1f;


Random random;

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
        return m_data[i * m_size3 + j * m_size2 + k * m_size + l];
    }

    const float& operator()(size_t i, size_t j, size_t k, size_t l) const {
        return m_data[i * m_size3 + j * m_size2 + k * m_size + l];
    }

    size_t size() const { return m_size; }
};

namespace lat
{
    static float bond_V(float r) {
        float ex = 1.0f - expf(-a * (r - r0) * (r - r0));
        return De * (ex * ex - 1.0f);
    }

    static void get_neighbours(const std::vector<pt>& atoms, uint32_t index, std::vector<uint32_t>& ns) {
        for (uint32_t j = 0; j < atoms.size(); j++) {
            if (index == j || atoms[j].is_flagged) continue;
            float r_sqr = get_r_sqr(atoms[index], atoms[j]);
            if (0.8f < r_sqr && r_sqr < 1.2f)
                ns.push_back(j);
        }
    }

    static float get_neighbour_E(const std::vector<pt>& atoms, const std::vector<uint32_t>& indices) {
        std::vector<uint32_t> ns;
        for (uint32_t i : indices) get_neighbours(atoms, i, ns);
        float E = 0.0f;
        for (uint32_t i : indices) {
            for (uint32_t j : ns) {
                E += bond_V(get_r(atoms[i], atoms[j]));
            }
        }
        return E;
    }

    static void relax_lattice(std::vector<pt>& atoms, const std::vector<uint32_t>& indices) {
        float E_prev = get_neighbour_E(atoms, indices);
        for (uint32_t step = 0; step < 100; step++) {
            for (uint32_t i : indices) {
                float x = atoms[i].x;
                float y = atoms[i].y;
                float delta_x = random.next_float() * 0.1f;
                float delta_y = random.next_float() * 0.1f;
                atoms[i].x = x + delta_x;
                atoms[i].y += y + delta_y;
                float E_new = get_neighbour_E(atoms, indices);
                if (E_new < E_prev) {
                    E_prev = E_new;
                }
                else {
                    atoms[i].x = x;
                    atoms[i].y = y;
                }
            }
        }
    }

    static void gen_lattice(std::vector<pt>& atoms) {
        constexpr float h = 0.866f;
        constexpr uint32_t rows = 7;
        constexpr uint32_t pts_per_row = 6;

        float steps[2] = { 0.0f,0.0f };
        float x = 0.0f;
        float y = 0.0f;

        for (uint32_t row = 0; row < rows; row++) {
            y = row * h;
            if (row % 2) {
                x = -1.0f;
                steps[0] = 2.0f;
                steps[1] = 1.0f;
            }
            else {
                x = -0.5f;
                steps[0] = 1.0f;
                steps[1] = 2.0f;
            }
            for (uint32_t j = 0; j < pts_per_row; j++) {
                atoms.push_back({ .x = x - 3.0f, .y = y - 2.6f });
                x += steps[j % 2];
            }
        }

    }

    static void gen_stonewales_lattice(std::vector<pt>& atoms) {
        gen_lattice(atoms);
        uint32_t i = random.next_uint() % atoms.size();
        std::vector<uint32_t> ns;
        get_neighbours(atoms, i, ns);
        uint32_t j = ns[random.next_uint() % ns.size()];
        float x1 = atoms[i].x; float y1 = atoms[i].y;
        float x2 = atoms[j].x; float y2 = atoms[j].y;
        atoms[i].x = (x1 + x2 + y1 - y2) * 0.5f;
        atoms[i].y = (-x1 + x2 + y1 + y2) * 0.5f;
        atoms[j].x = (x1 + x2 - y1 + y2) * 0.5f;
        atoms[j].y = (x1 - x2 + y1 + y2) * 0.5f;
        relax_lattice(atoms, { i,j });
    }

    static void gen_vacancy_lattice(std::vector<pt>& atoms) {
        gen_lattice(atoms);
        uint32_t i = random.next_uint() % atoms.size();
        std::vector<uint32_t> ns;
        get_neighbours(atoms, i, ns);
        uint32_t j = ns[random.next_uint() % ns.size()];
        atoms[i].is_flagged = true;
        relax_lattice(atoms, ns);
        atoms.erase(atoms.begin() + i);
    }

    static void save_lattice(const std::vector<pt>& atoms, const std::string& filename) {
        std::ofstream py_file(filename + ".py");
        py_file << "import numpy as np\n";
        py_file << "import matplotlib.pyplot as plt\n";
        py_file << "atoms = [";
        for (pt p : atoms) py_file << std::format("({},{}), ", p.x, p.y);
        py_file << "]\n";
        py_file << "xs = [p[0] for p in atoms]\n";
        py_file << "ys = [p[1] for p in atoms]\n";
        py_file << "plt.scatter(xs,ys,color='Black')\n";
        py_file << "plt.show()";
        py_file.close();
    }
}

namespace dft
{
    static void get_R_sqr(const std::vector<pt>& atoms, Eigen::MatrixXf& R_sqr) {
        uint32_t n = (uint32_t)atoms.size();
        for (uint32_t i = 0; i < n; i++) {
            for (uint32_t j = i; j < n; j++) {
                float r_sqr = get_r_sqr(atoms[i], atoms[j]);
                R_sqr(i, j) = r_sqr;
                R_sqr(j, i) = r_sqr;
            }
        }
    }

    static void get_G(const Eigen::MatrixXf& R_sqr, Eigen::MatrixXf& G) {
        uint32_t n = (uint32_t)G.rows();
        for (uint32_t i = 0; i < n; i++) {
            for (uint32_t j = i + 1; j < n; j++) {
                float g_overlap = expf(-0.5f * g_alpha * R_sqr(i, j));
                G(i, j) = g_overlap;
                G(j, i) = g_overlap;
            }
            G(i, i) = 1.0f;
        }
    }

    static void get_T(const Eigen::MatrixXf& R_sqr, const Eigen::MatrixXf& G, Eigen::MatrixXf& T) {
        uint32_t n = (uint32_t)T.rows();
        for (uint32_t i = 0; i < n; i++) {
            for (uint32_t j = i + 1; j < n; j++) {
                float T_energy = param_electron_inv_mass * g_alpha * (1.0f - 0.5f * g_alpha * R_sqr(i, j)) * G(i, j);
                T(i, j) = T_energy;
                T(j, i) = T_energy;
            }
            T(i, i) = param_electron_inv_mass * g_alpha;
        }
    }

    static void get_ERI(const std::vector<pt>& atoms, const Eigen::MatrixXf& R_sqr, array4& ERI) {
        constexpr float NORM = 8.746709163812431f; // pi^(5/2)/2

        uint32_t n = (uint32_t)atoms.size();

        std::vector<std::pair<uint32_t, uint32_t>> pairs;
        for (uint32_t i = 0; i < n; i++) {
            for (uint32_t j = i; j < n; j++) {
                pairs.push_back({ i,j });
            }
        }

        for (const auto& [i, j] : pairs) {
            pt Ri = atoms[i]; pt Rj = atoms[j];
            pt R_ij = { (Ri.x + Rj.x) * 0.5f, (Ri.y + Rj.y) * 0.5f };
            float K_ij = std::expf(-0.5f * g_alpha * R_sqr(i, j));

            for (const auto& [k, l] : pairs) {
                pt Rk = atoms[k]; pt Rl = atoms[l];
                pt R_kl = { (Rk.x + Rl.x) * 0.5f, (Rk.y + Rl.y) * 0.5f };
                float K_kl = std::expf(-0.5f * g_alpha * R_sqr(k, l));

                float R = get_r(R_ij, R_kl);
                float boys_func = 1.0f;
                if (R > 0.001f) {
                    boys_func = std::erf(R) / R;
                }
                float value = NORM * K_ij * K_kl * boys_func;

                //(i,j,k,l), (j,i,k,l), (i,j,l,k), (j,i,l,k), (k, l, i, j), (l, k, i, j), (k, l, j, i), (l, k, j, i)
                ERI(i, j, k, l) = value;
                ERI(j, i, k, l) = value;
                ERI(i, j, l, k) = value;
                ERI(j, i, l, k) = value;
                ERI(k, l, i, j) = value;
                ERI(l, k, i, j) = value;
                ERI(k, l, j, i) = value;
                ERI(l, k, j, i) = value;
            }
        }
    }

    static void get_P(const Eigen::MatrixXcf& C, Eigen::MatrixXf& P) {
        uint32_t n = (uint32_t)C.cols();
        if (n % 2 == 0) {
            //Even number of electrons
            Eigen::MatrixXcf C_occ = C.leftCols(n / 2);
            Eigen::MatrixXcf P_complex = 2.0f * C_occ * C_occ.adjoint();
            P = P_complex.real();
        }
        else {
            //Odd number of electrons
            uint32_t n_up = (n + 1) / 2;
            Eigen::MatrixXcf C_occ_up = C.leftCols(n_up);
            Eigen::MatrixXcf P_complex_up = C_occ_up * C_occ_up.adjoint();

            uint32_t n_down = (n - 1) / 2;
            Eigen::MatrixXcf C_occ_down = C.leftCols(n_down);
            Eigen::MatrixXcf P_complex_down = C_occ_down * C_occ_down.adjoint();

            P = P_complex_up.real() + P_complex_down.real();
        }
    }

    static void get_J(const Eigen::MatrixXf& P, const array4& ERI, Eigen::MatrixXf& J) {
        uint32_t n = (uint32_t)J.rows();
        for (uint32_t i = 0; i < n; i++) {
            for (uint32_t j = i; j < n; j++) {
                float value = 0.0f;
                for (uint32_t k = 0; k < n; k++) {
                    for (uint32_t l = 0; l < n; l++) {
                        value += P(k, l) * ERI(i, j, k, l);
                    }
                }
                J(i, j) = value;
                J(j, i) = value;
            }
        }
    }

    static void get_V_lattice(const std::vector<pt>& atoms, Eigen::MatrixXf& V_lattice) {
        uint32_t n = (uint32_t)atoms.size();

        std::ofstream py_file("lattice_potential.py");
        py_file << "import numpy as np\n";
        py_file << "import matplotlib.pyplot as plt\n";
        py_file << "V = [";
        Eigen::MatrixXf V_lattice_potential = Eigen::MatrixXf::Zero(PIXEL_COUNT, PIXEL_COUNT);
        for (uint32_t row = 0; row < PIXEL_COUNT; row++) {
            py_file << "[";
            for (uint32_t col = 0; col < PIXEL_COUNT; col++) {
                for (const pt& Rk : atoms) {
                    float r = get_r({ x_min + col * dx, y_min + row * dy }, Rk);
                    if (r > dr) {
                        V_lattice_potential(row, col) += -param_lattice_potential / r;
                    }
                    else {
                        V_lattice_potential(row, col) += -param_lattice_potential / dr;
                    }
                }
                py_file << V_lattice_potential(row, col) << ", ";
            }
            py_file << "], ";
        }
        py_file << "]\n";
        py_file << std::format("plt.imshow(V,extent=[{},{},{},{}])\n", x_min, x_max, y_min, y_max);
        py_file << "plt.show()";
        py_file.close();

        for (uint32_t i = 0; i < n; i++) {
            for (uint32_t j = i; j < n; j++) {
                float value = 0.0f;
                for (uint32_t row = 0; row < PIXEL_COUNT; row++) {
                    for (uint32_t col = 0; col < PIXEL_COUNT; col++) {
                        float ri_sqr = get_r_sqr({ x_min + col * dx, y_min + row * dy }, atoms[i]);
                        float rj_sqr = get_r_sqr({ x_min + col * dx, y_min + row * dy }, atoms[j]);
                        float gi = g_norm * std::expf(-g_alpha * ri_sqr);
                        float gj = g_norm * std::expf(-g_alpha * rj_sqr);
                        value += gi * V_lattice_potential(row, col) * gj * dx * dy;
                    }
                }
                V_lattice(i, j) = value;
                V_lattice(j, i) = value;
            }
        }
    }

    static void get_V_xc(const std::vector<pt>& atoms, Eigen::MatrixXf& P, Eigen::MatrixXf& V_xc) {
        uint32_t n = (uint32_t)atoms.size();

        //calculate sqrt(n(x,y))
        Eigen::MatrixXf sqrt_n = Eigen::MatrixXf::Zero(PIXEL_COUNT, PIXEL_COUNT);
        for (uint32_t row = 0; row < PIXEL_COUNT; row++) {
            for (uint32_t col = 0; col < PIXEL_COUNT; col++) {
                float x = x_min + col * dx;
                float y = y_min + row * dy;
                for (uint32_t i = 0; i < n; i++) {
                    for (uint32_t j = 0; j < n; j++) {
                        float ri_sqr = get_r_sqr({ x,y }, atoms[i]);
                        float rj_sqr = get_r_sqr({ x,y }, atoms[j]);
                        float gi = g_norm * std::expf(-g_alpha * ri_sqr);
                        float gj = g_norm * std::expf(-g_alpha * rj_sqr);
                        sqrt_n(row, col) += P(i, j) * gi * gj;
                    }
                }
                sqrt_n(row, col) = sqrtf(sqrt_n(row, col));
            }
        }

        //Calculate matrix elements
        for (uint32_t i = 0; i < n; i++) {
            for (uint32_t j = i; j < n; j++) {
                float value = 0.0f;
                for (uint32_t row = 0; row < PIXEL_COUNT; row++) {
                    for (uint32_t col = 0; col < PIXEL_COUNT; col++) {
                        float x = x_min + col * dx;
                        float y = y_min + row * dy;
                        float ri_sqr = get_r_sqr({ x,y }, atoms[i]);
                        float rj_sqr = get_r_sqr({ x,y }, atoms[j]);
                        float gi = g_norm * std::expf(-g_alpha * ri_sqr);
                        float gj = g_norm * std::expf(-g_alpha * rj_sqr);
                        value += gi * VXC_NORM * sqrt_n(row, col) * gj * dx * dy;
                    }
                }
                V_xc(i, j) = value;
                V_xc(j, i) = value;
            }
        }
    }

    static void solve(const Eigen::MatrixXf& H, const Eigen::MatrixXf& G, Eigen::VectorXf& eigenvalues, Eigen::MatrixXcf& eigenvectors) {
        Eigen::GeneralizedEigenSolver<Eigen::MatrixXf> ges(H, G);

        Eigen::VectorXf unsorted_eigenvalues = ges.eigenvalues().real();
        Eigen::MatrixXcf unsorted_eigenvectors = ges.eigenvectors();

        uint32_t n = (uint32_t)unsorted_eigenvalues.rows();

        std::vector<uint32_t> indices(n);
        std::iota(indices.begin(), indices.end(), 0);

        std::sort(indices.begin(), indices.end(),
            [&unsorted_eigenvalues](uint32_t a, uint32_t b) {
                return unsorted_eigenvalues(a) < unsorted_eigenvalues(b);
            }
        );

        eigenvalues = Eigen::VectorXf::Zero(n);
        eigenvectors = Eigen::MatrixXcf::Zero(n, n);

        for (uint32_t i = 0; i < n; ++i) {
            eigenvalues(i) = unsorted_eigenvalues(indices[i]);
            eigenvectors.col(i) = unsorted_eigenvectors.col(indices[i]);
        }

        for (uint32_t i = 0; i < n; ++i) {
            std::complex<float> norm =
                eigenvectors.col(i).adjoint() *
                G.cast<std::complex<float>>() *
                eigenvectors.col(i);

            eigenvectors.col(i) /= std::sqrt(norm.real());
        }
    }

    static void get_n(const std::vector<pt>& atoms, const Eigen::MatrixXf& P, Eigen::MatrixXf& density) {
        uint32_t n = (uint32_t)atoms.size();
        density = Eigen::MatrixXf::Zero(PIXEL_COUNT, PIXEL_COUNT);
        for (uint32_t row = 0; row < PIXEL_COUNT; row++) {
            for (uint32_t col = 0; col < PIXEL_COUNT; col++) {
                float x = x_min + col * dx;
                float y = y_min + row * dy;
                for (uint32_t i = 0; i < n; i++) {
                    for (uint32_t j = 0; j < n; j++) {
                        float ri_sqr = get_r_sqr({ x,y }, atoms[i]);
                        float rj_sqr = get_r_sqr({ x,y }, atoms[j]);
                        float gi = g_norm * std::expf(-g_alpha * ri_sqr);
                        float gj = g_norm * std::expf(-g_alpha * rj_sqr);
                        density(row, col) += P(i, j) * gi * gj;
                    }
                }
            }
        }
    }

    static vecf calc_density(const std::vector<pt>& atoms) {
        uint32_t n = (uint32_t)atoms.size();

        Eigen::MatrixXf H = Eigen::MatrixXf::Zero(n, n);
        Eigen::MatrixXf R_sqr = Eigen::MatrixXf::Zero(n, n);
        Eigen::MatrixXf G = Eigen::MatrixXf::Zero(n, n);
        Eigen::MatrixXf T = Eigen::MatrixXf::Zero(n, n);
        Eigen::MatrixXf V_lattice = Eigen::MatrixXf::Zero(n, n);
        Eigen::MatrixXf J = Eigen::MatrixXf::Zero(n, n);
        Eigen::MatrixXf V_xc = Eigen::MatrixXf::Zero(n, n);
        array4 ERI(n);

        dft::get_R_sqr(atoms, R_sqr);
        dft::get_G(R_sqr, G);
        dft::get_T(R_sqr, G, T);
        dft::get_V_lattice(atoms, V_lattice);
        dft::get_ERI(atoms, R_sqr, ERI);

        // orbitals (1)   (2)     (n)
        //         | c1 | c1 |   | c1 | \
        //         | c2 | c2 |   | c2 | |
        //  C_ij = |    |    |   |    | |== Orbital expansion coefficients
        //         |    |    |   |    | |
        //         | cn | cn |   | cn | /

        Eigen::LLT<Eigen::MatrixXf> llt(G);
        Eigen::MatrixXcf C_prev = llt.matrixU().solve(Eigen::MatrixXf::Identity(n, n));
        Eigen::MatrixXf P_prev = Eigen::MatrixXf::Zero(n, n);
        dft::get_P(C_prev, P_prev);

        constexpr float P_mix_param = 0.05f;
        constexpr float conv_tolerance = 0.1f;

        for (uint32_t step = 0; step < 100; step++) {
            dft::get_J(P_prev, ERI, J);
            dft::get_V_xc(atoms, P_prev, V_xc);

            H = T + V_lattice + J + V_xc;

            //SOLVE
            Eigen::VectorXf eigenvalues;
            Eigen::MatrixXcf eigenvectors;
            dft::solve(H, G, eigenvalues, eigenvectors);

            Eigen::MatrixXf P_new = Eigen::MatrixXf::Zero(n, n);
            dft::get_P(eigenvectors, P_new);

            float delta_P_rms = std::sqrt((P_new - P_prev).array().square().mean());

            //std::cout<< "Tr(PG) = " << (P_new.cwiseProduct(G)).sum() << std::endl;

            //std::cout << step << " Error " << delta_P_rms << '\n';
            if (delta_P_rms <= conv_tolerance) {
                break;
            }

            P_prev = P_mix_param * P_new + (1.0f - P_mix_param) * P_prev;
        }

        Eigen::MatrixXf density;
        dft::get_n(atoms, P_prev, density);

        return { density.data(), PIXEL_COUNT * PIXEL_COUNT };
    }
}


void generate_training_data() {
    Random random;

    std::ofstream lattices_file("training_lattices_coords.txt");
    std::ofstream dft_file("training_lattices_dft.txt");

    std::cout << "Generating training lattices\n";

    for (uint32_t i = 0; i < TRAINING_SIZE; i++) {
        std::vector<pt> atoms;
        switch (random.next_uint() % 3) {
        case 0: { //Pristine
            lat::gen_lattice(atoms);
            break;
        }
        case 1: { //Stone-Wales
            lat::gen_stonewales_lattice(atoms);
            break;

        }
        case 2: { //Single Vacancy
            lat::gen_vacancy_lattice(atoms);
            break;
        }
        }

        //save atoms to file
        for (const auto& [x, y, _] : atoms) {
            lattices_file << std::format("{},{},", x, y);
        }
        lattices_file << '\n';

        vecf expected_output = dft::calc_density(atoms);

        //save dft to file
        for (uint32_t i = 0; i < PIXEL_COUNT * PIXEL_COUNT; i++) {
            dft_file << expected_output[i] << ' ';
        }
        dft_file << '\n';

        std::cout << std::format("Generated {} of {} lattices\n", i + 1, TRAINING_SIZE);
    }

    lattices_file.close();
    dft_file.close();

    std::cout << "Applying batch convolutions to the training lattices\n";
    //system("convert_lattice_coords_to_lattice_convolutions.py");
}

void benchmark_train(NeuralNetwork& net) {
    float duration = 0.0f;
    {
        Timer timer(&duration);
        std::vector<vecf> inputs;
        inputs.reserve(TRAINING_SIZE);

        std::vector<vecf> expected_outputs;
        expected_outputs.reserve(TRAINING_SIZE);

        std::ifstream convs_file("benchmark_training//benchmark_training_lattices_convs.txt");
        std::ifstream dft_file("benchmark_training//benchmark_training_lattices_dft.txt");

        for (uint32_t i = 0; i < TRAINING_SIZE; i++) {
            vecf input(INPUT_VEC_SIZE);
            for (uint32_t j = 0; j < INPUT_VEC_SIZE; j++) {
                convs_file >> input[j];
            }
            inputs.push_back(input);

            vecf expected_output(OUTPUT_VEC_SIZE);
            for (uint32_t j = 0; j < OUTPUT_VEC_SIZE; j++) {
                dft_file >> expected_output[j];
            }
            expected_outputs.push_back(expected_output);

            std::cout << std::format("Getting training data {} of {}\n", i + 1, TRAINING_SIZE);
        }

        TrainingInfo training_info;
        training_info.batch_size = BATCH_SIZE;
        training_info.epochs = MAX_EPOCHS;
        training_info.inputs = &inputs;
        training_info.expected_outputs = &expected_outputs;

        net.train(training_info);
    }
    std::cout << "Total Duration = " << duration << "\n";
}


void train(NeuralNetwork& net) {
    std::vector<vecf> inputs;
    inputs.reserve(TRAINING_SIZE);

    std::vector<vecf> expected_outputs;
    expected_outputs.reserve(TRAINING_SIZE);

    
    std::ifstream convs_file("training_lattices_convs.txt");
    std::ifstream dft_file("training_lattices_dft.txt");

    for (uint32_t i = 0; i < TRAINING_SIZE; i++) {
        vecf input(INPUT_VEC_SIZE);
        for (uint32_t j = 0; j < INPUT_VEC_SIZE; j++) {
            convs_file >> input[j];
        }
        inputs.push_back(input);

        vecf expected_output(OUTPUT_VEC_SIZE);
        for (uint32_t j = 0; j < OUTPUT_VEC_SIZE; j++) {
            dft_file >> expected_output[j];
        }
        expected_outputs.push_back(expected_output);
    }

    TrainingInfo training_info;
    training_info.batch_size = BATCH_SIZE;
    training_info.epochs = MAX_EPOCHS;
    training_info.inputs = &inputs;
    training_info.expected_outputs = &expected_outputs;

    net.train(training_info);
}



// The list of atom locations is converted into an input vector using the python script convert_atoms_array_to_lattice.py
// This script performs 4 convolutions (vertical line test, horizontal line test and two diagonal tests) to extract what type of
// lattice feature is present at that point

int main()
{

    std::vector<pt> graphene_pristine = { {-3.5,-2.6}, {-2.5,-2.6}, {-0.5,-2.6}, {0.5,-2.6}, {2.5,-2.6}, {3.5,-2.6}, {-4,-1.734}, {-2,-1.734}, {-1,-1.734}, {1,-1.734}, {2,-1.734}, {4,-1.734}, {-3.5,-0.8679999}, {-2.5,-0.8679999}, {-0.5,-0.8679999}, {0.5,-0.8679999}, {2.5,-0.8679999}, {3.5,-0.8679999}, {-4,-0.001999855}, {-2,-0.001999855}, {-1,-0.001999855}, {1,-0.001999855}, {2,-0.001999855}, {4,-0.001999855}, {-3.5,0.8640001}, {-2.5,0.8640001}, {-0.5,0.8640001}, {0.5,0.8640001}, {2.5,0.8640001}, {3.5,0.8640001}, {-4,1.73}, {-2,1.73}, {-1,1.73}, {1,1.73}, {2,1.73}, {4,1.73}, {-3.5,2.5960002}, {-2.5,2.5960002}, {-0.5,2.5960002}, {0.5,2.5960002}, {2.5,2.5960002}, {3.5,2.5960002} };
    std::vector<pt> graphene_vacancy = { {-4.0, 1.73}, {-4.0, 0.0}, {-4.0, -1.73}, {-3.5, 2.6}, {-3.5, 0.87}, {-3.5, -0.87}, {-3.5, -2.6}, {-2.5, 2.6}, {-2.5, -2.6},{-2.36, 0.62}, {-2.36, -0.62},{-2.0, 1.73}, {-2.0, -1.73}, {-1.26, 0.0},{-1.0, 1.73}, {-1.0, -1.73},  {-0.5, 2.6}, {-0.5, 0.87}, {-0.5, -0.87}, {-0.5, -2.6}, {0.5, 2.6}, {0.5, 0.87}, {0.5, -0.87}, {0.5, -2.6},{1.0, 1.73}, {1.0, 0.0}, {1.0, -1.73},{2.0, 1.73}, {2.0, 0.0}, {2.0, -1.73},  {2.5, 2.6}, {2.5, 0.87}, {2.5, -0.87}, {2.5, -2.6}, {3.5, 2.6}, {3.5, 0.87}, {3.5, -0.87}, {3.5, -2.6},  {4.0, 1.73}, {4.0, 0.0}, {4.0, -1.73} };
    std::vector<pt> graphene_stonewales = { {-4.0, 1.73}, {-4.0, 0.0}, {-4.0, -1.73},{-3.5, 2.6}, {-3.5, 0.87}, {-3.5, -0.87}, {-3.5, -2.6},{-2.5, 2.6}, {-2.5, 0.87}, {-2.5, -0.87}, {-2.5, -2.6},{-2.0, 1.73}, {-2.0, -1.73},{-1.5, 0.5}, {-1.5, -0.5},{-1.0, 1.73}, {-1.0, -1.73},{-0.5, 2.6}, {-0.5, 0.87}, {-0.5, -0.87}, {-0.5, -2.6},{0.5, 2.6}, {0.5, 0.87}, {0.5, -0.87}, {0.5, -2.6},{1.0, 1.73}, {1.0, 0.0}, {1.0, -1.73},{2.0, 1.73}, {2.0, 0.0}, {2.0, -1.73},{2.5, 2.6}, {2.5, 0.87}, {2.5, -0.87}, {2.5, -2.6},{3.5, 2.6}, {3.5, 0.87}, {3.5, -0.87}, {3.5, -2.6},{4.0, 1.73}, {4.0, 0.0}, {4.0, -1.73} };

    std::vector<pt> atoms = graphene_pristine;
    
    std::vector<uint32_t> layer_sizes = { INPUT_VEC_SIZE,5000,1000,5000, OUTPUT_VEC_SIZE };
    NeuralNetwork net("autoencoder", layer_sizes);

    benchmark_train(net);
    exit(0);

    vecf input_vec(INPUT_VEC_SIZE);
    vecf output_vec(OUTPUT_VEC_SIZE);

    std::ifstream input_file("lattice.txt");
    for (uint32_t i = 0; i < INPUT_VEC_SIZE; i++) {
        input_file >> input_vec[i];
    }

    constexpr uint32_t BENCHMARK_STEPS = 100;
    std::vector<float> durations(BENCHMARK_STEPS, 0.0f);

    for (uint32_t step = 0; step < BENCHMARK_STEPS; step++) {
        float duration = 0.0f;
        {
            Timer timer(&duration);
            net.feedforward(input_vec, output_vec);
        }
        durations[step] = duration/1000.0;
        std::cout << step << " " << durations[step] << "\n";
    }
   
    std::ofstream timer_plot_py("AE_timing_stats.py");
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
    timer_plot_py << "plt.title('Auto-encoder runtimes for 100 iterations)\n";
    timer_plot_py << "plt.xlabel('Runtime (s)')\n";
    timer_plot_py << "plt.ylabel('Frequency')\n";
    timer_plot_py << "plt.show()";
    timer_plot_py.close();
}
