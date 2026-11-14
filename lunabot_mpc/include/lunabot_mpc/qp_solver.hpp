#ifndef LUNABOT_MPC_QP_SOLVER_HPP
#define LUNABOT_MPC_QP_SOLVER_HPP

#include <Eigen/Dense>

namespace lunabot_mpc {

using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;

// Dense quadratic program:
//   minimize   0.5 z'Hz + f'z
//   subject to l <= Az <= u
// Use +/- infinity in l/u for one-sided rows.
struct QpProblem {
  Matrix H;
  Vector f;
  Matrix A;
  Vector l;
  Vector u;
};

struct QpSettings {
  int max_iterations = 4000;
  double eps_abs = 1e-4;
  double eps_rel = 1e-4;
  double rho = 0.1;
  double sigma = 1e-6;
  double alpha = 1.6;           // over-relaxation
  int rho_update_interval = 25; // iterations between rho adaptations
};

enum class QpStatus { Solved, MaxIterations, Invalid };

struct QpResult {
  QpStatus status = QpStatus::Invalid;
  Vector z;
  int iterations = 0;
  double primal_residual = 0.0;
  double dual_residual = 0.0;
};

// ADMM solver in the style of OSQP, sized for small dense MPC problems
// (tens to a couple hundred variables). No dependencies beyond Eigen, so it
// builds anywhere the rest of the stack builds. Warm-started from the previous
// solution when the problem size has not changed.
class QpSolver {
 public:
  explicit QpSolver(QpSettings settings = QpSettings()) : settings_(settings) {}

  QpResult solve(const QpProblem &qp);
  void reset();

 private:
  QpSettings settings_;
  Vector z_warm_;
  Vector y_warm_;
};

}  // namespace lunabot_mpc

#endif  // LUNABOT_MPC_QP_SOLVER_HPP
