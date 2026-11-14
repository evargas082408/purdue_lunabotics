#include "lunabot_mpc/qp_solver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace lunabot_mpc {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kRhoMin = 1e-6;
constexpr double kRhoMax = 1e6;
constexpr double kEqualityRhoScale = 1e3;

double infNorm(const Vector &v) {
  return v.size() == 0 ? 0.0 : v.cwiseAbs().maxCoeff();
}

// Per-row step size: stiff for equalities, near zero for free rows.
Vector rowRho(const QpProblem &qp, double rho) {
  Vector r(qp.A.rows());
  for (int i = 0; i < r.size(); i++) {
    bool lower_free = qp.l(i) <= -1e19 || std::isinf(qp.l(i));
    bool upper_free = qp.u(i) >= 1e19 || std::isinf(qp.u(i));
    if (lower_free && upper_free) {
      r(i) = kRhoMin;
    } else if (std::abs(qp.u(i) - qp.l(i)) < 1e-9) {
      r(i) = kEqualityRhoScale * rho;
    } else {
      r(i) = rho;
    }
  }
  return r;
}

}  // namespace

void QpSolver::reset() {
  z_warm_.resize(0);
  y_warm_.resize(0);
}

QpResult QpSolver::solve(const QpProblem &qp) {
  QpResult result;
  const int n = static_cast<int>(qp.H.rows());
  const int m = static_cast<int>(qp.A.rows());
  if (qp.H.cols() != n || qp.f.size() != n || qp.A.cols() != n ||
      qp.l.size() != m || qp.u.size() != m) {
    return result;
  }

  Vector x = (z_warm_.size() == n) ? z_warm_ : Vector::Zero(n);
  Vector y = (y_warm_.size() == m) ? y_warm_ : Vector::Zero(m);
  Vector z = (qp.A * x).cwiseMax(qp.l).cwiseMin(qp.u);

  double rho = settings_.rho;
  Vector rho_vec = rowRho(qp, rho);
  const Matrix sigma_eye = settings_.sigma * Matrix::Identity(n, n);
  Eigen::LDLT<Matrix> kkt(qp.H + sigma_eye + qp.A.transpose() * rho_vec.asDiagonal() * qp.A);

  const double alpha = settings_.alpha;
  const double f_norm = infNorm(qp.f);

  for (int it = 1; it <= settings_.max_iterations; it++) {
    Vector rhs = settings_.sigma * x - qp.f + qp.A.transpose() * (rho_vec.cwiseProduct(z) - y);
    Vector x_tilde = kkt.solve(rhs);
    Vector z_tilde = qp.A * x_tilde;

    Vector x_next = alpha * x_tilde + (1.0 - alpha) * x;
    Vector z_relaxed = alpha * z_tilde + (1.0 - alpha) * z;
    Vector z_next = (z_relaxed + y.cwiseQuotient(rho_vec)).cwiseMax(qp.l).cwiseMin(qp.u);
    y += rho_vec.cwiseProduct(z_relaxed - z_next);
    x = x_next;
    z = z_next;

    if (it % 5 != 0 && it != settings_.max_iterations) {
      continue;
    }

    Vector Ax = qp.A * x;
    Vector Hx = qp.H * x;
    Vector Aty = qp.A.transpose() * y;
    double r_prim = infNorm(Ax - z);
    double r_dual = infNorm(Hx + qp.f + Aty);
    double prim_scale = std::max(infNorm(Ax), infNorm(z));
    double dual_scale = std::max({infNorm(Hx), infNorm(Aty), f_norm});
    double eps_prim = settings_.eps_abs + settings_.eps_rel * prim_scale;
    double eps_dual = settings_.eps_abs + settings_.eps_rel * dual_scale;

    result.iterations = it;
    result.primal_residual = r_prim;
    result.dual_residual = r_dual;

    if (r_prim <= eps_prim && r_dual <= eps_dual) {
      result.status = QpStatus::Solved;
      break;
    }

    if (settings_.rho_update_interval > 0 && it % settings_.rho_update_interval == 0) {
      double num = r_prim / std::max(prim_scale, 1e-10);
      double den = r_dual / std::max(dual_scale, 1e-10);
      double rho_new = std::clamp(rho * std::sqrt(num / std::max(den, 1e-10)), kRhoMin, kRhoMax);
      if (rho_new > 5.0 * rho || rho_new < 0.2 * rho) {
        rho = rho_new;
        rho_vec = rowRho(qp, rho);
        kkt.compute(qp.H + sigma_eye + qp.A.transpose() * rho_vec.asDiagonal() * qp.A);
      }
    }
  }

  if (result.status != QpStatus::Solved) {
    result.status = QpStatus::MaxIterations;
  }
  result.z = x;
  z_warm_ = x;
  y_warm_ = y;
  return result;
}

}  // namespace lunabot_mpc
