#include "lunabot_mpc/ltv_mpc.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace lunabot_mpc {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr int kNx = 3;
constexpr int kNu = 2;
// Rows per horizon step: speed, yaw rate, left wheel, right wheel,
// speed change, yaw-rate change.
constexpr int kRowsPerStep = 6;
// Half-width of the chord used to estimate heading and curvature. S-Theta*
// paths are polylines with sharp corners; this rounds them off.
constexpr double kHeadingWindow = 0.25;
// Heading error beyond which the robot turns in place before driving.
constexpr double kTurnInPlaceAngle = 1.05;  // ~60 degrees
// How far outside the keep-out circle a bent reference point is placed.
constexpr double kReferenceClearance = 0.05;

}  // namespace

double wrapAngle(double angle) {
  return std::atan2(std::sin(angle), std::cos(angle));
}

// ---------------------------------------------------------------------------
// Reference
// ---------------------------------------------------------------------------

void ReferenceBuilder::setPath(const std::vector<Pose2> &path) {
  path_.clear();
  arc_.clear();
  last_segment_ = 0;
  for (const auto &p : path) {
    if (!path_.empty() && std::hypot(p.x - path_.back().x, p.y - path_.back().y) < 1e-4) {
      path_.back().theta = p.theta;  // keep the latest orientation (the goal's)
      continue;
    }
    path_.push_back(p);
  }
  arc_.resize(path_.size(), 0.0);
  for (size_t i = 1; i < path_.size(); i++) {
    arc_[i] = arc_[i - 1] + std::hypot(path_[i].x - path_[i - 1].x, path_[i].y - path_[i - 1].y);
  }
}

ReferenceBuilder::Projection ReferenceBuilder::project(const Pose2 &robot) const {
  double best_dist = kInf;
  Projection best{0.0};
  for (size_t i = 0; i + 1 < path_.size(); i++) {
    double dx = path_[i + 1].x - path_[i].x;
    double dy = path_[i + 1].y - path_[i].y;
    double len2 = dx * dx + dy * dy;
    double t = std::clamp(((robot.x - path_[i].x) * dx + (robot.y - path_[i].y) * dy) / len2, 0.0, 1.0);
    double px = path_[i].x + t * dx;
    double py = path_[i].y + t * dy;
    double dist = std::hypot(robot.x - px, robot.y - py);
    if (dist < best_dist) {
      best_dist = dist;
      best.s = arc_[i] + t * std::sqrt(len2);
      last_segment_ = i;
    }
  }
  return best;
}

Pose2 ReferenceBuilder::sample(double s) const {
  const double length = arc_.back();
  auto position = [&](double sq) {
    sq = std::clamp(sq, 0.0, length);
    size_t i = std::upper_bound(arc_.begin(), arc_.end(), sq) - arc_.begin();
    i = std::clamp<size_t>(i, 1, path_.size() - 1);
    double seg = arc_[i] - arc_[i - 1];
    double t = seg > 0 ? (sq - arc_[i - 1]) / seg : 0.0;
    return std::pair<double, double>{path_[i - 1].x + t * (path_[i].x - path_[i - 1].x),
                                     path_[i - 1].y + t * (path_[i].y - path_[i - 1].y)};
  };
  auto [x, y] = position(s);
  auto [xa, ya] = position(s - kHeadingWindow);
  auto [xb, yb] = position(s + kHeadingWindow);
  if (std::hypot(xb - xa, yb - ya) < 1e-6) {
    // Path shorter than the window: fall back to the whole path's direction.
    xa = path_.front().x; ya = path_.front().y;
    xb = path_.back().x;  yb = path_.back().y;
  }
  return Pose2{x, y, std::atan2(yb - ya, xb - xa)};
}

double ReferenceBuilder::curvature(double s) const {
  double h0 = sample(s - kHeadingWindow).theta;
  double h1 = sample(s + kHeadingWindow).theta;
  return wrapAngle(h1 - h0) / (2.0 * kHeadingWindow);
}

double ReferenceBuilder::remainingDistance(const Pose2 &robot) const {
  if (!hasPath()) {
    return 0.0;
  }
  Projection p = project(robot);
  // Also count straight-line distance to the goal so a robot that is beside the
  // final point is not reported as arrived.
  const Pose2 &goal = path_.back();
  return std::max(arc_.back() - p.s, std::hypot(goal.x - robot.x, goal.y - robot.y));
}

std::vector<ReferencePoint> ReferenceBuilder::build(const Pose2 &robot, double current_speed,
                                                    bool backwards) const {
  const int n = settings_.horizon;
  const double dt = settings_.dt;
  const double length = arc_.back();
  const double sign = backwards ? -1.0 : 1.0;
  const double heading_offset = backwards ? M_PI : 0.0;
  std::vector<ReferencePoint> ref(n + 1);

  Projection proj = project(robot);
  const Pose2 &goal = path_.back();
  double remaining = std::max(length - proj.s, std::hypot(goal.x - robot.x, goal.y - robot.y));

  // At the goal: hold position and turn to the goal heading.
  if (remaining < settings_.goal_tolerance) {
    double goal_heading = settings_.align_final_heading ? goal.theta : robot.theta;
    for (auto &r : ref) {
      r.pose = Pose2{goal.x, goal.y, goal_heading};
      r.cmd = Command{};
    }
    return ref;
  }

  // Facing well away from the path: turn in place first.
  Pose2 start = sample(proj.s);
  double start_heading = wrapAngle(start.theta + heading_offset);
  if (std::abs(wrapAngle(robot.theta - start_heading)) > kTurnInPlaceAngle) {
    for (auto &r : ref) {
      r.pose = Pose2{robot.x, robot.y, start_heading};
      r.cmd = Command{};
    }
    return ref;
  }

  double s = proj.s;
  double v_prev = std::abs(current_speed);
  for (int k = 0; k <= n; k++) {
    Pose2 p = sample(s);
    p.theta = wrapAngle(p.theta + heading_offset);
    ref[k].pose = p;

    double kappa = std::abs(curvature(s));
    double v = settings_.cruise_speed;
    v = std::min(v, backwards ? limits_.max_v_reverse : limits_.max_v_forward);
    if (kappa > 1e-6) {
      v = std::min(v, std::sqrt(settings_.max_lateral_accel / kappa));
      v = std::min(v, 0.8 * limits_.max_omega / kappa);
    }
    v = std::min(v, std::sqrt(2.0 * limits_.max_accel * std::max(length - s, 0.0)));
    v = std::min(v, v_prev + limits_.max_accel * dt);
    v_prev = v;
    ref[k].cmd.v = sign * v;
    s = std::min(s + v * dt, length);
  }
  for (int k = 0; k < n; k++) {
    ref[k].cmd.omega = wrapAngle(ref[k + 1].pose.theta - ref[k].pose.theta) / dt;
  }
  ref[n].cmd.omega = ref[n - 1].cmd.omega;
  return ref;
}

// ---------------------------------------------------------------------------
// MPC
// ---------------------------------------------------------------------------

LtvMpc::LtvMpc(const MpcSettings &settings, const DriveLimits &limits, const MpcWeights &weights,
               QpSettings qp_settings)
    : settings_(settings),
      limits_(limits),
      weights_(weights),
      reference_builder_(settings, limits),
      solver_(qp_settings) {}

double LtvMpc::keepOutRadius(const Crater &crater) const {
  double confidence = std::clamp(crater.confidence, 0.0, 1.0);
  return crater.radius + settings_.robot_radius + settings_.crater_margin +
         (1.0 - confidence) * settings_.low_confidence_margin;
}

void LtvMpc::deformAroundCraters(std::vector<ReferencePoint> &ref, const Pose2 &robot,
                                 const std::vector<const Crater *> &craters) const {
  const int n = static_cast<int>(ref.size()) - 1;
  bool moved = false;
  for (const Crater *c : craters) {
    const double radius = keepOutRadius(*c) + kReferenceClearance;

    // Pick the side to pass on once per crater, from the reference point
    // closest to it: the side that point is already on, or the robot's side
    // if the crater sits right on the path.
    int closest = 0;
    double closest_dist = kInf;
    for (int k = 0; k <= n; k++) {
      double d = std::hypot(ref[k].pose.x - c->x, ref[k].pose.y - c->y);
      if (d < closest_dist) {
        closest_dist = d;
        closest = k;
      }
    }
    if (closest_dist >= radius) {
      continue;
    }
    const double th = ref[closest].pose.theta;
    auto side_of = [&](double px, double py) {
      return std::cos(th) * (py - c->y) - std::sin(th) * (px - c->x);
    };
    double side = side_of(ref[closest].pose.x, ref[closest].pose.y);
    if (std::abs(side) < 0.05) {
      side = side_of(robot.x, robot.y);
    }
    const double sign = side >= 0 ? 1.0 : -1.0;
    const double tx = std::cos(th), ty = std::sin(th);
    const double nx = -ty * sign, ny = tx * sign;

    // Points before the robot's current position (k = 0) are never moved.
    for (int k = 1; k <= n; k++) {
      double rx = ref[k].pose.x - c->x, ry = ref[k].pose.y - c->y;
      if (std::hypot(rx, ry) >= radius) {
        continue;
      }
      double along = rx * tx + ry * ty;
      double lateral = std::sqrt(std::max(radius * radius - along * along, 0.0));
      ref[k].pose.x = c->x + along * tx + lateral * nx;
      ref[k].pose.y = c->y + along * ty + lateral * ny;
      moved = true;
    }
  }
  if (!moved) {
    return;
  }
  // Re-derive headings from the bent positions, then yaw rates.
  for (int k = 1; k <= n; k++) {
    const auto &a = ref[k - 1].pose;
    const auto &b = ref[std::min(k + 1, n)].pose;
    if (std::hypot(b.x - a.x, b.y - a.y) > 1e-4) {
      double heading = std::atan2(b.y - a.y, b.x - a.x);
      if (ref[k].cmd.v < 0) {
        heading = wrapAngle(heading + M_PI);
      }
      ref[k].pose.theta = heading;
    }
  }
  const double dt = settings_.dt;
  for (int k = 0; k < n; k++) {
    ref[k].cmd.omega = std::clamp(wrapAngle(ref[k + 1].pose.theta - ref[k].pose.theta) / dt,
                                  -limits_.max_omega, limits_.max_omega);
    // The bent spacing is longer, so the same timing needs a little more speed.
    double step = std::hypot(ref[k + 1].pose.x - ref[k].pose.x, ref[k + 1].pose.y - ref[k].pose.y) / dt;
    bool reverse = ref[k].cmd.v < 0;
    double magnitude = std::min(step, reverse ? limits_.max_v_reverse : limits_.max_v_forward);
    ref[k].cmd.v = reverse ? -magnitude : magnitude;
  }
}

MpcSolution LtvMpc::solve(const Pose2 &robot, const Command &previous_command, bool backwards) {
  MpcSolution sol;
  if (!hasPath()) {
    return sol;
  }

  const int N = settings_.horizon;
  const double dt = settings_.dt;
  const int M = std::max(settings_.max_craters_per_step, 0);
  const int n_u = kNu * N;
  const int n_s = M * N;
  const int n_z = n_u + n_s;

  std::vector<const Crater *> nearby;
  for (const auto &c : craters_) {
    if (std::hypot(c.x - robot.x, c.y - robot.y) - c.radius < settings_.crater_lookahead) {
      nearby.push_back(&c);
    }
  }

  sol.reference = reference_builder_.build(robot, previous_command.v, backwards);
  deformAroundCraters(sol.reference, robot, nearby);
  const auto &ref = sol.reference;

  // Arrived: within position tolerance and (if wanted) facing the goal heading.
  double remaining = reference_builder_.remainingDistance(robot);
  if (remaining < settings_.goal_tolerance) {
    double heading_error = wrapAngle(robot.theta - ref[0].pose.theta);
    if (!settings_.align_final_heading || std::abs(heading_error) < settings_.heading_tolerance) {
      sol.ok = true;
      sol.at_goal = true;
      return sol;
    }
  }

  // --- Linearize the unicycle about the reference at each step -------------
  // delta_x_{k+1} = A_k delta_x_k + B_k delta_u_k + c_k
  // c_k is the reference's own model mismatch (the quadruped MPC carries the
  // same kind of affine term through its gravity state).
  Vector dx0(kNx);
  dx0 << robot.x - ref[0].pose.x, robot.y - ref[0].pose.y, wrapAngle(robot.theta - ref[0].pose.theta);

  Matrix G = Matrix::Zero(kNx * N, n_u);  // predicted deltas, steps 1..N, w.r.t. delta_u
  Vector x_free(kNx * N);                 // predicted deltas with delta_u = 0
  Vector state = dx0;
  for (int k = 0; k < N; k++) {
    const double th = ref[k].pose.theta;
    const double v = ref[k].cmd.v;
    const double w = ref[k].cmd.omega;
    Matrix A = Matrix::Identity(kNx, kNx);
    A(0, 2) = -dt * v * std::sin(th);
    A(1, 2) = dt * v * std::cos(th);
    Matrix B = Matrix::Zero(kNx, kNu);
    B(0, 0) = dt * std::cos(th);
    B(1, 0) = dt * std::sin(th);
    B(2, 1) = dt;
    Vector c(kNx);
    c << ref[k].pose.x + dt * v * std::cos(th) - ref[k + 1].pose.x,
         ref[k].pose.y + dt * v * std::sin(th) - ref[k + 1].pose.y,
         wrapAngle(th + dt * w - ref[k + 1].pose.theta);

    state = A * state + c;
    x_free.segment(kNx * k, kNx) = state;
    if (k > 0) {
      G.block(kNx * k, 0, kNx, kNu * k) = A * G.block(kNx * (k - 1), 0, kNx, kNu * k);
    }
    G.block(kNx * k, kNu * k, kNx, kNu) = B;
  }

  // --- Cost -----------------------------------------------------------------
  Vector q_diag(kNx * N);
  for (int k = 0; k < N; k++) {
    double scale = (k == N - 1) ? weights_.terminal_scale : 1.0;
    q_diag.segment(kNx * k, kNx) << scale * weights_.q_pos, scale * weights_.q_pos, scale * weights_.q_theta;
  }
  Vector r_diag(n_u), rd_diag(n_u), u_ref(n_u);
  for (int k = 0; k < N; k++) {
    r_diag.segment(kNu * k, kNu) << weights_.r_v, weights_.r_omega;
    rd_diag.segment(kNu * k, kNu) << weights_.rd_v, weights_.rd_omega;
    u_ref.segment(kNu * k, kNu) << ref[k].cmd.v, ref[k].cmd.omega;
  }
  // Difference operator: (D u)_k = u_k - u_{k-1}; u_{-1} enters through e0.
  Matrix D = Matrix::Identity(n_u, n_u);
  for (int i = kNu; i < n_u; i++) {
    D(i, i - kNu) = -1.0;
  }
  Vector e0 = Vector::Zero(n_u);
  e0(0) = previous_command.v;
  e0(1) = previous_command.omega;
  Vector du_ref = D * u_ref - e0;  // command change if delta_u = 0

  QpProblem qp;
  qp.H = Matrix::Zero(n_z, n_z);
  qp.f = Vector::Zero(n_z);
  Matrix QG = q_diag.asDiagonal() * G;
  qp.H.topLeftCorner(n_u, n_u) = 2.0 * (G.transpose() * QG + Matrix(r_diag.asDiagonal()) +
                                        D.transpose() * rd_diag.asDiagonal() * D);
  qp.f.head(n_u) = 2.0 * (QG.transpose() * x_free + D.transpose() * rd_diag.cwiseProduct(du_ref));
  for (int i = n_u; i < n_z; i++) {
    qp.H(i, i) = 2.0 * weights_.slack_quadratic;
    qp.f(i) = weights_.slack_linear;
  }

  // --- Constraints ----------------------------------------------------------
  const int n_rows = kRowsPerStep * N + 2 * n_s;
  qp.A = Matrix::Zero(n_rows, n_z);
  qp.l = Vector::Constant(n_rows, -kInf);
  qp.u = Vector::Constant(n_rows, kInf);
  const double half_track = 0.5 * limits_.track_width;
  const double dv_max = limits_.max_accel * dt;
  const double dw_max = limits_.max_alpha * dt;

  for (int k = 0; k < N; k++) {
    const int row = kRowsPerStep * k;
    const int iv = kNu * k, iw = kNu * k + 1;
    const double vr = ref[k].cmd.v, wr = ref[k].cmd.omega;

    // Speed and yaw-rate bounds.
    qp.A(row, iv) = 1.0;
    qp.l(row) = -limits_.max_v_reverse - vr;
    qp.u(row) = limits_.max_v_forward - vr;
    qp.A(row + 1, iw) = 1.0;
    qp.l(row + 1) = -limits_.max_omega - wr;
    qp.u(row + 1) = limits_.max_omega - wr;

    // Wheel speeds: left = v - omega*W/2, right = v + omega*W/2.
    qp.A(row + 2, iv) = 1.0;
    qp.A(row + 2, iw) = -half_track;
    qp.l(row + 2) = -limits_.max_wheel_speed - (vr - wr * half_track);
    qp.u(row + 2) = limits_.max_wheel_speed - (vr - wr * half_track);
    qp.A(row + 3, iv) = 1.0;
    qp.A(row + 3, iw) = half_track;
    qp.l(row + 3) = -limits_.max_wheel_speed - (vr + wr * half_track);
    qp.u(row + 3) = limits_.max_wheel_speed - (vr + wr * half_track);

    // Acceleration between consecutive commands (first step vs. now).
    qp.A.block(row + 4, 0, 1, n_u) = D.row(iv);
    qp.l(row + 4) = -dv_max - du_ref(iv);
    qp.u(row + 4) = dv_max - du_ref(iv);
    qp.A.block(row + 5, 0, 1, n_u) = D.row(iw);
    qp.l(row + 5) = -dw_max - du_ref(iw);
    qp.u(row + 5) = dw_max - du_ref(iw);
  }

  // Crater keep-out. For each step, the nearest craters are turned into a
  // half-plane tangent to the keep-out circle on the side of that step's
  // reference point. The reference was already bent around the craters, so
  // consecutive tangents wrap around each circle rather than walling it off.
  // A slack per row keeps the QP feasible if the robot is already too close.
  const int crater_row0 = kRowsPerStep * N;
  for (int k = 0; k < N && M > 0 && !nearby.empty(); k++) {
    const Pose2 &lin = ref[k + 1].pose;
    std::vector<std::pair<double, const Crater *>> ranked;
    for (const Crater *c : nearby) {
      double gap = std::hypot(lin.x - c->x, lin.y - c->y) - keepOutRadius(*c);
      ranked.emplace_back(gap, c);
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });

    for (int m = 0; m < M && m < static_cast<int>(ranked.size()); m++) {
      const Crater &c = *ranked[m].second;
      double nx = lin.x - c.x, ny = lin.y - c.y;
      double norm = std::hypot(nx, ny);
      if (norm < 1e-6) {
        nx = robot.x - c.x;
        ny = robot.y - c.y;
        norm = std::hypot(nx, ny);
      }
      if (norm < 1e-6) {
        continue;
      }
      nx /= norm;
      ny /= norm;
      // n'(p_ref + dp - c) >= R  ->  n' G_k dU + s >= R - n'(p_ref - c) - n' x_free_k
      const int row = crater_row0 + M * k + m;
      const int slack = n_u + M * k + m;
      qp.A.block(row, 0, 1, n_u) = nx * G.row(kNx * k) + ny * G.row(kNx * k + 1);
      qp.A(row, slack) = 1.0;
      const Pose2 &pr = ref[k + 1].pose;
      qp.l(row) = keepOutRadius(c) - (nx * (pr.x - c.x) + ny * (pr.y - c.y)) -
                  (nx * x_free(kNx * k) + ny * x_free(kNx * k + 1));
    }
  }
  // Slacks are non-negative (unused slacks are pinned to zero by their cost).
  for (int i = 0; i < n_s; i++) {
    qp.A(crater_row0 + n_s + i, n_u + i) = 1.0;
    qp.l(crater_row0 + n_s + i) = 0.0;
  }

  // --- Solve ----------------------------------------------------------------
  sol.qp = solver_.solve(qp);
  bool usable = sol.qp.status == QpStatus::Solved ||
                (sol.qp.status == QpStatus::MaxIterations && sol.qp.primal_residual < 5e-3 &&
                 sol.qp.dual_residual < 5e-2);
  if (!usable || !sol.qp.z.allFinite()) {
    solver_.reset();
    return sol;
  }

  const Vector du = sol.qp.z.head(n_u);
  sol.command.v = std::clamp(ref[0].cmd.v + du(0), -limits_.max_v_reverse, limits_.max_v_forward);
  sol.command.omega = std::clamp(ref[0].cmd.omega + du(1), -limits_.max_omega, limits_.max_omega);

  Vector dx = G * du + x_free;
  sol.predicted.resize(N);
  for (int k = 0; k < N; k++) {
    const Pose2 &pr = ref[k + 1].pose;
    sol.predicted[k] = Pose2{pr.x + dx(kNx * k), pr.y + dx(kNx * k + 1),
                             wrapAngle(pr.theta + dx(kNx * k + 2))};
  }
  sol.ok = true;
  return sol;
}

}  // namespace lunabot_mpc
