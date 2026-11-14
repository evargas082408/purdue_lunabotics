// Closed-loop tests for the Luna LTV-MPC core. Plain executable (no gtest) so
// it runs with `colcon test` and also builds outside ROS with only Eigen.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "lunabot_mpc/ltv_mpc.hpp"
#include "lunabot_mpc/safety_filter.hpp"

using namespace lunabot_mpc;

namespace {

int failures = 0;

void check(bool condition, const std::string &what) {
  std::printf("  [%s] %s\n", condition ? "ok" : "FAIL", what.c_str());
  if (!condition) {
    failures++;
  }
}

std::vector<Pose2> polyline(std::vector<std::pair<double, double>> points, double goal_heading) {
  std::vector<Pose2> path;
  for (auto [x, y] : points) {
    path.push_back(Pose2{x, y, 0.0});
  }
  path.back().theta = goal_heading;
  return path;
}

struct RunStats {
  bool arrived = false;
  double time = 0.0;
  double min_crater_gap = 1e9;     // robot center to crater rim minus robot radius
  double max_wheel_speed = 0.0;
  double max_accel = 0.0;
  double max_solve_ms = 0.0;
  int failed_solves = 0;
  Pose2 final_pose;
};

// Simulated drivetrain: the wheels track the command with a first-order lag,
// and loose soil loses `slip` of the commanded forward speed.
RunStats simulate(LtvMpc &mpc, Pose2 robot, const std::vector<Crater> &true_craters, bool backwards,
                  double slip, double time_limit) {
  RunStats stats;
  SafetyFilter safety;
  const double dt = mpc.settings().dt;
  const double half_track = 0.5 * mpc.limits().track_width;
  Command applied{};
  Command actual{};
  for (double t = 0; t < time_limit; t += dt) {
    auto start = std::chrono::steady_clock::now();
    MpcSolution sol = mpc.solve(robot, applied, backwards);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    stats.max_solve_ms = std::max(stats.max_solve_ms, ms);

    if (sol.at_goal) {
      stats.arrived = true;
      stats.time = t;
      break;
    }
    Command cmd{};
    if (sol.ok) {
      cmd = safety.filter(robot, sol.command, true_craters).command;
    } else {
      stats.failed_solves++;
    }
    stats.max_wheel_speed = std::max({stats.max_wheel_speed, std::abs(cmd.v - cmd.omega * half_track),
                                      std::abs(cmd.v + cmd.omega * half_track)});
    stats.max_accel = std::max(stats.max_accel, std::abs(cmd.v - applied.v) / dt);
    applied = cmd;

    // Plant: integrate in small steps with actuator lag and slip.
    for (int i = 0; i < 10; i++) {
      double h = dt / 10;
      actual.v += (applied.v - actual.v) * std::min(1.0, h / 0.08);
      actual.omega += (applied.omega - actual.omega) * std::min(1.0, h / 0.08);
      double v_ground = actual.v * (1.0 - slip);
      robot.x += h * v_ground * std::cos(robot.theta);
      robot.y += h * v_ground * std::sin(robot.theta);
      robot.theta = wrapAngle(robot.theta + h * actual.omega);
      for (const auto &c : true_craters) {
        double gap = std::hypot(robot.x - c.x, robot.y - c.y) - c.radius - mpc.settings().robot_radius;
        stats.min_crater_gap = std::min(stats.min_crater_gap, gap);
      }
    }
    stats.time = t;
  }
  stats.final_pose = robot;
  return stats;
}

MpcSettings mainBotSettings() {
  MpcSettings s;
  return s;
}

DriveLimits mainBotLimits() {
  // Main robot: BLD-305S at 3000 rpm * 0.8, 50:1 gearbox, 0.3429 m wheels,
  // pwm_to_velocity_factor 3.5 (same conversion as differential_drive_controller).
  DriveLimits l;
  double wheel = 3000.0 * 0.8 * M_PI * 0.3429 / (60.0 * 3.5 * 50.0);
  l.max_wheel_speed = wheel;
  l.max_v_forward = wheel;
  l.max_v_reverse = wheel;
  l.max_omega = 2.0 * wheel / l.track_width;
  return l;
}

void report(const RunStats &s) {
  std::printf("    time %.1fs, min crater gap %.2fm, max wheel %.3fm/s, max accel %.2fm/s^2, "
              "worst solve %.2fms, failed solves %d, final (%.2f, %.2f, %.2f)\n",
              s.time, s.min_crater_gap, s.max_wheel_speed, s.max_accel, s.max_solve_ms,
              s.failed_solves, s.final_pose.x, s.final_pose.y, s.final_pose.theta);
}

}  // namespace

int main() {
  const DriveLimits limits = mainBotLimits();
  const double accel_tolerance = limits.max_accel * 1.05;
  const double wheel_tolerance = limits.max_wheel_speed * 1.02;
  std::printf("main robot wheel speed limit: %.3f m/s\n", limits.max_wheel_speed);

  {
    std::printf("QP solver: known solution\n");
    QpSolver solver;
    QpProblem qp;
    qp.H = 2.0 * Matrix::Identity(2, 2);
    qp.f = Vector(2);
    qp.f << -2.0, -4.0;  // min (x-1)^2 + (y-2)^2
    qp.A = Matrix(1, 2);
    qp.A << 1.0, 1.0;    // x + y <= 1
    qp.l = Vector::Constant(1, -1e30);
    qp.u = Vector::Constant(1, 1.0);
    QpResult r = solver.solve(qp);
    check(r.status == QpStatus::Solved, "solved");
    check(std::abs(r.z(0) - 0.0) < 1e-3 && std::abs(r.z(1) - 1.0) < 1e-3, "z = (0, 1)");
  }

  {
    std::printf("Straight path, starting 0.3 m off the line\n");
    LtvMpc mpc(mainBotSettings(), limits, MpcWeights());
    mpc.setPath(polyline({{0, 0}, {4, 0}}, 0.0));
    RunStats s = simulate(mpc, Pose2{0, 0.3, 0}, {}, false, 0.0, 60);
    report(s);
    check(s.arrived, "arrives");
    check(s.max_wheel_speed <= wheel_tolerance, "wheel speed within motor limit");
    check(s.max_accel <= accel_tolerance, "acceleration within limit");
    check(s.failed_solves == 0, "every solve succeeds");
  }

  {
    std::printf("Corner path with a crater beside the corner, 10%% wheel slip\n");
    LtvMpc mpc(mainBotSettings(), limits, MpcWeights());
    mpc.setPath(polyline({{0, 0}, {3, 0}, {3, 3}}, M_PI / 2));
    std::vector<Crater> craters{{2.6, 0.75, 0.25, 0.9}};
    mpc.setCraters(craters);
    RunStats s = simulate(mpc, Pose2{0, 0, 0}, craters, false, 0.1, 90);
    report(s);
    check(s.arrived, "arrives");
    check(s.min_crater_gap > 0.0, "never enters a crater");
    check(s.max_wheel_speed <= wheel_tolerance, "wheel speed within motor limit");
  }

  {
    std::printf("Crater directly on a straight path\n");
    LtvMpc mpc(mainBotSettings(), limits, MpcWeights());
    mpc.setPath(polyline({{0, 0}, {5, 0}}, 0.0));
    std::vector<Crater> craters{{2.5, 0.05, 0.3, 1.0}};
    mpc.setCraters(craters);
    RunStats s = simulate(mpc, Pose2{0, 0, 0}, craters, false, 0.05, 90);
    report(s);
    check(s.min_crater_gap > 0.0, "never enters the crater");
    check(s.arrived, "gets around it and arrives");
  }

  {
    std::printf("Facing away from the path: turns in place, then drives\n");
    LtvMpc mpc(mainBotSettings(), limits, MpcWeights());
    mpc.setPath(polyline({{0, 0}, {3, 0}}, 0.0));
    RunStats s = simulate(mpc, Pose2{0, 0, M_PI}, {}, false, 0.0, 60);
    report(s);
    check(s.arrived, "arrives");
  }

  {
    std::printf("Driving backwards along the path\n");
    LtvMpc mpc(mainBotSettings(), limits, MpcWeights());
    mpc.setPath(polyline({{0, 0}, {3, 0}}, M_PI));
    RunStats s = simulate(mpc, Pose2{0, 0, M_PI}, {}, true, 0.0, 60);
    report(s);
    check(s.arrived, "arrives backwards");
    check(std::abs(wrapAngle(s.final_pose.theta - M_PI)) < 0.3, "still facing away from travel");
  }

  {
    // Reproduces the simple_sim run: the planner (which cannot see the crater)
    // hands over a path that crosses the crater almost through its center.
    std::printf("Planner path straight through a crater, robot beside it\n");
    LtvMpc mpc(mainBotSettings(), limits, MpcWeights());
    mpc.setPath(polyline({{1.85, 0.35}, {2.0, 0.2}, {1.7, -0.75}, {2.7, -1.15}, {3.0, -1.0}}, 0.0));
    std::vector<Crater> craters{{1.5, -0.5, 0.25, 0.9}};
    mpc.setCraters(craters);
    RunStats s = simulate(mpc, Pose2{1.9, 0.3, -0.6}, craters, false, 0.0, 90);
    report(s);
    check(s.min_crater_gap > 0.0, "never enters the crater");
    check(s.arrived, "gets past it and arrives");
  }

  {
    std::printf("Safety filter\n");
    SafetyFilter safety;
    std::vector<Crater> craters{{1.0, 0.0, 0.3, 1.0}};
    SafetyResult r = safety.filter(Pose2{0, 0, 0}, Command{0.25, 0.0}, craters);
    check(r.modified && r.command.v < 0.25, "slows a command heading into a crater");
    SafetyResult away = safety.filter(Pose2{0.3, 0, M_PI}, Command{0.2, 0.0}, craters);
    check(!away.modified, "allows backing away from a crater it is too close to");
  }

  std::printf(failures == 0 ? "ALL TESTS PASSED\n" : "%d CHECK(S) FAILED\n", failures);
  return failures == 0 ? 0 : 1;
}
