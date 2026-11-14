#include "lunabot_mpc/safety_filter.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace lunabot_mpc {

void SafetyFilter::clearance(const Pose2 &robot, const Command &command,
                             const std::vector<Crater> &craters, double &min_clearance,
                             double &start_clearance) const {
  auto gap = [&](double x, double y) {
    double best = std::numeric_limits<double>::infinity();
    for (const auto &c : craters) {
      double keep_out = c.radius + settings_.robot_radius + settings_.hard_margin;
      best = std::min(best, std::hypot(x - c.x, y - c.y) - keep_out);
    }
    return best;
  };

  Pose2 p = robot;
  start_clearance = gap(p.x, p.y);
  min_clearance = start_clearance;
  const int steps = static_cast<int>(std::ceil(settings_.rollout_time / settings_.rollout_step));
  for (int i = 0; i < steps; i++) {
    p.x += settings_.rollout_step * command.v * std::cos(p.theta);
    p.y += settings_.rollout_step * command.v * std::sin(p.theta);
    p.theta += settings_.rollout_step * command.omega;
    min_clearance = std::min(min_clearance, gap(p.x, p.y));
  }
}

SafetyResult SafetyFilter::filter(const Pose2 &robot, const Command &command,
                                  const std::vector<Crater> &craters) const {
  SafetyResult result{command, false};
  if (craters.empty()) {
    return result;
  }

  // A command is safe if its rollout stays clear, or if the robot is already
  // inside a keep-out zone and the command does not take it any deeper.
  auto safe = [&](const Command &cmd) {
    double min_clearance, start_clearance;
    clearance(robot, cmd, craters, min_clearance, start_clearance);
    return min_clearance >= 0.0 || min_clearance >= start_clearance - 1e-3;
  };

  if (safe(command)) {
    return result;
  }
  result.modified = true;
  for (double scale : {0.5, 0.25}) {
    Command slower{command.v * scale, command.omega};
    if (safe(slower)) {
      result.command = slower;
      return result;
    }
  }
  // Turning in place cannot move the robot's center toward a crater.
  result.command = Command{0.0, command.omega};
  return result;
}

}  // namespace lunabot_mpc
