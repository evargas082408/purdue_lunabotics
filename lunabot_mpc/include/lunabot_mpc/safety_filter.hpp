#ifndef LUNABOT_MPC_SAFETY_FILTER_HPP
#define LUNABOT_MPC_SAFETY_FILTER_HPP

#include <vector>

#include "lunabot_mpc/ltv_mpc.hpp"

namespace lunabot_mpc {

struct SafetySettings {
  double rollout_time = 1.0;   // s of motion to check ahead
  double rollout_step = 0.05;  // s
  double robot_radius = 0.45;  // m
  double hard_margin = 0.05;   // m beyond the crater rim that must never be entered
};

struct SafetyResult {
  Command command;
  bool modified = false;
};

// Independent last check, in the spirit of DWA: roll the command forward for
// a short time and, if that run would enter a crater, try slower versions of
// it (keeping the turn) until one is clear. It uses no optimization, so it can
// run every control cycle even when the MPC fails, and it never blocks a
// command that moves the robot away from a crater it is already too close to.
class SafetyFilter {
 public:
  explicit SafetyFilter(SafetySettings settings = SafetySettings()) : settings_(settings) {}

  SafetyResult filter(const Pose2 &robot, const Command &command,
                      const std::vector<Crater> &craters) const;

 private:
  // Smallest clearance (distance minus hard keep-out radius) along the rollout,
  // and the clearance at the start.
  void clearance(const Pose2 &robot, const Command &command, const std::vector<Crater> &craters,
                 double &min_clearance, double &start_clearance) const;

  SafetySettings settings_;
};

}  // namespace lunabot_mpc

#endif  // LUNABOT_MPC_SAFETY_FILTER_HPP
