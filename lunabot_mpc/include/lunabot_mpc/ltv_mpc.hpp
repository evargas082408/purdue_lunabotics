#ifndef LUNABOT_MPC_LTV_MPC_HPP
#define LUNABOT_MPC_LTV_MPC_HPP

#include <vector>

#include "lunabot_mpc/qp_solver.hpp"

namespace lunabot_mpc {

// Planar pose of the robot: x, y in meters, theta in radians.
struct Pose2 {
  double x = 0.0;
  double y = 0.0;
  double theta = 0.0;
};

// Body-frame command: linear velocity v (m/s), yaw rate omega (rad/s).
struct Command {
  double v = 0.0;
  double omega = 0.0;
};

// A crater as reported by crater detection: center, rim radius and how sure
// the detector is (0..1). Lower confidence widens the keep-out margin.
struct Crater {
  double x = 0.0;
  double y = 0.0;
  double radius = 0.0;
  double confidence = 1.0;
};

// Skid-steer drivetrain limits. Wheel speed is the ground speed of one side.
// These are derived from the BLD-305S drive motors (Modbus IDs 0x01 left,
// 0x02 right) through the gearbox and wheel, so the MPC never asks a side for
// more RPM than its motor can give.
struct DriveLimits {
  double track_width = 0.5588;      // m, left-to-right wheel spacing
  double max_wheel_speed = 0.25;    // m/s per side
  double max_v_forward = 0.25;      // m/s
  double max_v_reverse = 0.25;      // m/s (magnitude)
  double max_omega = 0.6;           // rad/s
  double max_accel = 0.3;           // m/s^2, sized for braking on loose regolith
  double max_alpha = 1.0;           // rad/s^2
};

struct MpcWeights {
  double q_pos = 20.0;        // per-step position error
  double q_theta = 4.0;       // per-step heading error
  double terminal_scale = 5.0;// terminal cost multiplier
  double r_v = 0.5;           // deviation from reference speed
  double r_omega = 0.2;       // deviation from reference yaw rate
  double rd_v = 4.0;          // change in speed between steps
  double rd_omega = 1.0;      // change in yaw rate between steps
  double slack_quadratic = 2e4;
  double slack_linear = 2e3;
};

struct MpcSettings {
  int horizon = 20;             // steps
  double dt = 0.1;              // s per step (should match the control period)
  double cruise_speed = 0.2;    // m/s along straight path sections
  double max_lateral_accel = 0.15; // m/s^2, slows the reference in turns
  double goal_tolerance = 0.15; // m
  double heading_tolerance = 0.17; // rad, final heading at the goal
  bool align_final_heading = true;
  // Crater keep-out: rim radius + robot radius + margin, with an extra margin
  // that grows as detection confidence drops.
  double robot_radius = 0.45;
  double crater_margin = 0.15;
  double low_confidence_margin = 0.25;
  double crater_lookahead = 4.0;  // m, ignore craters farther than this
  int max_craters_per_step = 3;
};

// Point on the reference trajectory the controller linearizes about.
struct ReferencePoint {
  Pose2 pose;
  Command cmd;  // feed-forward command at this step
};

struct MpcSolution {
  bool ok = false;
  bool at_goal = false;
  Command command;                 // command to apply now
  std::vector<Pose2> predicted;    // predicted poses, steps 1..N
  std::vector<ReferencePoint> reference;  // linearization points, steps 0..N
  QpResult qp;
};

// Builds a time-parameterized reference from a geometric path.
// The speed profile respects cruise speed, curvature (lateral acceleration),
// acceleration from the current speed, and braking to stop at the goal.
class ReferenceBuilder {
 public:
  ReferenceBuilder(const MpcSettings &settings, const DriveLimits &limits)
      : settings_(settings), limits_(limits) {}

  void setPath(const std::vector<Pose2> &path);
  bool hasPath() const { return path_.size() >= 2; }
  const std::vector<Pose2> &path() const { return path_; }

  // Distance left along the path from the point nearest the robot.
  double remainingDistance(const Pose2 &robot) const;

  // N+1 reference points starting at the projection of the robot onto the
  // path. Driving backwards flips the reference heading and speed sign.
  std::vector<ReferencePoint> build(const Pose2 &robot, double current_speed, bool backwards) const;

 private:
  struct Projection {
    double s;   // arc length
  };
  Projection project(const Pose2 &robot) const;
  Pose2 sample(double s) const;
  double curvature(double s) const;

  MpcSettings settings_;
  DriveLimits limits_;
  std::vector<Pose2> path_;
  std::vector<double> arc_;  // cumulative arc length per path vertex
  mutable size_t last_segment_ = 0;
};

// Linear time-varying MPC for the Luna skid-steer robot.
//
// Model: unicycle  x' = v cos(theta), y' = v sin(theta), theta' = omega,
// linearized about the reference at every step of the horizon (so A_k and B_k
// change along the horizon, as in the quadruped LTV-MPC this is based on) and
// condensed into one QP over the command deviations.
//
// Constraints, all linear in the decision variables:
//   * per-side wheel speed  |v +/- omega * W/2| <= max_wheel_speed
//   * speed and yaw-rate bounds
//   * acceleration limits between consecutive commands
//   * crater keep-out half-planes, softened with slack so the QP stays feasible
class LtvMpc {
 public:
  LtvMpc(const MpcSettings &settings, const DriveLimits &limits, const MpcWeights &weights,
         QpSettings qp_settings = QpSettings());

  // The path is tracked with a detour bent around every crater it crosses, so
  // progress along the path keeps advancing while the robot goes around one.
  void setPath(const std::vector<Pose2> &path);
  bool hasPath() const { return raw_path_.size() >= 2; }
  void setCraters(const std::vector<Crater> &craters);

  // The path the MPC is actually following (with crater detours), as of the
  // last solve().
  const std::vector<Pose2> &trackedPath() const { return reference_builder_.path(); }

  // previous_command: what the wheels are doing now (last command applied, or
  // measured from wheel feedback). Used for the acceleration constraint.
  MpcSolution solve(const Pose2 &robot, const Command &previous_command, bool backwards);

  // Keep-out distance from a crater's center for the robot's center.
  double keepOutRadius(const Crater &crater) const;

  const MpcSettings &settings() const { return settings_; }
  const DriveLimits &limits() const { return limits_; }

 private:
  // Resamples the raw path and moves every point inside a crater's keep-out
  // circle onto the circle, on one side per crater: the side the path already
  // passes on, or the robot's side if the crater sits on the path's center
  // line. Bending the path (not just the horizon) matters: the reference is
  // built from the robot's projection onto the path, and on an unbent path
  // that projection stops advancing once the robot is out on the detour.
  std::vector<Pose2> detourPath(const Pose2 &robot) const;

  MpcSettings settings_;
  DriveLimits limits_;
  MpcWeights weights_;
  ReferenceBuilder reference_builder_;
  QpSolver solver_;
  std::vector<Pose2> raw_path_;
  std::vector<Crater> craters_;
  bool detour_dirty_ = true;
};

double wrapAngle(double angle);

}  // namespace lunabot_mpc

#endif  // LUNABOT_MPC_LTV_MPC_HPP
