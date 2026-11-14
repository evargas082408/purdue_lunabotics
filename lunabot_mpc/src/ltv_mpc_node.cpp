// ROS 2 node for the Luna LTV-MPC. Drop-in replacement for
// lunabot_control's point_to_point_node: same inputs (position, nav_path,
// traversal/enabled, traversal/backwards), same outputs (cmd_vel, ARRIVED on
// events), plus crater circles from crater detection and optional wheel speed
// feedback from the drive motors.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "lunabot_mpc/ltv_mpc.hpp"
#include "lunabot_mpc/safety_filter.hpp"
#include "lunabot_msgs/msg/crater_array.hpp"
#include "lunabot_msgs/msg/event.hpp"
#include "lunabot_msgs/msg/robot_sensors.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"

using namespace lunabot_mpc;
using PoseStampedMsg = geometry_msgs::msg::PoseStamped;
using TwistMsg = geometry_msgs::msg::Twist;
using PathMsg = nav_msgs::msg::Path;
using BoolMsg = std_msgs::msg::Bool;
using CraterArrayMsg = lunabot_msgs::msg::CraterArray;
using EventMsg = lunabot_msgs::msg::Event;
using RobotSensorsMsg = lunabot_msgs::msg::RobotSensors;

namespace {

double yawOf(const geometry_msgs::msg::Quaternion &q) {
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

std::string bareFrame(std::string frame) {
  while (!frame.empty() && frame.front() == '/') {
    frame.erase(frame.begin());
  }
  return frame;
}

}  // namespace

class LtvMpcNode : public rclcpp::Node {
 public:
  LtvMpcNode() : rclcpp::Node("ltv_mpc_node") {
    // --- Drive motors (BLD-305S, Modbus IDs 0x01 left / 0x02 right) ---------
    // Same conversion differential_drive_controller uses to turn m/s into the
    // RPM command, inverted to get the fastest ground speed each side can do.
    motor_max_rpm_ = declare_parameter("motor.max_rpm", 3000.0);
    max_speed_fraction_ = declare_parameter("motor.max_speed_fraction", 0.8);
    gearbox_ratio_ = declare_parameter("motor.gearbox_ratio", 50.0);
    wheel_diameter_ = declare_parameter("motor.wheel_diameter", 0.3429);
    pwm_to_velocity_factor_ = declare_parameter("motor.pwm_to_velocity_factor", 3.5);
    use_wheel_feedback_ = declare_parameter("motor.use_wheel_feedback", false);

    DriveLimits limits;
    limits.track_width = declare_parameter("drive.track_width", 0.5588);
    limits.max_wheel_speed = rpmToWheelSpeed(motor_max_rpm_ * max_speed_fraction_);
    limits.max_v_forward = std::min(declare_parameter("drive.max_v_forward", 0.25), limits.max_wheel_speed);
    limits.max_v_reverse = std::min(declare_parameter("drive.max_v_reverse", 0.25), limits.max_wheel_speed);
    limits.max_omega = std::min(declare_parameter("drive.max_omega", 0.6),
                                2.0 * limits.max_wheel_speed / limits.track_width);
    limits.max_accel = declare_parameter("drive.max_accel", 0.3);
    limits.max_alpha = declare_parameter("drive.max_alpha", 1.0);

    // --- MPC ----------------------------------------------------------------
    const double rate = declare_parameter("rate", 10.0);
    MpcSettings settings;
    settings.dt = 1.0 / rate;
    settings.horizon = declare_parameter("horizon", 20);
    settings.cruise_speed = declare_parameter("cruise_speed", 0.2);
    settings.max_lateral_accel = declare_parameter("max_lateral_accel", 0.15);
    settings.goal_tolerance = declare_parameter("goal_tolerance", 0.15);
    settings.heading_tolerance = declare_parameter("heading_tolerance_deg", 10.0) * M_PI / 180.0;
    settings.align_final_heading = declare_parameter("align_final_heading", true);
    settings.robot_radius = declare_parameter("crater.robot_radius", 0.45);
    settings.crater_margin = declare_parameter("crater.margin", 0.15);
    settings.low_confidence_margin = declare_parameter("crater.low_confidence_margin", 0.25);
    settings.crater_lookahead = declare_parameter("crater.lookahead", 4.0);
    settings.max_craters_per_step = declare_parameter("crater.max_per_step", 3);

    MpcWeights weights;
    weights.q_pos = declare_parameter("weights.position", weights.q_pos);
    weights.q_theta = declare_parameter("weights.heading", weights.q_theta);
    weights.terminal_scale = declare_parameter("weights.terminal_scale", weights.terminal_scale);
    weights.r_v = declare_parameter("weights.speed", weights.r_v);
    weights.r_omega = declare_parameter("weights.yaw_rate", weights.r_omega);
    weights.rd_v = declare_parameter("weights.speed_change", weights.rd_v);
    weights.rd_omega = declare_parameter("weights.yaw_rate_change", weights.rd_omega);

    QpSettings qp_settings;
    qp_settings.max_iterations = declare_parameter("qp.max_iterations", qp_settings.max_iterations);

    SafetySettings safety;
    safety.robot_radius = settings.robot_radius;
    safety.rollout_time = declare_parameter("safety.rollout_time", safety.rollout_time);
    safety.hard_margin = declare_parameter("safety.hard_margin", safety.hard_margin);

    pose_timeout_ = declare_parameter("pose_timeout", 1.0);
    crater_timeout_ = declare_parameter("crater.timeout", 3.0);
    require_crater_feed_ = declare_parameter("crater.require_feed", false);
    stale_crater_speed_scale_ = declare_parameter("crater.stale_speed_scale", 0.5);
    max_failed_solves_ = declare_parameter("max_failed_solves", 5);

    mpc_ = std::make_unique<LtvMpc>(settings, limits, weights, qp_settings);
    safety_ = std::make_unique<SafetyFilter>(safety);

    RCLCPP_INFO(get_logger(),
                "LTV-MPC: horizon %d x %.2fs, wheel limit %.3f m/s, v <= %.3f m/s, omega <= %.2f rad/s",
                settings.horizon, settings.dt, limits.max_wheel_speed, limits.max_v_forward,
                limits.max_omega);

    // --- Topics (names match point_to_point_node after its launch remaps) ---
    cmd_pub_ = create_publisher<TwistMsg>("cmd_vel", 10);
    event_pub_ = create_publisher<EventMsg>("events", 10);
    predicted_pub_ = create_publisher<PathMsg>("mpc/predicted_path", 10);
    reference_pub_ = create_publisher<PathMsg>("mpc/reference_path", 10);

    pose_sub_ = create_subscription<PoseStampedMsg>("position", 1, [this](PoseStampedMsg::SharedPtr msg) {
      robot_ = Pose2{msg->pose.position.x, msg->pose.position.y, yawOf(msg->pose.orientation)};
      pose_frame_ = bareFrame(msg->header.frame_id);
      last_pose_time_ = now();
      has_pose_ = true;
    });
    path_sub_ = create_subscription<PathMsg>("nav_path", 1, [this](PathMsg::SharedPtr msg) { onPath(*msg); });
    backwards_sub_ = create_subscription<BoolMsg>("traversal/backwards", 1,
                                                  [this](BoolMsg::SharedPtr msg) { backwards_ = msg->data; });
    enabled_sub_ = create_subscription<BoolMsg>("traversal/enabled", 1, [this](BoolMsg::SharedPtr msg) {
      if (enabled_ && !msg->data) {
        publishCommand(Command{});
      }
      enabled_ = msg->data;
    });
    crater_sub_ = create_subscription<CraterArrayMsg>("craters", 1, [this](CraterArrayMsg::SharedPtr msg) {
      craters_.clear();
      for (const auto &c : msg->craters) {
        craters_.push_back(Crater{c.x, c.y, c.radius, c.confidence});
      }
      crater_frame_ = bareFrame(msg->header.frame_id);
      last_crater_time_ = now();
      has_craters_ = true;
      mpc_->setCraters(craters_);
    });
    sensors_sub_ = create_subscription<RobotSensorsMsg>("sensors", 1, [this](RobotSensorsMsg::SharedPtr msg) {
      // Motor RPM from the BLD-305S drivers; -1 means the read failed.
      if (msg->drive_left_vel == -1 || msg->drive_right_vel == -1) {
        return;
      }
      double left = rpmToWheelSpeed(msg->drive_left_vel);
      double right = rpmToWheelSpeed(msg->drive_right_vel);
      measured_ = Command{0.5 * (left + right), (right - left) / mpc_->limits().track_width};
      last_sensor_time_ = now();
      has_sensors_ = true;
    });

    timer_ = create_wall_timer(std::chrono::duration<double>(settings.dt), [this] { step(); });
  }

 private:
  double rpmToWheelSpeed(double rpm) const {
    return rpm * M_PI * wheel_diameter_ / (60.0 * pwm_to_velocity_factor_ * gearbox_ratio_);
  }

  void onPath(const PathMsg &msg) {
    std::vector<Pose2> path;
    for (const auto &p : msg.poses) {
      path.push_back(Pose2{p.pose.position.x, p.pose.position.y, yawOf(p.pose.orientation)});
    }
    path_frame_ = bareFrame(msg.header.frame_id);
    // nav2_bridge republishes the same goal every 500 ms; only a new goal
    // re-arms the ARRIVED event.
    if (path.empty() || std::hypot(path.back().x - goal_.x, path.back().y - goal_.y) > 0.05 ||
        !mpc_->hasPath()) {
      arrived_sent_ = false;
    }
    if (!path.empty()) {
      goal_ = path.back();
    }
    mpc_->setPath(path);
  }

  void step() {
    if (!enabled_) {
      return;
    }
    const rclcpp::Time t = now();
    if (!has_pose_ || (t - last_pose_time_).seconds() > pose_timeout_) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "No recent position; holding still");
      publishCommand(Command{});
      return;
    }
    if (!mpc_->hasPath()) {
      publishCommand(Command{});
      return;
    }
    checkFrames();

    // What the wheels are doing now, for the acceleration constraint.
    Command current = applied_;
    if (use_wheel_feedback_ && has_sensors_ && (t - last_sensor_time_).seconds() < 0.5) {
      current = measured_;
    }

    MpcSolution sol = mpc_->solve(robot_, current, backwards_);
    publishPaths(sol);

    if (sol.at_goal) {
      publishCommand(Command{});
      if (!arrived_sent_) {
        EventMsg event;
        event.data = EventMsg::ARRIVED;
        event_pub_->publish(event);
        arrived_sent_ = true;
      }
      return;
    }

    Command cmd;
    if (sol.ok) {
      failed_solves_ = 0;
      cmd = sol.command;
    } else {
      // Brake at the allowed deceleration rather than stopping dead.
      failed_solves_++;
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "MPC solve failed (%d in a row); braking",
                           failed_solves_);
      double dv = mpc_->limits().max_accel * mpc_->settings().dt;
      cmd.v = std::abs(applied_.v) <= dv ? 0.0 : applied_.v - std::copysign(dv, applied_.v);
      cmd.omega = 0.0;
      if (failed_solves_ >= max_failed_solves_) {
        cmd = Command{};
      }
    }

    // Perception gone quiet: slow down rather than drive at full speed blind.
    bool craters_stale = has_craters_ ? (t - last_crater_time_).seconds() > crater_timeout_ : require_crater_feed_;
    if (craters_stale) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Crater detection is stale; slowing down");
      cmd.v *= stale_crater_speed_scale_;
    }

    SafetyResult safe = safety_->filter(robot_, cmd, craters_);
    if (safe.modified) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "Safety filter slowed a command near a crater");
    }
    publishCommand(safe.command);
  }

  void publishCommand(const Command &cmd) {
    applied_ = cmd;
    TwistMsg msg;
    msg.linear.x = cmd.v;
    msg.angular.z = cmd.omega;
    cmd_pub_->publish(msg);
  }

  void publishPaths(const MpcSolution &sol) {
    auto to_path = [this](const auto &poses, auto get) {
      PathMsg path;
      path.header.stamp = now();
      path.header.frame_id = path_frame_.empty() ? "map" : path_frame_;
      for (const auto &item : poses) {
        const Pose2 &p = get(item);
        PoseStampedMsg ps;
        ps.header = path.header;
        ps.pose.position.x = p.x;
        ps.pose.position.y = p.y;
        ps.pose.orientation.z = std::sin(0.5 * p.theta);
        ps.pose.orientation.w = std::cos(0.5 * p.theta);
        path.poses.push_back(ps);
      }
      return path;
    };
    predicted_pub_->publish(to_path(sol.predicted, [](const Pose2 &p) -> const Pose2 & { return p; }));
    reference_pub_->publish(
        to_path(sol.reference, [](const ReferencePoint &r) -> const Pose2 & { return r.pose; }));
  }

  // The controller does no TF lookups, so position, path and craters must all
  // be in the same frame (map). Warn once if they are not.
  void checkFrames() {
    if (frame_warned_) {
      return;
    }
    bool mismatch = (!pose_frame_.empty() && !path_frame_.empty() && pose_frame_ != path_frame_) ||
                    (has_craters_ && !crater_frame_.empty() && !path_frame_.empty() &&
                     crater_frame_ != path_frame_);
    if (mismatch) {
      RCLCPP_ERROR(get_logger(), "Frame mismatch: position '%s', path '%s', craters '%s'",
                   pose_frame_.c_str(), path_frame_.c_str(), crater_frame_.c_str());
      frame_warned_ = true;
    }
  }

  std::unique_ptr<LtvMpc> mpc_;
  std::unique_ptr<SafetyFilter> safety_;

  double motor_max_rpm_, max_speed_fraction_, gearbox_ratio_, wheel_diameter_, pwm_to_velocity_factor_;
  bool use_wheel_feedback_;
  double pose_timeout_, crater_timeout_, stale_crater_speed_scale_;
  bool require_crater_feed_;
  int max_failed_solves_;

  Pose2 robot_, goal_;
  Command applied_, measured_;
  std::vector<Crater> craters_;
  std::string pose_frame_, path_frame_, crater_frame_;
  bool has_pose_ = false, has_craters_ = false, has_sensors_ = false;
  bool enabled_ = false, backwards_ = false, arrived_sent_ = false, frame_warned_ = false;
  int failed_solves_ = 0;
  rclcpp::Time last_pose_time_, last_crater_time_, last_sensor_time_;

  rclcpp::Publisher<TwistMsg>::SharedPtr cmd_pub_;
  rclcpp::Publisher<EventMsg>::SharedPtr event_pub_;
  rclcpp::Publisher<PathMsg>::SharedPtr predicted_pub_, reference_pub_;
  rclcpp::Subscription<PoseStampedMsg>::SharedPtr pose_sub_;
  rclcpp::Subscription<PathMsg>::SharedPtr path_sub_;
  rclcpp::Subscription<BoolMsg>::SharedPtr backwards_sub_, enabled_sub_;
  rclcpp::Subscription<CraterArrayMsg>::SharedPtr crater_sub_;
  rclcpp::Subscription<RobotSensorsMsg>::SharedPtr sensors_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<LtvMpcNode>());
  rclcpp::shutdown();
  return 0;
}
