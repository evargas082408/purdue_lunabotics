# lunabot_mpc

Linear time-varying model predictive controller (LTV-MPC) that follows the
planner's path and steers around craters. Drop-in replacement for
`lunabot_control/point_to_point_node`.

Select it at launch (the default is still `ptp`):

```bash
ros2 launch lunabot_bringup robot.launch controller:=mpc
```

## How it works

Every control cycle (10 Hz by default):

1. **Reference:** the `nav_path` polyline is turned into a timed reference 2 s
   ahead. Speed is limited by cruise speed, curvature, acceleration from the
   current speed, and braking distance to the goal. If the robot faces more
   than about 60° away from the path, the reference turns it in place first.
   At the goal, the reference holds position and turns to the goal heading.
2. **Craters:** whenever the path or the crater list changes, every stretch
   of the path inside a crater's keep-out circle is replaced by an arc around
   the circle, on the side the path already passes (the robot's side if it
   goes through the middle). The path itself is bent, not just the horizon,
   so progress along it keeps advancing while the robot goes around. The
   keep-out radius is the rim radius plus the robot radius plus a margin;
   low detection confidence widens it.
3. **LTV model:** a unicycle model (x, y, heading; speed and yaw rate) is
   linearized about the reference at *every* step of the horizon, so `A_k`
   and `B_k` change along the horizon. The reference's own model mismatch is
   carried as an affine term, like the gravity state in the quadruped MPC
   this is based on (Quad_ConvexMPC).
4. **QP:** the horizon is condensed into one quadratic program over the
   command deviations, with these constraints:
   - per-side wheel speed `|v ± ω·W/2| ≤ max_wheel_speed`, derived from the
     BLD-305S drive motors (Modbus IDs 0x01 left / 0x02 right): max RPM,
     gearbox, wheel diameter and the same conversion factor that
     `differential_drive_controller` uses
   - speed and yaw-rate bounds
   - acceleration and yaw-acceleration limits between consecutive commands
   - one half-plane per crater per step, tangent to the keep-out circle,
     with a slack variable so the problem stays feasible
   The QP is solved by a small built-in ADMM solver that needs only Eigen and
   warm-starts each cycle.
5. **Safety filter:** before publishing, the command is rolled forward for
   1 s. If that run would enter a crater rim (plus the robot radius), the
   speed is cut to 50%, then 25%, then 0, keeping the turn. A move away from
   a crater the robot is already too close to is never blocked.
6. **Fallbacks:**
   - no position for `pose_timeout` → stop
   - a failed solve → brake at the deceleration limit, and stop fully after
     `max_failed_solves` failures in a row
   - crater data older than `crater.timeout` → speed scaled down

## Topics

| Direction | Topic | Type |
|---|---|---|
| in | `position` | `geometry_msgs/PoseStamped` (map frame) |
| in | `nav_path` | `nav_msgs/Path` |
| in | `traversal/enabled`, `traversal/backwards` | `std_msgs/Bool` |
| in | `craters` (remapped to `rtabmap/craters`) | `lunabot_msgs/CraterArray` |
| in | `sensors` | `lunabot_msgs/RobotSensors`, used only if `motor.use_wheel_feedback` |
| out | `cmd_vel` | `geometry_msgs/Twist` |
| out | `events` | `lunabot_msgs/Event` (`ARRIVED`) |
| out | `mpc/predicted_path`, `mpc/reference_path` | `nav_msgs/Path`, for Foxglove |

`crater_generation.py` now publishes `craters` (circles) alongside its
existing `crater` point cloud. Position, path and craters must share one
frame (map); the node logs an error if they differ.

## Parameters

See `lunabot_config/config/mpc.yml`. Keep the `motor.*` values in sync with
`differential_drive_controller_node` in `control.yml`.

## Tests

`test/test_ltv_mpc.cpp` runs the controller in closed loop against a simulated
skid-steer robot with actuator lag and wheel slip. It covers path tracking,
a crater beside a corner, a crater on the path, a planner path straight
through a crater (the case seen in `simple_sim`), turning in place, driving
in reverse, and the safety filter. It needs only Eigen:

```bash
colcon test --packages-select lunabot_mpc --event-handlers console_direct+
```

## Known limits

- Heading and curvature come from a ±0.25 m chord, so sharp S-Theta* corners
  are cut by up to about 0.25 m. The costmap's 1.5 m inflation covers this.
- Crater avoidance is local (2 s ahead). The global planner must still route
  around clusters of craters; craters also go into the costmap as before.
- `motor.use_wheel_feedback` is off because the units of
  `drive_left_vel`/`drive_right_vel` (motor RPM vs. command units, given the
  3.5 conversion factor) have not been confirmed on the robot.
