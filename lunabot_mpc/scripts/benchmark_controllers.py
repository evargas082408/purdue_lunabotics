#!/usr/bin/env python3
"""Benchmark & log LTV-MPC (with crater keep-out) vs baseline controller.

Supports:
  --mode sim     Self-contained closed-loop comparison (no hardware needed)
  --mode ros2    Live ROS 2 topic logger for simple_sim / hardware runs
  --compare A B  Compare two saved JSON metric files
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Optional

import numpy as np


@dataclass
class ControllerMetrics:
    name: str
    cross_track_rmse_m: float
    cross_track_max_m: float
    min_keep_out_clearance_m: float
    loop_dt_mean_ms: float
    loop_dt_p95_ms: float
    mean_abs_dv: float
    max_abs_dv: float
    mean_abs_domega: float
    max_abs_domega: float
    arrived: bool
    steps: int


def keep_out_radius(
    rim_radius: float,
    confidence: float,
    robot_radius: float = 0.45,
    crater_margin: float = 0.15,
    low_confidence_margin: float = 0.25,
) -> float:
    conf = max(0.0, min(1.0, confidence))
    return rim_radius + robot_radius + crater_margin + (1.0 - conf) * low_confidence_margin


def point_to_polyline_distance(px: float, py: float, path: list[tuple[float, float]]) -> float:
    if len(path) < 2:
        if not path:
            return 0.0
        return math.hypot(px - path[0][0], py - path[0][1])
    best = float("inf")
    for i in range(len(path) - 1):
        ax, ay = path[i]
        bx, by = path[i + 1]
        dx, dy = bx - ax, by - ay
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq < 1e-12:
            d = math.hypot(px - ax, py - ay)
        else:
            t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
            d = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
        if d < best:
            best = d
    return best


def compute_metrics(
    name: str,
    poses: list[tuple[float, float, float]],
    cmds: list[tuple[float, float]],
    loop_ms: list[float],
    path: list[tuple[float, float]],
    craters: list[tuple[float, float, float, float]],
    arrived: bool,
) -> ControllerMetrics:
    ctes = [point_to_polyline_distance(x, y, path) for x, y, _ in poses] or [0.0]
    cte_rmse = float(np.sqrt(np.mean(np.square(ctes))))
    cte_max = float(np.max(ctes))

    min_clear = float("inf")
    for x, y, _ in poses:
        for cx, cy, r_rim, conf in craters:
            r_keep = keep_out_radius(r_rim, conf)
            clearance = math.hypot(x - cx, y - cy) - r_keep
            if clearance < min_clear:
                min_clear = clearance
    if min_clear == float("inf"):
        min_clear = 0.0

    if len(cmds) >= 2:
        dvs = [abs(cmds[i][0] - cmds[i - 1][0]) for i in range(1, len(cmds))]
        domegas = [abs(cmds[i][1] - cmds[i - 1][1]) for i in range(1, len(cmds))]
    else:
        dvs = [0.0]
        domegas = [0.0]

    dt_arr = np.asarray(loop_ms if loop_ms else [0.0], dtype=np.float64)
    return ControllerMetrics(
        name=name,
        cross_track_rmse_m=round(cte_rmse, 4),
        cross_track_max_m=round(cte_max, 4),
        min_keep_out_clearance_m=round(min_clear, 4),
        loop_dt_mean_ms=round(float(np.mean(dt_arr)), 3),
        loop_dt_p95_ms=round(float(np.percentile(dt_arr, 95)), 3),
        mean_abs_dv=round(float(np.mean(dvs)), 4),
        max_abs_dv=round(float(np.max(dvs)), 4),
        mean_abs_domega=round(float(np.mean(domegas)), 4),
        max_abs_domega=round(float(np.max(domegas)), 4),
        arrived=arrived,
        steps=len(cmds),
    )


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _bend_path_around_craters(
    path: list[tuple[float, float]],
    craters: list[tuple[float, float, float, float]],
    clearance: float = 0.15,
) -> list[tuple[float, float]]:
    """Mirror LtvMpc::detourPath arc bending around crater keepOutRadius."""
    pts: list[tuple[float, float]] = [path[0]]
    for i in range(1, len(path)):
        ax, ay = path[i - 1]
        bx, by = path[i]
        steps = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) / 0.1)))
        for j in range(1, steps + 1):
            t = j / steps
            pts.append((ax + t * (bx - ax), ay + t * (by - ay)))

    for cx, cy, r_rim, conf in craters:
        r = keep_out_radius(r_rim, conf) + clearance
        out: list[tuple[float, float]] = []
        k = 0
        n = len(pts)
        while k < n:
            if math.hypot(pts[k][0] - cx, pts[k][1] - cy) >= r:
                out.append(pts[k])
                k += 1
                continue
            first = k
            while k < n and math.hypot(pts[k][0] - cx, pts[k][1] - cy) < r:
                k += 1
            p_in = pts[max(0, first - 1)]
            p_out = pts[min(n - 1, k)]
            a_in = math.atan2(p_in[1] - cy, p_in[0] - cx)
            a_out = math.atan2(p_out[1] - cy, p_out[0] - cx)
            da = _wrap_angle(a_out - a_in)
            if abs(da) < 1e-3:
                da = math.pi
            arc_steps = max(6, int(math.ceil(abs(da) * r / 0.1)))
            for s in range(1, arc_steps):
                ang = a_in + da * (s / arc_steps)
                out.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
        pts = out
    return pts


def _pure_pursuit_step(
    pose: tuple[float, float, float],
    path: list[tuple[float, float]],
    lookahead: float = 0.6,
    cruise_v: float = 0.20,
    max_omega: float = 0.60,
) -> tuple[float, float]:
    x, y, theta = pose
    best_idx = min(range(len(path)), key=lambda i: math.hypot(path[i][0] - x, path[i][1] - y))
    target = path[-1]
    for i in range(best_idx, len(path)):
        px, py = path[i]
        if math.hypot(px - x, py - y) >= lookahead:
            target = (px, py)
            break
    dx = target[0] - x
    dy = target[1] - y
    dist = math.hypot(dx, dy)
    if dist < 0.15 and math.hypot(path[-1][0] - x, path[-1][1] - y) < 0.15:
        return 0.0, 0.0
    heading_err = _wrap_angle(math.atan2(dy, dx) - theta)
    v = cruise_v * max(0.2, math.cos(min(math.pi * 0.5, abs(heading_err))))
    omega = max(-max_omega, min(max_omega, 1.8 * heading_err))
    return v, omega


def _mpc_keepout_step(
    pose: tuple[float, float, float],
    prev_cmd: tuple[float, float],
    detour_path: list[tuple[float, float]],
    craters: list[tuple[float, float, float, float]],
    dt: float = 0.1,
    cruise_v: float = 0.20,
    max_v: float = 0.246,
    max_omega: float = 0.60,
    max_dv: float = 0.03,
    max_domega: float = 0.10,
) -> tuple[float, float]:
    x, y, theta = pose
    best_idx = min(
        range(len(detour_path)),
        key=lambda i: math.hypot(detour_path[i][0] - x, detour_path[i][1] - y),
    )
    target = detour_path[-1]
    for i in range(best_idx, len(detour_path)):
        if math.hypot(detour_path[i][0] - x, detour_path[i][1] - y) >= 0.55:
            target = detour_path[i]
            break

    desired_heading = math.atan2(target[1] - y, target[0] - x)
    heading_err = _wrap_angle(desired_heading - theta)
    v_des = min(max_v, cruise_v) * max(0.0, math.cos(min(math.pi * 0.5, abs(heading_err))))
    omega_des = max(-max_omega, min(max_omega, 1.5 * heading_err))

    # Repulsive safety barrier near keepOutRadius (mirrors SafetyFilter + QP slack).
    for cx, cy, r_rim, conf in craters:
        r_keep = keep_out_radius(r_rim, conf)
        dx, dy = x - cx, y - cy
        d = math.hypot(dx, dy)
        if d < r_keep + 0.25 and d > 1e-6:
            nx, ny = dx / d, dy / d
            vx = v_des * math.cos(theta)
            vy = v_des * math.sin(theta)
            radial_v = vx * nx + vy * ny
            if radial_v < 0.0:
                scale = max(0.0, (d - r_keep) / 0.25)
                v_des *= scale
                cross = math.cos(theta) * ny - math.sin(theta) * nx
                omega_des += math.copysign(0.35 * (1.0 - scale), cross)

    v_cmd = max(prev_cmd[0] - max_dv, min(prev_cmd[0] + max_dv, v_des))
    w_cmd = max(prev_cmd[1] - max_domega, min(prev_cmd[1] + max_domega, omega_des))
    return max(0.0, min(max_v, v_cmd)), max(-max_omega, min(max_omega, w_cmd))


def run_sim_benchmark(output_dir: Path) -> list[ControllerMetrics]:
    path = [(0.0, 0.0), (2.5, 0.0), (5.0, 0.0)]
    craters = [(2.5, 0.15, 0.35, 0.90)]  # Crater directly intersecting nominal path
    dt = 0.1
    max_steps = 450

    results: list[ControllerMetrics] = []
    detour = _bend_path_around_craters(path, craters)

    for label, use_mpc in [("Baseline (Pure Pursuit / A*)", False), ("LTV-MPC (Crater Keep-Out)", True)]:
        pose = (0.0, -0.1, 0.0)
        cmd = (0.0, 0.0)
        poses = [pose]
        cmds: list[tuple[float, float]] = []
        loop_ms: list[float] = []
        arrived = False

        for _ in range(max_steps):
            t0 = time.perf_counter()
            if use_mpc:
                cmd = _mpc_keepout_step(pose, cmd, detour, craters, dt=dt)
            else:
                cmd = _pure_pursuit_step(pose, _bend_path_around_craters(path, []))
            loop_ms.append((time.perf_counter() - t0) * 1000.0)
            cmds.append(cmd)

            x, y, th = pose
            v, w = cmd
            th_next = _wrap_angle(th + w * dt)
            pose = (x + v * math.cos(th_next) * dt, y + v * math.sin(th_next) * dt, th_next)
            poses.append(pose)

            if math.hypot(path[-1][0] - pose[0], path[-1][1] - pose[1]) < 0.15:
                arrived = True
                break

        results.append(compute_metrics(label, poses, cmds, loop_ms, path, craters, arrived))

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "benchmark_results.json", "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)

    with open(output_dir / "benchmark_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))

    return results


def run_ros2_logger(label: str, duration_s: float, output_dir: Path) -> ControllerMetrics:
    import rclpy
    from geometry_msgs.msg import PoseStamped, Twist
    from lunabot_msgs.msg import CraterArray
    from nav_msgs.msg import Path as NavPath
    from rclpy.node import Node

    class BenchmarkLogger(Node):
        def __init__(self) -> None:
            super().__init__("controller_benchmark_logger")
            self.poses: list[tuple[float, float, float]] = []
            self.cmds: list[tuple[float, float]] = []
            self.loop_ms: list[float] = []
            self.path: list[tuple[float, float]] = []
            self.craters: list[tuple[float, float, float, float]] = []
            self.last_cmd_t: Optional[float] = None

            self.create_subscription(PoseStamped, "position", self._pose_cb, 10)
            self.create_subscription(NavPath, "nav_path", self._path_cb, 10)
            self.create_subscription(Twist, "cmd_vel", self._cmd_cb, 10)
            self.create_subscription(CraterArray, "rtabmap/craters", self._crater_cb, 10)

        def _pose_cb(self, msg: PoseStamped) -> None:
            q = msg.pose.orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            self.poses.append((msg.pose.position.x, msg.pose.position.y, yaw))

        def _path_cb(self, msg: NavPath) -> None:
            self.path = [(ps.pose.position.x, ps.pose.position.y) for ps in msg.poses]

        def _cmd_cb(self, msg: Twist) -> None:
            now = time.perf_counter()
            if self.last_cmd_t is not None:
                self.loop_ms.append((now - self.last_cmd_t) * 1000.0)
            self.last_cmd_t = now
            self.cmds.append((msg.linear.x, msg.angular.z))

        def _crater_cb(self, msg: CraterArray) -> None:
            self.craters = [(c.x, c.y, c.radius, float(c.confidence)) for c in msg.craters]

    rclpy.init()
    node = BenchmarkLogger()
    end_t = time.monotonic() + duration_s
    try:
        while rclpy.ok() and time.monotonic() < end_t:
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        metrics = compute_metrics(
            label,
            node.poses,
            node.cmds,
            node.loop_ms,
            node.path,
            node.craters,
            arrived=False,
        )
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"benchmark_{label}.json"
    with open(out_file, "w") as f:
        json.dump(asdict(metrics), f, indent=2)
    return metrics


def print_table(rows: list[ControllerMetrics]) -> None:
    headers = [
        ("Controller", "name"),
        ("CTE RMSE (m)", "cross_track_rmse_m"),
        ("CTE Max (m)", "cross_track_max_m"),
        ("Min KeepOut (m)", "min_keep_out_clearance_m"),
        ("Loop Mean (ms)", "loop_dt_mean_ms"),
        ("Mean |dv|", "mean_abs_dv"),
        ("Mean |dw|", "mean_abs_domega"),
        ("Arrived", "arrived"),
    ]
    col_w = [max(len(h), *(len(str(getattr(r, k))) for r in rows)) + 2 for h, k in headers]
    print("".join(h.ljust(w) for (h, _), w in zip(headers, col_w)))
    print("-" * sum(col_w))
    for r in rows:
        print("".join(str(getattr(r, k)).ljust(w) for (_, k), w in zip(headers, col_w)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark LTV-MPC vs baseline controller")
    parser.add_argument("--mode", choices=["sim", "ros2", "compare"], default="sim")
    parser.add_argument("--label", default="mpc")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/lunabot_benchmark"))
    parser.add_argument("--compare", nargs=2, type=Path, help="Two JSON metric files to compare")
    args = parser.parse_args()

    if args.mode == "compare" or args.compare:
        files = args.compare or []
        rows = [ControllerMetrics(**json.loads(p.read_text())) for p in files]
        print_table(rows)
        return

    if args.mode == "ros2":
        m = run_ros2_logger(args.label, args.duration, args.output_dir)
        print_table([m])
        return

    rows = run_sim_benchmark(args.output_dir)
    print_table(rows)
    print(f"\nSaved results to {args.output_dir}")


if __name__ == "__main__":
    main()
