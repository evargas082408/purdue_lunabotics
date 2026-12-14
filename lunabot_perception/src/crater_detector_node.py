#!/usr/bin/env python3
"""Real-time RGB + aligned-depth crater detector publishing CraterArray and OccupancyGrid."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Optional

import cv2
from cv_bridge import CvBridge
from lunabot_msgs.msg import Crater, CraterArray
from nav_msgs.msg import OccupancyGrid
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header
import tf2_ros


@dataclass
class Detection2D:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    label: str = "crater"


def keep_out_radius(
    rim_radius: float,
    confidence: float,
    robot_radius: float = 0.45,
    crater_margin: float = 0.15,
    low_confidence_margin: float = 0.25,
) -> float:
    """Mirror LtvMpc::keepOutRadius(const Crater&) for costmap inflation."""
    conf = max(0.0, min(1.0, float(confidence)))
    return (
        float(rim_radius)
        + float(robot_radius)
        + float(crater_margin)
        + (1.0 - conf) * float(low_confidence_margin)
    )


def extract_depth_meters(depth_img: np.ndarray, encoding: str) -> np.ndarray:
    """Convert ROS depth image (16UC1 mm or 32FC1 m) to float32 meters."""
    if encoding in ("16UC1", "mono16") or depth_img.dtype == np.uint16:
        return depth_img.astype(np.float32) * 0.001
    return depth_img.astype(np.float32)


def pixel_to_camera_3d(
    u: float,
    v: float,
    depth_m: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> tuple[float, float, float]:
    """Project pixel (u, v) and depth Z (m) into optical camera frame (x right, y down, z forward)."""
    x = (u - cx) * depth_m / fx
    y = (v - cy) * depth_m / fy
    return float(x), float(y), float(depth_m)


def estimate_crater_from_bbox(
    det: Detection2D,
    depth_m: np.ndarray,
    k_matrix: np.ndarray,
    min_depth: float = 0.3,
    max_depth: float = 12.0,
    min_radius: float = 0.10,
    max_radius: float = 2.00,
) -> Optional[tuple[float, float, float, float, float]]:
    """Estimate (cam_x, cam_y, cam_z, rim_radius_m, confidence) from a 2D bbox and aligned depth."""
    h, w = depth_m.shape[:2]
    x1 = max(0, min(w - 1, int(round(det.x1))))
    y1 = max(0, min(h - 1, int(round(det.y1))))
    x2 = max(x1 + 1, min(w, int(round(det.x2))))
    y2 = max(y1 + 1, min(h, int(round(det.y2))))

    patch = depth_m[y1:y2, x1:x2]
    valid = patch[np.isfinite(patch) & (patch >= min_depth) & (patch <= max_depth)]
    if valid.size == 0:
        return None

    z = float(np.median(valid))
    fx = float(k_matrix[0, 0])
    fy = float(k_matrix[1, 1])
    cx = float(k_matrix[0, 2])
    cy = float(k_matrix[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        return None

    u_center = 0.5 * (det.x1 + det.x2)
    v_center = 0.5 * (det.y1 + det.y2)
    cam_x, cam_y, cam_z = pixel_to_camera_3d(u_center, v_center, z, fx, fy, cx, cy)

    r_px = 0.25 * ((det.x2 - det.x1) + (det.y2 - det.y1))
    f_avg = 0.5 * (fx + fy)
    rim_radius = float(np.clip(r_px * z / f_avg, min_radius, max_radius))
    return cam_x, cam_y, cam_z, rim_radius, float(det.confidence)


def optical_to_base_approx(cam_x: float, cam_y: float, cam_z: float) -> tuple[float, float, float]:
    """Fallback ROS optical (x right, y down, z forward) -> base (x forward, y left, z up)."""
    return cam_z, -cam_x, -cam_y


def build_occupancy_grid(
    craters: list[Crater],
    header: Header,
    resolution: float = 0.1,
    width_m: float = 16.0,
    height_m: float = 16.0,
    origin_x: float = -8.0,
    origin_y: float = -8.0,
    robot_radius: float = 0.45,
    crater_margin: float = 0.15,
    low_confidence_margin: float = 0.25,
) -> OccupancyGrid:
    """Build a nav_msgs/OccupancyGrid inflated using LtvMpc::keepOutRadius."""
    cols = max(1, int(round(width_m / resolution)))
    rows = max(1, int(round(height_m / resolution)))
    grid = np.zeros((rows, cols), dtype=np.int8)

    if craters:
        xs = origin_x + (np.arange(cols, dtype=np.float64) + 0.5) * resolution
        ys = origin_y + (np.arange(rows, dtype=np.float64) + 0.5) * resolution
        gx, gy = np.meshgrid(xs, ys)

        for crater in craters:
            r_keep = keep_out_radius(
                crater.radius,
                crater.confidence,
                robot_radius=robot_radius,
                crater_margin=crater_margin,
                low_confidence_margin=low_confidence_margin,
            )
            dist = np.hypot(gx - crater.x, gy - crater.y)
            rim_mask = dist <= crater.radius
            keep_mask = (dist > crater.radius) & (dist <= r_keep)
            grid[rim_mask] = 100
            if np.any(keep_mask):
                span = max(1e-3, r_keep - crater.radius)
                # Linearly decay cost from 99 at the rim to 50 at keepOutRadius.
                decay = np.clip(1.0 - (dist[keep_mask] - crater.radius) / span, 0.0, 1.0)
                inflated = (50.0 + 49.0 * decay).astype(np.int8)
                grid[keep_mask] = np.maximum(grid[keep_mask], inflated)

    msg = OccupancyGrid()
    msg.header = header
    msg.info.resolution = float(resolution)
    msg.info.width = cols
    msg.info.height = rows
    msg.info.origin.position.x = float(origin_x)
    msg.info.origin.position.y = float(origin_y)
    msg.info.origin.orientation.w = 1.0
    msg.data = grid.ravel().tolist()
    return msg


def make_synthetic_rgbd_and_info(
    width: int = 424,
    height: int = 240,
    crater_specs: Optional[list[tuple[float, float, float, float]]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Detection2D]]:
    """Generate synthetic RGB, aligned depth (m), K matrix, and expected 2D boxes."""
    fx = 320.0
    fy = 320.0
    cx = width * 0.5
    cy = height * 0.5
    k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    rgb = np.full((height, width, 3), 110, dtype=np.uint8)
    depth = np.full((height, width), 4.0, dtype=np.float32)
    specs = crater_specs or [(0.0, 0.0, 3.0, 0.45), (1.1, 0.1, 4.2, 0.35)]

    dets: list[Detection2D] = []
    yy, xx = np.mgrid[0:height, 0:width]
    for cam_x, cam_y, cam_z, rim_r in specs:
        if cam_z <= 0.2:
            continue
        u = cx + fx * (cam_x / cam_z)
        v = cy + fy * (cam_y / cam_z)
        r_px = rim_r * fx / cam_z
        dist_px = np.hypot(xx - u, yy - v)
        inside = dist_px <= r_px
        if np.any(inside):
            rgb[inside] = (65, 65, 70)
            cv2.circle(rgb, (int(round(u)), int(round(v))), max(2, int(round(r_px))), (160, 160, 165), 2)
            depth[inside] = cam_z
            dets.append(
                Detection2D(
                    x1=max(0.0, u - r_px),
                    y1=max(0.0, v - r_px),
                    x2=min(float(width - 1), u + r_px),
                    y2=min(float(height - 1), v + r_px),
                    confidence=0.9,
                )
            )
    return rgb, depth, k, dets


class Yolo26Detector:
    """Wrapper supporting ultralytics YOLO26 (.pt/.onnx), ONNX Runtime, or fallback."""

    def __init__(self, weights_path: str, conf_threshold: float, backend: str = "auto", logger=None):
        self.weights_path = weights_path
        self.conf_threshold = conf_threshold
        self.logger = logger
        self.mode = "fallback"
        self._model = None
        self._ort_session = None
        self._init_backend(backend)

    def _init_backend(self, backend: str) -> None:
        if backend == "synthetic":
            self.mode = "synthetic"
            return

        weights_ok = bool(self.weights_path) and Path(self.weights_path).exists()
        if backend in ("auto", "yolo") and weights_ok:
            try:
                from ultralytics import YOLO  # type: ignore

                self._model = YOLO(self.weights_path)
                self.mode = "yolo"
                return
            except Exception as exc:
                if self.logger is not None:
                    self.logger.warn(f"ultralytics unavailable ({exc}); trying ONNX/fallback")

        if backend in ("auto", "onnx") and weights_ok and self.weights_path.endswith(".onnx"):
            try:
                import onnxruntime as ort  # type: ignore

                self._ort_session = ort.InferenceSession(self.weights_path)
                self.mode = "onnx"
                return
            except Exception as exc:
                if self.logger is not None:
                    self.logger.warn(f"onnxruntime unavailable ({exc}); using fallback detector")

        self.mode = "fallback"

    def detect(self, rgb_bgr: np.ndarray) -> list[Detection2D]:
        if self.mode == "yolo" and self._model is not None:
            results = self._model.predict(rgb_bgr, conf=self.conf_threshold, verbose=False)
            out: list[Detection2D] = []
            for res in results:
                if res.boxes is None:
                    continue
                for box in res.boxes:
                    xyxy = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    out.append(Detection2D(xyxy[0], xyxy[1], xyxy[2], xyxy[3], conf))
            return out

        if self.mode == "onnx" and self._ort_session is not None:
            return self._detect_onnx(rgb_bgr)

        return self._detect_fallback_contours(rgb_bgr)

    def _detect_onnx(self, rgb_bgr: np.ndarray) -> list[Detection2D]:
        assert self._ort_session is not None
        inp = self._ort_session.get_inputs()[0]
        h, w = rgb_bgr.shape[:2]
        target_h = int(inp.shape[2]) if len(inp.shape) >= 4 and isinstance(inp.shape[2], int) else 640
        target_w = int(inp.shape[3]) if len(inp.shape) >= 4 and isinstance(inp.shape[3], int) else 640
        resized = cv2.resize(rgb_bgr, (target_w, target_h))
        blob = resized[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        preds = np.asarray(self._ort_session.run(None, {inp.name: blob})[0])
        preds = np.squeeze(preds)
        if preds.ndim != 2:
            return []
        if preds.shape[0] < preds.shape[1] and preds.shape[0] <= 16:
            preds = preds.T

        sx = w / float(target_w)
        sy = h / float(target_h)
        out: list[Detection2D] = []
        for row in preds:
            if row.shape[0] < 5:
                continue
            conf = float(np.max(row[4:])) if row.shape[0] > 5 else float(row[4])
            if conf < self.conf_threshold:
                continue
            cx, cy, bw, bh = float(row[0]) * sx, float(row[1]) * sy, float(row[2]) * sx, float(row[3]) * sy
            out.append(Detection2D(cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh, conf))
        return out

    def _detect_fallback_contours(self, rgb_bgr: np.ndarray) -> list[Detection2D]:
        """Lightweight circular-rim contour fallback when YOLO weights/runtime are absent."""
        gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 120)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out: list[Detection2D] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 250.0:
                continue
            perim = cv2.arcLength(cnt, True)
            if perim <= 1e-3:
                continue
            circularity = 4.0 * math.pi * area / (perim * perim)
            if circularity < 0.45:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            conf = float(min(0.95, max(0.3, circularity)))
            if conf >= self.conf_threshold:
                out.append(Detection2D(float(x), float(y), float(x + bw), float(y + bh), conf))
        return out


class CraterDetectorNode(Node):
    """ROS 2 node converting RGB + aligned depth + CameraInfo into CraterArray + OccupancyGrid."""

    def __init__(self) -> None:
        super().__init__("crater_detector_node")

        self.declare_parameter("rgb_topic", "d455_front/color/image_raw")
        self.declare_parameter("depth_topic", "d455_front/aligned_depth_to_color/image_raw")
        self.declare_parameter("camera_info_topic", "d455_front/aligned_depth_to_color/camera_info")
        self.declare_parameter("craters_topic", "rtabmap/craters")
        self.declare_parameter("costmap_topic", "crater_costmap")
        self.declare_parameter("target_frame", "map")
        self.declare_parameter("weights_path", "yolo26n.pt")
        self.declare_parameter("backend", "auto")
        self.declare_parameter("conf_threshold", 0.35)
        self.declare_parameter("use_tf", True)
        self.declare_parameter("synthetic_mode", False)
        self.declare_parameter("synthetic_rate_hz", 5.0)
        self.declare_parameter("costmap_resolution", 0.1)
        self.declare_parameter("costmap_width_m", 16.0)
        self.declare_parameter("costmap_height_m", 16.0)
        self.declare_parameter("robot_radius", 0.45)
        self.declare_parameter("crater_margin", 0.15)
        self.declare_parameter("low_confidence_margin", 0.25)

        rgb_topic = self.get_parameter("rgb_topic").get_parameter_value().string_value
        depth_topic = self.get_parameter("depth_topic").get_parameter_value().string_value
        info_topic = self.get_parameter("camera_info_topic").get_parameter_value().string_value
        craters_topic = self.get_parameter("craters_topic").get_parameter_value().string_value
        costmap_topic = self.get_parameter("costmap_topic").get_parameter_value().string_value
        self.target_frame = self.get_parameter("target_frame").get_parameter_value().string_value
        weights_path = self.get_parameter("weights_path").get_parameter_value().string_value
        backend = self.get_parameter("backend").get_parameter_value().string_value
        conf = self.get_parameter("conf_threshold").get_parameter_value().double_value
        self.use_tf = self.get_parameter("use_tf").get_parameter_value().bool_value
        self.synthetic_mode = self.get_parameter("synthetic_mode").get_parameter_value().bool_value

        self.bridge = CvBridge()
        self.detector = Yolo26Detector(weights_path, conf, backend=backend, logger=self.get_logger())
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.latest_depth: Optional[Image] = None
        self.latest_info: Optional[CameraInfo] = None

        self.craters_pub = self.create_publisher(CraterArray, craters_topic, 10)
        self.costmap_pub = self.create_publisher(OccupancyGrid, costmap_topic, 10)

        if self.synthetic_mode:
            rate = max(0.5, self.get_parameter("synthetic_rate_hz").get_parameter_value().double_value)
            self.create_timer(1.0 / rate, self._synthetic_tick)
            self.get_logger().info(f"CraterDetectorNode running in synthetic mode at {rate:.1f} Hz")
        else:
            self.create_subscription(CameraInfo, info_topic, self._info_cb, 10)
            self.create_subscription(Image, depth_topic, self._depth_cb, 10)
            self.create_subscription(Image, rgb_topic, self._rgb_cb, 10)
            self.get_logger().info(
                f"CraterDetectorNode ready (backend={self.detector.mode}, rgb={rgb_topic}, depth={depth_topic})"
            )

    def _info_cb(self, msg: CameraInfo) -> None:
        self.latest_info = msg

    def _depth_cb(self, msg: Image) -> None:
        self.latest_depth = msg

    def _rgb_cb(self, msg: Image) -> None:
        if self.latest_depth is None or self.latest_info is None:
            return
        rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        depth_raw = self.bridge.imgmsg_to_cv2(self.latest_depth, desired_encoding="passthrough")
        depth_m = extract_depth_meters(depth_raw, self.latest_depth.encoding)
        k_mat = np.asarray(self.latest_info.k, dtype=np.float64).reshape(3, 3)
        dets = self.detector.detect(rgb)
        source_frame = msg.header.frame_id or self.latest_info.header.frame_id or self.target_frame
        self._process_and_publish(dets, depth_m, k_mat, source_frame, msg.header.stamp)

    def _synthetic_tick(self) -> None:
        rgb, depth_m, k_mat, synth_dets = make_synthetic_rgbd_and_info()
        dets = self.detector.detect(rgb) if self.detector.mode in ("yolo", "onnx") else synth_dets
        stamp = self.get_clock().now().to_msg()
        self._process_and_publish(dets, depth_m, k_mat, self.target_frame, stamp, already_optical=True)

    def _transform_to_target(
        self, cam_x: float, cam_y: float, cam_z: float, source_frame: str
    ) -> tuple[float, float]:
        if source_frame == self.target_frame or not self.use_tf:
            bx, by, _ = optical_to_base_approx(cam_x, cam_y, cam_z)
            return bx, by
        try:
            tf = self.tf_buffer.lookup_transform(self.target_frame, source_frame, rclpy.time.Time())
            t = tf.transform.translation
            q = tf.transform.rotation
            # Rotate (cam_x, cam_y, cam_z) by quaternion (x, y, z, w).
            qx, qy, qz, qw = q.x, q.y, q.z, q.w
            ux = 2.0 * (qy * cam_z - qz * cam_y)
            uy = 2.0 * (qz * cam_x - qx * cam_z)
            uz = 2.0 * (qx * cam_y - qy * cam_x)
            wx = cam_x + qw * ux + (qy * uz - qz * uy)
            wy = cam_y + qw * uy + (qz * ux - qx * uz)
            return float(wx + t.x), float(wy + t.y)
        except Exception:
            bx, by, _ = optical_to_base_approx(cam_x, cam_y, cam_z)
            return bx, by

    def _process_and_publish(
        self,
        dets: list[Detection2D],
        depth_m: np.ndarray,
        k_mat: np.ndarray,
        source_frame: str,
        stamp,
        already_optical: bool = False,
    ) -> None:
        craters: list[Crater] = []
        for det in dets:
            est = estimate_crater_from_bbox(det, depth_m, k_mat)
            if est is None:
                continue
            cam_x, cam_y, cam_z, rim_r, conf = est
            if already_optical:
                mx, my, _ = optical_to_base_approx(cam_x, cam_y, cam_z)
            else:
                mx, my = self._transform_to_target(cam_x, cam_y, cam_z, source_frame)
            craters.append(Crater(x=float(mx), y=float(my), radius=float(rim_r), confidence=float(conf)))

        header = Header()
        header.stamp = stamp
        header.frame_id = self.target_frame

        self.craters_pub.publish(CraterArray(header=header, craters=craters))

        res = self.get_parameter("costmap_resolution").get_parameter_value().double_value
        w_m = self.get_parameter("costmap_width_m").get_parameter_value().double_value
        h_m = self.get_parameter("costmap_height_m").get_parameter_value().double_value
        r_rob = self.get_parameter("robot_radius").get_parameter_value().double_value
        c_mar = self.get_parameter("crater_margin").get_parameter_value().double_value
        lc_mar = self.get_parameter("low_confidence_margin").get_parameter_value().double_value
        grid = build_occupancy_grid(
            craters,
            header,
            resolution=res,
            width_m=w_m,
            height_m=h_m,
            origin_x=-0.5 * w_m,
            origin_y=-0.5 * h_m,
            robot_radius=r_rob,
            crater_margin=c_mar,
            low_confidence_margin=lc_mar,
        )
        self.costmap_pub.publish(grid)


def main() -> None:
    rclpy.init()
    node = CraterDetectorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
