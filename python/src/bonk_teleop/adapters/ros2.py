"""ROS 2 node. Run it in a sourced ROS 2 environment: `python -m bonk_teleop.adapters.ros2`.

Publishes, in `base_frame`:
  ~/target_pose   geometry_msgs/PoseStamped    absolute target, while the operator is driving
  ~/twist         geometry_msgs/TwistStamped   the same motion as a velocity, for MoveIt Servo
  ~/gripper       std_msgs/Float64             0 open .. 1 closed
  ~/active        std_msgs/Bool                the hold-to-move state
  ~/image         sensor_msgs/Image            phone camera, stamped with its capture time (camera:=true)

`target_pose` starts from the tool's current pose, read from TF (`base_frame` -> `tool_frame`)
each time the operator takes hold, so the arm never jumps to a stale target. Without that
transform only `~/twist` moves anything. Record with `ros2 bag record`.
"""

from __future__ import annotations

import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float64
from tf2_ros import Buffer, TransformException, TransformListener

from ..geometry import mat_to_quat, mat_to_rotvec, quat_to_mat
from ..link import PhoneLink
from ..teleop import Limits, TeleopMapper


class TeleopNode(Node):
    def __init__(self, link: PhoneLink | None = None):
        super().__init__("bonk_teleop")
        param = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self.base, self.tool = param("base_frame", "base_link"), param("tool_frame", "tool0")
        self.rate = param("rate", 60.0)
        camera = param("camera", False)
        limits = Limits(speed=param("max_speed", 0.25), turn_rate=param("max_turn_rate", 1.0))
        self.mapper = TeleopMapper(forward=param("forward", [1.0, 0.0, 0.0]), scale=param("scale", 1.0), limits=limits)
        port = param("port", 8765)
        self.link = link or PhoneLink(port=port, camera=camera).start()
        self.get_logger().info(f"Open http://localhost:{self.link.port} and scan the code with Bonk Teleop.")

        self.pose_pub = self.create_publisher(PoseStamped, "~/target_pose", 10)
        self.twist_pub = self.create_publisher(TwistStamped, "~/twist", 10)
        self.grip_pub = self.create_publisher(Float64, "~/gripper", 10)
        self.active_pub = self.create_publisher(Bool, "~/active", 10)
        self.image_pub = self.create_publisher(Image, "~/image", 5) if self.link.camera else None
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.have_pose = False
        self.was_active = False
        self.last_image = 0.0
        self.mapper.reset(np.zeros(3), np.eye(3))
        self.create_timer(1 / self.rate, self.tick)

    def tool_pose(self) -> tuple[np.ndarray, np.ndarray] | None:
        try:
            t = self.tf.lookup_transform(self.base, self.tool, Time()).transform
        except TransformException:
            return None
        q = t.rotation
        return np.array([t.translation.x, t.translation.y, t.translation.z]), quat_to_mat(np.array([q.w, q.x, q.y, q.z]))

    def tick(self) -> None:
        for command in self.link.commands():
            if command["t"] == "align":
                self.mapper.align()
        if not self.was_active:
            # Not driving: keep the starting point on the real tool, wherever it has moved to.
            pose = self.tool_pose()
            self.have_pose = pose is not None
            if pose:
                self.mapper.reset(*pose, self.mapper.target.grip)
        before = self.mapper.target
        sample, age = self.link.latest()
        target = self.mapper.step(sample, age, time.monotonic())

        stamp = self.get_clock().now().to_msg()
        twist = TwistStamped()
        twist.header.stamp, twist.header.frame_id = stamp, self.base
        if target.active:
            v, w = (target.pos - before.pos) * self.rate, mat_to_rotvec(target.rot @ before.rot.T) * self.rate
            twist.twist.linear.x, twist.twist.linear.y, twist.twist.linear.z = map(float, v)
            twist.twist.angular.x, twist.twist.angular.y, twist.twist.angular.z = map(float, w)
        if target.active or self.was_active:  # the last one is zero, so the arm stops at once
            self.twist_pub.publish(twist)
        if target.active and self.have_pose:
            pose = PoseStamped()
            pose.header = twist.header
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, target.pos)
            o = pose.pose.orientation
            o.w, o.x, o.y, o.z = map(float, mat_to_quat(target.rot))
            self.pose_pub.publish(pose)
        self.grip_pub.publish(Float64(data=float(target.grip)))
        self.active_pub.publish(Bool(data=target.active))
        self.was_active = target.active
        if self.image_pub:
            self.publish_image()

    def publish_image(self) -> None:
        now = time.monotonic()
        frame = self.link.camera_frame(now)
        if frame is None or frame[0] <= self.last_image:
            return
        self.last_image, rgb = frame
        captured = self.get_clock().now().nanoseconds - int((now - self.last_image) * 1e9)
        msg = Image(height=rgb.shape[0], width=rgb.shape[1], encoding="rgb8", step=rgb.shape[1] * 3, data=rgb.tobytes())
        msg.header.stamp, msg.header.frame_id = Time(nanoseconds=captured).to_msg(), "phone_camera"
        self.image_pub.publish(msg)


def main() -> None:
    rclpy.init()
    node = TeleopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.link.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
