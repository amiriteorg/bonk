"""The ROS 2 node with a real ROS graph. Needs ROS 2; `tests/ros2.sh` runs it in Docker."""

import time

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")

from bonk_teleop.fake_phone import FakePhone, Hand  # noqa: E402
from bonk_teleop.link import PhoneLink  # noqa: E402

IDENTITY = np.array([0, 0, 0, 1.0])


def test_drives_from_the_real_tool_pose(port):
    from geometry_msgs.msg import PoseStamped, TransformStamped, TwistStamped
    from rclpy.executors import SingleThreadedExecutor
    from sensor_msgs.msg import Image
    from std_msgs.msg import Bool, Float64
    from tf2_ros import StaticTransformBroadcaster

    from bonk_teleop.adapters.ros2 import TeleopNode

    start = {"t": None}

    def hand(t):
        """Take hold, raise the phone 10 cm, let go, keep moving."""
        if start["t"] is None:
            return Hand(np.zeros(3), IDENTITY)
        s = t - start["t"]
        return Hand(np.array([0, 0.1 * np.clip((s - 0.3) / 0.8, 0, 1) + 0.2 * max(0, s - 1.6), 0]), IDENTITY, 0.5, s < 1.5)

    rclpy.init()
    link = PhoneLink(port=port, key=bytes(16), host_ip="127.0.0.1", camera=True).start()
    phone = FakePhone(link.uri, hand).start()
    node = TeleopNode(link)
    ear = rclpy.create_node("ear")
    heard = {"target_pose": [], "twist": [], "gripper": [], "active": [], "image": []}
    types = {"target_pose": PoseStamped, "twist": TwistStamped, "gripper": Float64, "active": Bool, "image": Image}
    for topic, kind in types.items():
        ear.create_subscription(kind, f"/bonk_teleop/{topic}", lambda m, t=topic: heard[t].append((ear.get_clock().now(), m)), 50)
    tool = TransformStamped()
    tool.header.frame_id, tool.child_frame_id = "base_link", "tool0"
    tool.transform.translation.x, tool.transform.translation.z = 0.4, 0.3
    tool.transform.rotation.x, tool.transform.rotation.w = 1.0, 0.0  # gripper pointing down
    caster = StaticTransformBroadcaster(ear)
    caster.sendTransform(tool)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(ear)

    def spin(until, seconds=10):
        end = time.monotonic() + seconds
        while not until():
            assert time.monotonic() < end, "timed out"
            executor.spin_once(timeout_sec=0.02)

    try:
        spin(lambda: link.latest()[0] is not None and node.have_pose and heard["active"] and heard["image"])
        assert not heard["target_pose"] and not heard["twist"]  # silent until someone takes hold
        start["t"] = phone.clock()
        spin(lambda: phone.clock() - start["t"] > 2.2)
    finally:
        phone.stop()
        link.stop()
        executor.shutdown()
        node.destroy_node()
        ear.destroy_node()
        rclpy.try_shutdown()

    poses = [m for _, m in heard["target_pose"]]
    at = lambda m: [getattr(m.pose.position, a) for a in "xyz"]  # noqa: E731
    np.testing.assert_allclose(at(poses[0]), [0.4, 0, 0.3], atol=0.003)
    np.testing.assert_allclose(at(poses[-1]), [0.4, 0, 0.4], atol=0.005)
    assert abs(poses[-1].pose.orientation.x) > 0.999 and poses[-1].header.frame_id == "base_link"

    twists = [m.twist for _, m in heard["twist"]]
    np.testing.assert_allclose(sum(t.linear.z for t in twists) / node.rate, 0.1, atol=0.005)
    assert twists[-1].linear.z == 0  # letting go stops the arm
    active = [m.data for _, m in heard["active"]]
    assert True in active and not active[-1]
    assert heard["gripper"][-1][1].data == pytest.approx(0.5, abs=0.01)
    ages = [(now - rclpy.time.Time.from_msg(m.header.stamp)).nanoseconds / 1e9 for now, m in heard["image"]]
    assert len(ages) > 30 and 0 < np.median(ages) < 0.25
    image = heard["image"][-1][1]
    assert (image.height, image.width, image.encoding, len(image.data)) == (640, 480, "rgb8", 640 * 480 * 3)
