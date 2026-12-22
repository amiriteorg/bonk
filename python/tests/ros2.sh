#!/bin/sh
# Runs the ROS 2 node's test in Docker, installed the way the README says.
set -eu
cd "$(dirname "$0")/.."
docker run --rm -v "$PWD:/src:ro" "ros:${ROS_DISTRO:-jazzy}-ros-base" bash -c '
  set -e
  apt-get update -qq && apt-get install -yqq python3-venv >/dev/null
  cp -r /src/src /src/tests /src/pyproject.toml /src/README.md /tmp/
  python3 -m venv --system-site-packages /tmp/venv
  /tmp/venv/bin/pip install -q /tmp pytest
  . "/opt/ros/$ROS_DISTRO/setup.bash"
  cd /tmp && /tmp/venv/bin/python -m pytest -q tests/test_ros2.py'
