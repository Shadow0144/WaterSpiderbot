"""Runs a node for locomoting a Spiderbot using hand-crafted angles."""

from typing import List

import rclpy
from rclpy.executors import ExternalShutdownException

from .locomotion_node import LocomotionNode


def main(args: List[str] | None = None) -> None:
    """Run the Spiderbot locomotor."""
    rclpy.init(args=args)
    locomotion_node = None
    try:
        locomotion_node = LocomotionNode()
        while rclpy.ok() and locomotion_node.is_running():
            rclpy.spin_once(locomotion_node, timeout_sec=0)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Exit on interrupt
    finally:
        if locomotion_node is not None:
            locomotion_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
