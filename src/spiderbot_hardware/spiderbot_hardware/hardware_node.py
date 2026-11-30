"""Provide an inferface for the hardware of a Spiderbot."""

from rclpy.node import Node


class HardwareNode(Node):
    """A hardware node for a Spiderbot."""

    def __init__(self) -> None:
        """Initialize the hardware node."""
        super().__init__('hardware_node')

    def is_running(self) -> bool:
        """Return if the node is running."""
        return False
