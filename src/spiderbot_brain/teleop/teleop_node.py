"""Provide a teleop interface for a Spiderbot."""

from rclpy.node import Node

from spiderbot_interfaces.msg import LocomotionTarget
from spiderbot_interfaces.msg import SpiderbotPose
from spiderbot_interfaces.srv import GetTrainingConfiguration

from .controller import Controller


class TeleopNode(Node):
    """A teleop node for a Spiderbot."""

    def __init__(self) -> None:
        """Initialize the teleop node."""
        super().__init__('teleop_node')

        self._controller = Controller(self)

        self._target_publisher = self.create_publisher(
            LocomotionTarget,
            'locomotion_target',
            10
        )

        self._spiderbot_pose_subscription = self.create_subscription(
            SpiderbotPose,
            'spiderbot_pose',
            self._spiderbot_pose_callback,
            10
        )

        self._get_training_configuration_service = self.create_service(
            GetTrainingConfiguration,
            'get_training_configuration',
            self._get_training_configuration_callback
        )

    def destroy_node(self) -> None:
        """Destroy the window and finish destroying the node."""
        self._controller.destroy()
        super().destroy_node()

    def get_is_running(self) -> bool:
        """Return if the node is running."""
        return self._controller.get_is_running()

    def set_target(
            self,
            locomotion_target: list[float]
            ) -> None:
        """Publish a new target."""
        message = LocomotionTarget()
        message.target_x = locomotion_target[0]
        message.target_y = locomotion_target[1]
        message.target_theta = locomotion_target[2]
        self._target_publisher.publish(message)
        self.get_logger().info(
            f'Setting target '
            f'{[f"{item:.6f}" for item in locomotion_target]}',
            throttle_duration_sec=3.0
        )

    def _get_training_configuration_callback(
            self,
            _: GetTrainingConfiguration.Request,
            response: GetTrainingConfiguration.Response
            ) -> None:
        """Provide the training configuration."""
        response.training_mode_enabled = False
        response.num_targets_per_episode = 0
        response.num_episodes_per_candidate = 0
        response.candidate_topic_prefixes = ['spiderbot']
        response.train_parallel = False
        return response

    def _spiderbot_pose_callback(
            self,
            message: SpiderbotPose
            ) -> None:
        """Handle the updated Spiderbot pose."""
        # Update the stored position of the Spiderbot
        pose = message.body_odometry.pose.pose
        self._controller.update_spiderbot_pose(pose)

    def update(self) -> None:
        """Update the node and viewer."""
        if not self.get_is_running():
            return

        self._controller.update()
