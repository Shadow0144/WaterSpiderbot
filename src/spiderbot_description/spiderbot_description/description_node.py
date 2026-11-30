"""Provide a description for a Spiderbot."""

from rclpy.node import Node

from spiderbot_interfaces.msg import LegDescription
from spiderbot_interfaces.srv import GetSpiderbotDescription
from spiderbot_interfaces.srv import GetWorldDescription

from .spiderbot import Spiderbot
from .world import World


class DescriptionNode(Node):
    """A description node for a Spiderbot."""

    def __init__(self) -> None:
        """Initialize and describe a Spiderbot."""
        super().__init__('description_node')

        self.get_logger().info('Starting spiderbot description node')

        self._spiderbot = Spiderbot()

        self._world = World()

        self._get_spiderbot_description_service = self.create_service(
            GetSpiderbotDescription,
            'get_spiderbot_description',
            self._get_spiderbot_description_callback
        )

        self._get_world_description_service = self.create_service(
            GetWorldDescription,
            'get_world_description',
            self._get_world_description_callback
        )

        self.get_logger().info('Spiderbot description node started')

    def is_running(self) -> bool:
        """Return if the node is running or if it's ready to shut down."""
        return True

    def _get_spiderbot_description_callback(
            self,
            _: GetSpiderbotDescription.Request,
            response: GetSpiderbotDescription.Response
            ) -> GetSpiderbotDescription.Response:
        """Publish the Spiderbot description."""
        leg_descriptions = []
        segment_lengths_per_leg = self._spiderbot.get_segment_lengths_per_leg()
        for i, leg_name in enumerate(self._spiderbot.get_leg_names()):
            leg_description = LegDescription()
            leg_description.leg_name = leg_name
            leg_description.segment_lengths = (
                segment_lengths_per_leg[i]
            )
            leg_descriptions.append(leg_description)
        response.leg_descriptions = leg_descriptions
        response.mesh_dir = self._spiderbot.get_mesh_path()
        response.texture_dir = self._spiderbot.get_texture_path()
        response.spec_xml = self._spiderbot.get_spec_xml()
        return response

    def _get_world_description_callback(
            self,
            _: GetWorldDescription.Request,
            response: GetWorldDescription.Response
            ) -> GetWorldDescription.Response:
        """Publish the world description."""
        response.mesh_dir = self._world.get_mesh_path()
        response.texture_dir = self._world.get_texture_path()
        response.spec_xml = self._world.get_spec_xml()
        return response
