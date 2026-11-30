"""Creates a window and manages user input."""

import math
import time

from geometry_msgs.msg import Pose

import pygame

from rclpy.node import Node

from .joystick_sprite import JoystickSprite
from .key_sprite import KeySprite


class Controller:
    """Create a window and manage user input."""

    def __init__(
            self,
            node: Node
            ) -> None:
        """Initialize the controller."""
        self._node = node

        self._running = True

        self._window_width = 275
        self._window_height = 130

        self._window_background_color = (119, 136, 153)  # Light Slate Gray

        target_fps = 60.0
        self._render_interval = 1.0 / target_fps
        self._last_render_time = time.time()

        self._spiderbot_body_x = 0.0
        self._spiderbot_body_y = 0.0
        self._spiderbot_yaw = 0.0

        self._keyboard_step_x = 0.1
        self._keyboard_step_y = 0.1
        self._keyboard_step_theta = math.pi / 8.0

        self._controller_step_x = 0.1
        self._controller_step_y = 0.1
        self._controller_step_theta = math.pi / 8.0

        self._controller_deadzone_x = 0.1
        self._controller_deadzone_y = 0.1

        self._pressed_keys = {
            'forward': False,
            'left': False,
            'backward': False,
            'right': False,
            'counterclockwise': False,
            'clockwise': False
        }

        pygame.init()
        pygame.joystick.init()

        self._screen = pygame.display.set_mode(
            (self._window_width, self._window_height)
        )
        pygame.display.set_caption('Spiderbot Controller')

        self._key_sprites = {
            'Q': KeySprite('Q', None, self._screen, 10, 10),
            'W': KeySprite('W', None, self._screen, 70, 10),
            'E': KeySprite('E', None, self._screen, 130, 10),
            'A': KeySprite('A', None, self._screen, 10, 70),
            'S': KeySprite('S', None, self._screen, 70, 70),
            'D': KeySprite('D', None, self._screen, 130, 70)
        }

        if pygame.joystick.get_count() > 0:
            self._left_joystick = pygame.joystick.Joystick(0)
        else:
            self._left_joystick = None
        if pygame.joystick.get_count() > 1:
            self._right_joystick = pygame.joystick.Joystick(1)
        else:
            self._right_joystick = None

        self._left_joystick_sprite = JoystickSprite(self._screen, 215, 35)
        self._right_joystick_sprite = JoystickSprite(self._screen, 240, 95)

        self._joystick_1_x = 0.0
        self._joystick_1_y = 0.0
        self._joystick_2_x = 0.0
        self._joystick_2_y = 0.0

    def destroy(self) -> None:
        """Clean up the pygame."""
        pygame.quit()

    def get_is_running(self) -> bool:
        """Return if the window is still open and pygame is runnning."""
        return self._running

    def _poll_keyboard(self) -> None:
        """Get the keyboard state."""
        target_x = self._spiderbot_body_x
        target_y = self._spiderbot_body_y
        target_theta = self._spiderbot_yaw
        cos_yaw = math.cos(self._spiderbot_yaw)
        sin_yaw = math.sin(self._spiderbot_yaw)
        keys_pressed = pygame.key.get_pressed()
        # Forward
        if keys_pressed[pygame.K_w] or keys_pressed[pygame.K_UP]:
            target_x += self._keyboard_step_x * cos_yaw
            target_y += self._keyboard_step_y * sin_yaw
            self._pressed_keys['forward'] = True
        else:
            self._pressed_keys['forward'] = False
        # Back
        if keys_pressed[pygame.K_s] or keys_pressed[pygame.K_DOWN]:
            target_x -= self._keyboard_step_x * cos_yaw
            target_y -= self._keyboard_step_y * sin_yaw
            self._pressed_keys['backward'] = True
        else:
            self._pressed_keys['backward'] = False
        # Left
        if keys_pressed[pygame.K_a] or keys_pressed[pygame.K_LEFT]:
            target_x -= self._keyboard_step_x * sin_yaw
            target_y += self._keyboard_step_y * cos_yaw
            self._pressed_keys['left'] = True
        else:
            self._pressed_keys['left'] = False
        # Right
        if keys_pressed[pygame.K_d] or keys_pressed[pygame.K_RIGHT]:
            target_x += self._keyboard_step_x * sin_yaw
            target_y -= self._keyboard_step_y * cos_yaw
            self._pressed_keys['right'] = True
        else:
            self._pressed_keys['right'] = False
        # Counterclockwise
        if keys_pressed[pygame.K_q] or keys_pressed[pygame.K_RCTRL]:
            target_theta += self._keyboard_step_theta
            self._pressed_keys['counterclockwise'] = True
        else:
            self._pressed_keys['counterclockwise'] = False
        # Clockwise
        if keys_pressed[pygame.K_e] or keys_pressed[pygame.K_KP0]:
            target_theta -= self._keyboard_step_theta
            self._pressed_keys['clockwise'] = True
        else:
            self._pressed_keys['clockwise'] = False
        target = [
            target_x,
            target_y,
            target_theta
        ]
        self._node.set_target(target)

    def _poll_controller(self) -> None:
        """Get the controller state."""
        if not self._left_joystick:
            return

        d_x = 0.0
        d_y = 0.0
        d_yaw = 0.0

        if self._left_joystick:
            if (
                math.abs(self._left_joystick.get_axis(0)) >
                self._controller_deadzone_x
            ):
                d_x = self._left_joystick.get_axis(0) * self._controller_step_x
            if (
                math.abs(self._left_joystick.get_axis(1)) >
                self._controller_deadzone_y
            ):
                d_y = self._left_joystick.get_axis(1) * self._controller_step_y
        if self._right_joystick:
            d_yaw = (
                self._right_joystick.get_axis(0) * self._controller_step_theta
            )

        self._joystick_1_x = d_x
        self._joystick_1_y = d_y
        self._joystick_2_x = d_yaw
        self._joystick_2_y = 0.0

        target_x = self._spiderbot_body_x
        target_y = self._spiderbot_body_y
        target_theta = self._spiderbot_yaw
        target_x += d_x * math.cos(self._spiderbot_yaw)
        target_y += d_y * math.sin(self._spiderbot_yaw)
        target_theta += d_yaw
        target = [
            target_x,
            target_y,
            target_theta
        ]
        self._node.set_target(target)

    def update_spiderbot_pose(
            self,
            pose: Pose
            ) -> None:
        """Handle the updated Spiderbot pose."""
        # Position
        self._spiderbot_body_x = pose.position.x
        self._spiderbot_body_y = pose.position.y
        # Angle
        qx = pose.orientation.x
        qy = pose.orientation.y
        qz = pose.orientation.z
        qw = pose.orientation.w
        self._spiderbot_yaw = (
            math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
        )

        pygame.display.flip()

    def _draw(self) -> None:
        """Draw the window."""
        self._screen.fill(self._window_background_color)

        self._key_sprites['Q'].draw(self._pressed_keys['counterclockwise'])
        self._key_sprites['W'].draw(self._pressed_keys['forward'])
        self._key_sprites['E'].draw(self._pressed_keys['clockwise'])
        self._key_sprites['A'].draw(self._pressed_keys['left'])
        self._key_sprites['S'].draw(self._pressed_keys['backward'])
        self._key_sprites['D'].draw(self._pressed_keys['right'])

        self._left_joystick_sprite.draw(
            self._joystick_1_x, self._joystick_1_y
        )
        self._right_joystick_sprite.draw(
            self._joystick_2_x, self._joystick_2_y
        )

    def update(self) -> None:
        """Update the inputs and the window."""
        if not self.get_is_running():
            return

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._running = False

        current_timestamp = time.time()
        delta_time = current_timestamp - self._last_render_time
        if delta_time >= self._render_interval:
            self._last_render_time = current_timestamp

            pygame.event.pump()
            self._poll_keyboard()
            self._poll_controller()
            self._draw()
