"""Sprite class for drawing joysticks."""

import pygame
from pygame import Surface


class JoystickSprite:
    """Sprite class for drawing a joystick."""

    def __init__(
            self,
            screen: Surface,
            x: float,
            y: float
            ) -> None:
        """Initialize the joystick sprite."""
        self._screen = screen
        self._x = x
        self._y = y

        self._offset_scaling = 0.1

        self._background_color = (0, 0, 0)  # Black
        self._joystick_color = (105, 105, 105)  # Dim Gray

        self._background_radius = 25
        self._joystick_radius = 20

    def draw(
            self,
            x_offset: float,
            y_offset: float
            ) -> None:
        """Draw the joystick sprite."""
        pygame.draw.circle(
            self._screen,
            self._background_color,
            (self._x, self._y),
            self._background_radius
        )
        pygame.draw.circle(
            self._screen,
            self._joystick_color,
            (
                self._x + (x_offset * self._offset_scaling),
                self._y + (y_offset * self._offset_scaling)
            ),
            self._joystick_radius
        )
