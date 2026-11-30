"""Sprite class for drawing keys."""

import pygame
from pygame import Surface


class KeySprite:
    """Sprite class for drawing keys."""

    def __init__(
            self,
            key1: str,
            key2: str,
            screen: Surface,
            x: float,
            y: float
            ) -> None:
        """Initialize the key sprite."""
        self._key1 = key1
        self._key2 = key2
        self._screen = screen
        self._x = x
        self._y = y

        self._key_background_up_color = (255, 255, 240)  # Ivory
        self._key_background_down_color = (128, 128, 128)  # Gray
        self._key_text_up_color = (0, 0, 0)  # Black
        self._key_text_down_color = (0, 0, 0)  # Black

        self._key_width = 50
        self._key_height = 50
        self._key_half_width = self._key_width / 2
        self._key_half_height = self._key_height / 2
        self._key_border_radius = 10

        self._font = pygame.font.Font(None, 48)
        self._key_text_offset_x = 25
        self._key_text_offset_y = 27

    def draw(
            self,
            is_key_down: bool
            ) -> None:
        """Draw the key sprite."""
        if is_key_down:
            pygame.draw.rect(
                self._screen,
                self._key_background_down_color,
                pygame.Rect(
                    self._x, self._y, self._key_width, self._key_height
                ),
                border_radius=self._key_border_radius
            )
            text_render = self._font.render(
                self._key1, True, self._key_text_down_color
            )
        else:
            pygame.draw.rect(
                self._screen,
                self._key_background_up_color,
                pygame.Rect(
                    self._x, self._y, self._key_width, self._key_height
                ),
                border_radius=self._key_border_radius
            )
            text_render = self._font.render(
                self._key1, True, self._key_text_up_color
            )
        text_rect = text_render.get_rect()
        text_rect.center = (
            self._x + self._key_text_offset_x,
            self._y + self._key_text_offset_y
        )
        self._screen.blit(text_render, text_rect)
