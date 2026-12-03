"""Lets type checkers know that every screen and widget lives inside ShioriApp.

Textual types ``self.app`` as a plain ``App``, so attributes such as ``app.request``
or ``app.palette`` look unknown. Mixing ``ShioriNode`` into a widget narrows that type.
It adds nothing at runtime.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .app import ShioriApp


class ShioriNode:
    if TYPE_CHECKING:

        @property
        def app(self) -> ShioriApp: ...
