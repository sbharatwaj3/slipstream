"""The base every screen shares, so none can forget its header, keys or help."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, cast

from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen

from slipstream.ui.widgets import Banner, HelpBox, KeyBar, key_name

if TYPE_CHECKING:
    from slipstream.ui.app import SlipstreamApp

ALWAYS = [
    Binding("question_mark,f1", "help", "Help", key_display="?"),
    Binding("ctrl+p", "app.command_palette", "Go to", tooltip="Search every screen and action"),
    Binding("escape", "back", "Back"),
]


def pair(
    down: str, up: str, action: str, less: object, more: object, label: str, tip: str = ""
) -> list[Binding]:
    """Two keys that do the same thing in opposite directions, shown as one hint."""
    shown = f"{key_name(down)}/{key_name(up)}"
    return [
        Binding(up, f"{action}({more!r})", label, key_display=shown, tooltip=tip),
        Binding(down, f"{action}({less!r})", label, show=False),
    ]


class SlipScreen(Screen[None]):
    """Header line on top, content in the middle, key hints at the bottom."""

    NAME: ClassVar[str] = ""
    WHAT: ClassVar[str] = ""
    GUIDE: ClassVar[str] = ""
    KEYS: ClassVar[list[Binding]] = []
    AUTO_FOCUS = ""

    DEFAULT_CSS = """
    SlipScreen .side { width: 40; height: 1fr; padding: 0 1; border-left: tall $panel; }
    SlipScreen .side Static { height: auto; margin-bottom: 1; }
    SlipScreen .main { width: 1fr; height: 1fr; }
    """

    def __init_subclass__(cls, **kwargs: object) -> None:
        cls.BINDINGS = [*cls.KEYS, *ALWAYS]
        super().__init_subclass__(**kwargs)  # type: ignore[arg-type]

    @property
    def slip(self) -> SlipstreamApp:
        return cast("SlipstreamApp", self.app)

    @classmethod
    def all_keys(cls) -> list[Binding]:
        return [*cls.KEYS, *ALWAYS]

    def compose(self) -> ComposeResult:
        yield Banner(self.NAME, self.WHAT)
        yield from self.body()
        yield KeyBar(self.all_keys())

    def body(self) -> ComposeResult:
        raise NotImplementedError

    def say(self, what: str) -> None:
        """Change the "what am I looking at" line."""
        self.query_one(Banner).say(what)

    def action_help(self) -> None:
        self.app.push_screen(HelpBox(self.NAME, self.WHAT, self.GUIDE, self.all_keys()))

    def action_back(self) -> None:
        self.app.pop_screen()
