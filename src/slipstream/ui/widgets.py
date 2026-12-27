"""Shared pieces: the header, the key hint bar and pop-up boxes."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from rich.markup import escape as rich_escape
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

_KEY_NAMES = {
    "left_square_bracket": "[", "right_square_bracket": "]", "question_mark": "?",
    "full_stop": ".", "comma": ",", "plus": "+", "minus": "-", "equals_sign": "=",
    "space": "Space", "enter": "Enter", "escape": "Esc", "tab": "Tab", "shift+tab": "Shift+Tab",
    "left": "←", "right": "→", "up": "↑", "down": "↓", "slash": "/", "delete": "Del",
    "backspace": "Bksp", "f1": "F1", "ctrl+p": "Ctrl+P", "ctrl+z": "Ctrl+Z",
}  # fmt: skip


def plain(text: str) -> str:
    """Make any text safe to show: square brackets must not act as markup."""
    return rich_escape(text)


def key_name(keys: str) -> str:
    """How a key is printed on screen, e.g. "left,right" becomes "←/→"."""
    return "/".join(_KEY_NAMES.get(k.strip(), k.strip()) for k in keys.split(","))


class KeyBar(Static):
    """Always-visible list of keys that work on this screen. You can click them too."""

    DEFAULT_CSS = """
    KeyBar { dock: bottom; height: auto; max-height: 5; padding: 0 1;
             background: $panel; color: $text; link-color: $text; link-style: none;
             link-background-hover: $primary; link-color-hover: $text; }
    """

    def __init__(self, bindings: Sequence[Binding]) -> None:
        super().__init__(markup=True)
        self._bindings_shown = [b for b in bindings if b.show]
        self.lines: list[str] = []

    def on_resize(self) -> None:
        self.lay_out()

    def lay_out(self) -> None:
        """Wrap by hand so a key never gets parted from its meaning."""
        room = max(20, self.content_size.width)
        rows: list[list[str]] = [[]]
        plain_rows: list[str] = [""]
        used = 0
        for b in self._bindings_shown:
            name = b.key_display or key_name(b.key)
            width = len(name) + 1 + len(b.description)
            if used and used + 2 + width > room:
                rows.append([])
                plain_rows.append("")
                used = 0
            action = b.action if "." in b.action.split("(")[0] else f"screen.{b.action}"
            shown = name.replace("[", "\\[")
            rows[-1].append(f"[@click={action}][b $accent]{shown}[/] {b.description}[/]")
            plain_rows[-1] += ("  " if used else "") + f"{name} {b.description}"
            used += width + (2 if used else 0)
        if plain_rows != self.lines:
            self.lines = plain_rows
            self.update("\n".join("  ".join(row) for row in rows))


class Banner(Static):
    """Screen name plus one plain line saying what you are looking at."""

    DEFAULT_CSS = """
    Banner { dock: top; height: auto; max-height: 3; padding: 0 1; background: $primary-background;
             color: $text; }
    """

    def __init__(self, title: str, what: str) -> None:
        super().__init__(markup=True)
        self.title_text, self.what = title, what

    def on_mount(self) -> None:
        self.say(self.what)

    def say(self, what: str) -> None:
        self.what = what
        self.update(f"[b $accent]{plain(self.title_text)}[/]  {plain(what)}")


class HelpBox(ModalScreen[None]):
    """Help for the current screen."""

    DEFAULT_CSS = """
    HelpBox { align: center middle; }
    HelpBox > VerticalScroll { width: 84; max-width: 96%; height: auto; max-height: 90%;
        border: round $accent; background: $surface; padding: 1 2; }
    HelpBox Static { height: auto; }
    """
    BINDINGS = [Binding("escape,f1,question_mark,enter,q", "close", "Close")]

    def __init__(self, title: str, what: str, body: str, bindings: Sequence[Binding]) -> None:
        super().__init__()
        self.title_text, self.what, self.body, self.keys = title, what, body, bindings

    def text(self) -> str:
        lines = [f"[b $accent]{plain(self.title_text)}[/]", "", plain(self.what), "",
                 plain(self.body.strip()), "", "[b]Keys[/]"]  # fmt: skip
        for b in self.keys:
            if b.show and b.description:
                shown = plain(b.key_display or key_name(b.key)).replace("[", "\\[")
                lines.append(f"  [b $accent]{shown:<12}[/] {plain(b.tooltip or b.description)}")
        lines += ["", "[dim]Press Esc to close.[/]"]
        return "\n".join(lines)

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Static(self.text(), markup=True)

    def action_close(self) -> None:
        self.dismiss(None)


class Ask(ModalScreen[str | None]):
    """Ask for one line of text. ``check`` returns an error message or None."""

    DEFAULT_CSS = """
    Ask { align: center middle; }
    Ask > Vertical { width: 70; max-width: 96%; height: auto; border: round $accent;
        background: $surface; padding: 1 2; }
    Ask Static { height: auto; }
    Ask #error { color: $error; }
    """
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(
        self, title: str, hint: str, default: str = "",
        check: Callable[[str], str | None] | None = None,
    ) -> None:  # fmt: skip
        super().__init__()
        self.title_text, self.hint, self.default, self.check = title, hint, default, check

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(f"[b]{plain(self.title_text)}[/]\n{plain(self.hint)}")
            yield Input(self.default)
            yield Static("", id="error", markup=False)
            yield Static("[dim]Enter to accept, Esc to cancel.[/]")

    def on_mount(self) -> None:
        self.query_one(Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        problem = self.check(event.value) if self.check else None
        if problem:
            self.query_one("#error", Static).update(problem)
        else:
            self.dismiss(event.value)

    def action_cancel(self) -> None:
        self.dismiss(None)


class Pick(ModalScreen[str | None]):
    """Choose one item from a list."""

    DEFAULT_CSS = """
    Pick { align: center middle; }
    Pick > Vertical { width: 70; max-width: 96%; height: auto; max-height: 90%;
        border: round $accent; background: $surface; padding: 1 2; }
    Pick Static { height: auto; }
    Pick OptionList { height: auto; max-height: 20; }
    """
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, title: str, options: Sequence[tuple[str, str]]) -> None:
        """``options`` are (value, label) pairs."""
        super().__init__()
        self.title_text, self.options = title, list(options)

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(f"[b]{plain(self.title_text)}[/]")
            yield OptionList(*[Option(plain(label)) for _, label in self.options])
            yield Static("[dim]↑/↓ to move, Enter to choose, Esc to cancel.[/]")

    def on_mount(self) -> None:
        self.query_one(OptionList).focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(self.options[event.option_index][0])

    def action_cancel(self) -> None:
        self.dismiss(None)


def confirm(title: str) -> Pick:
    """A yes/no box; the safe answer comes first."""
    return Pick(title, [("no", "No, go back"), ("yes", "Yes, do it")])


def bar(value: float, low: float, high: float, width: int = 20) -> str:
    """A little slider drawn with text."""
    t = 0.0 if high <= low else min(1.0, max(0.0, (value - low) / (high - low)))
    at = round(t * (width - 1))
    return "─" * at + "●" + "─" * (width - 1 - at)


def stars(count: int, total: int = 3) -> str:
    return "★" * count + "☆" * (total - count)
