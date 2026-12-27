"""Running slow work without freezing the screen."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any, TypeVar

from textual.widgets import Static
from textual.worker import Worker, get_current_worker

from slipstream.aero.runner import Progress, RunCancelled
from slipstream.solver.tunnel import SolverDiverged
from slipstream.ui.base import SlipScreen
from slipstream.ui.widgets import plain

T = TypeVar("T")


class JobScreen(SlipScreen):
    """A screen that can run one slow job at a time in a background thread.

    Give it a ``Static`` with the id ``status`` and progress shows up there.
    """

    busy = False

    def status(self, text: str) -> None:
        for box in self.query("#status").results(Static):
            box.update(plain(text))

    def start_job(
        self, label: str, work: Callable[[Progress], T], done: Callable[[T], None]
    ) -> bool:
        """Run ``work(progress)`` in the background, then ``done(result)`` on screen."""
        if self.busy:
            self.notify("Still busy with the last job. Press x to stop it.", severity="warning")
            return False
        self.busy = True
        self.status(f"{label}...")

        def progress(fraction: float) -> None:
            if get_current_worker().is_cancelled:
                raise RunCancelled
            shown = round(fraction * 20)
            line = f"{label} {'█' * shown}{'░' * (20 - shown)} {fraction:.0%}"
            self.from_job(self.status, line)

        def body() -> None:
            try:
                result = work(progress)
            except RunCancelled:
                self.from_job(self._finish, "Stopped.")
            except (ValueError, SolverDiverged, OSError) as exc:
                self.from_job(self._finish, str(exc), True)
            else:
                if not get_current_worker().is_cancelled:
                    self.from_job(self._succeed, done, result)

        self.job: Worker[None] = self.run_worker(body, thread=True, group="job", exclusive=True)
        return True

    def from_job(self, call: Callable[..., Any], *args: Any) -> None:
        """Hop back to the screen's thread. Quietly gives up if the app is closing."""
        with contextlib.suppress(RuntimeError):
            self.app.call_from_thread(self._if_here, call, *args)

    def _if_here(self, call: Callable[..., Any], *args: Any) -> None:
        if self.is_attached:
            call(*args)

    def _succeed(self, done: Callable[[Any], None], result: Any) -> None:
        self._finish("Done.")
        done(result)

    def _finish(self, message: str, problem: bool = False) -> None:
        self.busy = False
        self.status(message)
        if problem:
            self.notify(message, severity="error", timeout=8, markup=False)

    def action_stop_job(self) -> None:
        if self.busy:
            self.job.cancel()
            self.busy = False
            self.status("Stopping...")
