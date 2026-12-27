"""The lab: runs the tunnel, remembers every answer, and keeps the fast model sharp."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import asdict

from slipstream.aero import runner
from slipstream.aero.runner import AeroResult, FlowPicture, Progress
from slipstream.aero.surrogate import Guess, Surrogate, default_surrogate
from slipstream.race.car import CarDesign
from slipstream.shapes.scene import Setup, default_setup
from slipstream.shapes.shape import Part, Shape
from slipstream.store.db import Store

CAR = "race car"


class Lab:
    """Tunnel runs with a memory. Asking twice for the same run is instant."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self._pictures: OrderedDict[str, FlowPicture] = OrderedDict()
        self._car_model: Surrogate | None = None

    def run_parts(
        self, parts: Sequence[Part], setup: Setup, subject: str, *,
        progress: Progress | None = None, need_picture: bool = False,
    ) -> tuple[AeroResult, FlowPicture | None]:  # fmt: skip
        """Run, or look the answer up. ``need_picture`` re-runs if the flow is not in memory."""
        settle, steps = runner.default_steps(setup)
        key = runner.run_key(parts, setup, settle, steps)
        picture = self._pictures.get(key)
        cached = self.store.cached_run(key)
        if cached is not None and (picture is not None or not need_picture):
            return cached, picture
        result, picture = runner.run(parts, setup, progress=progress)
        self.store.save_run(key, subject, asdict(setup), result)
        self._pictures[key] = picture
        while len(self._pictures) > 12:
            self._pictures.popitem(last=False)
        return result, picture

    def run_shape(
        self, shape: Shape, setup: Setup, *, progress: Progress | None = None,
        need_picture: bool = False,
    ) -> tuple[AeroResult, FlowPicture | None]:  # fmt: skip
        problems = shape.problems()
        if problems:
            raise ValueError(" ".join(problems))
        return self.run_parts(
            shape.parts(), setup, shape.name, progress=progress, need_picture=need_picture
        )

    def quick(self, shape: Shape, setup: Setup) -> AeroResult:
        """Just the numbers; the signature sweeps expect."""
        return self.run_shape(shape, setup)[0]

    def measured(self, shape: Shape) -> AeroResult | None:
        """The stored result for exactly this outline at its usual settings, if any."""
        setup = default_setup(shape)
        key = runner.run_key(shape.parts(), setup, *runner.default_steps(setup))
        return self.store.cached_run(key)

    # ---- the race car -------------------------------------------------------

    def car_run_key(self, design: CarDesign) -> str:
        setup = design.setup()
        return runner.run_key(design.parts(), setup, *runner.default_steps(setup))

    def car_tested(self, design: CarDesign) -> AeroResult | None:
        """The tunnel result for exactly this car, if it has been run."""
        return self.store.cached_run(self.car_run_key(design))

    def run_car(
        self, design: CarDesign, progress: Progress | None = None, need_picture: bool = False
    ) -> tuple[AeroResult, FlowPicture | None]:
        """Put the car in the tunnel and teach the fast model the answer."""
        result, picture = self.run_parts(
            design.parts(), design.setup(), CAR, progress=progress, need_picture=need_picture
        )
        self.store.set_setting(f"car:{self.car_run_key(design)}", _pack(design))
        self._car_model = None
        return result, picture

    @property
    def car_model(self) -> Surrogate:
        if self._car_model is None:
            runs = []
            for record in self.store.runs(CAR):
                packed = self.store.setting(f"car:{record.key}")
                if packed:
                    r = record.result
                    runs.append((_unpack(packed), r.drag, r.downforce, r.balance))
            self._car_model = default_surrogate().with_runs(runs)
        return self._car_model

    def guess(self, design: CarDesign) -> Guess:
        """Instant prediction for a car."""
        return self.car_model.guess(design)


def _pack(design: CarDesign) -> str:
    return ",".join(f"{v:.6g}" for v in design.to_dict().values())


def _unpack(text: str) -> CarDesign:
    names = list(CarDesign().to_dict())
    return CarDesign.from_dict(dict(zip(names, map(float, text.split(",")), strict=True)))
