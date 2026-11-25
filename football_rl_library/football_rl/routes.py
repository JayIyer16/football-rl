"""Route library and playbook.

A route is a list of waypoints RELATIVE to the receiver's alignment, written for a receiver
on the LEFT side (x<=0); right-side receivers are mirrored automatically. Add one with:

    ROUTES["hitch2"] = Route([(0, 6), (0, 4)], speeds=[1.0, 0.5])

A play is a tuple of route names, assigned to receivers in order (cycled if there are more
receivers than routes):

    PLAYBOOK["custom_play"] = ("post", "hitch2")
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Route:
    waypoints: tuple
    speeds: tuple | None = None      # per-leg fraction of top speed (default 1.0)

    def __post_init__(self):
        wps = tuple((float(x), float(y)) for x, y in self.waypoints)
        sp = tuple(float(v) for v in self.speeds) if self.speeds is not None else (1.0,) * len(wps)
        if not wps or len(sp) != len(wps):
            raise ValueError("a route needs >=1 waypoints and one speed per waypoint")
        object.__setattr__(self, "waypoints", wps)
        object.__setattr__(self, "speeds", sp)


ROUTES: dict[str, Route] = {
    "go":       Route([(0, 25)]),
    "slant":    Route([(0, 3), (6, 9)]),
    "out":      Route([(0, 8), (-8, 8)]),
    "in":       Route([(0, 10), (10, 10)]),
    "curl":     Route([(0, 12), (1, 9)], speeds=[1.0, 0.6]),
    "post":     Route([(0, 10), (8, 22)]),
    "corner":   Route([(0, 10), (-8, 22)]),
    "flat":     Route([(-4, 1), (-8, 2)]),
    "comeback": Route([(0, 15), (-4, 11)], speeds=[1.0, 0.7]),
    "hitch":    Route([(0, 7), (0, 5)], speeds=[1.0, 0.5]),
    "drag":     Route([(3, 3), (14, 4)]),
}

PLAYBOOK: dict[str, tuple] = {
    "slant_go": ("slant", "go"),
    "go_go": ("go", "go"),
    "curl_flat": ("curl", "flat"),
    "out_dig": ("out", "in"),
    "post_corner": ("post", "corner"),
    "comeback_slant": ("comeback", "slant"),
}


def route_names() -> list[str]:
    """Stable ordering of the route library (index = route id in "route" mode)."""
    return list(ROUTES)


def build_route(route: Route, align_x: float, align_y: float) -> list[tuple]:
    """Absolute [(x, y, speed_fraction), ...] for a receiver aligned at (align_x, align_y)."""
    side = -1.0 if align_x > 0 else 1.0
    return [(align_x + side * wx, align_y + wy, sp) for (wx, wy), sp in zip(route.waypoints, route.speeds)]
