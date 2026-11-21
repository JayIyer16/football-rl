"""pygame renderer (imported lazily by `FootballEnv.render`).

Keys in "human" mode: Space pause | Right-arrow single-step while paused | R next play | +/- speed | H HUD | Esc quit
"""
from __future__ import annotations

import os

import numpy as np

from .config import Config

_WR_COLORS = [(60, 220, 90), (60, 220, 220), (180, 120, 255), (255, 120, 200), (200, 200, 90), (120, 170, 255)]


class Renderer:
    SCALE = 14  # pixels per yard

    def __init__(self, cfg: Config, mode: str = "human", base_fps: int = 10):
        if mode == "rgb_array":
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame
        self.pg = pygame
        pygame.init()
        pygame.font.init()
        self.cfg, self.mode = cfg, mode
        f = cfg.field
        self.w, self.h = int(f.width * self.SCALE), int((f.y_max - f.y_min) * self.SCALE)
        self.screen = pygame.display.set_mode((self.w, self.h)) if mode == "human" else pygame.Surface((self.w, self.h))
        if mode == "human":
            pygame.display.set_caption("football_rl")
        self.font = pygame.font.SysFont("menlo,monospace", 14)
        self.clock = pygame.time.Clock()
        self.base_fps, self.speed = base_fps, 1.0
        self.paused = self.step_once = False
        self.show_hud = True
        self.quit_requested = self.reset_requested = False

    def _p(self, x: float, y: float) -> tuple[int, int]:
        f = self.cfg.field
        return int((x + f.half_width) * self.SCALE), int((f.y_max - y) * self.SCALE)

    def pump(self) -> None:
        """Handle input; block while paused (until unpause / single-step / quit / reset)."""
        pg = self.pg
        while True:
            for e in pg.event.get():
                if e.type == pg.QUIT:
                    self.quit_requested = True
                elif e.type == pg.KEYDOWN:
                    if e.key == pg.K_ESCAPE:
                        self.quit_requested = True
                    elif e.key == pg.K_SPACE:
                        self.paused = not self.paused
                    elif e.key == pg.K_RIGHT and self.paused:
                        self.step_once = True
                    elif e.key == pg.K_r:
                        self.reset_requested = True
                    elif e.key in (pg.K_PLUS, pg.K_EQUALS, pg.K_KP_PLUS):
                        self.speed = min(8.0, self.speed * 1.5)
                    elif e.key in (pg.K_MINUS, pg.K_KP_MINUS):
                        self.speed = max(0.1, self.speed / 1.5)
                    elif e.key == pg.K_h:
                        self.show_hud = not self.show_hud
            if self.quit_requested or self.reset_requested or not self.paused or self.step_once:
                self.step_once = False
                return
            self.clock.tick(30)

    def draw(self, env):
        pg, S, s = self.pg, self.screen, env.s
        f = self.cfg.field
        S.fill((34, 110, 52))
        for yd in range(int(f.y_min), int(f.y_max) + 1):
            if yd % 5 == 0:
                col = (255, 215, 0) if yd == f.goal_line else (255, 255, 255) if yd == 0 else (70, 150, 85)
                pg.draw.line(S, col, self._p(-f.half_width, yd), self._p(f.half_width, yd), 3 if yd in (0, f.goal_line) else 1)
                if yd != 0:
                    S.blit(self.font.render(str(yd), True, (200, 230, 200)), (4, self._p(0, yd)[1] - 14))
        label = lambda text, x, y: S.blit(self.font.render(text, True, (255, 255, 255)), (x + 9, y - 6))
        for w in range(s.n_wr):                                        # route traces
            pts = [tuple(s.pos[s.wr0 + w])] + [(x, y) for x, y, _ in s.route[w][s.route_wp[w]:]]
            for a, b in zip(pts[:-1], pts[1:]):
                self._dotted(self._p(*a), self._p(*b), _WR_COLORS[w % len(_WR_COLORS)])
        for k, j in enumerate(s.ol_engaged):                           # blocks
            if j >= 0:
                pg.draw.line(S, (255, 150, 0), self._p(*s.pos[s.ol0 + k]), self._p(*s.pos[s.d0 + j]), 3)
        for j in range(s.n_def):                                       # defense: red triangles
            x, y = self._p(*s.pos[s.d0 + j])
            pg.draw.polygon(S, (220, 40, 40), [(x, y - 9), (x - 8, y + 7), (x + 8, y + 7)])
            S.blit(self.font.render(f"d{j + 1}", True, (255, 220, 220)), (x + 8, y - 6))
        for w in range(s.n_wr):                                        # receivers: circles
            x, y = self._p(*s.pos[s.wr0 + w])
            pg.draw.circle(S, _WR_COLORS[w % len(_WR_COLORS)], (x, y), 8)
            label(f"WR{w + 1}", x, y)
        for k in range(s.n_ol):                                        # blockers: squares
            x, y = self._p(*s.pos[s.ol0 + k])
            pg.draw.rect(S, (255, 140, 0), (x - 7, y - 7, 14, 14))
            label(f"OL{k + 1}", x, y)
        x, y = self._p(*s.pos[0])
        pg.draw.circle(S, (250, 220, 40), (x, y), 8)
        label("QB", x, y)
        if s.thrown:
            tx, ty = self._p(*s.ball_target)
            pg.draw.line(S, (255, 255, 255), (tx - 6, ty - 6), (tx + 6, ty + 6), 2)
            pg.draw.line(S, (255, 255, 255), (tx - 6, ty + 6), (tx + 6, ty - 6), 2)
        if s.ball_in_flight:
            pg.draw.circle(S, (255, 255, 255), self._p(*s.ball_pos), 4)
        if self.show_hud:
            lines = [f"tick {s.tick}  routes {','.join(s.routes_run)}", f"defense {s.scheme_name}",
                     f"outcome {s.outcome}  yards {s.yards:.1f}"]
            for k, ln in enumerate(lines):
                S.blit(self.font.render(ln, True, (255, 255, 255), (0, 0, 0)), (6, 6 + 18 * k))
        if self.mode == "human":
            self.pump()
            pg.display.flip()
            self.clock.tick(self.base_fps * self.speed)
            return None
        return np.transpose(pg.surfarray.array3d(S), (1, 0, 2))

    def _dotted(self, a, b, col, gap: int = 8) -> None:
        d = max(np.hypot(b[0] - a[0], b[1] - a[1]), 1)
        for k in range(0, int(d // gap) + 1, 2):
            t0, t1 = k * gap / d, min(1.0, (k + 1) * gap / d)
            self.pg.draw.line(self.screen, col, (a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0),
                              (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1), 1)

    def close(self) -> None:
        if self.mode == "human":
            self.pg.display.quit()
