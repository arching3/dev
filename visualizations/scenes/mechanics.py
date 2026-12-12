"""Real-image decomposition, operator mechanics, and reassembly helpers for RoadCls Manim scenes.

Works purely with Pillow + NumPy + Manim (no torch import). Every image loaded comes from
``visualizations/activations/<experiment_key>/<sample>/<name>.png``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image
from manim import (
    DOWN, LEFT, ORIGIN, RIGHT, UP, UL, UR, DL, DR,
    AnimationGroup, Arrow, Circle, Create, CurvedArrow, Dot, FadeIn, FadeOut,
    Group, GrowArrow, ImageMobject, LaggedStart, Line, MoveAlongPath, Polygon,
    Rectangle, RoundedRectangle, ShowPassingFlash, Square, Succession,
    SurroundingRectangle, Text, Transform, VGroup, VMobject,
    RESAMPLING_ALGORITHMS, rate_functions,
)

ACT_DIR = Path(__file__).resolve().parents[1] / "activations"

# Shared visual constants (duplicated lightly so mechanics.py has no circular import)
C_BG = "#0f1117"
C_PANEL = "#161b26"
C_TEXT = "#f3f4f6"
C_SUB = "#9ca3af"
C_TRAIN = "#3b82f6"
C_FROZEN = "#4b5563"
C_HEAD = "#f59e0b"
C_INPUT = "#14b8a6"
C_FLOW = "#facc15"
C_SKIP = "#c084fc"
C_POOL = "#10b981"
C_NORMAL = "#22c55e"
C_POTHOLE = "#ef4444"
C_REMOVED = "#f87171"
C_CYAN = "#38bdf8"
C_PINK = "#f472b6"


# ------------------------------------------------------------------ PIL loaders
def load_pil(key: str, sample: str, name: str) -> Image.Image:
    """Load an activation or input PNG as an RGB PIL Image."""
    path = ACT_DIR / key / sample / f"{name}.png"
    if not path.is_file():
        raise FileNotFoundError(f"Activation image not found: {path}")
    with Image.open(path) as im:
        return im.convert("RGB")


def pil_to_image_mob(
    pil_img: Image.Image,
    height: float,
    pixelated: bool = False,
    max_aspect: float = 1.65,
) -> ImageMobject:
    """Convert an in-memory PIL RGB image into a Manim ImageMobject."""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    mob = ImageMobject(arr)
    if pixelated:
        mob.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    mob.scale_to_fit_height(height)
    if mob.width > height * max_aspect:
        mob.scale_to_fit_width(height * max_aspect)
    return mob


def crop_pil_region(
    pil_img: Image.Image,
    box_frac: tuple[float, float, float, float],
    height: float,
    pixelated: bool = False,
) -> ImageMobject:
    """Crop normalized ``(x0, y0, x1, y1)`` in ``[0, 1]`` from ``pil_img`` into an ImageMobject."""
    w, h = pil_img.size
    x0 = max(0, min(w - 1, int(round(box_frac[0] * w))))
    y0 = max(0, min(h - 1, int(round(box_frac[1] * h))))
    x1 = max(x0 + 1, min(w, int(round(box_frac[2] * w))))
    y1 = max(y0 + 1, min(h, int(round(box_frac[3] * h))))
    return pil_to_image_mob(pil_img.crop((x0, y0, x1, y1)), height=height, pixelated=pixelated)


def rgb_channel_planes(
    key: str,
    sample: str = "pothole",
    height: float = 2.0,
) -> tuple[Group, list[Group]]:
    """Split real ``input.png`` into 3 tinted R, G, B ImageMobject planes with colored frames.

    Returns ``(all_planes_group, [r_card, g_card, b_card])``.
    Each card is a ``Group(img_mob, frame)`` initially stacked at ORIGIN.
    """
    arr = np.asarray(load_pil(key, sample, "input"), dtype=np.uint8)
    specs = [
        (0, "#ef4444"),
        (1, "#22c55e"),
        (2, "#3b82f6"),
    ]
    cards: list[Group] = []
    for ch_idx, border_col in specs:
        tinted = np.zeros_like(arr)
        tinted[..., ch_idx] = arr[..., ch_idx]
        # add subtle luminance lift so dark road details remain crisp
        tinted[..., (ch_idx + 1) % 3] = (arr[..., ch_idx] * 0.14).astype(np.uint8)
        tinted[..., (ch_idx + 2) % 3] = (arr[..., ch_idx] * 0.14).astype(np.uint8)
        mob = ImageMobject(tinted)
        mob.scale_to_fit_height(height)
        frame = SurroundingRectangle(mob, color=border_col, buff=0.0, stroke_width=2.2)
        cards.append(Group(mob, frame))
    return Group(*cards), cards


def slice_image_tiles(
    pil_img: Image.Image,
    rows: int,
    cols: int,
    side_len: float,
    gap: float = 0.0,
    pixelated: bool = False,
    border_color: str | None = C_FLOW,
    border_width: float = 1.0,
) -> tuple[Group, list[Group]]:
    """Slice ``pil_img`` into ``rows × cols`` real ImageMobject tiles in row-major order.

    Returns ``(grid_group, tiles_list)``. Each element in ``tiles_list`` is a ``Group`` containing
    the tile's ``ImageMobject`` (and optional border).
    """
    w, h = pil_img.size
    tile_h = (side_len - gap * (rows - 1)) / rows
    tile_w = (side_len - gap * (cols - 1)) / cols
    tiles: list[Group] = []
    for r in range(rows):
        y0 = int(round(r * h / rows))
        y1 = max(y0 + 1, int(round((r + 1) * h / rows)))
        for c in range(cols):
            x0 = int(round(c * w / cols))
            x1 = max(x0 + 1, int(round((c + 1) * w / cols)))
            sub = pil_img.crop((x0, y0, x1, y1))
            mob = ImageMobject(np.asarray(sub, dtype=np.uint8))
            if pixelated:
                mob.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            mob.scale_to_fit_height(tile_h)
            if abs(mob.width - tile_w) > 1e-3:
                mob.stretch_to_fit_width(tile_w)
            cx = (c - (cols - 1) / 2.0) * (tile_w + gap)
            cy = ((rows - 1) / 2.0 - r) * (tile_h + gap)
            mob.move_to([cx, cy, 0.0])
            if border_color:
                fr = SurroundingRectangle(mob, color=border_color, buff=0.0, stroke_width=border_width)
                tiles.append(Group(mob, fr))
            else:
                tiles.append(Group(mob))
    return Group(*tiles), tiles


def explode_tiles_anims(
    tiles: Sequence[Group],
    rows: int,
    cols: int,
    spread: float = 0.14,
    center: np.ndarray | None = None,
) -> list:
    """Return animations that radially expand a ``rows × cols`` tile grid outward."""
    if center is None:
        center = Group(*tiles).get_center()
    anims = []
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        dx = (c - (cols - 1) / 2.0) * spread
        dy = ((rows - 1) / 2.0 - r) * spread
        anims.append(tile.animate.shift(RIGHT * dx + UP * dy))
    return anims


def make_masked_tiles(
    pil_img: Image.Image,
    rows: int,
    cols: int,
    side_len: float,
    masked_indices: Iterable[int],
    gap: float = 0.04,
    mask_color: str = "#1f2937",
    border_color: str = C_CYAN,
) -> tuple[Group, list[Group], list[Rectangle]]:
    """Slice ``pil_img`` into tiles and return opaque mask overlays for ``masked_indices`` (e.g. iBOT)."""
    grid, tiles = slice_image_tiles(
        pil_img, rows, cols, side_len, gap=gap, pixelated=False,
        border_color=border_color, border_width=1.0,
    )
    masks: list[Rectangle] = []
    for idx in masked_indices:
        if 0 <= idx < len(tiles):
            t = tiles[idx]
            m = Rectangle(
                width=t.width,
                height=t.height,
                fill_color=mask_color,
                fill_opacity=0.92,
                stroke_color=C_HEAD,
                stroke_width=2.0,
            ).move_to(t)
            masks.append(m)
    return grid, tiles, masks


# ------------------------------------------------------------------ glow & energy pulses
def neon_pulse(
    path: VMobject,
    color: str = C_FLOW,
    run_time: float = 1.1,
    stroke_width: float = 5.5,
    dot_radius: float = 0.085,
) -> AnimationGroup:
    """Luminous pulse: a ShowPassingFlash neon streak plus a glowing leading orb along ``path``."""
    flash_path = path.copy().set_stroke(color=color, width=stroke_width, opacity=0.95)
    flash_path.set_z_index(11)
    core = Dot(radius=dot_radius, color="#ffffff").move_to(path.get_start()).set_z_index(13)
    halo = Circle(
        radius=dot_radius * 2.1,
        stroke_width=0,
        fill_color=color,
        fill_opacity=0.42,
    ).move_to(path.get_start()).set_z_index(12)
    orb = VGroup(halo, core)
    orb_anim = Succession(
        FadeIn(orb, run_time=min(0.08, run_time * 0.12)),
        MoveAlongPath(orb, path, run_time=max(0.15, run_time * 0.78), rate_func=rate_functions.smooth),
        FadeOut(orb, run_time=min(0.1, run_time * 0.12)),
    )
    flash_anim = ShowPassingFlash(
        flash_path,
        time_width=0.38,
        run_time=run_time,
        rate_func=rate_functions.smooth,
    )
    return AnimationGroup(flash_anim, orb_anim)


def multi_pulse(
    paths: Sequence[VMobject],
    color: str = C_FLOW,
    run_time: float = 1.0,
    lag_ratio: float = 0.12,
) -> LaggedStart:
    """Launch neon pulses along multiple paths with a staggered wave."""
    return LaggedStart(*[neon_pulse(p, color=color, run_time=run_time) for p in paths], lag_ratio=lag_ratio)


# ------------------------------------------------------------------ feature & operator visuals
def feature_card(
    img_mob: ImageMobject,
    title: str,
    sub: str | None = None,
    accent: str = C_TRAIN,
    font: str = "Sans",
    title_size: float = 14,
    sub_size: float = 12,
) -> Group:
    """Sleek dark-studio card wrapping an activation ImageMobject + accent frame + captions."""
    frame = SurroundingRectangle(img_mob, color=accent, buff=0.02, stroke_width=2.0)
    glow = SurroundingRectangle(img_mob, color=accent, buff=0.05, stroke_width=5.0, stroke_opacity=0.18)
    parts: list = [glow, img_mob, frame]
    t = Text(title, font=font, font_size=title_size, color=C_TEXT, weight="BOLD")
    if t.width > max(img_mob.width + 0.35, 1.3):
        t.scale_to_fit_width(max(img_mob.width + 0.35, 1.3))
    t.next_to(frame, UP, buff=0.08)
    parts.append(t)
    if sub:
        s = Text(sub, font=font, font_size=sub_size, color=C_SUB)
        if s.width > max(img_mob.width + 0.35, 1.3):
            s.scale_to_fit_width(max(img_mob.width + 0.35, 1.3))
        s.next_to(frame, DOWN, buff=0.07)
        parts.append(s)
    card = Group(*parts)
    card.img = img_mob
    card.frame = frame
    return card


def receptive_field_rays(
    src_box: VMobject,
    dst_point: np.ndarray,
    color: str = C_FLOW,
    stroke_width: float = 1.6,
    opacity: float = 0.72,
) -> VGroup:
    """Four projection rays from a receptive-field square's corners to a single output pixel."""
    corners = [src_box.get_corner(UL), src_box.get_corner(UR), src_box.get_corner(DL), src_box.get_corner(DR)]
    return VGroup(*[
        Line(c, dst_point, stroke_color=color, stroke_width=stroke_width, stroke_opacity=opacity)
        for c in corners
    ])


def atrous_kernel_overlay(
    center: np.ndarray,
    step: float,
    rate: int,
    color: str = C_CYAN,
    dot_r: float = 0.055,
) -> VGroup:
    """3×3 atrous/dilated kernel footprint: 9 active sample dots + dashed receptive span."""
    dots = VGroup()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            p = center + RIGHT * (dc * rate * step) + UP * (dr * rate * step)
            dots.add(Dot(point=p, radius=dot_r, color=color))
    span = max(2 * rate * step + dot_r * 2.4, step * 1.4)
    outline = Square(span, stroke_color=color, stroke_width=2.0, stroke_opacity=0.8, fill_color=color, fill_opacity=0.08)
    outline.move_to(center)
    return VGroup(outline, dots)


def vector_barcode(
    n_bars: int = 16,
    width: float = 2.6,
    height: float = 0.42,
    color: str = C_POOL,
    seed: int = 42,
) -> VGroup:
    """Compact colorful 1D feature vector strip (illustrative representation of a D-dim vector)."""
    rng = np.random.default_rng(seed)
    vals = rng.uniform(0.2, 1.0, size=n_bars)
    bw = width / n_bars
    bars = VGroup()
    for i, v in enumerate(vals):
        r = Rectangle(
            width=bw * 0.84,
            height=height,
            stroke_width=0.6,
            stroke_color=color,
            fill_color=color,
            fill_opacity=float(0.18 + 0.78 * v),
        )
        bars.add(r)
    bars.arrange(RIGHT, buff=bw * 0.16)
    border = SurroundingRectangle(bars, color=color, buff=0.04, stroke_width=1.6, corner_radius=0.06)
    return VGroup(border, bars)


# ------------------------------------------------------------------ animated probability bars
class AnimatedProbBars(VGroup):
    """Two-class probability bars that start empty and smoothly animate to exact JSON values."""

    def __init__(
        self,
        probs: dict[str, float],
        width: float = 2.0,
        bar_h: float = 0.28,
        font: str = "Sans",
        **kw,
    ) -> None:
        super().__init__(**kw)
        self._targets: list[tuple[Rectangle, float, Rectangle]] = []
        self._val_texts: list[Text] = []
        rows = VGroup()
        winner = "pothole" if float(probs["pothole"]) >= float(probs["normal"]) else "normal"
        for cls, ko, color in (("normal", "정상", C_NORMAL), ("pothole", "포트홀", C_POTHOLE)):
            p = float(probs[cls])
            is_win = cls == winner
            bg = Rectangle(
                width=width,
                height=bar_h,
                stroke_color=color if is_win else C_SUB,
                stroke_width=1.8 if is_win else 1.0,
                fill_color=C_PANEL,
                fill_opacity=0.85,
            )
            bar = Rectangle(
                width=0.002,
                height=bar_h - 0.02,
                stroke_width=0,
                fill_color=color,
                fill_opacity=0.92 if is_win else 0.55,
            ).align_to(bg, LEFT).shift(RIGHT * 0.01)
            lab = Text(ko, font=font, font_size=14, color=C_TEXT if is_win else C_SUB,
                       weight="BOLD" if is_win else "NORMAL").next_to(bg, LEFT, buff=0.1)
            val = Text(f"{p * 100:4.1f}%", font=font, font_size=13, color=C_TEXT,
                       weight="BOLD" if is_win else "NORMAL").move_to(bg)
            val.set_opacity(0.0)
            self._targets.append((bar, max(width * p - 0.02, 0.004), bg))
            self._val_texts.append(val)
            rows.add(VGroup(lab, bg, bar, val))
        rows.arrange(DOWN, buff=0.1, aligned_edge=RIGHT)
        self.rows = rows
        self.add(rows)

    def grow_anims(self, run_time: float = 0.85) -> AnimationGroup:
        """Animate bars filling smoothly from 0 to their true probabilities."""
        anims = []
        for bar, target_w, bg in self._targets:
            target = bar.copy()
            target.stretch_to_fit_width(target_w)
            target.align_to(bg, LEFT).shift(RIGHT * 0.01)
            anims.append(Transform(bar, target, run_time=run_time, rate_func=rate_functions.ease_out_cubic))
        for val in self._val_texts:
            anims.append(val.animate(run_time=run_time * 0.7).set_opacity(1.0))
        return AnimationGroup(*anims)


# ------------------------------------------------------------------ real-image mini demo widgets
def conv_kernel_step_overlay(
    img_mob: ImageMobject,
    grid_n: int,
    row: int,
    col: int,
    k_size: int = 3,
    color: str = C_FLOW,
) -> Square:
    """Place a ``k_size × k_size`` kernel highlight square at ``(row, col)`` on ``img_mob``."""
    cell_w = img_mob.width / grid_n
    cell_h = img_mob.height / grid_n
    left = img_mob.get_left()[0]
    top = img_mob.get_top()[1]
    cx = left + (col + k_size / 2.0) * cell_w
    cy = top - (row + k_size / 2.0) * cell_h
    sq = Rectangle(
        width=cell_w * k_size,
        height=cell_h * k_size,
        stroke_color=color,
        stroke_width=3.0,
        fill_color=color,
        fill_opacity=0.18,
    ).move_to([cx, cy, 0.0])
    return sq


def build_stage_spotlight_arrow(
    src_img: ImageMobject,
    dst_img: ImageMobject,
    color: str = C_FLOW,
    op_label: str = "",
    font: str = "Sans",
) -> VGroup:
    """Compact glowing arrow + operator pill between two real feature cards."""
    arr = Arrow(
        src_img.get_right() + RIGHT * 0.04,
        dst_img.get_left() + LEFT * 0.04,
        buff=0.04,
        color=color,
        stroke_width=2.4,
        tip_length=0.12,
        max_tip_length_to_length_ratio=0.45,
    )
    if not op_label:
        return VGroup(arr)
    lbl = Text(op_label, font=font, font_size=10, color=color, weight="BOLD")
    max_lbl_w = max(0.34, arr.width - 0.04)
    if lbl.width > max_lbl_w:
        lbl.scale_to_fit_width(max_lbl_w)
    lbl.next_to(arr, UP, buff=0.05)
    return VGroup(arr, lbl)
