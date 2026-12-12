"""Shared Manim building blocks for the RoadCls architecture videos.

Every number shown on screen (tensor shapes, parameter counts, trainable ranges, F1, latency,
probabilities) is read from ``visualizations/arch/<experiment_key>.json`` and
``visualizations/activations/<experiment_key>/summary.json``.
Nothing here imports torch, so the render environment stays separate from training.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import manimpango
from manim import (
    DOWN, LEFT, ORIGIN, RIGHT, UP, UL, UR, DL, DR,
    AnimationGroup, Arrow, Circle, Create, Cross, CurvedArrow, DashedVMobject, Dot,
    Ellipse, FadeIn, FadeOut, Group, GrowArrow, ImageMobject, LaggedStart, Line,
    MoveAlongPath, Polygon, Rectangle, RoundedRectangle, Scene, ShowPassingFlash,
    Square, Succession, SurroundingRectangle, Text, Transform, VGroup, VMobject,
    Write, RESAMPLING_ALGORITHMS, rate_functions,
)

from mechanics import (
    AnimatedProbBars,
    atrous_kernel_overlay,
    build_stage_spotlight_arrow,
    conv_kernel_step_overlay,
    crop_pil_region,
    explode_tiles_anims,
    feature_card,
    load_pil,
    make_masked_tiles,
    multi_pulse,
    neon_pulse,
    pil_to_image_mob,
    receptive_field_rays,
    rgb_channel_planes,
    slice_image_tiles,
    vector_barcode,
)

ARCH_DIR = Path(__file__).resolve().parents[1] / "arch"
ACT_DIR = Path(__file__).resolve().parents[1] / "activations"


def _pick_font() -> str:
    wanted = os.environ.get("ROADCLS_MANIM_FONT")
    available = set(manimpango.list_fonts())
    for name in ([wanted] if wanted else []) + [
        "Pretendard", "Malgun Gothic", "Noto Sans KR", "NanumGothic", "Apple SD Gothic Neo"
    ]:
        if name and name in available:
            return name
    return wanted or "Sans"


FONT = _pick_font()

# ------------------------------------------------------------------ palette
BG = "#0b0f19"
C_PANEL = "#151c2c"
C_BORDER = "#273248"
C_TEXT = "#f3f4f6"
C_SUB = "#94a3b8"
C_TRAIN = "#3b82f6"     # trainable parameters
C_FROZEN = "#4b5563"    # frozen parameters
C_HEAD = "#f59e0b"      # shared CommonHead
C_INPUT = "#14b8a6"
C_FLOW = "#facc15"
C_SKIP = "#c084fc"
C_POOL = "#10b981"
C_NORMAL = "#22c55e"
C_POTHOLE = "#ef4444"
C_REMOVED = "#f87171"
C_NOTE = "#fde68a"
C_CYAN = "#38bdf8"
C_PINK = "#f472b6"

FRAME_W = 14.2
FRAME_H = 8.0


# ------------------------------------------------------------------ data
def load_arch(key: str) -> dict[str, Any]:
    path = ARCH_DIR / f"{key}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run `python visualizations/extract_arch.py` in the training "
            f"environment first (needs runs/<run_id>/config.json + best.pth)."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def stage(data: dict[str, Any], sid: str) -> dict[str, Any]:
    for st in data["stages"]:
        if st["id"] == sid:
            if st["shape"] is None:
                raise ValueError(f"{data['experiment_key']}: stage {sid} has no captured shape")
            return st
    raise KeyError(f"{data['experiment_key']}: stage {sid!r} missing from JSON")


def shape_text(st: dict[str, Any] | Sequence[int], layout: str | None = None) -> str:
    """Format a captured shape (batch dim removed) as H×W×C, N×D or D."""
    if isinstance(st, dict):
        shape, layout = st["shape"], st["layout"]
    else:
        shape = list(st)
    if layout == "nchw" and len(shape) == 3:
        c, h, w = shape
        return f"{h}×{w}×{c}" if h * w > 1 else f"{c}"
    if layout == "nhwc" and len(shape) == 3:
        h, w, c = shape
        return f"{h}×{w}×{c}"
    return "×".join(str(int(x)) for x in shape)


def hw(st: dict[str, Any]) -> int:
    """Spatial side length of an nchw/nhwc stage."""
    shape = st["shape"]
    return shape[1] if st["layout"] == "nchw" else shape[0]


def channels(st: dict[str, Any]) -> int:
    shape = st["shape"]
    return shape[0] if st["layout"] == "nchw" else shape[-1]


def fmt_params(n: int | float | None) -> str:
    if n is None:
        return "?"
    n = float(n)
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return f"{int(n)}"


def fmt_f1(x: float | None) -> str:
    return "미측정" if x is None else f"{x:.4f}"


# ------------------------------------------------------------------ text
def T(text: str, size: float = 24, color: str = C_TEXT, weight: str = "NORMAL", **kw) -> Text:
    return Text(text, font=FONT, font_size=size, color=color, weight=weight, **kw)


def fit(mob, max_w: float | None = None, max_h: float | None = None):
    if max_w is not None and mob.width > max_w:
        mob.scale_to_fit_width(max_w)
    if max_h is not None and mob.height > max_h:
        mob.scale_to_fit_height(max_h)
    return mob


def pill(text: str, color: str = C_NOTE, size: float = 15, bg: str = C_PANEL, pad_x: float = 0.24,
         pad_y: float = 0.12) -> VGroup:
    """Compact rounded badge pill."""
    t = T(text, size, color, weight="BOLD")
    r = RoundedRectangle(
        corner_radius=0.12,
        width=t.width + pad_x * 2,
        height=t.height + pad_y * 2,
        stroke_color=color,
        stroke_width=1.6,
        fill_color=bg,
        fill_opacity=0.92,
    )
    t.move_to(r)
    return VGroup(r, t)


# ------------------------------------------------------------------ shapes
class Box(VGroup):
    """Dark-studio rounded block with subtle outer glow, accent top strip, title and optional sub line."""

    def __init__(
        self,
        title: str,
        sub: str | None = None,
        color: str = C_TRAIN,
        width: float = 1.6,
        height: float = 0.9,
        title_size: float = 20,
        sub_size: float = 15,
        fill_opacity: float = 0.22,
        dashed: bool = False,
        **kw,
    ) -> None:
        super().__init__(**kw)
        base = RoundedRectangle(
            corner_radius=0.12,
            width=width,
            height=height,
            stroke_color=color,
            stroke_width=2.2,
            fill_color=color,
            fill_opacity=fill_opacity,
        )
        glow = RoundedRectangle(
            corner_radius=0.15,
            width=width + 0.06,
            height=height + 0.06,
            stroke_color=color,
            stroke_width=4.5,
            stroke_opacity=0.14,
            fill_opacity=0,
        )
        if dashed:
            self.rect = DashedVMobject(base, num_dashes=28)
            self.add(self.rect)
        else:
            self.rect = base
            accent = Line(
                base.get_corner(UL) + RIGHT * 0.14 + DOWN * 0.03,
                base.get_corner(UR) + LEFT * 0.14 + DOWN * 0.03,
                stroke_color=color,
                stroke_width=3.0,
                stroke_opacity=0.85,
            )
            self.add(glow, self.rect, accent)

        self.title = fit(T(title, title_size, weight="BOLD"), width - 0.18)
        parts = [self.title]
        if sub:
            self.sub = fit(T(sub, sub_size, C_SUB), width - 0.18)
            parts.append(self.sub)
        label = VGroup(*parts).arrange(DOWN, buff=0.07)
        fit(label, width - 0.16, height - 0.14)
        label.move_to(base)
        self.add(label)


class Slab(VGroup):
    """Pseudo-3D feature-map prism: front face height ∝ spatial size, depth ∝ channels."""

    def __init__(
        self,
        h: float,
        depth: float,
        color: str = C_TRAIN,
        thickness: float = 0.34,
        label: str | None = None,
        sub: str | None = None,
        label_size: float = 16,
        **kw,
    ) -> None:
        super().__init__(**kw)
        dx, dy = depth * 0.56, depth * 0.34
        front = Rectangle(
            width=thickness,
            height=h,
            stroke_color=color,
            stroke_width=2.0,
            fill_color=color,
            fill_opacity=0.58,
        )
        tl, tr = front.get_corner(UL), front.get_corner(UR)
        br = front.get_corner(DR)
        off = RIGHT * dx + UP * dy
        top = Polygon(
            tl, tr, tr + off, tl + off,
            stroke_color=color,
            stroke_width=1.8,
            fill_color=color,
            fill_opacity=0.38,
        )
        side = Polygon(
            tr, br, br + off, tr + off,
            stroke_color=color,
            stroke_width=1.8,
            fill_color=color,
            fill_opacity=0.22,
        )
        # Subtle channel slice ribs along the side face
        ribs = VGroup()
        n_ribs = max(1, min(4, int(round(depth * 3.0))))
        for k in range(1, n_ribs):
            frac = k / n_ribs
            p_top = tr + off * frac
            p_bot = br + off * frac
            ribs.add(Line(p_top, p_bot, stroke_color=color, stroke_width=0.9, stroke_opacity=0.45))

        self.body = VGroup(side, ribs, top, front)
        self.add(self.body)
        texts = []
        if label:
            texts.append(T(label, label_size, weight="BOLD"))
        if sub:
            texts.append(T(sub, max(12, label_size - 2), C_SUB))
        if texts:
            self.caption = VGroup(*texts).arrange(DOWN, buff=0.05).next_to(self.body, DOWN, buff=0.14)
            self.add(self.caption)


def road_image(side: float = 1.6, label: str | None = "입력 이미지") -> VGroup:
    """Stylised road photo with a pothole (illustration, not a dataset sample)."""
    sq = Square(side, stroke_color=C_INPUT, stroke_width=3, fill_color="#374151", fill_opacity=1)
    lane = Rectangle(width=side * 0.06, height=side * 0.9, fill_color="#e5e7eb", fill_opacity=0.8,
                     stroke_width=0).move_to(sq).shift(LEFT * side * 0.25)
    hole = Ellipse(width=side * 0.42, height=side * 0.22, fill_color="#111827", fill_opacity=1,
                   stroke_color="#6b7280", stroke_width=2).move_to(sq).shift(RIGHT * side * 0.12 + DOWN * side * 0.12)
    g = VGroup(sq, lane, hole)
    if label:
        g.add(T(label, 16, C_SUB).next_to(sq, DOWN, buff=0.1))
    return g


def patch_grid(n: int, side: float, color: str = C_INPUT, stroke: float = 1.0) -> VGroup:
    """n×n grid of squares occupying side×side."""
    cell = side / n
    cells = VGroup(*[Square(cell, stroke_color=color, stroke_width=stroke, fill_opacity=0)
                     for _ in range(n * n)])
    cells.arrange_in_grid(rows=n, cols=n, buff=0)
    return cells


def token_column(
    n_show: int,
    color: str,
    cell: float = 0.26,
    first_color: str | None = None,
    ellipsis: bool = True,
) -> VGroup:
    """Vertical strip of tokens, optional distinct first (CLS) token and a ⋮ marker."""
    toks = VGroup()
    for i in range(n_show):
        c = first_color if (i == 0 and first_color) else color
        toks.add(Square(cell, stroke_color=c, stroke_width=1.5, fill_color=c, fill_opacity=0.45))
    toks.arrange(DOWN, buff=0.04)
    if ellipsis:
        dots = vdots().next_to(toks, DOWN, buff=0.08)
        return VGroup(toks, dots)
    return VGroup(toks)


def vdots(color: str = C_SUB, r: float = 0.035, gap: float = 0.09) -> VGroup:
    return VGroup(*[Dot(radius=r, color=color) for _ in range(3)]).arrange(DOWN, buff=gap)


def hdots(color: str = C_SUB, r: float = 0.035, gap: float = 0.09) -> VGroup:
    return VGroup(*[Dot(radius=r, color=color) for _ in range(3)]).arrange(RIGHT, buff=gap)


def arrow(a, b, color: str = C_SUB, buff: float = 0.08, stroke: float = 2.6, direction=None) -> Arrow:
    if direction is None:
        start, end = a.get_right(), b.get_left()
    elif direction == "down":
        start, end = a.get_bottom(), b.get_top()
    elif direction == "up":
        start, end = a.get_top(), b.get_bottom()
    else:
        start, end = a.get_left(), b.get_right()
    return Arrow(
        start, end, buff=buff, color=color, stroke_width=stroke,
        max_tip_length_to_length_ratio=0.18, tip_length=0.15,
    )


def chain(mobs: Sequence, color: str = C_SUB) -> VGroup:
    return VGroup(*[arrow(a, b, color) for a, b in zip(mobs[:-1], mobs[1:])])


def polyline(points: Iterable) -> VMobject:
    path = VMobject()
    path.set_points_as_corners([p for p in points])
    return path


def flow_dot(path: VMobject, run_time: float = 1.4, color: str = C_FLOW) -> AnimationGroup:
    """Upgraded luminous signal pulse along ``path`` (replaces flat single dot)."""
    return neon_pulse(path, color=color, run_time=run_time)


def through(mobs: Sequence) -> VMobject:
    pts = [mobs[0].get_left()] + [m.get_center() for m in mobs] + [mobs[-1].get_right()]
    return polyline(pts)


def removed_tag(text: str, width: float = 2.6) -> VGroup:
    box = Box(text, "프로젝트에서 제거", C_REMOVED, width=width, height=0.95, title_size=15, sub_size=12,
              fill_opacity=0.10, dashed=True)
    cross = Cross(box.rect, stroke_color=C_REMOVED, stroke_width=3.8)
    return VGroup(box, cross)


def note(text: str, size: float = 18, color: str = C_NOTE) -> Text:
    return T(text, size, color)


# ------------------------------------------------------------------ reusable blocks
def plus_node(color: str = C_SKIP) -> VGroup:
    c = Circle(0.22, stroke_color=color, stroke_width=2.6, fill_color=C_PANEL, fill_opacity=1.0)
    glow = Circle(0.28, stroke_color=color, stroke_width=4.0, stroke_opacity=0.22, fill_opacity=0)
    return VGroup(glow, c, T("+", 22, color, weight="BOLD").move_to(c))


def residual_row(
    parts: Sequence[VGroup],
    adds: Sequence[int],
    color: str = C_SKIP,
    buff: float = 0.35,
    arc_h: float = 0.78,
) -> tuple[VGroup, VGroup, list]:
    """Lay out ``parts`` left→right; insert ⊕ after indices in ``adds`` with skip arcs."""
    nodes: list = []
    plus_nodes = []
    for i, p in enumerate(parts):
        nodes.append(p)
        if i in adds:
            pn = plus_node(color)
            nodes.append(pn)
            plus_nodes.append(pn)
    row = VGroup(*nodes).arrange(RIGHT, buff=buff)
    arrows = chain(nodes)
    skips = VGroup()
    start_x = nodes[0].get_left() + LEFT * 0.35
    prev = start_x
    for pn in plus_nodes:
        top = max(n.get_top()[1] for n in nodes) + arc_h * 0.52
        p0 = prev
        pts = [p0, [p0[0], top, 0], [pn.get_center()[0], top, 0], pn.get_top()]
        skip = polyline(pts).set_stroke(color, 2.6)
        tip = Arrow(pn.get_top() + UP * 0.25, pn.get_top(), buff=0, color=color, stroke_width=2.6,
                    tip_length=0.13)
        skips.add(VGroup(skip, tip))
        prev = pn.get_right() + RIGHT * buff * 0.5
    return VGroup(row, arrows), skips, nodes


def transformer_block(
    hidden: int,
    heads: int,
    mlp: int,
    color: str,
    layer_scale: bool = False,
    width: float = 1.9,
) -> tuple[VGroup, VGroup, list]:
    ln1 = Box("LayerNorm", None, color, width * 0.85, 0.8, 17)
    attn = Box("Multi-Head", f"Self-Attn ×{heads}", color, width, 1.0, 18, 15)
    ln2 = Box("LayerNorm", None, color, width * 0.85, 0.8, 17)
    ffn = Box("MLP", f"{hidden}→{mlp}→{hidden}", color, width, 1.0, 18, 15)
    parts: list = [ln1, attn]
    if layer_scale:
        parts.append(Box("LayerScale", "× γ", C_FLOW, width * 0.85, 0.8, 16, 14))
    parts += [ln2, ffn]
    if layer_scale:
        parts.append(Box("LayerScale", "× γ", C_FLOW, width * 0.85, 0.8, 16, 14))
    adds = [2, 5] if layer_scale else [1, 3]
    return residual_row(parts, adds, buff=0.28)


def slab_dims(side: int, ch: int, max_side: int = 224) -> tuple[float, float]:
    h = 0.52 + 2.75 * math.log2(side / 7 + 1) / math.log2(max_side / 7 + 1)
    depth = max(0.18, 0.22 * math.log2(max(ch, 2)) - 0.52)
    return h, depth


def feature_slab(
    st: dict[str, Any] | None,
    color: str,
    label: str | None = None,
    sub: str | None = None,
    side: int | None = None,
    ch: int | None = None,
    max_side: int = 224,
    label_size: float = 18,
) -> Slab:
    if st is not None:
        side, ch = hw(st), channels(st)
        sub = sub if sub is not None else shape_text(st)
    h, depth = slab_dims(side, ch, max_side)
    return Slab(h, depth, color, label=label, sub=sub, label_size=label_size)


def slab_row(slabs: Sequence[Slab], buff: float = 0.45, max_w: float = 12.6, max_h: float = 4.6) -> VGroup:
    row = VGroup(*slabs).arrange(RIGHT, buff=buff, aligned_edge=DOWN)
    for s in slabs:
        s.shift(UP * (slabs[0].body.get_center()[1] - s.body.get_center()[1]))
    row.scale_to_fit_width(max_w)
    fit(row, max_h=max_h)
    return row


def slab_arrows(slabs: Sequence[Slab], color: str = C_SUB) -> VGroup:
    return VGroup(*[
        Arrow(a.body.get_right(), b.body.get_left(), buff=0.06, color=color, stroke_width=2.4, tip_length=0.13)
        for a, b in zip(slabs[:-1], slabs[1:])
    ])


def slab_path(slabs: Sequence[Slab]) -> VMobject:
    pts = [slabs[0].body.get_left()] + [s.body.get_center() for s in slabs] + [slabs[-1].body.get_right()]
    return polyline(pts)


def input_slab(size: int, color: str = C_INPUT) -> Slab:
    return feature_slab(None, color, "입력", f"{size}×{size}×3", side=size, ch=3, max_side=max(size, 224))


# ------------------------------------------------------------------ real image pass data
SAMPLE_ORDER = (("pothole", "포트홀", C_POTHOLE), ("normal", "정상", C_NORMAL))
CLASS_KO = {"pothole": "포트홀", "normal": "정상"}


def load_activations(key: str) -> dict[str, Any]:
    path = ACT_DIR / key / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run `python visualizations/extract_activations.py` in the training "
            f"environment first (needs runs/<run_id>/best.pth and images/)."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def act_image(key: str, sample: str, name: str, height: float, pixelated: bool = True) -> ImageMobject:
    img = ImageMobject(str(ACT_DIR / key / sample / f"{name}.png"))
    if pixelated:
        img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    img.scale_to_fit_height(height)
    if img.width > height * 1.6:
        img.scale_to_fit_width(height * 1.6)
    return img


def prob_bars(probs: dict[str, float], width: float = 1.9) -> AnimatedProbBars:
    """Return an AnimatedProbBars widget (call ``bars.grow_anims()`` to animate)."""
    return AnimatedProbBars(probs, width=width, font=FONT)


# ------------------------------------------------------------------ base scene
class ArchScene(Scene):
    """Base scene with dark-studio HUD, kinetic intro, decompose-reassemble real_pass, and dynamic ending."""

    ARCH_KEY = ""
    TITLE = ""
    SUBTITLE = ""
    FAMILY_TAG = "ROADCLS ARCHITECTURE"

    def setup(self) -> None:
        self.camera.background_color = BG
        self.data = load_arch(self.ARCH_KEY) if self.ARCH_KEY else None
        self._hud: list = []
        self._section = None
        self._caption = None

    # -------------------------------------------------- framing
    def intro(self) -> VGroup:
        tag = pill(self.FAMILY_TAG, C_CYAN, size=14)
        title = fit(T(self.TITLE, 54, C_TEXT, weight="BOLD"), FRAME_W - 1.2)
        rule = Line(LEFT * 3.2, RIGHT * 3.2, stroke_color=C_TRAIN, stroke_width=3.5)
        sub = fit(T(self.SUBTITLE, 23, C_SUB), FRAME_W - 1.4)
        g = VGroup(tag, title, rule, sub).arrange(DOWN, buff=0.28)
        self.play(
            FadeIn(tag, shift=DOWN * 0.2),
            Write(title, run_time=0.95),
            Create(rule, run_time=0.7),
        )
        self.play(FadeIn(sub, shift=UP * 0.18), run_time=0.55)
        if self.data:
            p = self.data["params"]
            m = self.data["metrics"]
            quick = pill(
                f"{fmt_params(p['total'])} params  ·  {self.data['image_size']}px  ·  Test F1 {fmt_f1(m['test_f1'])}",
                C_NOTE, size=15,
            ).next_to(g, DOWN, buff=0.35)
            self.play(FadeIn(quick, shift=UP * 0.15), run_time=0.45)
        else:
            quick = None
        self.wait(0.85)

        header = fit(T(self.TITLE, 25, C_TEXT, weight="BOLD"), 5.6).to_corner(UL, buff=0.32)
        hud_line = Line(
            [-FRAME_W / 2 + 0.3, 3.08, 0],
            [FRAME_W / 2 - 0.3, 3.08, 0],
            stroke_color=C_BORDER,
            stroke_width=1.4,
        )
        fades = [FadeOut(tag), FadeOut(rule), FadeOut(sub)]
        if quick is not None:
            fades.append(FadeOut(quick))
        self.play(
            *fades,
            title.animate.become(header),
            Create(hud_line),
            run_time=0.75,
            rate_func=rate_functions.smooth,
        )
        self.header = title
        self.hud_line = hud_line
        self._hud = [self.header, self.hud_line]
        self.add_legend()
        return g

    def add_legend(self) -> None:
        items = [(C_TRAIN, "학습"), (C_FROZEN, "동결"), (C_HEAD, "공통 헤드")]
        chips = VGroup()
        for color, label in items:
            sq = RoundedRectangle(corner_radius=0.04, width=0.2, height=0.2,
                                  fill_color=color, fill_opacity=0.9, stroke_width=0)
            chips.add(VGroup(sq, T(label, 14, C_SUB).next_to(sq, RIGHT, buff=0.07)))
        chips.arrange(RIGHT, buff=0.28).to_corner(UR, buff=0.34)
        self.legend = chips
        self._hud.append(self.legend)
        self.play(FadeIn(chips, shift=LEFT * 0.15), run_time=0.4)

    def clear_stage(self, keep_section: bool = False, run_time: float = 0.45) -> None:
        """Fade out everything except top HUD (and optionally the current section badge)."""
        keep = set(self._hud)
        if keep_section and self._section is not None:
            keep.add(self._section)
        else:
            self._section = None
        self._caption = None
        gone = [m for m in self.mobjects if m not in keep]
        if gone:
            self.play(*[FadeOut(m) for m in gone], run_time=run_time)

    def section(self, text: str) -> VGroup:
        """Section badge anchored right under the HUD bar on the left."""
        badge = pill(text, C_NOTE, size=17, bg=C_PANEL, pad_x=0.2, pad_y=0.08)
        fit(badge, 12.8)
        badge.next_to(self.hud_line, DOWN, aligned_edge=LEFT, buff=0.14)
        old = self._section
        if old is not None:
            self.play(FadeOut(old, shift=UP * 0.1, run_time=0.25),
                      FadeIn(badge, shift=RIGHT * 0.15, run_time=0.35))
        else:
            self.play(FadeIn(badge, shift=RIGHT * 0.15), run_time=0.35)
        self._section = badge
        return badge

    def caption(self, text: str, size: float = 18, wait: float = 0.0) -> VGroup:
        """Sleek dark-pill bottom caption bar (never overlaps stage content)."""
        txt = fit(T(text, size, C_TEXT), FRAME_W - 1.3)
        bg = RoundedRectangle(
            corner_radius=0.14,
            width=min(FRAME_W - 0.6, txt.width + 0.55),
            height=txt.height + 0.24,
            stroke_color=C_BORDER,
            stroke_width=1.4,
            fill_color=C_PANEL,
            fill_opacity=0.92,
        )
        bar = VGroup(bg, txt.move_to(bg)).to_edge(DOWN, buff=0.2)
        bar.set_z_index(20)
        old = self._caption
        anims = [FadeIn(bar, shift=UP * 0.1, run_time=0.32)]
        if old is not None:
            anims.insert(0, FadeOut(old, run_time=0.22))
        self.play(*anims)
        self._caption = bar
        if wait:
            self.wait(wait)
        return bar

    def clear_caption(self) -> None:
        old = self._caption
        if old is not None:
            self.play(FadeOut(old), run_time=0.25)
            self._caption = None

    def stage_color(self) -> str:
        p = self.data["params"]
        return C_TRAIN if p["trainable"] - self.data["head"]["trainable_params"] > 0 else C_FROZEN

    # -------------------------------------------------- common head & ending
    def common_head(self, feature_dim: int, compact: bool = False) -> VGroup:
        w, h, ts, ss = (1.35, 0.62, 15, 12) if compact else (2.15, 0.86, 20, 16)
        ln = Box("LayerNorm", f"{feature_dim}", C_HEAD, w, h, ts, ss)
        dp = Box("Dropout", "p=0.1", C_HEAD, w, h, ts, ss)
        out = self.data["head"]["out"][0] if self.data else 2
        lin = Box("Linear", f"{feature_dim}→{out}", C_HEAD, w, h, ts, ss)
        head = VGroup(ln, dp, lin).arrange(DOWN, buff=0.18)
        frame = SurroundingRectangle(head, color=C_HEAD, buff=0.14, corner_radius=0.12, stroke_width=1.8)
        title = pill("CommonHead", C_HEAD, size=12 if compact else 15).next_to(frame, UP, buff=0.08)
        arrows = VGroup(arrow(ln, dp, C_HEAD, direction="down"), arrow(dp, lin, C_HEAD, direction="down"))
        g = VGroup(frame, title, head, arrows)
        g.head_in = frame
        g.layers = head
        return g

    def class_outputs(self, anchor, probs: tuple[float, float] | None = None) -> VGroup:
        normal = Box("정상", "Normal", C_NORMAL, 1.75, 0.8, 22, 13, fill_opacity=0.28)
        pothole = Box("포트홀", "Pothole", C_POTHOLE, 1.75, 0.8, 22, 13, fill_opacity=0.28)
        g = VGroup(normal, pothole).arrange(DOWN, buff=0.45).next_to(anchor, RIGHT, buff=1.15)
        arrows = VGroup(
            Arrow(anchor.get_right(), normal.get_left(), buff=0.08, color=C_NORMAL, stroke_width=2.4, tip_length=0.14),
            Arrow(anchor.get_right(), pothole.get_left(), buff=0.08, color=C_POTHOLE, stroke_width=2.4, tip_length=0.14),
        )
        softmax = pill("Softmax", C_SUB, size=13).next_to(g, DOWN, buff=0.18)
        return VGroup(arrows, softmax, g)

    def stats_cards(self) -> VGroup:
        d = self.data
        p = d["params"]
        m = d["metrics"]
        trainable = "전체 학습" if p["trainable"] == p["total"] else f"학습 {fmt_params(p['trainable'])}"
        items = [
            ("파라미터", f"{fmt_params(p['total'])} ({trainable})", C_TRAIN),
            ("입력 해상도", f"{d['image_size']}×{d['image_size']}×3", C_INPUT),
            ("Test F1", fmt_f1(m["test_f1"]), C_FLOW),
        ]
        if m.get("infer_ms_per_img"):
            items.append(("추론 속도", f"{m['infer_ms_per_img']:.2f} ms/img", C_POOL))
        cards = VGroup(*[
            Box(val, lbl, col, width=2.85, height=0.82, title_size=19, sub_size=13, fill_opacity=0.14)
            for lbl, val, col in items
        ]).arrange(RIGHT, buff=0.25)
        fit(cards, FRAME_W - 0.9)
        return cards

    def stats_line(self) -> Text:
        d = self.data
        p = d["params"]
        m = d["metrics"]
        trainable = "전체 학습" if p["trainable"] == p["total"] else f"학습 {fmt_params(p['trainable'])}"
        txt = (
            f"파라미터 {fmt_params(p['total'])} ({trainable})  ·  입력 {d['image_size']}×{d['image_size']}  ·  "
            f"Test F1 {fmt_f1(m['test_f1'])}  ·  {m['infer_ms_per_img']:.2f} ms/img"
            if m.get("infer_ms_per_img")
            else f"파라미터 {fmt_params(p['total'])}  ·  Test F1 {fmt_f1(m['test_f1'])}"
        )
        return fit(T(txt, 20, C_TEXT), FRAME_W - 1)

    def ending(self, feature_text: str, feature_dim: int) -> None:
        """Feature barcode vector → CommonHead → Softmax classes + metric cards."""
        self.clear_stage(keep_section=False, run_time=0.5)
        self.section("분류 단계: 모든 모델 공통 헤드 (CommonHead)")

        feat_box = Box("특징 벡터", f"{feature_text} → {feature_dim}D", C_POOL, 3.2, 1.0, 20, 15)
        barcode = vector_barcode(18, width=2.9, height=0.38, color=C_POOL)
        feat_grp = VGroup(feat_box, barcode).arrange(DOWN, buff=0.18).move_to(LEFT * 4.35 + UP * 0.25)

        head = self.common_head(feature_dim).move_to(RIGHT * 0.1 + UP * 0.2)
        outs = self.class_outputs(head.head_in)
        a1 = arrow(feat_box, head.head_in, C_POOL)

        self.play(FadeIn(feat_box, shift=RIGHT * 0.25), Create(barcode), run_time=0.7)
        self.play(GrowArrow(a1), FadeIn(head, shift=UP * 0.15), run_time=0.8)
        self.play(LaggedStart(Create(outs[0]), FadeIn(outs[2]), FadeIn(outs[1]), lag_ratio=0.2), run_time=0.7)

        p_norm = polyline([
            feat_box.get_center(), head.head_in.get_left(),
            head.layers[0].get_center(), head.layers[2].get_center(), outs[2][0].get_center(),
        ])
        p_pot = polyline([
            feat_box.get_center(), head.head_in.get_left(),
            head.layers[0].get_center(), head.layers[2].get_center(), outs[2][1].get_center(),
        ])
        self.play(
            neon_pulse(p_norm, C_NORMAL, run_time=1.35),
            neon_pulse(p_pot, C_POTHOLE, run_time=1.35),
        )
        cards = self.stats_cards().to_edge(DOWN, buff=0.28)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in cards], lag_ratio=0.12), run_time=0.85)
        self.wait(2.2)

    # -------------------------------------------------- real image decompose-transform-reassemble pass
    def real_pass(
        self,
        stage_ids: Sequence[str],
        titles: Sequence[str] | None = None,
        mode: str = "conv",
        op_labels: Sequence[str] | None = None,
        skip_pairs: Sequence[tuple[int, int]] | None = None,
    ) -> None:
        """Show real pothole & normal road photos passing through trained weights with
        architecture-specific decomposition → transformation → reassembly overlays.

        ``mode`` selects the visual transition operator between stages:
        ``"conv"``, ``"residual"``, ``"tokens"``, ``"mixer"``, ``"window"``,
        ``"unet"``, ``"aspp"``, ``"pyramid"``.
        """
        key = self.ARCH_KEY
        acts = load_activations(key)
        arch = self.data
        self.clear_stage(keep_section=False, run_time=0.45)

        mode_title = {
            "conv": "실제 이미지 통과: 합성곱 필터 분해 → 풀링 압축 → 분류",
            "residual": "실제 이미지 통과: Bottleneck 변환 + Skip 잔차 합산 → 분류",
            "tokens": "실제 이미지 통과: 패치 분해 → Attention 재조립 → 분류",
            "mixer": "실제 이미지 통과: 패치 분해 → Token/Channel 교차 혼합 → 분류",
            "window": "실제 이미지 통과: 윈도우 분할/이동 → Patch Merging → 분류",
            "unet": "실제 이미지 통과: 인코더 압축 → Skip 결합 디코더 복원 → 분류",
            "aspp": "실제 이미지 통과: Dilated 특징 → 다중 스케일 ASPP 결합 → 분류",
            "pyramid": "실제 이미지 통과: Backbone → FPN/PAN 다중 스케일 융합 → 분류",
        }.get(mode, "실제 이미지 통과: 학습된 가중치의 단계별 분해·재조립")
        self.section(mode_title)

        tile = 1.32
        titles_list = list(titles) if titles else [stage(arch, sid)["label"] for sid in stage_ids]
        default_ops = {
            "conv": ["Conv+Pool"] * len(stage_ids),
            "residual": ["F(x)+x"] * len(stage_ids),
            "tokens": ["Patch"] + ["Attn+MLP"] * max(0, len(stage_ids) - 1),
            "mixer": ["Patch"] + ["Tok/Ch"] * max(0, len(stage_ids) - 1),
            "window": ["Embed"] + ["W/SW+Mrg"] * max(0, len(stage_ids) - 1),
            "unet": ["Down"] * max(1, len(stage_ids) // 2) + ["Up+Skip"] * (len(stage_ids) - max(1, len(stage_ids) // 2)),
            "aspp": ["Conv", "Conv", "Dilated", "ASPP×5", "Refine"][:len(stage_ids)],
            "pyramid": ["Stem", "Down", "FPN→P3", "PAN→P4", "PAN→P5"][:len(stage_ids)],
        }.get(mode, [""] * len(stage_ids))
        ops = list(op_labels) if op_labels is not None else default_ops
        while len(ops) < len(stage_ids):
            ops.append("")

        rows = []
        for sample, ko, color in SAMPLE_ORDER:
            info = acts["samples"][sample]
            tag = pill(f"정답: {ko}", color, size=14, pad_x=0.14, pad_y=0.07)
            inp = act_image(key, sample, "input", tile, pixelated=False)
            maps = [act_image(key, sample, sid, tile, pixelated=True) for sid in stage_ids]
            frames = [SurroundingRectangle(m, color=color if i == 0 else C_TRAIN, buff=0.01, stroke_width=1.8)
                      for i, m in enumerate([inp] + maps)]
            bars = AnimatedProbBars(info["probs"], width=1.95, bar_h=0.26, font=FONT)
            pred = info["pred"]
            ok = pred == sample
            verdict = pill(
                ("정답 · " if ok else "오분류 → ") + CLASS_KO.get(pred, pred),
                C_NORMAL if ok else C_REMOVED,
                size=13,
                pad_x=0.14,
                pad_y=0.05,
            )
            out = VGroup(bars, verdict).arrange(DOWN, buff=0.12)
            items = [tag, inp] + maps + [out]
            rows.append({
                "sample": sample, "color": color, "tag": tag, "inp": inp, "maps": maps,
                "frames": frames, "bars": bars, "verdict": verdict, "out": out, "items": items,
            })

        # Compute clean horizontal layout across FRAME_W
        gap = 0.50
        widths = [1.22, tile] + [max(m.width, tile) for m in rows[0]["maps"]] + [2.7]
        total = sum(widths) + gap * (len(widths) - 1)
        scale = min(1.0, 13.5 / total)
        x0 = -total * scale / 2
        ys = [0.78, -1.52]
        for row, y in zip(rows, ys):
            x = x0
            for item, w in zip(row["items"], widths):
                if scale < 1:
                    item.scale(scale)
                item.move_to([x + w * scale / 2, y, 0])
                x += (w + gap) * scale
            for i, (fr, m) in enumerate(zip(row["frames"], [row["inp"]] + row["maps"])):
                c = row["color"] if i == 0 else C_TRAIN
                fr.become(SurroundingRectangle(m, color=c, buff=0.01, stroke_width=1.8))

        # Column headers above top row
        heads = [T("실제 입력", 14, C_INPUT, weight="BOLD").next_to(rows[0]["inp"], UP, buff=0.14)]
        for sid, t_str, m in zip(stage_ids, titles_list, rows[0]["maps"]):
            st = stage(arch, sid)
            hdr = VGroup(
                T(t_str, 13, C_TEXT, weight="BOLD"),
                T(shape_text(st), 11, C_SUB),
            ).arrange(DOWN, buff=0.02).next_to(m, UP, buff=0.12)
            heads.append(hdr)
        heads.append(T("CommonHead 출력", 13, C_HEAD, weight="BOLD").next_to(rows[0]["out"], UP, buff=0.14))
        for h in heads:
            fit(h, tile * scale + 0.35)
        self.play(LaggedStart(*[FadeIn(h, shift=DOWN * 0.1) for h in heads], lag_ratio=0.06), run_time=0.5)

        # Row 0 (Pothole): interactive decompose -> transform -> reassemble step-by-step
        row0 = rows[0]
        r0_imgs = [row0["inp"]] + row0["maps"]
        r0_arrows = [
            build_stage_spotlight_arrow(a, b, color=C_FLOW, op_label=op, font=FONT)
            for a, b, op in zip(r0_imgs[:-1], r0_imgs[1:], ops)
        ]
        r0_out_arr = build_stage_spotlight_arrow(r0_imgs[-1], row0["out"], color=C_HEAD, op_label="Head", font=FONT)

        self.play(FadeIn(row0["tag"], shift=RIGHT * 0.15), FadeIn(row0["inp"]), Create(row0["frames"][0]), run_time=0.45)

        overlays_cleanup: list = []
        for idx in range(len(row0["maps"])):
            src = r0_imgs[idx]
            dst = r0_imgs[idx + 1]
            fr_dst = row0["frames"][idx + 1]
            arr_grp = r0_arrows[idx]
            wire = Line(src.get_right(), dst.get_left())

            if mode == "conv":
                k_sq = conv_kernel_step_overlay(src, 4, 1, 1, k_size=2, color=C_FLOW)
                rays = receptive_field_rays(k_sq, dst.get_center(), color=C_FLOW, stroke_width=1.4, opacity=0.65)
                self.play(Create(k_sq, run_time=0.22), Create(rays, run_time=0.25))
                self.play(
                    FadeIn(arr_grp, run_time=0.2),
                    FadeIn(dst, scale=0.88, run_time=0.32),
                    Create(fr_dst, run_time=0.28),
                    neon_pulse(wire, C_FLOW, run_time=0.45),
                )
                self.play(FadeOut(k_sq, run_time=0.15), FadeOut(rays, run_time=0.15))
            elif mode == "residual":
                k_sq = conv_kernel_step_overlay(src, 4, 1, 1, k_size=2, color=C_TRAIN)
                skip_arc = CurvedArrow(src.get_top() + UP * 0.04, dst.get_top() + UP * 0.04,
                                       angle=-0.55, color=C_SKIP, stroke_width=2.2, tip_length=0.11)
                self.play(Create(k_sq, run_time=0.18), Create(skip_arc, run_time=0.28))
                self.play(
                    FadeIn(arr_grp, run_time=0.18),
                    FadeIn(dst, scale=0.9, run_time=0.3),
                    Create(fr_dst, run_time=0.25),
                    neon_pulse(wire, C_TRAIN, run_time=0.42),
                    neon_pulse(skip_arc, C_SKIP, run_time=0.42),
                )
                self.play(FadeOut(k_sq, run_time=0.14), FadeOut(skip_arc, run_time=0.18))
            elif mode == "tokens":
                if idx == 0:
                    pg = patch_grid(4, src.width, C_FLOW, 1.1).move_to(src)
                    self.play(Create(pg, run_time=0.35))
                    self.play(
                        FadeIn(arr_grp, run_time=0.2),
                        FadeIn(dst, scale=0.9, run_time=0.35),
                        Create(fr_dst, run_time=0.25),
                        neon_pulse(wire, C_FLOW, run_time=0.45),
                    )
                    self.play(FadeOut(pg, run_time=0.18))
                else:
                    arcs = VGroup(
                        CurvedArrow(src.get_top() + LEFT * 0.25, src.get_top() + RIGHT * 0.25,
                                    angle=-0.7, color=C_CYAN, stroke_width=1.8, tip_length=0.09),
                        CurvedArrow(src.get_bottom() + LEFT * 0.2, src.get_bottom() + RIGHT * 0.2,
                                    angle=0.7, color=C_FLOW, stroke_width=1.8, tip_length=0.09),
                    )
                    self.play(Create(arcs, run_time=0.25))
                    self.play(
                        FadeIn(arr_grp, run_time=0.18),
                        FadeIn(dst, scale=0.92, run_time=0.32),
                        Create(fr_dst, run_time=0.25),
                        neon_pulse(wire, C_CYAN, run_time=0.42),
                    )
                    self.play(FadeOut(arcs, run_time=0.15))
            elif mode == "mixer":
                vbar = Rectangle(width=src.width * 0.22, height=src.height, stroke_color=C_CYAN,
                                 stroke_width=2.2, fill_color=C_CYAN, fill_opacity=0.22).move_to(src.get_left() + RIGHT * src.width * 0.2)
                hbar = Rectangle(width=src.width, height=src.height * 0.22, stroke_color=C_PINK,
                                 stroke_width=2.2, fill_color=C_PINK, fill_opacity=0.22).move_to(src.get_top() + DOWN * src.height * 0.2)
                self.play(FadeIn(vbar, run_time=0.14), vbar.animate(run_time=0.26).move_to(src.get_right() + LEFT * src.width * 0.2))
                self.play(FadeOut(vbar, run_time=0.1), FadeIn(hbar, run_time=0.12),
                          hbar.animate(run_time=0.24).move_to(src.get_bottom() + UP * src.height * 0.2))
                self.play(
                    FadeOut(hbar, run_time=0.12),
                    FadeIn(arr_grp, run_time=0.18),
                    FadeIn(dst, scale=0.92, run_time=0.3),
                    Create(fr_dst, run_time=0.25),
                    neon_pulse(wire, C_PINK, run_time=0.4),
                )
            elif mode == "window":
                wgrid = patch_grid(2, src.width, C_FLOW, 2.0).move_to(src)
                shifted = patch_grid(2, src.width * 0.86, C_SKIP, 2.0).move_to(src)
                self.play(Create(wgrid, run_time=0.24))
                self.play(Transform(wgrid, shifted, run_time=0.26))
                self.play(
                    FadeOut(wgrid, run_time=0.14),
                    FadeIn(arr_grp, run_time=0.18),
                    FadeIn(dst, scale=0.9, run_time=0.32),
                    Create(fr_dst, run_time=0.25),
                    neon_pulse(wire, C_SKIP, run_time=0.42),
                )
            elif mode == "aspp":
                ring = atrous_kernel_overlay(src.get_center(), step=src.width * 0.14, rate=2 if idx >= 2 else 1,
                                             color=C_CYAN if idx >= 2 else C_FLOW, dot_r=0.04)
                self.play(Create(ring, run_time=0.28))
                self.play(
                    FadeOut(ring, run_time=0.16),
                    FadeIn(arr_grp, run_time=0.18),
                    FadeIn(dst, scale=0.9, run_time=0.32),
                    Create(fr_dst, run_time=0.25),
                    neon_pulse(wire, C_CYAN, run_time=0.42),
                )
            elif mode in ("unet", "pyramid"):
                self.play(
                    FadeIn(arr_grp, run_time=0.18),
                    FadeIn(dst, scale=0.9, run_time=0.32),
                    Create(fr_dst, run_time=0.25),
                    neon_pulse(wire, C_FLOW, run_time=0.42),
                )
                # Highlight skip/FPN bridge if configured
                pairs = skip_pairs or ([(1, 5), (2, 4)] if mode == "unet" else [(1, 3), (2, 4)])
                for src_i, dst_i in pairs:
                    if dst_i == idx + 1 and 0 <= src_i < len(r0_imgs):
                        bridge = CurvedArrow(
                            r0_imgs[src_i].get_bottom() + DOWN * 0.04,
                            dst.get_bottom() + DOWN * 0.04,
                            angle=0.42,
                            color=C_SKIP,
                            stroke_width=2.4,
                            tip_length=0.12,
                        )
                        self.play(Create(bridge, run_time=0.3), neon_pulse(bridge, C_SKIP, run_time=0.5))
                        overlays_cleanup.append(bridge)
            else:
                self.play(
                    FadeIn(arr_grp, run_time=0.2),
                    FadeIn(dst, scale=0.9, run_time=0.3),
                    Create(fr_dst, run_time=0.25),
                    neon_pulse(wire, C_FLOW, run_time=0.4),
                )

        self.play(FadeIn(r0_out_arr, run_time=0.25), FadeIn(row0["bars"], run_time=0.3))
        self.play(row0["bars"].grow_anims(run_time=0.8), FadeIn(row0["verdict"], scale=0.85, run_time=0.5))
        if overlays_cleanup:
            self.play(*[FadeOut(o) for o in overlays_cleanup], run_time=0.3)

        # Row 1 (Normal): fast synchronized wave contrast
        row1 = rows[1]
        r1_imgs = [row1["inp"]] + row1["maps"]
        r1_arrows = VGroup(*[
            Arrow(a.get_right(), b.get_left(), buff=0.04, color=C_SUB, stroke_width=2.0,
                  tip_length=0.1, max_tip_length_to_length_ratio=0.5)
            for a, b in zip(r1_imgs[:-1], r1_imgs[1:])
        ])
        r1_out_arr = Arrow(r1_imgs[-1].get_right(), row1["out"].get_left(), buff=0.04, color=C_HEAD,
                           stroke_width=2.2, tip_length=0.1)

        self.play(FadeIn(row1["tag"], shift=RIGHT * 0.15), FadeIn(row1["inp"]), Create(row1["frames"][0]), run_time=0.38)
        self.play(
            LaggedStart(*[
                AnimationGroup(GrowArrow(a), FadeIn(m, scale=0.9), Create(fr))
                for m, fr, a in zip(row1["maps"], row1["frames"][1:], r1_arrows)
            ], lag_ratio=0.18),
            run_time=1.35,
        )
        r1_path = polyline([m.get_center() for m in r1_imgs] + [row1["out"].get_left()])
        self.play(
            GrowArrow(r1_out_arr, run_time=0.3),
            FadeIn(row1["bars"], run_time=0.25),
            neon_pulse(r1_path, C_NORMAL, run_time=0.95),
        )
        self.play(row1["bars"].grow_anims(run_time=0.8), FadeIn(row1["verdict"], scale=0.85, run_time=0.5))

        note_txt = (
            "색: 단계별 독립 정규화 · CNN 특징맵 = 채널 L2 노름 · 토큰 = 패치 PCA-1 · 벡터 = 값 격자"
        )
        self.caption(note_txt, size=14)
        parts = []
        for sample, _, _ in SAMPLE_ORDER:
            info = acts["samples"][sample]
            att = info.get("attribution")
            parts.append(
                f"images/{info['image']}"
                + (" (직접 촬영)" if not att else
                   f" ({att.get('title')} · {att.get('author')} · {att.get('license')} · {att.get('source')}, 리사이즈)")
            )
        credit = fit(T("사진: " + " / ".join(parts), 11, C_SUB), FRAME_W - 0.5)
        credit.to_corner(DR, buff=0.06)
        self.play(FadeIn(credit), run_time=0.25)
        self.wait(2.4)
