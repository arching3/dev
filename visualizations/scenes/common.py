"""Shared Manim building blocks for the RoadCls architecture videos.

Every number shown on screen (tensor shapes, parameter counts, trainable ranges, F1) is read
from ``visualizations/arch/<experiment_key>.json`` produced by ``extract_arch.py``.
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
    AnimationGroup, Arrow, Create, CurvedArrow, Dot, FadeIn, FadeOut, GrowArrow, Line,
    MoveAlongPath, Polygon, Rectangle, RoundedRectangle, Scene, Square, SurroundingRectangle,
    Text, VGroup, VMobject, Write, Cross, LaggedStart, Succession, rate_functions,
)

ARCH_DIR = Path(__file__).resolve().parents[1] / "arch"


def _pick_font() -> str:
    wanted = os.environ.get("ROADCLS_MANIM_FONT")
    available = set(manimpango.list_fonts())
    for name in ([wanted] if wanted else []) + ["Pretendard", "Malgun Gothic", "Noto Sans KR",
                                                   "NanumGothic", "Apple SD Gothic Neo"]:
        if name and name in available:
            return name
    return wanted or "Sans"


FONT = _pick_font()

# ------------------------------------------------------------------ palette
BG = "#0f1117"
C_TEXT = "#f3f4f6"
C_SUB = "#9ca3af"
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


# ------------------------------------------------------------------ shapes
class Box(VGroup):
    """Rounded block with a title and an optional sub line (shape, repeat count...)."""

    def __init__(self, title: str, sub: str | None = None, color: str = C_TRAIN, width: float = 1.6,
                 height: float = 0.9, title_size: float = 20, sub_size: float = 16, fill_opacity: float = 0.25,
                 dashed: bool = False, **kw) -> None:
        super().__init__(**kw)
        self.rect = RoundedRectangle(corner_radius=0.12, width=width, height=height, stroke_color=color,
                                     stroke_width=2.5, fill_color=color, fill_opacity=fill_opacity)
        if dashed:
            from manim import DashedVMobject
            self.rect = DashedVMobject(self.rect, num_dashes=28)
        self.title = fit(T(title, title_size, weight="BOLD"), width - 0.15)
        parts = [self.title]
        if sub:
            self.sub = fit(T(sub, sub_size, C_SUB), width - 0.15)
            parts.append(self.sub)
        label = VGroup(*parts).arrange(DOWN, buff=0.08)
        fit(label, width - 0.15, height - 0.1)
        label.move_to(self.rect)
        self.add(self.rect, label)


class Slab(VGroup):
    """Pseudo-3D feature-map prism: front face height ∝ spatial size, depth ∝ channels."""

    def __init__(self, h: float, depth: float, color: str = C_TRAIN, thickness: float = 0.3,
                 label: str | None = None, sub: str | None = None, label_size: float = 16, **kw) -> None:
        super().__init__(**kw)
        dx, dy = depth * 0.55, depth * 0.35
        front = Rectangle(width=thickness, height=h, stroke_color=color, stroke_width=2,
                          fill_color=color, fill_opacity=0.55)
        tl, tr = front.get_corner(UL), front.get_corner(UR)
        br = front.get_corner(DR)
        off = RIGHT * dx + UP * dy
        top = Polygon(tl, tr, tr + off, tl + off, stroke_color=color, stroke_width=2,
                      fill_color=color, fill_opacity=0.35)
        side = Polygon(tr, br, br + off, tr + off, stroke_color=color, stroke_width=2,
                       fill_color=color, fill_opacity=0.2)
        self.body = VGroup(side, top, front)
        self.add(self.body)
        texts = []
        if label:
            texts.append(T(label, label_size, weight="BOLD"))
        if sub:
            texts.append(T(sub, label_size - 2, C_SUB))
        if texts:
            self.caption = VGroup(*texts).arrange(DOWN, buff=0.05).next_to(self.body, DOWN, buff=0.12)
            self.add(self.caption)


def road_image(side: float = 1.6, label: str | None = "입력 이미지") -> VGroup:
    """Stylised road photo with a pothole (illustration, not a dataset sample)."""
    sq = Square(side, stroke_color=C_INPUT, stroke_width=3, fill_color="#374151", fill_opacity=1)
    lane = Rectangle(width=side * 0.06, height=side * 0.9, fill_color="#e5e7eb", fill_opacity=0.8,
                     stroke_width=0).move_to(sq).shift(LEFT * side * 0.25)
    from manim import Ellipse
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


def token_column(n_show: int, color: str, cell: float = 0.26, first_color: str | None = None,
                 ellipsis: bool = True) -> VGroup:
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
    """Vertical ellipsis drawn with dots (font-independent)."""
    return VGroup(*[Dot(radius=r, color=color) for _ in range(3)]).arrange(DOWN, buff=gap)


def hdots(color: str = C_SUB, r: float = 0.035, gap: float = 0.09) -> VGroup:
    return VGroup(*[Dot(radius=r, color=color) for _ in range(3)]).arrange(RIGHT, buff=gap)


def arrow(a, b, color: str = C_SUB, buff: float = 0.08, stroke: float = 3, direction=None) -> Arrow:
    if direction is None:
        start, end = a.get_right(), b.get_left()
    elif direction == "down":
        start, end = a.get_bottom(), b.get_top()
    elif direction == "up":
        start, end = a.get_top(), b.get_bottom()
    else:
        start, end = a.get_left(), b.get_right()
    return Arrow(start, end, buff=buff, color=color, stroke_width=stroke,
                 max_tip_length_to_length_ratio=0.18, tip_length=0.16)


def chain(mobs: Sequence, color: str = C_SUB) -> VGroup:
    return VGroup(*[arrow(a, b, color) for a, b in zip(mobs[:-1], mobs[1:])])


def polyline(points: Iterable) -> VMobject:
    path = VMobject()
    path.set_points_as_corners([p for p in points])
    return path


def flow_dot(path: VMobject, run_time: float = 1.6, color: str = C_FLOW) -> Succession:
    dot = Dot(radius=0.09, color=color).move_to(path.get_start())
    dot.set_z_index(10)
    return Succession(FadeIn(dot, run_time=0.1),
                      MoveAlongPath(dot, path, run_time=run_time, rate_func=rate_functions.linear),
                      FadeOut(dot, run_time=0.1))


def through(mobs: Sequence) -> VMobject:
    """Path through the centers of a sequence of mobjects (left→right)."""
    pts = [mobs[0].get_left()] + [m.get_center() for m in mobs] + [mobs[-1].get_right()]
    return polyline(pts)


def removed_tag(text: str, width: float = 2.6) -> VGroup:
    box = Box(text, "프로젝트에서 제거", C_REMOVED, width=width, height=1.0, title_size=16, sub_size=13,
              fill_opacity=0.08)
    cross = Cross(box.rect, stroke_color=C_REMOVED, stroke_width=4)
    return VGroup(box, cross)


def note(text: str, size: float = 18, color: str = C_NOTE) -> Text:
    return T(text, size, color)


# ------------------------------------------------------------------ base scene
class ArchScene(Scene):  # real_pass() is mixed in below
    """Base scene: title → overview → detail → classification ending with stats."""

    ARCH_KEY = ""
    TITLE = ""
    SUBTITLE = ""

    def setup(self) -> None:
        self.camera.background_color = BG
        self.data = load_arch(self.ARCH_KEY) if self.ARCH_KEY else None

    # -------------------------------------------------- framing
    def intro(self) -> VGroup:
        title = T(self.TITLE, 54, weight="BOLD")
        sub = T(self.SUBTITLE, 26, C_SUB)
        g = VGroup(title, sub).arrange(DOWN, buff=0.3)
        self.play(Write(title), run_time=1.2)
        self.play(FadeIn(sub, shift=UP * 0.2), run_time=0.8)
        self.wait(1.2)
        header = T(self.TITLE, 26, weight="BOLD").to_corner(UL, buff=0.35)
        self.play(FadeOut(sub), title.animate.become(header), run_time=0.9)
        self.header = title
        self.add_legend()
        return g

    def add_legend(self) -> None:
        items = [(C_TRAIN, "학습"), (C_FROZEN, "동결"), (C_HEAD, "공통 헤드")]
        chips = VGroup()
        for color, label in items:
            sq = Square(0.2, fill_color=color, fill_opacity=0.8, stroke_width=0)
            chips.add(VGroup(sq, T(label, 15, C_SUB).next_to(sq, RIGHT, buff=0.08)))
        chips.arrange(RIGHT, buff=0.3).to_corner(UR, buff=0.35)
        self.legend = chips
        self.play(FadeIn(chips), run_time=0.5)

    def section(self, text: str) -> Text:
        """Small section caption below the header; replaces the previous one."""
        cap = T(text, 22, C_NOTE).next_to(self.header, DOWN, aligned_edge=LEFT, buff=0.15)
        old = getattr(self, "_section", None)
        if old is not None:
            self.play(FadeOut(old, run_time=0.3), FadeIn(cap, run_time=0.4))
        else:
            self.play(FadeIn(cap), run_time=0.4)
        self._section = cap
        return cap

    def caption(self, text: str, size: float = 20, wait: float = 0.0) -> Text:
        cap = fit(T(text, size, C_TEXT), FRAME_W - 1).to_edge(DOWN, buff=0.35)
        old = getattr(self, "_caption", None)
        anims = [FadeIn(cap, run_time=0.4)]
        if old is not None:
            anims.insert(0, FadeOut(old, run_time=0.3))
        self.play(*anims)
        self._caption = cap
        if wait:
            self.wait(wait)
        return cap

    def clear_caption(self) -> None:
        old = getattr(self, "_caption", None)
        if old is not None:
            self.play(FadeOut(old), run_time=0.3)
            self._caption = None

    def stage_color(self) -> str:
        """Backbone color from the trainable ratio stored in the JSON."""
        p = self.data["params"]
        return C_TRAIN if p["trainable"] - self.data["head"]["trainable_params"] > 0 else C_FROZEN

    # -------------------------------------------------- common head
    def common_head(self, feature_dim: int, compact: bool = False) -> VGroup:
        """CommonHead (LayerNorm → Dropout → Linear) + 정상/포트홀 outputs."""
        w, h, ts, ss = (1.3, 0.62, 16, 13) if compact else (2.1, 0.9, 21, 17)
        ln = Box("LayerNorm", f"{feature_dim}", C_HEAD, w, h, ts, ss)
        dp = Box("Dropout", "p=0.1", C_HEAD, w, h, ts, ss)
        out = self.data["head"]["out"][0] if self.data else 2
        lin = Box("Linear", f"{feature_dim}→{out}", C_HEAD, w, h, ts, ss)
        head = VGroup(ln, dp, lin).arrange(DOWN, buff=0.18)
        frame = SurroundingRectangle(head, color=C_HEAD, buff=0.12, corner_radius=0.1, stroke_width=1.5)
        title = T("CommonHead", 13 if compact else 19, C_HEAD).next_to(frame, UP, buff=0.06)
        arrows = VGroup(arrow(ln, dp, direction="down"), arrow(dp, lin, direction="down"))
        g = VGroup(frame, title, head, arrows)
        g.head_in = frame
        return g

    def class_outputs(self, anchor, probs: tuple[float, float] | None = None) -> VGroup:
        normal = Box("정상", None, C_NORMAL, 1.5, 0.7, 24, fill_opacity=0.3)
        pothole = Box("포트홀", None, C_POTHOLE, 1.5, 0.7, 24, fill_opacity=0.3)
        g = VGroup(normal, pothole).arrange(DOWN, buff=0.35).next_to(anchor, RIGHT, buff=0.9)
        arrows = VGroup(*[Arrow(anchor.get_right(), b.get_left(), buff=0.08, color=C_SUB, stroke_width=2.5,
                                tip_length=0.14) for b in (normal, pothole)])
        softmax = T("softmax", 14, C_SUB).next_to(g, DOWN, buff=0.12)
        return VGroup(arrows, softmax, g)

    def stats_line(self) -> Text:
        d = self.data
        p = d["params"]
        m = d["metrics"]
        trainable = "전체 학습" if p["trainable"] == p["total"] else f"학습 {fmt_params(p['trainable'])}"
        txt = (f"파라미터 {fmt_params(p['total'])} ({trainable})  ·  입력 {d['image_size']}×{d['image_size']}  ·  "
               f"Test F1 {fmt_f1(m['test_f1'])}  ·  {m['infer_ms_per_img']:.2f} ms/img"
               if m.get("infer_ms_per_img") else
               f"파라미터 {fmt_params(p['total'])}  ·  Test F1 {fmt_f1(m['test_f1'])}")
        return fit(T(txt, 20, C_TEXT), FRAME_W - 1)

    def ending(self, feature_text: str, feature_dim: int) -> None:
        """Clear the stage and show feature vector → CommonHead → classes + stats."""
        keep = [self.header, self.legend]
        self.play(*[FadeOut(m) for m in self.mobjects if m not in keep], run_time=0.8)
        self._caption = None
        self._section = None
        self.section("분류 단계: 모든 모델 공통 헤드")
        feat = Box("특징 벡터", f"{feature_text} → {feature_dim}", C_POOL, 3.0, 1.1, 22, 18)
        head = self.common_head(feature_dim)
        feat.move_to(LEFT * 4.3)
        head.move_to(ORIGIN + RIGHT * 0.3)
        outs = self.class_outputs(head.head_in)
        a1 = arrow(feat, head.head_in)
        self.play(FadeIn(feat, shift=RIGHT * 0.3))
        self.play(GrowArrow(a1), FadeIn(head), run_time=1.0)
        self.play(FadeIn(outs), run_time=0.8)
        path = polyline([feat.get_center(), head.head_in.get_left(), head[2][0].get_center(),
                         head[2][2].get_center(), outs[2][1].get_center()])
        self.play(flow_dot(path, 1.8))
        stats = self.stats_line().to_edge(DOWN, buff=0.45)
        self.play(FadeIn(stats, shift=UP * 0.2))
        self.wait(3)


# ------------------------------------------------------------------ reusable blocks
def plus_node(color: str = C_SKIP) -> VGroup:
    from manim import Circle
    c = Circle(0.2, stroke_color=color, stroke_width=2.5, fill_color=BG, fill_opacity=1)
    return VGroup(c, T("+", 22, color).move_to(c))


def residual_row(parts: Sequence[VGroup], adds: Sequence[int], color: str = C_SKIP,
                 buff: float = 0.35, arc_h: float = 0.75) -> tuple[VGroup, VGroup, list]:
    """Lay out ``parts`` left→right; insert ⊕ after indices in ``adds`` with skip arcs.

    Returns (row, skips, ordered_nodes) where ordered_nodes is the main data path.
    """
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
        top = max(n.get_top()[1] for n in nodes) + arc_h * 0.5
        p0 = prev
        pts = [p0, [p0[0], top, 0], [pn.get_center()[0], top, 0], pn.get_top()]
        skip = polyline(pts).set_stroke(color, 2.5)
        tip = Arrow(pn.get_top() + UP * 0.25, pn.get_top(), buff=0, color=color, stroke_width=2.5,
                    tip_length=0.13)
        skips.add(VGroup(skip, tip))
        prev = pn.get_right() + RIGHT * buff * 0.5
    return VGroup(row, arrows), skips, nodes


def transformer_block(hidden: int, heads: int, mlp: int, color: str, layer_scale: bool = False,
                      width: float = 1.9) -> tuple[VGroup, VGroup, list]:
    ln1 = Box("LayerNorm", None, color, width * 0.85, 0.8, 18)
    attn = Box("Multi-Head", f"Self-Attn ×{heads}", color, width, 1.0, 19, 16)
    ln2 = Box("LayerNorm", None, color, width * 0.85, 0.8, 18)
    ffn = Box("MLP", f"{hidden}→{mlp}→{hidden}", color, width, 1.0, 19, 16)
    parts: list = [ln1, attn]
    if layer_scale:
        parts.append(Box("LayerScale", None, color, width * 0.85, 0.8, 17))
    parts += [ln2, ffn]
    if layer_scale:
        parts.append(Box("LayerScale", None, color, width * 0.85, 0.8, 17))
    adds = [2, 5] if layer_scale else [1, 3]
    return residual_row(parts, adds, buff=0.28)


def slab_dims(side: int, ch: int, max_side: int = 224) -> tuple[float, float]:
    """Map a feature map (side, channels) to on-screen (height, depth) on log scales."""
    h = 0.45 + 2.9 * math.log2(side / 7 + 1) / math.log2(max_side / 7 + 1)
    depth = max(0.15, 0.22 * math.log2(max(ch, 2)) - 0.55)
    return h, depth


def feature_slab(st: dict[str, Any] | None, color: str, label: str | None = None, sub: str | None = None,
                 side: int | None = None, ch: int | None = None, max_side: int = 224,
                 label_size: float = 19) -> Slab:
    if st is not None:
        side, ch = hw(st), channels(st)
        sub = sub if sub is not None else shape_text(st)
    h, depth = slab_dims(side, ch, max_side)
    return Slab(h, depth, color, label=label, sub=sub, label_size=label_size)


def slab_row(slabs: Sequence[Slab], buff: float = 0.45, max_w: float = 12.6, max_h: float = 5.2) -> VGroup:
    """Arrange slabs left→right with body centers aligned; scale to fill the frame width."""
    row = VGroup(*slabs).arrange(RIGHT, buff=buff, aligned_edge=DOWN)
    for s in slabs:  # align body centers instead of captions
        s.shift(UP * (slabs[0].body.get_center()[1] - s.body.get_center()[1]))
    row.scale_to_fit_width(max_w)
    fit(row, max_h=max_h)
    return row


def slab_arrows(slabs: Sequence[Slab], color: str = C_SUB) -> VGroup:
    return VGroup(*[Arrow(a.body.get_right(), b.body.get_left(), buff=0.06, color=color, stroke_width=2.5,
                          tip_length=0.13) for a, b in zip(slabs[:-1], slabs[1:])])


def slab_path(slabs: Sequence[Slab]) -> VMobject:
    pts = [slabs[0].body.get_left()] + [s.body.get_center() for s in slabs] + [slabs[-1].body.get_right()]
    return polyline(pts)


def input_slab(size: int, color: str = C_INPUT) -> Slab:
    return feature_slab(None, color, "입력", f"{size}×{size}×3", side=size, ch=3, max_side=max(size, 224))


# ------------------------------------------------------------------ real image pass
ACT_DIR = Path(__file__).resolve().parents[1] / "activations"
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


def act_image(key: str, sample: str, name: str, height: float, pixelated: bool = True):
    from manim import ImageMobject, RESAMPLING_ALGORITHMS
    img = ImageMobject(str(ACT_DIR / key / sample / f"{name}.png"))
    if pixelated:
        img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    img.scale_to_fit_height(height)
    if img.width > height * 1.6:
        img.scale_to_fit_width(height * 1.6)
    return img


def prob_bars(probs: dict[str, float], width: float = 1.9) -> VGroup:
    rows = VGroup()
    for cls, ko, color in (("normal", "정상", C_NORMAL), ("pothole", "포트홀", C_POTHOLE)):
        p = float(probs[cls])
        bg = Rectangle(width=width, height=0.3, stroke_color=C_SUB, stroke_width=1, fill_opacity=0)
        bar = Rectangle(width=max(width * p, 0.001), height=0.3, stroke_width=0, fill_color=color,
                        fill_opacity=0.85).align_to(bg, LEFT)
        lab = T(ko, 15, C_TEXT).next_to(bg, LEFT, buff=0.1)
        val = T(f"{p:.3f}", 15, C_TEXT).move_to(bg)
        rows.add(VGroup(lab, bg, bar, val))
    rows.arrange(DOWN, buff=0.12, aligned_edge=RIGHT)
    return rows


class RealPassMixin:
    """Adds `real_pass(stage_ids)` to ArchScene: real pothole/normal photo through the trained model."""

    def real_pass(self, stage_ids: Sequence[str], titles: Sequence[str] | None = None) -> None:
        key = self.ARCH_KEY
        acts = load_activations(key)
        arch = self.data
        keep = [self.header, self.legend]
        self.play(*[FadeOut(m) for m in self.mobjects if m not in keep], run_time=0.6)
        self._caption = None
        self._section = None
        self.section("실제 이미지 통과: 학습된 가중치로 단계별 특징 변화")

        tile = 1.45
        header_row = VGroup()
        rows = []
        for r, (sample, ko, color) in enumerate(SAMPLE_ORDER):
            info = acts["samples"][sample]
            tag = VGroup(T(f"정답", 14, C_SUB), T(ko, 20, color, weight="BOLD")).arrange(DOWN, buff=0.05)
            inp = act_image(key, sample, "input", tile, pixelated=False)
            maps = [act_image(key, sample, sid, tile) for sid in stage_ids]
            frames = [SurroundingRectangle(m, color=C_SUB, buff=0.0, stroke_width=1) for m in [inp] + maps]
            bars = prob_bars(info["probs"])
            pred = info["pred"]
            ok = pred == sample
            verdict = T(("정답 " if ok else "오분류 → ") + CLASS_KO.get(pred, pred), 16,
                        C_NORMAL if ok else C_REMOVED, weight="BOLD")
            out = VGroup(bars, verdict).arrange(DOWN, buff=0.12)
            items = [tag, inp] + maps + [out]
            rows.append({"tag": tag, "inp": inp, "maps": maps, "frames": frames, "out": out, "items": items})

        # layout (Group-free: position each item explicitly so ImageMobjects and VMobjects mix)
        gap = 0.32
        widths = [0.9, tile] + [max(m.width, tile) for m in rows[0]["maps"]] + [2.7]
        total = sum(widths) + gap * (len(widths) - 1)
        scale = min(1.0, 13.4 / total)
        x0 = -total * scale / 2
        ys = [0.95, -1.75]
        for row, y in zip(rows, ys):
            x = x0
            for item, w in zip(row["items"], widths):
                if scale < 1:
                    item.scale(scale)
                item.move_to([x + w * scale / 2, y, 0])
                x += (w + gap) * scale
            for fr, m in zip(row["frames"], [row["inp"]] + row["maps"]):
                fr.become(SurroundingRectangle(m, color=C_SUB, buff=0.0, stroke_width=1))
        # stage titles above the first row
        titles = list(titles) if titles else [stage(arch, sid)["label"] for sid in stage_ids]
        heads = [T("모델 입력", 14, C_SUB).next_to(rows[0]["inp"], UP, buff=0.12)]
        for sid, t, m in zip(stage_ids, titles, rows[0]["maps"]):
            st = stage(arch, sid)
            heads.append(VGroup(T(t, 14, C_TEXT), T(shape_text(st), 12, C_SUB)).arrange(DOWN, buff=0.03)
                         .next_to(m, UP, buff=0.1))
        heads.append(T("CommonHead 출력", 14, C_SUB).next_to(rows[0]["out"], UP, buff=0.12))
        for h in heads:
            fit(h, tile * scale + 0.1)

        self.play(*[FadeIn(h) for h in heads], run_time=0.6)
        for row in rows:
            arrows = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.04, color=C_SUB, stroke_width=2,
                                    tip_length=0.1, max_tip_length_to_length_ratio=0.5)
                              for a, b in zip(row["items"][1:-1], row["items"][2:])])
            self.play(FadeIn(row["tag"]), FadeIn(row["inp"]), Create(row["frames"][0]), run_time=0.5)
            for m, fr, a in zip(row["maps"], row["frames"][1:], arrows):
                self.play(GrowArrow(a), FadeIn(m), Create(fr), run_time=0.45)
            self.play(GrowArrow(arrows[-1]), FadeIn(row["out"]), run_time=0.6)
            self.wait(0.6)
        note_txt = ("색: 단계별 독립 정규화 · CNN 특징맵 = 위치별 채널 L2 노름 · 토큰 = 패치 토큰 주성분(PCA-1) · "
                    "벡터 = 값 격자")
        self.caption(note_txt, size=15)
        parts = []
        for sample, _, _ in SAMPLE_ORDER:
            info = acts["samples"][sample]
            att = info.get("attribution")
            parts.append(f"images/{info['image']}" + (" (직접 촬영)" if not att else
                         f" ({att.get('title')} · {att.get('author')} · {att.get('license')} · {att.get('source')}, 리사이즈)"))
        credit = fit(T("사진: " + " / ".join(parts), 12, C_SUB), FRAME_W - 0.5)
        credit.to_corner(DR, buff=0.12)
        self.play(FadeIn(credit), run_time=0.3)
        self.wait(3.5)


# expose real_pass on every ArchScene
ArchScene.real_pass = RealPassMixin.real_pass
