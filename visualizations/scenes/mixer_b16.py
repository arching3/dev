"""MixerB16 architecture scene (split from tokens.py)."""

from __future__ import annotations

from manim import (
    DOWN, LEFT, RIGHT, UP, ORIGIN, Create, FadeIn, FadeOut, GrowArrow, LaggedStart, Line, Rectangle,
    Square, Transform, VGroup, Arrow, Indicate, SurroundingRectangle, DashedLine,
)

from common import (
    C_FLOW, C_FROZEN, C_HEAD, C_INPUT, C_NOTE, C_POOL, C_SKIP, C_SUB, C_TEXT, C_TRAIN, ArchScene, Box, T,
    arrow, chain, feature_slab, fit, flow_dot, input_slab, patch_grid, polyline, residual_row, road_image,
    slab_arrows, slab_path, slab_row, stage, shape_text, token_column, transformer_block,
)

C_CLS = "#fb923c"
C_POS = "#a78bfa"
C_TOKMIX = "#38bdf8"
C_CHMIX = "#f472b6"


def boxes_row(items, color, width=2.0, height=1.5, buff=0.3, max_w=13.2):
    boxes = [Box(t, s, c or color, width, height, 21, 17) for t, s, c in items]
    row = VGroup(*boxes).arrange(RIGHT, buff=buff)
    fit(row, max_w)
    return boxes, row


class MixerB16(ArchScene):
    ARCH_KEY = "mixer_b16_full"
    TITLE = "MLP-Mixer-B/16"
    SUBTITLE = "Attention 없이 MLP만으로: Token Mixing ↔ Channel Mixing"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()
        size, ps = d["image_size"], det["patch_size"][0]
        n_side = size // ps
        patch = stage(d, "patch")
        n_tok, dim = patch["shape"]
        self.intro()

        self.section("① 패치 → 토큰 표 (토큰 수 × 채널)")
        boxes, row = boxes_row([
            ("입력", f"{size}×{size}×3", C_INPUT),
            ("Per-patch Linear", f"{ps}×{ps} 패치 → {dim}", None),
            ("토큰 표", shape_text(patch), None),
            (f"Mixer Block ×{det['num_blocks']}", shape_text(stage(d, "blocks")), None),
            ("LayerNorm", shape_text(stage(d, "norm")), None),
            ("Global Avg Pool", f"토큰 평균 → {stage(d, 'pool')['shape'][0]}", C_POOL),
        ], color)
        row.move_to(UP * 0.3)
        arrows = chain(boxes)
        self.play(LaggedStart(*[FadeIn(b, shift=RIGHT * 0.15) for b in boxes], lag_ratio=0.15),
                  Create(arrows), run_time=2.2)
        self.caption(f"{size}×{size} 이미지 → {ps}×{ps} 패치 {n_side}×{n_side} = {n_tok}개 → 표 {n_tok}×{dim}")
        self.play(flow_dot(polyline([b.get_center() for b in boxes]), 2.2))
        self.wait(2.0)
        self.clear_caption()
        self.play(FadeOut(VGroup(row, arrows)), run_time=0.5)

        self.section("② Mixer Block: 같은 표를 두 방향으로 섞는다")
        rows, cols = 6, 10
        cell = 0.5
        table = VGroup(*[Square(cell, stroke_color=color, stroke_width=1.2, fill_color=color, fill_opacity=0.18)
                         for _ in range(rows * cols)]).arrange_in_grid(rows=rows, cols=cols, buff=0)
        table.move_to(LEFT * 4.0 + DOWN * 0.1)
        ylab = T(f"토큰 {n_tok}", 18, C_SUB).rotate(1.5708).next_to(table, LEFT, buff=0.15)
        xlab = T(f"채널 {dim}", 18, C_SUB).next_to(table, UP, buff=0.12)
        self.play(FadeIn(table), FadeIn(ylab), FadeIn(xlab))

        col = SurroundingRectangle(VGroup(*[table[r * cols + 3] for r in range(rows)]), color=C_TOKMIX,
                                   buff=0.02, stroke_width=4)
        tm = Box("Token-Mixing MLP", f"{det['token_mlp'][0]}→{det['token_mlp'][1]}→{det['token_mlp'][0]}",
                 C_TOKMIX, 4.0, 1.2, 24, 19).move_to(RIGHT * 3.0 + UP * 1.0)
        tm_note = T("채널마다 같은 MLP를 토큰 축으로 적용 → 공간 정보 교환", 20, C_TOKMIX).next_to(tm, DOWN, buff=0.12)
        self.play(Create(col), FadeIn(tm), FadeIn(tm_note))
        for c in (4, 6, 8):
            self.play(col.animate.move_to(VGroup(*[table[r * cols + c] for r in range(rows)])), run_time=0.35)
        self.wait(1.5)
        rowbox = SurroundingRectangle(VGroup(*[table[2 * cols + c] for c in range(cols)]), color=C_CHMIX,
                                      buff=0.02, stroke_width=4)
        cm = Box("Channel-Mixing MLP",
                 f"{det['channel_mlp'][0]}→{det['channel_mlp'][1]}→{det['channel_mlp'][0]}",
                 C_CHMIX, 4.0, 1.2, 24, 19).move_to(RIGHT * 3.0 + DOWN * 1.2)
        cm_note = T("토큰마다 같은 MLP를 채널 축으로 적용 → 특징 변환", 20, C_CHMIX).next_to(cm, DOWN, buff=0.12)
        self.play(FadeOut(col), Create(rowbox), FadeIn(cm), FadeIn(cm_note))
        for r in (3, 5, 1):
            self.play(rowbox.animate.move_to(VGroup(*[table[r * cols + c] for c in range(cols)])), run_time=0.35)
        self.wait(1.5)
        self.play(FadeOut(VGroup(table, ylab, xlab, rowbox, tm, tm_note, cm, cm_note)), run_time=0.5)

        self.section("③ 블록 구조 (잔차 연결 2개) ×12")
        parts = [Box("LayerNorm", None, color, 1.5, 0.8, 17),
                 Box("Token MLP", "(전치 후 적용)", C_TOKMIX, 1.9, 0.95, 18, 14),
                 Box("LayerNorm", None, color, 1.5, 0.8, 17),
                 Box("Channel MLP", None, C_CHMIX, 1.9, 0.95, 18)]
        (main, arr), skips, nodes = residual_row(parts, adds=[1, 3], buff=0.35)
        blk = VGroup(main, arr, skips)
        blk.scale_to_fit_width(12.8).move_to(UP * 0.3)
        badge = T(f"×{det['num_blocks']}", 30, C_FLOW, weight="BOLD").next_to(blk, UP, buff=0.2)
        self.play(LaggedStart(*[FadeIn(n) for n in nodes], lag_ratio=0.12), Create(arr), run_time=1.4)
        self.play(Create(skips), FadeIn(badge))
        self.play(flow_dot(polyline([n.get_center() for n in nodes]), 2.0))
        self.caption(f"토큰 표 크기 {shape_text(patch)}는 {det['num_blocks']}블록 내내 그대로 유지", wait=3.0)

        self.real_pass(['patch', 'block0', 'blocks', 'pool'])

        self.ending(f"토큰 평균 {shape_text(stage(d, 'norm'))}", d["head"]["in"][0])
