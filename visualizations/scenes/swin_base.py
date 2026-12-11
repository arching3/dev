"""SwinB architecture scene (split from tokens.py)."""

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


def boxes_row(items, color, width=1.75, height=1.05, buff=0.42, max_w=12.8):
    boxes = [Box(t, s, c or color, width, height, 18, 15) for t, s, c in items]
    row = VGroup(*boxes).arrange(RIGHT, buff=buff)
    fit(row, max_w)
    return boxes, row


class SwinB(ArchScene):
    ARCH_KEY = "swin_base_full"
    TITLE = "Swin-B"
    SUBTITLE = "윈도우 Attention · Shifted Window · 계층적 Patch Merging"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()
        st = det["stages"]
        self.intro()

        self.section("① 4단계 계층 구조: 해상도 ½, 채널 ×2")
        slabs = [input_slab(d["image_size"]),
                 feature_slab(stage(d, "patch"), color, "Patch Embed", f"{det['patch_size'][0]}×{det['patch_size'][1]}\n"
                              f"{shape_text(stage(d, 'patch'))}")]
        for i, s in enumerate(st, start=1):
            sd = stage(d, f"stage{i}")
            merge = "Merge + " if s["patch_merging"] else ""
            slabs.append(feature_slab(sd, color, f"Stage {i}", f"{merge}×{s['depth']}  heads {s['heads']}\n"
                                      f"{shape_text(sd)}"))
        row = slab_row(slabs, buff=0.6).move_to(DOWN * 0.1)
        arrows = slab_arrows(slabs)
        self.play(FadeIn(slabs[0]))
        for s_, a in zip(slabs[1:], arrows):
            self.play(GrowArrow(a), FadeIn(s_, shift=RIGHT * 0.2), run_time=0.5)
        depths = "+".join(str(s["depth"]) for s in st)
        self.caption(f"Swin Block {depths} = {sum(s['depth'] for s in st)}개 · 각 Stage 시작에서 Patch Merging")
        self.play(flow_dot(slab_path(slabs), 2.2))
        self.wait(2.5)
        self.play(FadeOut(VGroup(row, arrows)), run_time=0.5)

        # window attention on stage-3 map (real size / window / shift from JSON)
        s3 = stage(d, "stage3")
        side = s3["shape"][0]
        win = st[2]["window"][0]
        shift = st[2]["shift"][0]
        self.section(f"② Stage 3 특징 맵 {side}×{side}: 윈도우 {win}×{win} Attention")
        cell = 0.3
        grid = VGroup(*[Square(cell, stroke_color=color, stroke_width=0.8, fill_color=color, fill_opacity=0.12)
                        for _ in range(side * side)]).arrange_in_grid(rows=side, cols=side, buff=0)
        grid.move_to(LEFT * 3.2 + DOWN * 0.15)
        self.play(FadeIn(grid))
        regular = self.window_lines(grid, side, cell, win, 0, C_FLOW)
        lab = T(f"W-MSA: {win}×{win} 윈도우 안에서만 Attention", 19, C_FLOW).next_to(grid, RIGHT, buff=0.5).shift(UP * 1.0)
        cost = T(f"전체 {side * side}토큰 대신 윈도우당 {win * win}토큰", 17, C_SUB).next_to(lab, DOWN, aligned_edge=LEFT)
        self.play(Create(regular), FadeIn(lab), FadeIn(cost))
        self.wait(2.5)
        shifted = self.window_lines(grid, side, cell, win, shift, C_SKIP)
        lab2 = T(f"SW-MSA: 다음 블록은 윈도우를 ({shift},{shift})칸 이동", 19, C_SKIP).next_to(cost, DOWN, buff=0.45,
                                                                                    aligned_edge=LEFT)
        note2 = T("→ 윈도우 경계 너머의 토큰끼리 정보 교환", 17, C_SUB).next_to(lab2, DOWN, aligned_edge=LEFT)
        self.play(Transform(regular, shifted), FadeIn(lab2), FadeIn(note2), run_time=1.2)
        self.caption("Swin Block은 W-MSA / SW-MSA를 번갈아 쌓음 (마지막 Stage는 7×7 = 윈도우 1개라 shift 0)")
        self.wait(3.5)
        self.play(FadeOut(VGroup(grid, regular, lab, cost, lab2, note2)), run_time=0.5)

        self.section("③ Patch Merging: 2×2 이웃 결합 → 해상도 ½, 채널 ×2")
        s1, s2 = stage(d, "stage1"), stage(d, "stage2")
        c1, c2 = s1["shape"][-1], s2["shape"][-1]
        quad = VGroup(*[Square(0.7, stroke_color=c, fill_color=c, fill_opacity=0.5)
                        for c in (C_TRAIN, C_TOKMIX, C_CHMIX, C_POOL)]).arrange_in_grid(2, 2, buff=0).move_to(LEFT * 4.5)
        qlab = T(f"2×2 패치 (각 {c1}ch)", 17, C_SUB).next_to(quad, DOWN)
        cat = VGroup(*[Rectangle(width=0.5, height=1.2, stroke_color=c, fill_color=c, fill_opacity=0.5)
                       for c in (C_TRAIN, C_TOKMIX, C_CHMIX, C_POOL)]).arrange(RIGHT, buff=0).move_to(LEFT * 1.2)
        clab = T(f"Concat {4 * c1}ch", 17, C_SUB).next_to(cat, DOWN)
        lin = Box("LayerNorm + Linear", f"{4 * c1}→{c2}", color, 2.6, 1.0, 18, 15).move_to(RIGHT * 2.2)
        res = Box("출력", f"{shape_text(s1)} → {shape_text(s2)}", C_POOL, 2.9, 1.0, 18, 15).move_to(RIGHT * 5.3)
        self.play(FadeIn(quad), FadeIn(qlab))
        self.play(Transform(quad.copy(), cat), FadeIn(clab), run_time=1.0)
        self.add(cat)
        self.play(GrowArrow(arrow(cat, lin)), FadeIn(lin))
        self.play(GrowArrow(arrow(lin, res)), FadeIn(res))
        self.wait(3.5)

        self.real_pass(['patch', 'stage1', 'stage2', 'stage3', 'stage4'])

        self.ending(f"GAP {shape_text(stage(d, 'norm'))}", d["head"]["in"][0])

    @staticmethod
    def window_lines(grid, side, cell, win, offset, color) -> VGroup:
        left, top = grid.get_left()[0], grid.get_top()[1]
        right, bottom = grid.get_right()[0], grid.get_bottom()[1]
        lines = VGroup()
        # timm rolls the map by -shift before partitioning, so in original coordinates the
        # window boundaries sit at shift, shift+win, ... (cyclic, masked at the border).
        pos = sorted({0, side} | set(range(offset, side, win)))
        for k in pos:
            x = left + k * cell
            y = top - k * cell
            lines.add(Line([x, top, 0], [x, bottom, 0], stroke_color=color, stroke_width=4))
            lines.add(Line([left, y, 0], [right, y, 0], stroke_color=color, stroke_width=4))
        return lines
