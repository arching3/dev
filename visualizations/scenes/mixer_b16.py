"""MLP-Mixer-B/16 architecture scene: Patchify -> Token×Channel Transpose-Mix -> Real Pass."""

from __future__ import annotations

import math

import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, ORIGIN,
    AnimationGroup, Arrow, Create, FadeIn, FadeOut, Group, GrowArrow, LaggedStart,
    Line, Rectangle, Rotate, Square, SurroundingRectangle, VGroup,
)

from common import (
    C_CYAN, C_FLOW, C_INPUT, C_NOTE, C_PANEL, C_PINK, C_POOL, C_SKIP, C_SUB, C_TEXT, C_TRAIN,
    ArchScene, Box, T, arrow, fit, pill, polyline, residual_row, shape_text, stage,
)
from mechanics import (
    explode_tiles_anims, load_pil, neon_pulse, slice_image_tiles,
)


def _shaded_matrix(rows: int, cols: int, cell: float, base_color: str, seed: int = 7) -> VGroup:
    """Create a richly shaded rows×cols cell matrix representing a Token×Channel table."""
    rng = np.random.default_rng(seed)
    cells = VGroup()
    for r in range(rows):
        for c in range(cols):
            op = float(rng.uniform(0.14, 0.58))
            sq = Square(
                cell,
                stroke_color=base_color,
                stroke_width=1.0,
                stroke_opacity=0.65,
                fill_color=base_color,
                fill_opacity=op,
            )
            cells.add(sq)
    cells.arrange_in_grid(rows=rows, cols=cols, buff=0)
    return cells


class MixerB16(ArchScene):
    ARCH_KEY = "mixer_b16_full"
    TITLE = "MLP-Mixer-B/16"
    SUBTITLE = "Attention 없이 MLP만으로: Token Mixing ↔ Channel Mixing"
    FAMILY_TAG = "ALL-MLP ARCHITECTURE"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()
        size, ps = d["image_size"], det["patch_size"][0]
        n_side = size // ps
        patch = stage(d, "patch")
        n_tok, dim = patch["shape"]
        self.intro()

        # -------------------------------------------------- ① Real-Image Patchify -> Token×Channel Table
        self.section("① 실제 사진 패치 분할 → Token × Channel 표")
        pil_img = load_pil(self.ARCH_KEY, "pothole", "input")
        tile_grid, tiles = slice_image_tiles(
            pil_img, 4, 4, side_len=2.55, gap=0.0, border_color=C_FLOW, border_width=1.2,
        )
        tile_grid.move_to(LEFT * 4.55 + UP * 0.25)
        img_cap = T(f"입력 {size}×{size}×3", 15, C_INPUT, weight="BOLD").next_to(tile_grid, DOWN, buff=0.16)

        proj_box = Box(
            "Per-patch Linear", f"{ps}×{ps}×3 → {dim}", color,
            width=2.35, height=1.15, title_size=18, sub_size=14,
        ).move_to(LEFT * 0.85 + UP * 0.25)

        mat_rows, mat_cols, mat_cell = 6, 10, 0.34
        mat = _shaded_matrix(mat_rows, mat_cols, mat_cell, color, seed=11)
        mat.move_to(RIGHT * 3.75 + UP * 0.25)
        mat_frame = SurroundingRectangle(mat, color=color, buff=0.04, stroke_width=2.0)
        ylab = T(f"토큰 {n_tok} (공간)", 14, C_CYAN, weight="BOLD").rotate(math.pi / 2).next_to(mat_frame, LEFT, buff=0.12)
        xlab = T(f"채널 {dim} (특징)", 14, C_PINK, weight="BOLD").next_to(mat_frame, UP, buff=0.10)
        mat_sub = T(f"토큰 표 {shape_text(patch)}", 14, C_SUB).next_to(mat_frame, DOWN, buff=0.12)

        a1 = Arrow(tile_grid.get_right() + RIGHT * 0.16, proj_box.get_left() + LEFT * 0.06,
                   buff=0.06, color=C_FLOW, stroke_width=2.6, tip_length=0.14)
        a2 = Arrow(proj_box.get_right() + RIGHT * 0.06, ylab.get_left() + LEFT * 0.08,
                   buff=0.06, color=C_FLOW, stroke_width=2.6, tip_length=0.14)

        no_attn_pill = pill(
            f"Attention 없음 · CNN 없음 · 순수 MLP ×{det['num_blocks']}",
            C_FLOW, size=15,
        ).move_to(DOWN * 1.95)

        self.play(FadeIn(tile_grid), FadeIn(img_cap), run_time=0.65)
        self.play(*explode_tiles_anims(tiles, 4, 4, spread=0.09), run_time=0.75)
        patch_cap = T(f"{ps}×{ps} 패치 {n_side}×{n_side} = {n_tok}개", 14, C_FLOW, weight="BOLD").next_to(tile_grid, DOWN, buff=0.22)
        self.play(FadeOut(img_cap), FadeIn(patch_cap), GrowArrow(a1), FadeIn(proj_box, shift=RIGHT * 0.2), run_time=0.65)
        self.play(
            GrowArrow(a2),
            FadeIn(mat), Create(mat_frame),
            FadeIn(ylab), FadeIn(xlab), FadeIn(mat_sub),
            run_time=0.85,
        )
        self.play(
            neon_pulse(polyline([tile_grid.get_center(), proj_box.get_center(), mat.get_center()]), C_FLOW, run_time=1.0),
            FadeIn(no_attn_pill, shift=UP * 0.15),
        )
        self.caption(f"실제 도로 사진 → {n_tok}개 패치를 1D 투영해 {n_tok}×{dim} 표로 구성", wait=1.5)
        self.clear_stage()

        # -------------------------------------------------- ② Transpose-Mix-Transpose Dance
        self.section("② 직교 축 교차 혼합: Token-Mixing ↔ Channel-Mixing")
        rows, cols, cell = 6, 10, 0.34
        table = _shaded_matrix(rows, cols, cell, color, seed=21)
        table.move_to(LEFT * 3.45 + UP * 0.15)
        t_frame = SurroundingRectangle(table, color=color, buff=0.04, stroke_width=1.8)
        t_ylab = T(f"토큰 {n_tok} (공간)", 14, C_CYAN, weight="BOLD").rotate(math.pi / 2).next_to(t_frame, LEFT, buff=0.12)
        t_xlab = T(f"채널 {dim} (특징)", 14, C_PINK, weight="BOLD").next_to(t_frame, UP, buff=0.10)
        shape_pill = pill(f"{n_tok} × {dim}", C_SUB, size=14).next_to(t_frame, DOWN, buff=0.14)

        self.play(FadeIn(table), Create(t_frame), FadeIn(t_ylab), FadeIn(t_xlab), FadeIn(shape_pill), run_time=0.7)

        # Step A: Token-Mixing (Transpose 90° -> sweep cyan -> Transpose back)
        tok_in, tok_hid = det["token_mlp"]
        tm_box = Box(
            "Token-Mixing MLP", f"{tok_in} → {tok_hid} → {tok_in}", C_CYAN,
            width=4.3, height=1.15, title_size=20, sub_size=15,
        ).move_to(RIGHT * 3.15 + UP * 1.15)
        tm_note = fit(
            T("전치(T) 후 각 채널이 모든 공간 패치(포트홀↔주변 도로)와 교환", 15, C_CYAN),
            5.4,
        ).next_to(tm_box, DOWN, buff=0.14)

        trans_pill = pill(f"전치 (T): {dim} × {n_tok}", C_CYAN, size=14).move_to(LEFT * 3.45 + DOWN * 2.05)

        self.play(FadeIn(tm_box, shift=LEFT * 0.2), FadeIn(tm_note), run_time=0.55)
        self.play(
            FadeOut(t_frame), FadeOut(t_ylab), FadeOut(t_xlab), FadeOut(shape_pill),
            Rotate(table, angle=-math.pi / 2, run_time=0.75),
            FadeIn(trans_pill, shift=UP * 0.1),
        )

        # Sweep glowing cyan strips across the transposed table (each horizontal row now = original column across all tokens)
        col_hl = SurroundingRectangle(
            VGroup(*[table[r * cols + 2] for r in range(rows)]),
            color=C_CYAN, buff=0.02, stroke_width=3.5,
        )
        self.play(Create(col_hl), run_time=0.35)
        for c_idx in (2, 5, 8):
            col_cells = VGroup(*[table[r * cols + c_idx] for r in range(rows)])
            p_line = Line(col_cells.get_left(), col_cells.get_right())
            self.play(
                col_hl.animate.move_to(col_cells),
                neon_pulse(p_line, C_CYAN, run_time=0.55),
                run_time=0.55,
            )

        # Transpose back
        self.play(
            FadeOut(col_hl), FadeOut(trans_pill),
            Rotate(table, angle=math.pi / 2, run_time=0.75),
        )
        self.play(FadeIn(t_frame), FadeIn(t_ylab), FadeIn(t_xlab), FadeIn(shape_pill), run_time=0.35)

        # Step B: Channel-Mixing (Horizontal magenta sweep)
        ch_in, ch_hid = det["channel_mlp"]
        cm_box = Box(
            "Channel-Mixing MLP", f"{ch_in} → {ch_hid} → {ch_in}", C_PINK,
            width=4.3, height=1.15, title_size=20, sub_size=15,
        ).move_to(RIGHT * 3.15 + DOWN * 0.85)
        cm_note = fit(
            T("원래 축에서 각 패치의 768채널 특징을 독립적으로 변환", 15, C_PINK),
            5.4,
        ).next_to(cm_box, DOWN, buff=0.14)

        self.play(FadeIn(cm_box, shift=LEFT * 0.2), FadeIn(cm_note), run_time=0.55)
        row_hl = SurroundingRectangle(
            VGroup(*[table[1 * cols + c] for c in range(cols)]),
            color=C_PINK, buff=0.02, stroke_width=3.5,
        )
        self.play(Create(row_hl), run_time=0.35)
        for r_idx in (1, 3, 5):
            row_cells = VGroup(*[table[r_idx * cols + c] for c in range(cols)])
            p_line = Line(row_cells.get_left(), row_cells.get_right())
            self.play(
                row_hl.animate.move_to(row_cells),
                neon_pulse(p_line, C_PINK, run_time=0.55),
                run_time=0.55,
            )
        self.caption("공간 축(Token MLP)과 채널 축(Channel MLP)을 번갈아 적용해 Attention을 대체", wait=1.5)
        self.clear_stage()

        # -------------------------------------------------- ③ Residual Block ×12
        self.section(f"③ Mixer Block ×{det['num_blocks']} (잔차 연결 2개) → 토큰 평균")
        parts = [
            Box("LayerNorm", None, color, 1.45, 0.82, 16),
            Box("Token MLP", "(전치 후 적용)", C_CYAN, 2.05, 0.96, 17, 13),
            Box("LayerNorm", None, color, 1.45, 0.82, 16),
            Box("Channel MLP", f"{ch_in}→{ch_hid}→{ch_in}", C_PINK, 2.15, 0.96, 17, 13),
        ]
        (main, arr), skips, nodes = residual_row(parts, adds=[1, 3], color=C_SKIP, buff=0.30, arc_h=0.72)
        blk = VGroup(main, arr, skips)
        fit(blk, 12.5)
        blk.move_to(UP * 0.30)

        rep_badge = pill(
            f"×{det['num_blocks']} 반복 · 표 크기 {shape_text(patch)} 내내 유지",
            C_FLOW, size=15,
        ).next_to(blk, UP, buff=0.22)

        pool_note = pill(
            f"CLS 토큰 없음 → 마지막에 Token Global Avg Pool ({n_tok}×{dim} → {dim})",
            C_POOL, size=15,
        ).move_to(DOWN * 1.45)

        self.play(LaggedStart(*[FadeIn(n, shift=RIGHT * 0.1) for n in nodes], lag_ratio=0.1), Create(arr), run_time=1.0)
        self.play(Create(skips), FadeIn(rep_badge, shift=DOWN * 0.1), run_time=0.65)
        main_path = polyline([n.get_center() for n in nodes])
        skip_paths = [s[0] for s in skips]
        self.play(
            neon_pulse(main_path, C_FLOW, run_time=1.3),
            *[neon_pulse(sp, C_SKIP, run_time=1.3) for sp in skip_paths],
        )
        self.play(FadeIn(pool_note, shift=UP * 0.15), run_time=0.55)
        self.caption(f"12블록 모두 동일한 {shape_text(patch)} 형태 유지 후 토큰 평균으로 분류 벡터 생성", wait=1.6)

        # -------------------------------------------------- ④ Real-Image Pass + Ending
        self.real_pass(
            ["patch", "block0", "blocks", "pool"],
            titles=["Patch Embed", "Mixer Block 1", "Mixer Block 12", "Global Avg Pool"],
            mode="mixer",
            op_labels=["16×16분할", "Tok/Ch Mix", "Mix ×11", "토큰 평균"],
        )
        self.ending(f"토큰 평균 {shape_text(stage(d, 'norm'))}", d["head"]["in"][0])
