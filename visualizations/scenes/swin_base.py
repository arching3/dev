"""Swin-B (swin_base_full) architecture walkthrough — pyramid, W-MSA/SW-MSA on real image, Patch Merging."""

from __future__ import annotations

from manim import (
    DOWN, LEFT, RIGHT, UP, AnimationGroup, Arrow, Create, CurvedArrow, DashedLine,
    Dot, FadeIn, FadeOut, Group, GrowArrow, LaggedStart, Line, RoundedRectangle,
    SurroundingRectangle, VGroup,
)

from common import (
    C_BORDER, C_CYAN, C_FLOW, C_INPUT, C_PANEL, C_PINK, C_POOL, C_POTHOLE,
    C_SKIP, C_SUB, C_TEXT, C_TRAIN, ArchScene, Box, T, arrow, channels,
    feature_slab, fit, hw, input_slab, pill, shape_text, slab_arrows,
    slab_path, slab_row, stage,
)
from mechanics import (
    explode_tiles_anims, load_pil, multi_pulse, neon_pulse, pil_to_image_mob,
    slice_image_tiles,
)


class SwinB(ArchScene):
    ARCH_KEY = "swin_base_full"
    FAMILY_TAG = "HIERARCHICAL VISION TRANSFORMER"
    TITLE = "Swin-B"
    SUBTITLE = "계층적 피라미드 · W-MSA / Shifted Window · Patch Merging → 포트홀 분류"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()
        st = det["stages"]
        size = d["image_size"]

        self.intro()

        # ① 4-Stage Hierarchical Pyramid (Resolution /2, Channels x2)
        self.section("① 4단계 계층 피라미드: 해상도 ½, 채널 ×2")
        slabs = [
            input_slab(size),
            feature_slab(
                stage(d, "patch"),
                color,
                "Patch Embed",
                f"{det['patch_size'][0]}×{det['patch_size'][1]}\n{shape_text(stage(d, 'patch'))}",
            ),
        ]
        for i, s in enumerate(st, start=1):
            sd = stage(d, f"stage{i}")
            merge = "Merge + " if s["patch_merging"] else ""
            slabs.append(
                feature_slab(
                    sd,
                    color,
                    f"Stage {i}",
                    f"{merge}×{s['depth']}  H={s['heads']}\n{shape_text(sd)}",
                )
            )
        row = slab_row(slabs, buff=0.52, max_w=12.4, max_h=3.75).move_to(UP * 0.15)
        arrows = slab_arrows(slabs)

        res_seq = " → ".join([str(size)] + [str(hw(stage(d, f"stage{i}"))) for i in range(1, 5)])
        ch_seq = " → ".join(str(channels(stage(d, f"stage{i}"))) for i in range(1, 5))
        trend_pills = VGroup(
            pill(f"해상도 축소: {res_seq}", C_INPUT, size=14),
            pill(f"채널 확장: {ch_seq}", C_FLOW, size=14),
        ).arrange(RIGHT, buff=0.4).move_to(DOWN * 2.15)

        self.play(FadeIn(slabs[0]), run_time=0.45)
        for s_, a in zip(slabs[1:], arrows):
            self.play(GrowArrow(a), FadeIn(s_, shift=RIGHT * 0.18), run_time=0.42)
        self.play(FadeIn(trend_pills, shift=UP * 0.12), run_time=0.45)

        depths = "+".join(str(s["depth"]) for s in st)
        total_blocks = sum(s["depth"] for s in st)
        self.caption(f"Swin Block {depths} = {total_blocks}개 · CNN처럼 다중 스케일 특징 피라미드 구성")
        self.play(neon_pulse(slab_path(slabs), C_FLOW, run_time=1.55))
        self.wait(0.8)
        self.clear_stage()

        # ② W-MSA -> Cyclic Shift -> SW-MSA on REAL Road Photo
        s3 = stage(d, "stage3")
        side = hw(s3)
        win = st[2]["window"][0]
        shift = st[2]["shift"][0]
        s4_side = hw(stage(d, "stage4"))
        s4_shift = st[3]["shift"][0]

        self.section(f"② Stage 3 ({side}×{side}): W-MSA → Cyclic Shift ({shift},{shift}) → SW-MSA")
        pil_inp = load_pil(self.ARCH_KEY, "pothole", "input")
        map_side = 3.1
        win_grp, win_tiles = slice_image_tiles(
            pil_inp, 2, 2, map_side, gap=0.0, pixelated=False, border_color=C_FLOW, border_width=2.4,
        )
        win_grp.move_to(LEFT * 3.35 + DOWN * 0.08)
        map_lbl = T(f"Stage 3 기준 {side}×{side} 맵 (2×2 윈도우 분할)", 14, C_SUB).next_to(win_grp, DOWN, buff=0.35)

        self.play(FadeIn(win_grp), FadeIn(map_lbl), run_time=0.6)

        # W-MSA: Pull 4 windows apart + internal golden attention edges ONLY inside each window
        spread = 0.36
        self.play(*explode_tiles_anims(win_tiles, 2, 2, spread=spread), run_time=0.75)

        intra_edges = VGroup()
        for t in win_tiles:
            c = t.get_center()
            hw_t = t.width * 0.28
            hh_t = t.height * 0.28
            pts = [
                c + LEFT * hw_t + UP * hh_t,
                c + RIGHT * hw_t + UP * hh_t,
                c + LEFT * hw_t + DOWN * hh_t,
                c + RIGHT * hw_t + DOWN * hh_t,
            ]
            for p in pts:
                intra_edges.add(Dot(p, radius=0.045, color=C_FLOW))
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    intra_edges.add(Line(pts[i], pts[j], stroke_color=C_FLOW, stroke_width=1.6, stroke_opacity=0.8))

        center_pt = win_grp.get_center()
        blind_h = DashedLine(
            center_pt + LEFT * (map_side * 0.56),
            center_pt + RIGHT * (map_side * 0.56),
            color=C_POTHOLE,
            stroke_width=2.2,
        )
        blind_v = DashedLine(
            center_pt + UP * (map_side * 0.56),
            center_pt + DOWN * (map_side * 0.56),
            color=C_POTHOLE,
            stroke_width=2.2,
        )
        blind_tag = pill("윈도우 경계 차단", C_POTHOLE, size=12, pad_x=0.14, pad_y=0.05).move_to(center_pt)

        wmsa_card = VGroup(
            pill(f"1) W-MSA: {win}×{win} 독립 윈도우", C_FLOW, size=15),
            T(f"전역 {side * side}토큰 O(N²) → 윈도우당 {win * win}토큰", 16, C_TEXT),
            T("각 윈도우 내부만 Attention → 연산량 선형화", 14, C_SUB),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(RIGHT * 2.55 + UP * 0.95)
        fit(wmsa_card, 6.2)

        self.play(
            Create(intra_edges),
            Create(blind_h),
            Create(blind_v),
            FadeIn(blind_tag),
            FadeIn(wmsa_card, shift=LEFT * 0.2),
            run_time=0.95,
        )
        self.caption(f"W-MSA: {win}×{win}({win * win}토큰) 내부에서만 Attention 계산 — 단, 윈도우 경계 간 통신 단절", wait=1.0)

        # SW-MSA: Rejoin tiles, overlay shifted purple window boundaries + cross-boundary arcs
        self.play(
            FadeOut(intra_edges),
            FadeOut(blind_h),
            FadeOut(blind_v),
            FadeOut(blind_tag),
            *explode_tiles_anims(win_tiles, 2, 2, spread=-spread),
            run_time=0.75,
        )

        left_x = win_grp.get_left()[0]
        right_x = win_grp.get_right()[0]
        top_y = win_grp.get_top()[1]
        bot_y = win_grp.get_bottom()[1]
        cell_u = map_side / side
        shift_lines = VGroup()
        pos_ks = sorted({0, side} | set(range(shift, side, win)))
        for k in pos_ks:
            x = left_x + k * cell_u
            y = top_y - k * cell_u
            shift_lines.add(Line([x, top_y, 0], [x, bot_y, 0], stroke_color=C_SKIP, stroke_width=3.2))
            shift_lines.add(Line([left_x, y, 0], [right_x, y, 0], stroke_color=C_SKIP, stroke_width=3.2))

        shift_arrow = Arrow(
            [left_x + 0.08, top_y - 0.08, 0],
            [left_x + shift * cell_u, top_y - shift * cell_u, 0],
            buff=0.0,
            color=C_SKIP,
            stroke_width=3.2,
            tip_length=0.13,
        )
        cross_arcs = VGroup(
            CurvedArrow(win_tiles[0].get_center(), win_tiles[1].get_center(), angle=-0.45, color=C_SKIP, stroke_width=2.8, tip_length=0.13),
            CurvedArrow(win_tiles[2].get_center(), win_tiles[3].get_center(), angle=0.45, color=C_SKIP, stroke_width=2.8, tip_length=0.13),
            CurvedArrow(win_tiles[0].get_center(), win_tiles[2].get_center(), angle=0.45, color=C_SKIP, stroke_width=2.8, tip_length=0.13),
            CurvedArrow(win_tiles[1].get_center(), win_tiles[3].get_center(), angle=-0.45, color=C_SKIP, stroke_width=2.8, tip_length=0.13),
        )

        swmsa_card = VGroup(
            pill(f"2) SW-MSA: ({shift},{shift}) Cyclic Shift", C_SKIP, size=15),
            T("경계를 대각선으로 이동해 인접 윈도우 교차 통신", 16, C_TEXT),
            T(f"Stage 4는 {s4_side}×{s4_side} = 윈도우 1개 (shift {s4_shift})", 14, C_SUB),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(RIGHT * 2.55 + DOWN * 0.95)
        fit(swmsa_card, 6.2)

        self.play(
            Create(shift_lines),
            GrowArrow(shift_arrow),
            FadeIn(swmsa_card, shift=LEFT * 0.2),
            run_time=0.85,
        )
        self.play(
            LaggedStart(*[Create(a) for a in cross_arcs], lag_ratio=0.1),
            multi_pulse(list(cross_arcs), C_SKIP, run_time=0.95, lag_ratio=0.12),
            run_time=1.15,
        )
        self.caption("SW-MSA: 윈도우를 대각선 이동시켜 이전 경계 너머의 토큰끼리 정보를 교환", wait=1.1)
        self.clear_stage()

        # ③ Patch Merging: Real 2x2 Tile Unfold -> 4C Concat -> 2C Linear Compression
        s1, s2 = stage(d, "stage1"), stage(d, "stage2")
        c1, c2 = channels(s1), channels(s2)
        self.section(f"③ Patch Merging: 실제 2×2 타일 결합 ({4 * c1}ch) → 선형 압축 ({c2}ch)")

        pil_s1 = load_pil(self.ARCH_KEY, "pothole", "stage1")
        q_grp, q_tiles = slice_image_tiles(
            pil_s1, 2, 2, 2.25, gap=0.06, pixelated=True, border_color=None,
        )
        q_colors = (C_TRAIN, C_CYAN, C_PINK, C_POOL)
        q_cards: list[Group] = []
        for t, qc in zip(q_tiles, q_colors):
            fr = SurroundingRectangle(t, color=qc, buff=0.0, stroke_width=2.6)
            q_cards.append(Group(t, fr))
        q_all = Group(*q_cards).move_to(LEFT * 4.85 + UP * 0.12)
        q_lbl = VGroup(
            T(f"Stage 1 ({shape_text(s1)})", 15, C_TEXT, weight="BOLD"),
            T(f"2×2 이웃 패치 (각 {c1}ch)", 13, C_SUB),
        ).arrange(DOWN, buff=0.04).next_to(q_all, DOWN, buff=0.2)

        self.play(FadeIn(q_all), FadeIn(q_lbl), run_time=0.65)
        self.play(*explode_tiles_anims(q_cards, 2, 2, spread=0.1), run_time=0.5)

        # Unfold & stack the 4 real quadrants side-by-side along the channel axis (4C)
        q_copies = [c.copy() for c in q_cards]
        stack_slots = VGroup(*[
            RoundedRectangle(width=0.52, height=1.25, stroke_opacity=0, fill_opacity=0)
            for _ in range(4)
        ]).arrange(RIGHT, buff=0.04).move_to(LEFT * 1.45 + UP * 0.12)

        cat_frame = SurroundingRectangle(stack_slots, color=C_FLOW, buff=0.07, stroke_width=2.0, corner_radius=0.08)
        cat_lbl = VGroup(
            T(f"4C Concat ({4 * c1}ch)", 15, C_FLOW, weight="BOLD"),
            T(f"4 × {c1}ch 채널 축 결합", 12, C_SUB),
        ).arrange(DOWN, buff=0.04).next_to(cat_frame, DOWN, buff=0.18)

        self.play(
            LaggedStart(
                *[
                    qc.animate.stretch_to_fit_width(0.50).stretch_to_fit_height(1.22).move_to(slot)
                    for qc, slot in zip(q_copies, stack_slots)
                ],
                lag_ratio=0.1,
            ),
            Create(cat_frame),
            FadeIn(cat_lbl),
            run_time=1.05,
        )

        lin = Box(
            "LayerNorm + Linear",
            f"{4 * c1}ch → {c2}ch",
            color,
            width=2.45,
            height=1.05,
            title_size=17,
            sub_size=14,
        ).move_to(RIGHT * 1.7 + UP * 0.12)

        pil_s2 = load_pil(self.ARCH_KEY, "pothole", "stage2")
        s2_mob = pil_to_image_mob(pil_s2, height=1.25, pixelated=True).move_to(RIGHT * 4.85 + UP * 0.12)
        s2_frame = SurroundingRectangle(s2_mob, color=C_POOL, buff=0.02, stroke_width=2.6)
        s2_glow = SurroundingRectangle(s2_mob, color=C_POOL, buff=0.06, stroke_width=5.0, stroke_opacity=0.22)
        s2_card = Group(s2_glow, s2_mob, s2_frame)
        s2_lbl = VGroup(
            T(f"Stage 2 ({shape_text(s2)})", 15, C_POOL, weight="BOLD"),
            T("공간 크기 ½ · 채널 ×2", 13, C_SUB),
        ).arrange(DOWN, buff=0.04).next_to(s2_frame, DOWN, buff=0.2)

        a1 = arrow(cat_frame, lin, C_FLOW, buff=0.08)
        a2 = arrow(lin, s2_frame, C_POOL, buff=0.08)
        merge_wire = Line(cat_frame.get_right(), s2_frame.get_left())

        self.play(GrowArrow(a1), FadeIn(lin, shift=UP * 0.12), run_time=0.55)
        self.play(
            GrowArrow(a2),
            neon_pulse(merge_wire, C_FLOW, run_time=0.95),
            FadeIn(s2_card, scale=1.35),
            FadeIn(s2_lbl),
            run_time=1.0,
        )
        self.caption(
            f"2×2 공간 이웃을 채널 축으로 펼쳐 {4 * c1}ch 결합 후 Linear로 {c2}ch 압축 → 해상도 ½, 채널 ×2",
            wait=1.1,
        )

        # ④ Real-Image Pass + Ending
        self.real_pass(
            ['patch', 'stage1', 'stage2', 'stage3', 'stage4'],
            titles=['Patch Embed', 'Stage 1', 'Stage 2', 'Stage 3', 'Stage 4'],
            mode='window',
            op_labels=['4×4분할', 'W/SW×2', 'Merge+×2', 'Merge+×18', 'Merge+×2'],
        )

        self.ending(f"GAP {shape_text(stage(d, 'norm'))}", d["head"]["in"][0])
