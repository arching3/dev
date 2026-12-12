"""ViT-B/16 (vit_b16_full) architecture walkthrough — real-image patchify, Q/K/V attention, CLS readout."""

from __future__ import annotations

from manim import (
    DOWN, LEFT, RIGHT, UP, ORIGIN, AnimationGroup, Arrow, Circle, Create, CurvedArrow,
    FadeIn, FadeOut, Group, GrowArrow, LaggedStart, Line, Rectangle, RoundedRectangle,
    SurroundingRectangle, Transform, VGroup, rate_functions,
)

from common import (
    C_BORDER, C_CYAN, C_FLOW, C_HEAD, C_INPUT, C_NOTE, C_PANEL, C_POOL, C_POTHOLE,
    C_SKIP, C_SUB, C_TEXT, C_TRAIN, ArchScene, Box, T, arrow, fit, pill, polyline,
    shape_text, stage, transformer_block, vdots,
)
from mechanics import (
    explode_tiles_anims, load_pil, multi_pulse, neon_pulse, slice_image_tiles, vector_barcode,
)

C_CLS = "#fb923c"
C_POS = "#a78bfa"


def _token_bar(width: float, height: float, color: str, label: str | None = None, opacity: float = 0.48) -> VGroup:
    r = RoundedRectangle(
        corner_radius=0.05,
        width=width,
        height=height,
        stroke_color=color,
        stroke_width=1.8,
        fill_color=color,
        fill_opacity=opacity,
    )
    if label:
        t = T(label, 12, C_TEXT, weight="BOLD").move_to(r)
        fit(t, width - 0.08, height - 0.04)
        return VGroup(r, t)
    return VGroup(r)


def _pos_wave_column(n_bars: int, width: float, height: float, buff: float = 0.06) -> VGroup:
    """Wave-tinted positional embedding strip illustrating sinusoidal/learned position codes."""
    opacities = [0.85, 0.62, 0.35, 0.55, 0.82, 0.45, 0.72, 0.38]
    bars = VGroup()
    for i in range(n_bars):
        op = opacities[i % len(opacities)]
        b = RoundedRectangle(
            corner_radius=0.05,
            width=width,
            height=height,
            stroke_color=C_POS,
            stroke_width=1.5,
            fill_color=C_POS,
            fill_opacity=op,
        )
        bars.add(b)
    bars.arrange(DOWN, buff=buff)
    return bars


class ViTB16(ArchScene):
    ARCH_KEY = "vit_b16_full"
    FAMILY_TAG = "VISION TRANSFORMER"
    TITLE = "ViT-B/16"
    SUBTITLE = "실제 이미지 패치 분해 → Q·K·V Self-Attention ×12 → CLS 특징 → 포트홀 분류"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        size = d["image_size"]
        ps = det["patch_size"]
        n_side = size // ps
        n_patches = n_side * n_side
        hidden = det["hidden"]
        heads = det["heads"]
        head_dim = hidden // heads
        mlp = det["mlp"]
        num_blocks = det["num_blocks"]
        pos_tokens = det["pos_embed_stored_tokens"]

        patch = stage(d, "patch")
        embed = stage(d, "embed")
        block_last = stage(d, "block_last")
        norm_st = stage(d, "norm")
        head_in = d["head"]["in"][0]
        color = self.stage_color()

        self.intro()

        # ① Real-Image Patchify -> Flatten -> Linear Projection + [CLS] + Pos
        self.section("① 실제 이미지 패치 분할 → 선형 투영 → +CLS +위치 임베딩")
        pil_inp = load_pil(self.ARCH_KEY, "pothole", "input")
        grid_grp, tiles = slice_image_tiles(
            pil_inp, 4, 4, 2.55, gap=0.0, pixelated=False, border_color=C_FLOW, border_width=1.1,
        )
        grid_grp.move_to(LEFT * 4.55 + UP * 0.12)
        inp_lbl = VGroup(
            T(f"실제 입력 {size}×{size}×3", 15, C_INPUT, weight="BOLD"),
            T(f"{ps}×{ps} 분할 → {n_side}×{n_side}={n_patches} 패치 (4×4 대표)", 12, C_SUB),
        ).arrange(DOWN, buff=0.04).next_to(grid_grp, DOWN, buff=0.22)

        self.play(FadeIn(grid_grp), FadeIn(inp_lbl), run_time=0.65)
        self.play(*explode_tiles_anims(tiles, 4, 4, spread=0.12), run_time=0.8)
        self.caption(f"실제 도로 이미지를 {ps}×{ps} 패치 {n_patches}개로 분할해 1차원 시퀀스로 평탄화")

        # Highlight 6 representative tiles (including central/lower pothole patches)
        sample_idxs = (0, 2, 5, 6, 9, 10)
        pothole_idxs = {6, 9, 10}
        hl_frames = VGroup(*[
            SurroundingRectangle(
                tiles[i],
                color=C_POTHOLE if i in pothole_idxs else C_CYAN,
                buff=0.015,
                stroke_width=2.6,
            )
            for i in sample_idxs
        ])
        proj = Box(
            "Linear Projection",
            f"{ps}×{ps}×3 = {ps * ps * 3} → {hidden}",
            color,
            width=2.7,
            height=1.1,
            title_size=18,
            sub_size=14,
        ).move_to(LEFT * 0.8 + UP * 0.12)

        picks = Group(*[tiles[i].copy() for i in sample_idxs])
        seq_targets = VGroup(*[
            RoundedRectangle(width=0.34, height=0.34, stroke_opacity=0, fill_opacity=0)
            for _ in sample_idxs
        ]).arrange(DOWN, buff=0.06).next_to(proj, LEFT, buff=0.22)

        self.play(Create(hl_frames), FadeIn(proj, shift=UP * 0.12), run_time=0.55)
        self.play(
            LaggedStart(
                *[
                    p.animate.scale_to_fit_width(0.34).move_to(tgt)
                    for p, tgt in zip(picks, seq_targets)
                ],
                lag_ratio=0.1,
            ),
            run_time=1.05,
        )

        # Embedded token bars
        tok_w, tok_h, tok_buff = 0.82, 0.25, 0.06
        patch_bars = VGroup(*[
            _token_bar(
                tok_w, tok_h,
                C_POTHOLE if idx in pothole_idxs else color,
                f"P{k + 1}",
                opacity=0.52 if idx in pothole_idxs else 0.4,
            )
            for k, idx in enumerate(sample_idxs)
        ]).arrange(DOWN, buff=tok_buff)
        tok_dots = vdots(C_SUB, r=0.03, gap=0.07).next_to(patch_bars, DOWN, buff=0.07)
        tok_col = VGroup(patch_bars, tok_dots).move_to(RIGHT * 2.25 + DOWN * 0.05)

        a_proj = arrow(proj, tok_col, C_FLOW, buff=0.1)
        shape_badge = pill(shape_text(patch), C_CYAN, size=14).next_to(tok_col, DOWN, buff=0.14)

        self.play(
            LaggedStart(
                *[AnimationGroup(p.animate.move_to(proj.get_center()), FadeOut(p)) for p in picks],
                lag_ratio=0.06,
            ),
            GrowArrow(a_proj),
            neon_pulse(Line(proj.get_right(), tok_col.get_left()), C_FLOW, run_time=0.75),
            LaggedStart(*[FadeIn(b, shift=RIGHT * 0.15) for b in patch_bars], lag_ratio=0.07),
            FadeIn(tok_dots),
            FadeIn(shape_badge),
            run_time=1.0,
        )
        self.remove(*picks)

        # Prepend [CLS] + merge wave-tinted Positional Embedding
        cls_bar = _token_bar(tok_w, tok_h, C_CLS, "CLS", opacity=0.78).next_to(patch_bars, UP, buff=tok_buff)
        cls_glow = SurroundingRectangle(cls_bar, color=C_CLS, buff=0.03, stroke_width=2.2, corner_radius=0.06)
        cls_tag = T("학습 토큰", 12, C_CLS, weight="BOLD").next_to(cls_bar, LEFT, buff=0.14)

        pos_bars = _pos_wave_column(len(sample_idxs) + 1, tok_w * 0.85, tok_h, buff=tok_buff)
        pos_dots = vdots(C_POS, r=0.03, gap=0.07).next_to(pos_bars, DOWN, buff=0.07)
        pos_col = VGroup(pos_bars, pos_dots).next_to(VGroup(cls_bar, tok_col), RIGHT, buff=0.95).align_to(cls_bar, UP)
        pos_lbl = T(f"위치 임베딩\n({pos_tokens}개)", 13, C_POS, weight="BOLD").next_to(pos_col, RIGHT, buff=0.16)
        plus_txt = T("+", 28, C_POS, weight="BOLD").move_to((VGroup(cls_bar, patch_bars).get_right() + pos_bars.get_left()) / 2)

        self.play(
            FadeIn(cls_bar, shift=DOWN * 0.25),
            Create(cls_glow),
            FadeIn(cls_tag),
            run_time=0.55,
        )
        self.play(FadeIn(plus_txt), FadeIn(pos_col, shift=LEFT * 0.2), FadeIn(pos_lbl), run_time=0.6)

        merge_wires = [
            Line(pb.get_left(), tb.get_right())
            for pb, tb in zip(pos_bars, [cls_bar] + list(patch_bars))
        ]
        new_badge = pill(shape_text(embed), C_FLOW, size=14).move_to(shape_badge)
        self.play(
            multi_pulse(merge_wires, C_POS, run_time=0.65, lag_ratio=0.06),
            Transform(shape_badge, new_badge),
            run_time=0.85,
        )
        self.caption(f"[CLS] 토큰 1개 추가 + 2D 위치 임베딩 {pos_tokens}개 합산 → 입력 시퀀스 {shape_text(embed)}", wait=1.1)
        self.clear_stage()

        # ② Inside Transformer Encoder Block x12: Real Q/K/V & Multi-Head Self-Attention
        self.section(f"② Transformer Encoder ×{num_blocks}: Q·K·V & Multi-Head Self-Attention")
        row, skips, nodes = transformer_block(hidden, heads, mlp, color, width=1.85)
        block = VGroup(row, skips)
        fit(block, 9.4)
        block.move_to(UP * 1.15)

        inp_b = Box("입력", shape_text(embed), C_INPUT, 1.25, 0.72, 15, 12).next_to(block, LEFT, buff=0.3).match_y(nodes[0])
        out_b = Box("출력", shape_text(block_last), C_INPUT, 1.25, 0.72, 15, 12).next_to(block, RIGHT, buff=0.3).match_y(nodes[-1])
        a_in = arrow(inp_b, nodes[0], C_SUB, buff=0.05)
        a_out = arrow(nodes[-1], out_b, C_SUB, buff=0.05)
        rep_pill = pill(f"×{num_blocks} 블록 반복", C_FLOW, size=13).next_to(out_b, UP, buff=0.14)

        self.play(
            FadeIn(inp_b),
            GrowArrow(a_in),
            LaggedStart(*[FadeIn(n) for n in nodes], lag_ratio=0.08),
            Create(row[1]),
            Create(skips),
            GrowArrow(a_out),
            FadeIn(out_b),
            FadeIn(rep_pill),
            run_time=1.2,
        )
        main_path = polyline([inp_b.get_center()] + [n.get_center() for n in nodes] + [out_b.get_center()])
        self.play(
            neon_pulse(main_path, C_FLOW, run_time=1.35),
            neon_pulse(skips[0][0], C_SKIP, run_time=1.35),
            neon_pulse(skips[1][0], C_SKIP, run_time=1.35),
        )

        # Lower half: Explicit Q/K/V + Attention Weight Matrix + Weighted Aggregation into [CLS]
        mh_pill = pill(
            f"Multi-Head 병렬: {heads} heads × {head_dim} dim = {hidden}",
            C_CYAN,
            size=13,
            pad_x=0.18,
            pad_y=0.07,
        ).move_to(LEFT * 3.1 + DOWN * 0.05)
        disc_txt = T("구조 설명용 예시 (실제 Attention 가중치 아님)", 12, C_SUB).move_to(RIGHT * 3.4 + DOWN * 0.05)

        panel_bg = RoundedRectangle(
            corner_radius=0.14,
            width=12.9,
            height=2.15,
            stroke_color=C_BORDER,
            stroke_width=1.4,
            fill_color=C_PANEL,
            fill_opacity=0.65,
        ).move_to(DOWN * 1.38)

        tok_src = Box("패치 토큰", f"{hidden}D", color, 1.35, 0.72, 14, 12).move_to(LEFT * 5.45 + DOWN * 1.38)
        q_box = Box("Q (Query)", f"{head_dim}D", C_CYAN, 1.3, 0.48, 13, 11).move_to(LEFT * 3.45 + DOWN * 0.78)
        k_box = Box("K (Key)", f"{head_dim}D", C_FLOW, 1.3, 0.48, 13, 11).move_to(LEFT * 3.45 + DOWN * 1.38)
        v_box = Box("V (Value)", f"{head_dim}D", C_POOL, 1.3, 0.48, 13, 11).move_to(LEFT * 3.45 + DOWN * 1.98)
        qkv_arrs = VGroup(
            Arrow(tok_src.get_right(), q_box.get_left(), buff=0.06, color=C_CYAN, stroke_width=2.0, tip_length=0.1),
            Arrow(tok_src.get_right(), k_box.get_left(), buff=0.06, color=C_FLOW, stroke_width=2.0, tip_length=0.1),
            Arrow(tok_src.get_right(), v_box.get_left(), buff=0.06, color=C_POOL, stroke_width=2.0, tip_length=0.1),
        )

        # 4x4 Attention Weight Heatmap Matrix
        weights = [
            [0.18, 0.14, 0.42, 0.26],
            [0.12, 0.25, 0.35, 0.28],
            [0.08, 0.12, 0.56, 0.24],
            [0.10, 0.15, 0.48, 0.27],
        ]
        hm_cells = VGroup()
        for r in range(4):
            for c in range(4):
                w = weights[r][c]
                cell_col = C_POTHOLE if w >= 0.4 else C_FLOW
                sq = Rectangle(
                    width=0.31,
                    height=0.31,
                    stroke_color=C_BORDER,
                    stroke_width=0.9,
                    fill_color=cell_col,
                    fill_opacity=0.12 + 0.85 * w,
                )
                hm_cells.add(sq)
        hm_cells.arrange_in_grid(rows=4, cols=4, buff=0.03).move_to(LEFT * 0.75 + DOWN * 1.48)
        hm_frame = SurroundingRectangle(hm_cells, color=C_FLOW, buff=0.05, stroke_width=1.6, corner_radius=0.06)
        hm_title = T("Softmax(QK^T / √d)", 12, C_FLOW, weight="BOLD").next_to(hm_frame, UP, buff=0.07)

        a_q_hm = Arrow(q_box.get_right(), hm_frame.get_left() + UP * 0.25, buff=0.06, color=C_CYAN, stroke_width=2.0, tip_length=0.1)
        a_k_hm = Arrow(k_box.get_right(), hm_frame.get_left(), buff=0.06, color=C_FLOW, stroke_width=2.0, tip_length=0.1)

        # Right side of lower panel: Weighted aggregation from patches (strongest from pothole) into [CLS]
        cls_node = VGroup(
            Circle(0.24, stroke_color=C_CLS, stroke_width=2.4, fill_color=C_CLS, fill_opacity=0.65),
            T("CLS", 12, C_TEXT, weight="BOLD"),
        )
        cls_node[1].move_to(cls_node[0])
        cls_node.move_to(RIGHT * 1.55 + DOWN * 1.62)

        p_specs = [
            ("P1", C_TRAIN, 0.22),
            ("P2", C_TRAIN, 0.28),
            ("포트홀", C_POTHOLE, 0.92),
            ("포트홀", C_POTHOLE, 0.78),
            ("P5", C_TRAIN, 0.20),
        ]
        p_nodes = VGroup()
        for lbl, col, _ in p_specs:
            c = Circle(0.20, stroke_color=col, stroke_width=2.0, fill_color=col, fill_opacity=0.48)
            t = T(lbl, 10, C_TEXT, weight="BOLD")
            fit(t, 0.34)
            t.move_to(c)
            p_nodes.add(VGroup(c, t))
        p_nodes.arrange(RIGHT, buff=0.28).move_to(RIGHT * 4.35 + DOWN * 1.62)

        a_hm_agg = Arrow(hm_frame.get_right(), cls_node.get_left(), buff=0.08, color=C_POOL, stroke_width=2.0, tip_length=0.1)
        v_wire = polyline([v_box.get_right(), [hm_frame.get_center()[0], v_box.get_center()[1], 0], cls_node.get_bottom() + DOWN * 0.14, cls_node.get_bottom()])
        v_wire.set_stroke(C_POOL, 1.8, opacity=0.75)

        attn_arcs = VGroup()
        arc_paths = []
        for pn, (_, col, strength) in zip(p_nodes, p_specs):
            arc = CurvedArrow(
                pn.get_top() + UP * 0.03,
                cls_node.get_top() + UP * 0.03,
                angle=0.58,
                color=C_POTHOLE if strength > 0.6 else C_FLOW,
                stroke_width=1.2 + 3.6 * strength,
                stroke_opacity=0.28 + 0.68 * strength,
                tip_length=0.11,
            )
            attn_arcs.add(arc)
            if strength > 0.6:
                arc_paths.append(arc)

        agg_title = T("가중 합(×V) → CLS 토큰 갱신", 12, C_CLS, weight="BOLD").move_to(RIGHT * 3.7 + DOWN * 0.68)

        self.play(
            FadeIn(panel_bg),
            FadeIn(mh_pill),
            FadeIn(disc_txt),
            FadeIn(tok_src),
            run_time=0.55,
        )
        self.play(
            LaggedStart(*[GrowArrow(a) for a in qkv_arrs], lag_ratio=0.1),
            FadeIn(q_box),
            FadeIn(k_box),
            FadeIn(v_box),
            run_time=0.65,
        )
        self.play(
            GrowArrow(a_q_hm),
            GrowArrow(a_k_hm),
            FadeIn(hm_frame),
            FadeIn(hm_title),
            LaggedStart(*[FadeIn(c, scale=0.8) for c in hm_cells], lag_ratio=0.03),
            run_time=0.85,
        )
        self.play(
            GrowArrow(a_hm_agg),
            Create(v_wire),
            FadeIn(cls_node),
            FadeIn(p_nodes),
            FadeIn(agg_title),
            run_time=0.65,
        )
        self.play(
            LaggedStart(*[Create(a) for a in attn_arcs], lag_ratio=0.08),
            multi_pulse(arc_paths, C_POTHOLE, run_time=0.95, lag_ratio=0.15),
            run_time=1.1,
        )
        self.caption(
            f"Pre-LN 블록 ×{num_blocks}: Q·K 유사도로 가중치를 계산해 {heads}개 헤드가 포트홀 패치 정보를 CLS로 통합",
            wait=1.1,
        )
        self.clear_stage()

        # ③ Real-Image Token Evolution
        self.real_pass(
            ['patch', 'embed', 'block0', 'block_last', 'norm'],
            titles=['Patch Embed', '+CLS +Pos', 'Block 1', 'Block 12', 'LayerNorm'],
            mode='tokens',
            op_labels=['16×16분할', '+CLS/Pos', 'Attn×1', 'Attn×11', 'Norm'],
        )

        # Brief CLS Readout transition before CommonHead ending
        self.clear_stage()
        self.section("③ 최종 LayerNorm → [CLS] 토큰 단독 추출")
        cls_final = _token_bar(1.05, 0.32, C_CLS, "CLS", opacity=0.85)
        rest_bars = VGroup(*[
            _token_bar(1.05, 0.24, color, f"Patch {i + 1}", opacity=0.42)
            for i in range(6)
        ]).arrange(DOWN, buff=0.06)
        rest_dots = vdots(C_SUB, r=0.03, gap=0.06).next_to(rest_bars, DOWN, buff=0.07)
        cls_final.next_to(rest_bars, UP, buff=0.08)
        norm_col = VGroup(cls_final, rest_bars, rest_dots).move_to(LEFT * 3.6 + UP * 0.05)
        norm_lbl = pill(f"LayerNorm {shape_text(norm_st)}", color, size=14).next_to(norm_col, DOWN, buff=0.18)

        head_box = Box(
            "CommonHead 입력",
            f"CLS 벡터 ({head_in}D)",
            C_HEAD,
            width=3.2,
            height=1.1,
            title_size=19,
            sub_size=15,
        ).move_to(RIGHT * 2.5 + UP * 0.25)
        bc = vector_barcode(16, width=2.9, height=0.38, color=C_CLS).next_to(head_box, DOWN, buff=0.2)
        drop_tag = pill(f"나머지 {n_patches}개 패치 토큰 제외", C_SUB, size=13).next_to(rest_bars, RIGHT, buff=0.35)

        self.play(FadeIn(norm_col), FadeIn(norm_lbl), FadeIn(head_box), run_time=0.65)
        cls_fly = cls_final.copy()
        fly_path = polyline([cls_final.get_right(), head_box.get_left()])
        fly_arr = arrow(cls_final, head_box, C_CLS, buff=0.12)
        self.play(
            rest_bars.animate.set_opacity(0.14),
            rest_dots.animate.set_opacity(0.14),
            FadeIn(drop_tag),
            GrowArrow(fly_arr),
            cls_fly.animate.move_to(head_box.get_center()).set_opacity(0),
            neon_pulse(fly_path, C_CLS, run_time=0.95),
            Create(bc),
            run_time=1.05,
        )
        self.remove(cls_fly)
        self.caption(f"최종 {shape_text(norm_st)} 중 [CLS] {head_in}차원 벡터만 분리해 공통 헤드(CommonHead)로 전달", wait=0.9)

        self.ending("CLS 토큰", head_in)
