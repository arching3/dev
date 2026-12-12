"""DINOv2 ViT-B/14 (dinov2_vitb14_full) architecture walkthrough — Part A (ViT+LayerScale) & Part B (Meta SSL)."""

from __future__ import annotations

from manim import (
    DOWN, LEFT, RIGHT, UP, AnimationGroup, Arrow, Create, FadeIn, FadeOut,
    Group, GrowArrow, LaggedStart, Line, Rectangle, RoundedRectangle,
    SurroundingRectangle, VGroup,
)

from common import (
    C_BORDER, C_CYAN, C_FLOW, C_FROZEN, C_HEAD, C_INPUT, C_NOTE, C_PANEL,
    C_POOL, C_POTHOLE, C_SKIP, C_SUB, C_TEXT, C_TRAIN, ArchScene, Box, T,
    arrow, fit, fmt_params, patch_grid, pill, polyline, shape_text, stage,
    transformer_block,
)
from mechanics import (
    crop_pil_region, explode_tiles_anims, load_pil, make_masked_tiles,
    multi_pulse, neon_pulse, pil_to_image_mob, slice_image_tiles,
)

C_POS = "#a78bfa"


class DINOv2B14(ArchScene):
    ARCH_KEY = "dinov2_vitb14_full"
    FAMILY_TAG = "SELF-SUPERVISED ViT"
    TITLE = "DINOv2 ViT-B/14"
    SUBTITLE = "구조는 미세 패치 ViT(+LayerScale), 핵심은 Meta 자기지도 사전학습"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()
        size = d["image_size"]
        ps = det["patch_size"][0]
        patch = stage(d, "patch")
        embed = stage(d, "embed")
        n_side = patch["shape"][0]
        n_patches = n_side * n_side
        hidden = det["hidden"]
        heads = det["heads"]
        mlp = det["mlp"]
        num_blocks = det["num_blocks"]
        head_in = d["head"]["in"][0]
        p = d["params"]

        self.intro()

        # Part A · ① Fine-Grained 14x14 Patching (256 vs 196 tokens)
        self.section(f"Part A · 구조 ① 미세 {ps}×{ps} 패치 분할 ({n_patches} vs 196 토큰)")
        pil_inp = load_pil(self.ARCH_KEY, "pothole", "input")
        grid_grp, tiles = slice_image_tiles(
            pil_inp, 4, 4, 2.65, gap=0.0, pixelated=False, border_color=C_CYAN, border_width=1.0,
        )
        grid_grp.move_to(LEFT * 4.4 + UP * 0.15)
        fine_grid = patch_grid(n_side, 2.65, C_CYAN, stroke=0.55).move_to(grid_grp)
        inp_lbl = VGroup(
            T(f"실제 입력 {size}×{size}×3", 15, C_INPUT, weight="BOLD"),
            T(f"{ps}×{ps} 미세 격자 → {n_side}×{n_side}={n_patches} 패치", 12, C_CYAN),
        ).arrange(DOWN, buff=0.04).next_to(grid_grp, DOWN, buff=0.22)

        self.play(FadeIn(grid_grp), FadeIn(inp_lbl), run_time=0.6)
        self.play(Create(fine_grid), run_time=0.65)
        self.play(FadeOut(fine_grid), *explode_tiles_anims(tiles, 4, 4, spread=0.12), run_time=0.75)

        b_patch = Box(
            "Patch Embed",
            f"{ps}×{ps} → {hidden}\n{n_side}×{n_side} = {n_patches}개",
            color,
            width=2.7,
            height=1.22,
            title_size=18,
            sub_size=14,
        )
        b_emb = Box(
            "+CLS +Pos",
            f"{shape_text(embed)}\n(CLS 1 + {n_patches})",
            C_POS,
            width=2.55,
            height=1.22,
            title_size=18,
            sub_size=14,
        )
        top_row = VGroup(b_patch, b_emb).arrange(RIGHT, buff=0.75).move_to(RIGHT * 1.95 + UP * 0.65)
        a1 = arrow(grid_grp, b_patch, C_CYAN, buff=0.16)
        a2 = arrow(b_patch, b_emb, C_POS, buff=0.08)

        # Mini granularity comparison: ViT-B/16 (14x14=196) vs DINOv2-B/14 (16x16=256)
        g_vit = patch_grid(6, 0.72, C_SUB, stroke=0.8)
        cmp_vit = VGroup(
            g_vit,
            VGroup(
                T("ViT-B/16 (16×16)", 13, C_SUB, weight="BOLD"),
                T("14×14 = 196 (+CLS → 197)", 12, C_SUB),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.03),
        ).arrange(RIGHT, buff=0.18)

        g_dino = patch_grid(8, 0.72, C_CYAN, stroke=0.8)
        cmp_dino = VGroup(
            g_dino,
            VGroup(
                T(f"DINOv2-B/{ps} ({ps}×{ps})", 13, C_CYAN, weight="BOLD"),
                T(f"{n_side}×{n_side} = {n_patches} (+CLS → {embed['shape'][0]})", 12, C_FLOW),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.03),
        ).arrange(RIGHT, buff=0.18)

        cmp_row = VGroup(cmp_vit, cmp_dino).arrange(RIGHT, buff=0.55).move_to(RIGHT * 1.95 + DOWN * 1.15)
        cmp_bg = SurroundingRectangle(cmp_row, color=C_BORDER, buff=0.18, corner_radius=0.12, stroke_width=1.4)
        cmp_bg.set_fill(C_PANEL, opacity=0.75)

        self.play(GrowArrow(a1), FadeIn(b_patch, shift=RIGHT * 0.15), run_time=0.55)
        self.play(
            GrowArrow(a2),
            FadeIn(b_emb, shift=RIGHT * 0.15),
            neon_pulse(polyline([grid_grp.get_right(), b_patch.get_center(), b_emb.get_center()]), C_CYAN, run_time=0.9),
            run_time=0.95,
        )
        self.play(FadeIn(cmp_bg), FadeIn(cmp_row, shift=UP * 0.12), run_time=0.6)
        self.caption(
            f"패치 크기 {ps} → {n_side}×{n_side}={n_patches}개 토큰(ViT-B/16 대비 +31%)으로 미세 포트홀 경계 포착",
            wait=1.0,
        )
        self.clear_stage()

        # Part A · ② Transformer Block x12 with LayerScale (× γ)
        self.section(f"Part A · 구조 ② Transformer Block ×{num_blocks} (LayerScale × γ 포함)")
        (main, arr), skips, nodes = transformer_block(
            hidden, heads, mlp, color, layer_scale=det["layer_scale"], width=1.8,
        )
        blk = VGroup(main, arr, skips)
        fit(blk, 12.2).move_to(UP * 1.02)
        rep_pill = pill(f"×{num_blocks} 블록 반복", C_FLOW, size=13).move_to(RIGHT * 5.35 + UP * 2.15)

        self.play(
            LaggedStart(*[FadeIn(n) for n in nodes], lag_ratio=0.08),
            Create(arr),
            Create(skips),
            FadeIn(rep_pill),
            run_time=1.2,
        )
        main_p = polyline([n.get_center() for n in nodes])
        self.play(
            neon_pulse(main_p, C_FLOW, run_time=1.35),
            neon_pulse(skips[0][0], C_SKIP, run_time=1.35),
            neon_pulse(skips[1][0], C_SKIP, run_time=1.35),
        )

        # LayerScale channel modulation widget (lower half)
        ls_bg = RoundedRectangle(
            corner_radius=0.14,
            width=12.4,
            height=1.95,
            stroke_color=C_BORDER,
            stroke_width=1.4,
            fill_color=C_PANEL,
            fill_opacity=0.68,
        ).move_to(DOWN * 1.38)
        ls_title = pill("LayerScale 채널 변조:  y = x + γ × F(x)", C_FLOW, size=13).move_to(LEFT * 3.85 + DOWN * 0.56)

        fx_heights = [0.82, 0.54, 0.92, 0.44, 0.76, 0.62, 0.88, 0.50]
        gammas = [0.28, 0.35, 0.22, 0.42, 0.30, 0.38, 0.25, 0.34]

        def _bar_cluster(heights, col, max_h=0.95):
            bars = VGroup()
            for h in heights:
                r = Rectangle(
                    width=0.16,
                    height=max(0.1, h * max_h),
                    stroke_color=col,
                    stroke_width=1.2,
                    fill_color=col,
                    fill_opacity=0.65,
                )
                bars.add(r)
            bars.arrange(RIGHT, buff=0.05, aligned_edge=DOWN)
            return bars

        fx_bars = _bar_cluster(fx_heights, C_CYAN, 0.92)
        fx_grp = VGroup(fx_bars, T(f"F(x) ({hidden}ch)", 12, C_CYAN, weight="BOLD")).arrange(DOWN, buff=0.08)

        gamma_bars = _bar_cluster(gammas, C_FLOW, 0.92)
        gamma_grp = VGroup(gamma_bars, T("학습 계수 γ", 12, C_FLOW, weight="BOLD")).arrange(DOWN, buff=0.08)

        mod_heights = [h * g * 1.65 for h, g in zip(fx_heights, gammas)]
        mod_bars = _bar_cluster(mod_heights, C_POOL, 0.92)
        mod_grp = VGroup(mod_bars, T("γ × F(x)", 12, C_POOL, weight="BOLD")).arrange(DOWN, buff=0.08)

        x_box = Box("잔차 x", f"{hidden}D", C_SKIP, 1.3, 0.7, 14, 11)
        y_box = Box("출력 y", "안정화됨", C_TRAIN, 1.35, 0.7, 14, 11)

        op_mul = T("×", 26, C_FLOW, weight="BOLD")
        op_eq = T("=", 24, C_SUB, weight="BOLD")
        op_plus = T("+", 26, C_SKIP, weight="BOLD")
        op_arr = T("→", 24, C_TEXT, weight="BOLD")

        ls_row = VGroup(fx_grp, op_mul, gamma_grp, op_eq, mod_grp, op_plus, x_box, op_arr, y_box).arrange(
            RIGHT, buff=0.28,
        ).move_to(DOWN * 1.56)
        fit(ls_row, 11.7)

        self.play(FadeIn(ls_bg), FadeIn(ls_title), run_time=0.45)
        self.play(
            FadeIn(fx_grp),
            FadeIn(op_mul),
            FadeIn(gamma_grp),
            run_time=0.65,
        )
        self.play(
            FadeIn(op_eq),
            FadeIn(mod_grp, shift=RIGHT * 0.15),
            FadeIn(op_plus),
            FadeIn(x_box),
            FadeIn(op_arr),
            FadeIn(y_box),
            neon_pulse(Line(fx_grp.get_center(), y_box.get_center()), C_FLOW, run_time=0.95),
            run_time=1.0,
        )
        self.caption("LayerScale: 잔차 가지에 작은 학습 계수 γ를 채널별로 곱해 깊은 12블록 학습을 안정화", wait=1.0)
        self.clear_stage()

        # Part B · Self-Supervised Pretraining (Meta LVD-142M — NOT trained by this project)
        self.section("Part B · 사전학습 (Meta LVD-142M · 본 프로젝트 미수행, 공개 가중치 로드)")
        self.pretrain_diagram(pil_inp, color)
        self.clear_stage()

        # Brief bridge card: Meta weights -> Full Fine-tune in this project
        self.section("본 프로젝트 적용: 공개 가중치 로드 → 전체 미세조정 (Full Fine-tune)")
        bridge_bg = RoundedRectangle(
            corner_radius=0.16,
            width=12.4,
            height=2.8,
            stroke_color=C_TRAIN,
            stroke_width=2.2,
            fill_color=C_PANEL,
            fill_opacity=0.82,
        ).move_to(UP * 0.05)
        bridge_title = T(
            "본 프로젝트: Meta LVD-142M 공개 가중치 로드 → 전체 미세조정 (Full Fine-tune)",
            22,
            C_TEXT,
            weight="BOLD",
        )
        fit(bridge_title, 11.8)
        bridge_title.move_to(UP * 0.72)

        bridge_pills = VGroup(
            pill(f"입력 해상도: {size}×{size}px", C_INPUT, size=15),
            pill(f"학습 파라미터: {fmt_params(p['trainable'])} / {fmt_params(p['total'])}", C_TRAIN, size=15),
            pill(f"CLS {head_in}D → CommonHead", C_HEAD, size=15),
        ).arrange(RIGHT, buff=0.35).move_to(DOWN * 0.35)
        fit(bridge_pills, 11.8)

        bridge_bar = Line(LEFT * 5.2 + DOWN * 1.05, RIGHT * 5.2 + DOWN * 1.05, stroke_color=C_BORDER, stroke_width=2.0)

        self.play(FadeIn(bridge_bg), FadeIn(bridge_title, shift=DOWN * 0.12), run_time=0.55)
        self.play(
            LaggedStart(*[FadeIn(bp, shift=UP * 0.14) for bp in bridge_pills], lag_ratio=0.14),
            Create(bridge_bar),
            neon_pulse(bridge_bar, C_FLOW, run_time=1.0),
            run_time=1.05,
        )
        self.wait(1.2)

        # Real-Image Pass + Ending
        self.real_pass(
            ['patch', 'embed', 'block0', 'blocks', 'pool'],
            titles=['Patch 14×14', '+CLS +Pos', 'Block 1', 'Block 12', 'CLS 토큰'],
            mode='tokens',
            op_labels=['14×14분할', '+CLS/Pos', 'LS+Attn', 'LS+Attn×11', 'CLS추출'],
        )

        self.ending(f"CLS 토큰 ({shape_text(stage(d, 'norm'))})", head_in)

    def pretrain_diagram(self, pil_inp, color: str) -> None:
        """Real-photo Global/Local crops + iBOT patch masking + Teacher/Student EMA + 3 SSL losses."""
        orig_mob = pil_to_image_mob(pil_inp, height=1.65, pixelated=False).move_to(LEFT * 5.65 + UP * 0.05)
        orig_fr = SurroundingRectangle(orig_mob, color=C_INPUT, buff=0.015, stroke_width=2.2)
        orig_lbl = T("실제 입력", 13, C_INPUT, weight="BOLD").next_to(orig_fr, DOWN, buff=0.1)
        orig_grp = Group(orig_mob, orig_fr, orig_lbl)

        # 2 real Global crops (wide road views) & 2 real Local crops (tight pothole/road detail)
        g1_mob = crop_pil_region(pil_inp, (0.0, 0.0, 0.82, 0.82), height=0.84)
        g2_mob = crop_pil_region(pil_inp, (0.18, 0.18, 1.0, 1.0), height=0.84)
        l1_mob = crop_pil_region(pil_inp, (0.24, 0.42, 0.72, 0.90), height=0.62)
        l2_mob = crop_pil_region(pil_inp, (0.42, 0.30, 0.86, 0.74), height=0.62)

        g1 = Group(g1_mob, SurroundingRectangle(g1_mob, color=C_FLOW, buff=0.01, stroke_width=2.0)).move_to(LEFT * 3.8 + UP * 1.42)
        g2 = Group(g2_mob, SurroundingRectangle(g2_mob, color=C_FLOW, buff=0.01, stroke_width=2.0)).move_to(LEFT * 3.8 + UP * 0.42)
        l1 = Group(l1_mob, SurroundingRectangle(l1_mob, color=C_POS, buff=0.01, stroke_width=2.0)).move_to(LEFT * 3.8 + DOWN * 0.56)
        l2 = Group(l2_mob, SurroundingRectangle(l2_mob, color=C_POS, buff=0.01, stroke_width=2.0)).move_to(LEFT * 3.8 + DOWN * 1.34)

        g_lbl = T("Global ×2", 13, C_FLOW, weight="BOLD").next_to(g1, UP, buff=0.08)
        l_lbl = T("Local ×N", 13, C_POS, weight="BOLD").next_to(l2, DOWN, buff=0.08)

        # Student iBOT masked real image tiles
        mask_grid, _, mask_rects = make_masked_tiles(
            pil_inp, 4, 4, 1.15, masked_indices=(1, 5, 6, 9, 10, 14), gap=0.025,
        )
        mask_grid.move_to(LEFT * 2.05 + DOWN * 1.18)
        for m in mask_rects:
            m.shift(LEFT * 2.05 + DOWN * 1.18)
        mask_lbl = T("iBOT 마스킹", 12, C_HEAD, weight="BOLD").next_to(mask_grid, DOWN, buff=0.1)

        teacher = Box("Teacher ViT", "Global만 입력 (EMA)", C_FROZEN, 2.5, 0.96, 17, 13).move_to(RIGHT * 0.65 + UP * 1.2)
        student = Box("Student ViT", "전체 crop + 마스킹", color, 2.5, 0.96, 17, 13).move_to(RIGHT * 0.65 + DOWN * 1.18)

        a_ema = Arrow(student.get_top(), teacher.get_bottom(), buff=0.08, color=C_SKIP, stroke_width=3.0, tip_length=0.14)
        ema_pill = pill("EMA 모멘텀", C_SKIP, size=12, pad_x=0.12, pad_y=0.05).next_to(a_ema, RIGHT, buff=0.12)

        loss1 = Box("DINO loss", "CLS 일치", C_HEAD, 2.55, 0.82, 16, 13).move_to(RIGHT * 4.75 + UP * 1.2)
        loss2 = Box("iBOT loss", "마스킹 패치 복원", C_HEAD, 2.55, 0.82, 16, 13).move_to(RIGHT * 4.75 + UP * 0.01)
        loss3 = Box("KoLeo 정규화", "특징 분산", C_HEAD, 2.55, 0.82, 16, 13).move_to(RIGHT * 4.75 + DOWN * 1.18)

        self.play(FadeIn(orig_grp), run_time=0.5)
        self.play(
            LaggedStart(
                FadeIn(g1, shift=RIGHT * 0.35),
                FadeIn(g2, shift=RIGHT * 0.35),
                FadeIn(l1, shift=RIGHT * 0.35),
                FadeIn(l2, shift=RIGHT * 0.35),
                lag_ratio=0.12,
            ),
            FadeIn(g_lbl),
            FadeIn(l_lbl),
            run_time=0.85,
        )
        self.play(FadeIn(mask_grid), FadeIn(mask_lbl), run_time=0.45)
        self.play(LaggedStart(*[FadeIn(m, scale=1.18) for m in mask_rects], lag_ratio=0.08), run_time=0.6)

        arr_g = VGroup(
            Arrow(g1.get_right(), teacher.get_left() + UP * 0.15, buff=0.08, color=C_FLOW, stroke_width=2.0, tip_length=0.11),
            Arrow(g2.get_right(), teacher.get_left() + DOWN * 0.15, buff=0.08, color=C_FLOW, stroke_width=2.0, tip_length=0.11),
        )
        arr_s = VGroup(
            Arrow(l1.get_right(), mask_grid.get_left() + UP * 0.2, buff=0.08, color=C_POS, stroke_width=1.8, tip_length=0.1),
            Arrow(l2.get_right(), mask_grid.get_left() + DOWN * 0.2, buff=0.08, color=C_POS, stroke_width=1.8, tip_length=0.1),
            Arrow(mask_grid.get_right(), student.get_left(), buff=0.08, color=C_CYAN, stroke_width=2.2, tip_length=0.11),
        )

        self.play(
            FadeIn(teacher),
            FadeIn(student),
            LaggedStart(*[GrowArrow(a) for a in arr_g], lag_ratio=0.1),
            LaggedStart(*[GrowArrow(a) for a in arr_s], lag_ratio=0.1),
            run_time=0.75,
        )
        self.play(
            GrowArrow(a_ema),
            FadeIn(ema_pill),
            neon_pulse(a_ema, C_SKIP, run_time=0.85),
            run_time=0.9,
        )

        loss_arrs = VGroup(
            Arrow(teacher.get_right(), loss1.get_left() + UP * 0.1, buff=0.08, color=C_FLOW, stroke_width=2.0, tip_length=0.11),
            Arrow(student.get_right() + UP * 0.2, loss1.get_left() + DOWN * 0.15, buff=0.08, color=C_CYAN, stroke_width=2.0, tip_length=0.11),
            Arrow(student.get_right(), loss2.get_left(), buff=0.08, color=C_HEAD, stroke_width=2.0, tip_length=0.11),
            Arrow(student.get_right() + DOWN * 0.2, loss3.get_left(), buff=0.08, color=C_POOL, stroke_width=2.0, tip_length=0.11),
        )
        self.play(
            LaggedStart(FadeIn(loss1), FadeIn(loss2), FadeIn(loss3), lag_ratio=0.12),
            LaggedStart(*[GrowArrow(a) for a in loss_arrs], lag_ratio=0.08),
            multi_pulse(list(loss_arrs), C_HEAD, run_time=0.95, lag_ratio=0.12),
            run_time=1.1,
        )
        self.caption(
            "Meta가 레이블 없이 LVD-142M으로 Student가 Teacher를 모방하도록 자기증류 학습 (Oquab et al., 2023)",
            wait=1.2,
        )
