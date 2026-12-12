"""ResNet50 architecture scene — 50-layer pyramid, 3D Bottleneck squeeze-expand + Skip reassembly."""

from __future__ import annotations

from manim import (
    DOWN, LEFT, RIGHT, UP,
    Arrow, Create, FadeIn, FadeOut, Group, GrowArrow, Indicate, LaggedStart,
    VGroup,
)

from common import (
    C_CYAN, C_FLOW, C_INPUT, C_POOL, C_SKIP, C_SUB, C_TEXT, FONT,
    ArchScene, Box, Slab, T, act_image, arrow, feature_slab, fit, input_slab,
    pill, plus_node, polyline, shape_text, slab_arrows, slab_path, slab_row,
    stage,
)
from mechanics import feature_card, neon_pulse


class ResNet50(ArchScene):
    ARCH_KEY = "resnet50_full"
    TITLE = "ResNet-50"
    SUBTITLE = "Bottleneck 블록 16개와 잔차 연결(skip connection)"
    FAMILY_TAG = "RESIDUAL CNN"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()

        self.intro()

        # ① Stem -> 4-Stage Pyramid (50-Layer Overview)
        self._section_pyramid(d, det, color)
        self.clear_stage()

        # ② Inside a Bottleneck Block: 3D Channel Squeeze-Expand + Skip Reassembly on REAL Feature Maps
        self._section_bottleneck_reassembly(d, det, color)
        self.clear_stage()

        # ③ Real-Image Pass + Ending
        layer_blocks = [l["blocks"] for l in det["layers"]]
        self.real_pass(
            ["stem_conv", "layer1", "layer2", "layer3", "layer4"],
            titles=["Stem 7×7", "Stage 1", "Stage 2", "Stage 3", "Stage 4"],
            mode="residual",
            op_labels=["Stem"] + [f"F(x)+x ×{nb}" for nb in layer_blocks],
        )
        self.ending(f"GAP {shape_text(stage(d, 'layer4'))}", d["head"]["in"][0])

    # ------------------------------------------------------------------ Section ①
    def _section_pyramid(self, d: dict, det: dict, color: str) -> None:
        self.section("① Stem → 4-Stage 피라미드 (50층 Bottleneck 구조)")

        slabs = [
            input_slab(d["image_size"]),
            feature_slab(stage(d, "stem_conv"), color, "Conv 7×7", None),
            feature_slab(stage(d, "stem_pool"), color, "MaxPool", None),
        ]
        for i, layer in enumerate(det["layers"], start=1):
            st = stage(d, f"layer{i}")
            slabs.append(feature_slab(st, color, f"Stage {i}", f"×{layer['blocks']}\n{shape_text(st)}"))

        row = slab_row(slabs, buff=0.42, max_w=12.6, max_h=4.0).move_to(UP * 0.05)
        arrows = slab_arrows(slabs)

        self.play(FadeIn(slabs[0], shift=RIGHT * 0.15), run_time=0.4)
        for s, a in zip(slabs[1:], arrows):
            self.play(GrowArrow(a), FadeIn(s, shift=RIGHT * 0.18), run_time=0.35)

        total_blocks = sum(l["blocks"] for l in det["layers"])
        block_sum = "+".join(str(l["blocks"]) for l in det["layers"])
        self.caption(f"Bottleneck {block_sum} = {total_blocks}개 (각 3층) + Stem + 헤드 → 50층 구조")
        self.play(neon_pulse(slab_path(slabs), C_FLOW, run_time=2.2))
        self.wait(1.4)

    # ------------------------------------------------------------------ Section ②
    def _section_bottleneck_reassembly(self, d: dict, det: dict, color: str) -> None:
        self.section("② Bottleneck 채널 압축·복원 + Skip 잔차 합산 (y = F(x) + x)")

        st_in = stage(d, "stem_pool")
        st_out = stage(d, "layer1")
        b = det["layers"][0]["bottleneck"]  # [64, 64, 256]

        # Left: REAL stem_pool pothole activation card
        in_img = act_image(self.ARCH_KEY, "pothole", "stem_pool", 1.5, pixelated=True)
        in_card = feature_card(in_img, "입력 x (Stem Pool)", shape_text(st_in), accent=C_INPUT, font=FONT)
        in_card.move_to(LEFT * 5.15 + UP * 0.15)

        # Center: 3D Slab prisms of physically changing channel depth (hourglass bottleneck)
        # Wide-ish input -> thin squeezed 1x1 (64ch) -> 3x3 spatial conv (64ch) -> expanded 1x1 (256ch)
        s1 = Slab(1.38, 0.20, C_CYAN, thickness=0.22, label="1×1 압축", sub=f"{b[0]}ch", label_size=13)
        s2 = Slab(1.38, 0.20, color, thickness=0.22, label="3×3 Conv", sub=f"{b[1]}ch", label_size=13)
        s3 = Slab(1.38, 0.72, color, thickness=0.28, label="1×1 확장", sub=f"{b[2]}ch", label_size=13)

        bottle_slabs = VGroup(s1, s2, s3).arrange(RIGHT, buff=0.68, aligned_edge=DOWN)
        for s in (s2, s3):
            s.shift(UP * (s1.body.get_center()[1] - s.body.get_center()[1]))
        bottle_slabs.move_to(LEFT * 0.55 + DOWN * 0.05)
        b_arrows = slab_arrows([s1, s2, s3], color=color)

        # Reassembly ⊕ node
        plus = plus_node(C_SKIP).move_to(RIGHT * 2.85 + UP * 0.15)

        # Right: REAL layer1 output activation card
        out_img = act_image(self.ARCH_KEY, "pothole", "layer1", 1.5, pixelated=True)
        out_card = feature_card(out_img, "출력 y = F(x)+x", shape_text(st_out), accent=C_SKIP, font=FONT)
        out_card.move_to(RIGHT * 5.15 + UP * 0.15)

        a_in = Arrow(in_card.frame.get_right(), s1.body.get_left(), buff=0.1, color=color,
                     stroke_width=2.4, tip_length=0.13)
        a_to_plus = Arrow(s3.body.get_right(), plus.get_left(), buff=0.1, color=color,
                          stroke_width=2.4, tip_length=0.13)
        a_out = Arrow(plus.get_right(), out_card.frame.get_left(), buff=0.1, color=C_SKIP,
                      stroke_width=2.6, tip_length=0.14)

        # Top Skip Connection highway (purple)
        skip_y = 1.62
        p_split = in_card.frame.get_right() + RIGHT * 0.12
        skip_pts = [
            p_split,
            [p_split[0], skip_y, 0.0],
            [plus.get_center()[0], skip_y, 0.0],
            plus.get_top() + UP * 0.02,
        ]
        skip_line = polyline(skip_pts).set_stroke(C_SKIP, 2.8)
        skip_tip = Arrow(
            plus.get_top() + UP * 0.28,
            plus.get_top() + UP * 0.02,
            buff=0,
            color=C_SKIP,
            stroke_width=2.8,
            tip_length=0.13,
        )
        skip_badge = pill("Skip x  (첫 블록: 1×1 projection)", C_SKIP, size=13).move_to(
            [(p_split[0] + plus.get_center()[0]) / 2.0, skip_y + 0.36, 0.0]
        )
        fx_lbl = T("주 경로 F(x)", 13, C_CYAN, weight="BOLD").next_to(bottle_slabs, UP, buff=0.14)

        # Animate build-up
        self.play(FadeIn(in_card, shift=RIGHT * 0.2), run_time=0.55)
        self.play(
            GrowArrow(a_in),
            LaggedStart(FadeIn(s1, shift=RIGHT * 0.15), GrowArrow(b_arrows[0]),
                        FadeIn(s2, shift=RIGHT * 0.15), GrowArrow(b_arrows[1]),
                        FadeIn(s3, shift=RIGHT * 0.15), lag_ratio=0.18),
            FadeIn(fx_lbl),
            run_time=1.35,
        )
        self.caption("1×1로 채널을 좁혀 3×3 연산량을 줄이고 다시 4배 확장 (모래시계형 Bottleneck)")
        self.play(Indicate(s2.body, color=C_FLOW, scale_factor=1.08), run_time=0.55)

        self.play(
            GrowArrow(a_to_plus),
            FadeIn(plus, scale=0.8),
            Create(skip_line),
            FadeIn(skip_tip),
            FadeIn(skip_badge, shift=DOWN * 0.12),
            run_time=0.9,
        )
        self.caption("Bottleneck 출력 F(x)와 Skip 입력 x를 (+)에서 합산 → 깊어져도 기울기 보존")

        # Synchronized dual neon pulses colliding at ⊕ -> revealing REAL layer1 card
        main_path = polyline([
            in_card.frame.get_right(),
            s1.body.get_center(),
            s2.body.get_center(),
            s3.body.get_center(),
            plus.get_center(),
        ])
        skip_path = polyline(skip_pts)
        self.play(
            neon_pulse(main_path, C_CYAN, run_time=1.35),
            neon_pulse(skip_path, C_SKIP, run_time=1.35),
        )
        self.play(
            Indicate(plus, color=C_FLOW, scale_factor=1.35, run_time=0.45),
            GrowArrow(a_out),
            FadeIn(out_card, shift=LEFT * 0.2),
        )

        # Compact 4-Stage Bottleneck summary strip cleanly below
        strip_items = VGroup()
        for i, lyr in enumerate(det["layers"], start=1):
            bn = lyr["bottleneck"]
            st_i = Box(
                f"Stage {i}  (×{lyr['blocks']})",
                f"[{bn[0]}, {bn[1]}, {bn[2]}]  s={lyr['first_stride'][0]}",
                color,
                width=2.95,
                height=0.66,
                title_size=14,
                sub_size=12,
                fill_opacity=0.14,
            )
            strip_items.add(st_i)
        strip_items.arrange(RIGHT, buff=0.22)
        fit(strip_items, 12.6)
        strip_items.move_to(DOWN * 2.02)
        self.play(LaggedStart(*[FadeIn(it, shift=UP * 0.15) for it in strip_items], lag_ratio=0.1), run_time=0.65)
        self.wait(2.0)
