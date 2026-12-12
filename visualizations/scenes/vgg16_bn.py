"""VGG16BN architecture scene — RGB decomposition, 3x3 conv scan, 2x2 MaxPool, 5-block pyramid."""

from __future__ import annotations

from manim import (
    DOWN, LEFT, RIGHT, UP, UL, UR, DL, DR,
    AnimationGroup, Arrow, Create, Dot, FadeIn, FadeOut, Group, GrowArrow,
    Indicate, LaggedStart, Rectangle, Square, SurroundingRectangle, Transform, VGroup,
)

from common import (
    C_CYAN, C_FLOW, C_INPUT, C_PANEL, C_POOL, C_SUB, C_TEXT, C_TRAIN, FONT,
    ArchScene, Box, T, act_image, feature_slab, fit, hw, input_slab, pill,
    shape_text, slab_arrows, slab_path, slab_row, stage,
)
from mechanics import (
    conv_kernel_step_overlay, neon_pulse, receptive_field_rays, rgb_channel_planes,
)


class VGG16BN(ArchScene):
    ARCH_KEY = "vgg16_bn_full"
    TITLE = "VGG16-BN"
    SUBTITLE = "3×3 합성곱 13층 + MaxPool 5회: 공간은 줄이고 채널은 늘린다"
    FAMILY_TAG = "CLASSICAL CNN"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()

        self.intro()

        # ① Real-Image RGB Decomposition -> 3x3 Convolution -> Stacked Feature Channels
        self._section_rgb_conv(d, det, color)
        self.clear_stage()

        # ② 2x2 MaxPool Spatial Compression + 5-Block Pyramid
        self._section_maxpool_and_pyramid(d, det, color)
        self.clear_stage()

        # ③ Real-Image Pass + Ending
        self.real_pass(
            ["block1", "block2", "block3", "block4", "block5"],
            titles=["Block 1", "Block 2", "Block 3", "Block 4", "Block 5"],
            mode="conv",
            op_labels=["3×3+Pool", "3×3+Pool", "3×3+Pool", "3×3+Pool", "3×3+Pool"],
        )
        self.ending(f"GAP {shape_text(stage(d, 'block5'))}", d["head"]["in"][0])

    # ------------------------------------------------------------------ Section ①
    def _section_rgb_conv(self, d: dict, det: dict, color: str) -> None:
        k = det["kernel"]
        in_size = d["image_size"]
        b1_ch = det["blocks"][0]["channels"]
        b1_st = stage(d, "block1")

        self.section(f"① RGB 채널 분해 → {k}×{k} 합성곱 → {b1_ch}개 특징 맵")

        left_center = LEFT * 4.15 + DOWN * 0.15
        right_center = RIGHT * 3.85 + DOWN * 0.15

        # Original real pothole photo
        raw_img = act_image(self.ARCH_KEY, "pothole", "input", 2.2, pixelated=False).move_to(left_center)
        raw_frame = SurroundingRectangle(raw_img, color=C_INPUT, buff=0.02, stroke_width=2.2)
        raw_lbl = T(f"입력 도로 사진 ({in_size}×{in_size}×3)", 15, C_SUB).next_to(raw_frame, DOWN, buff=0.14)
        raw_grp = Group(raw_img, raw_frame, raw_lbl)

        self.play(FadeIn(raw_grp, shift=RIGHT * 0.2), run_time=0.6)
        self.caption("입력 도로 사진을 R·G·B 3개 색상 채널로 분해")

        # Peel apart diagonally into 3 tinted R, G, B planes
        planes_grp, [r_card, g_card, b_card] = rgb_channel_planes(self.ARCH_KEY, "pothole", height=2.2)
        planes_grp.move_to(left_center)
        self.play(FadeOut(raw_img), FadeOut(raw_frame), FadeIn(planes_grp), run_time=0.35)

        r_badge = pill("R", "#ef4444", size=12, pad_x=0.12, pad_y=0.05)
        g_badge = pill("G", "#22c55e", size=12, pad_x=0.12, pad_y=0.05)
        b_badge = pill("B", "#3b82f6", size=12, pad_x=0.12, pad_y=0.05)

        peel = 0.34
        self.play(
            r_card.animate.shift(LEFT * peel + UP * peel),
            b_card.animate.shift(RIGHT * peel + DOWN * peel),
            raw_lbl.animate.shift(DOWN * 0.32),
            run_time=0.8,
        )
        r_badge.next_to(r_card.get_corner(UL), DR, buff=0.06)
        g_badge.next_to(g_card.get_corner(UL), DR, buff=0.06)
        b_badge.next_to(b_card.get_corner(UL), DR, buff=0.06)
        self.play(FadeIn(r_badge), FadeIn(g_badge), FadeIn(b_badge), run_time=0.35)

        # Operator badge in center-top
        op_box = Box(
            f"Conv {k}×{k} (pad 1)",
            f"BatchNorm → ReLU  (3 → {b1_ch}ch)",
            color,
            width=3.25,
            height=0.86,
            title_size=16,
            sub_size=13,
        ).move_to(UP * 1.65 + LEFT * 0.05)

        # Output Block 1 real activation map backed by layered depth frames (64 filters)
        b1_img = act_image(self.ARCH_KEY, "pothole", "block1", 2.0, pixelated=True).move_to(right_center)
        depth_frames = VGroup()
        for idx in range(4, 0, -1):
            df = Rectangle(
                width=b1_img.width,
                height=b1_img.height,
                stroke_color=color,
                stroke_width=1.4,
                stroke_opacity=0.55,
                fill_color=color,
                fill_opacity=0.12,
            ).move_to(right_center + RIGHT * (0.11 * idx) + UP * (0.09 * idx))
            depth_frames.add(df)
        b1_frame = SurroundingRectangle(b1_img, color=color, buff=0.02, stroke_width=2.4)
        b1_title = T(f"Block 1 특징 맵 ({b1_ch} 필터)", 16, C_TEXT, weight="BOLD").next_to(
            depth_frames[0], UP, buff=0.1
        )
        b1_sub = T(f"출력 {shape_text(b1_st)} · 엣지/균열/구멍", 13, C_SUB).next_to(b1_frame, DOWN, buff=0.14)
        out_prism = Group(depth_frames, b1_img, b1_frame, b1_title, b1_sub)

        self.play(
            FadeIn(op_box, shift=DOWN * 0.15),
            FadeIn(out_prism, shift=LEFT * 0.2),
            run_time=0.75,
        )
        self.caption(f"Conv {k}×{k} (pad 1) → BatchNorm → ReLU: 공간 크기 유지, 채널 3 → {b1_ch} 확장")

        # Slide 3x3 kernel across 4 distinct positions with receptive field rays into Block 1
        grid_n = 7
        positions = [(0, 0), (0, 4), (3, 2), (4, 4)]

        def _dst_point(r: int, c: int):
            fx = (c + 1.5) / grid_n
            fy = (r + 1.5) / grid_n
            x = b1_img.get_left()[0] + fx * b1_img.width
            y = b1_img.get_top()[1] - fy * b1_img.height
            return [x, y, 0.0]

        r0, c0 = positions[0]
        kernel = conv_kernel_step_overlay(b_card[0], grid_n, r0, c0, k_size=3, color=C_FLOW)
        pt0 = _dst_point(r0, c0)
        rays = receptive_field_rays(kernel, pt0, color=C_FLOW, stroke_width=1.5, opacity=0.78)
        target_dot = Dot(pt0, radius=0.065, color=C_FLOW)

        self.play(Create(kernel), Create(rays), FadeIn(target_dot), run_time=0.45)
        for r, c in positions[1:]:
            next_k = conv_kernel_step_overlay(b_card[0], grid_n, r, c, k_size=3, color=C_FLOW)
            pt = _dst_point(r, c)
            next_rays = receptive_field_rays(next_k, pt, color=C_FLOW, stroke_width=1.5, opacity=0.78)
            self.play(
                Transform(kernel, next_k),
                Transform(rays, next_rays),
                target_dot.animate.move_to(pt),
                run_time=0.65,
            )
        self.wait(0.6)
        self.play(FadeOut(kernel), FadeOut(rays), FadeOut(target_dot), run_time=0.35)

    # ------------------------------------------------------------------ Section ②
    def _section_maxpool_and_pyramid(self, d: dict, det: dict, color: str) -> None:
        n_blocks = len(det["blocks"])
        self.section(f"② 2×2 MaxPool 공간 압축 & {n_blocks}-블록 피라미드")

        # --- Beat 2A: Interactive 2x2 MaxPool on a 4x4 numeric/shaded feature patch ---
        vals = [
            [0.2, 0.8, 0.1, 0.3],
            [0.4, 0.5, 0.9, 0.2],
            [0.7, 0.3, 0.2, 0.4],
            [0.1, 0.6, 0.5, 0.8],
        ]
        cell_s = 0.66
        src_cells: list[list[VGroup]] = []
        src_flat = VGroup()
        for r in range(4):
            row_cells = []
            for c in range(4):
                v = vals[r][c]
                sq = Square(
                    cell_s,
                    stroke_color=color,
                    stroke_width=1.6,
                    fill_color=color,
                    fill_opacity=0.10 + 0.55 * v,
                )
                txt = T(f"{v:.1f}", 15, C_TEXT, weight="BOLD").move_to(sq)
                cell = VGroup(sq, txt)
                row_cells.append(cell)
                src_flat.add(cell)
            src_cells.append(row_cells)
        src_flat.arrange_in_grid(rows=4, cols=4, buff=0.03).move_to(LEFT * 3.1 + UP * 0.05)
        src_lbl = T("4×4 특징 패치", 16, C_SUB).next_to(src_flat, DOWN, buff=0.18)

        # Target 2x2 pooled grid
        dst_cell_s = 0.82
        dst_slots: list[list[Square]] = []
        dst_flat = VGroup()
        for r in range(2):
            row_slots = []
            for c in range(2):
                sq = Square(
                    dst_cell_s,
                    stroke_color=C_POOL,
                    stroke_width=1.8,
                    fill_color=C_PANEL,
                    fill_opacity=0.65,
                )
                row_slots.append(sq)
                dst_flat.add(sq)
            dst_slots.append(row_slots)
        dst_flat.arrange_in_grid(rows=2, cols=2, buff=0.05).move_to(RIGHT * 2.95 + UP * 0.05)
        dst_lbl = T("2×2 MaxPool 출력 (H/2 × W/2)", 16, C_POOL, weight="BOLD").next_to(dst_flat, DOWN, buff=0.18)

        mid_arrow = Arrow(src_flat.get_right() + RIGHT * 0.25, dst_flat.get_left() + LEFT * 0.25,
                          color=C_FLOW, stroke_width=3.0, tip_length=0.16)
        mid_lbl = pill("MaxPool 2×2 · stride 2", C_FLOW, size=13).next_to(mid_arrow, UP, buff=0.14)

        self.play(
            FadeIn(src_flat, shift=RIGHT * 0.15),
            FadeIn(src_lbl),
            GrowArrow(mid_arrow),
            FadeIn(mid_lbl),
            FadeIn(dst_flat, shift=LEFT * 0.15),
            FadeIn(dst_lbl),
            run_time=0.75,
        )
        self.caption("2×2 영역에서 최댓값만 추출해 가로·세로 해상도를 절반으로 압축")

        win = Square(cell_s * 2 + 0.06, stroke_color=C_FLOW, stroke_width=3.6, fill_color=C_FLOW, fill_opacity=0.08)
        winners = VGroup()
        for qr in range(2):
            for qc in range(2):
                # Find max cell in this 2x2 quadrant
                quad_coords = [(2 * qr + dr, 2 * qc + dc) for dr in range(2) for dc in range(2)]
                best_r, best_c = max(quad_coords, key=lambda rc: vals[rc[0]][rc[1]])
                q_center = (
                    src_cells[2 * qr][2 * qc].get_center()
                    + src_cells[2 * qr + 1][2 * qc + 1].get_center()
                ) / 2.0

                if qr == 0 and qc == 0:
                    win.move_to(q_center)
                    self.play(Create(win), run_time=0.35)
                else:
                    self.play(win.animate.move_to(q_center), run_time=0.35)

                best_cell = src_cells[best_r][best_c]
                # Create a glowing winner clone that physically moves into the 2x2 output slot
                winner_sq = Square(
                    dst_cell_s,
                    stroke_color=C_FLOW,
                    stroke_width=2.4,
                    fill_color=C_POOL,
                    fill_opacity=0.45 + 0.4 * vals[best_r][best_c],
                ).move_to(dst_slots[qr][qc])
                winner_txt = T(f"{vals[best_r][best_c]:.1f}", 17, C_TEXT, weight="BOLD").move_to(winner_sq)
                winner_dst = VGroup(winner_sq, winner_txt)

                mover = best_cell.copy()
                mover[0].set_stroke(C_FLOW, width=3.2)
                self.play(
                    Indicate(best_cell, color=C_FLOW, scale_factor=1.12, run_time=0.3),
                    Transform(mover, winner_dst, run_time=0.55),
                )
                winners.add(mover)

        self.wait(0.6)
        self.clear_stage(keep_section=True, run_time=0.4)

        # --- Beat 2B: Full 5-Block Slab Pyramid ---
        in_size = d["image_size"]
        slabs = [input_slab(in_size)]
        for i, blk in enumerate(det["blocks"], start=1):
            st = stage(d, f"block{i}")
            slabs.append(feature_slab(st, color, f"Block {i}", f"Conv×{blk['convs']}\n{shape_text(st)}"))

        row = slab_row(slabs, buff=0.5, max_w=12.4, max_h=4.1).move_to(UP * 0.05)
        arrows = slab_arrows(slabs)

        self.play(FadeIn(slabs[0], shift=RIGHT * 0.15), run_time=0.4)
        for s, a in zip(slabs[1:], arrows):
            self.play(GrowArrow(a), FadeIn(s, shift=RIGHT * 0.18), run_time=0.38)

        spatial_seq = "→".join([str(in_size)] + [str(hw(stage(d, f"block{i}"))) for i in range(1, n_blocks + 1)])
        ch_seq = "→".join(["3"] + [str(b["channels"]) for b in det["blocks"]])
        self.caption(f"공간 {spatial_seq}  |  채널 {ch_seq}  (총 Conv {det['conv_layers']}층)")
        self.play(neon_pulse(slab_path(slabs), C_FLOW, run_time=2.2))
        self.wait(0.8)
