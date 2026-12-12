"""DeepLabV3ResNet50 architecture scene (split from seg.py).

The original segmentation head is drawn as removed; the project's
classification path (dilated ResNet-50 -> 5-branch ASPP -> refine -> GAP -> CommonHead)
is shown with real pothole/normal activation maps.
"""

from __future__ import annotations

from manim import (
    DOWN, LEFT, RIGHT, UP, Arrow, Create, FadeIn, FadeOut, Group, GrowArrow,
    LaggedStart, SurroundingRectangle, VGroup,
)

from common import (
    C_BORDER, C_CYAN, C_FLOW, C_POOL, C_REMOVED, C_SKIP, C_SUB, C_TEXT, FONT,
    ArchScene, Box, T, act_image, arrow, atrous_kernel_overlay, channels,
    feature_card, feature_slab, hw, input_slab, multi_pulse, neon_pulse,
    patch_grid, pill, polyline, removed_tag, shape_text, slab_arrows,
    slab_path, slab_row, stage,
)

C_ASPP = ["#38bdf8", "#22d3ee", "#2dd4bf", "#34d399", "#a3e635"]


class DeepLabV3ResNet50(ArchScene):
    ARCH_KEY = "deeplabv3_resnet50_full"
    TITLE = "DeepLabV3 (ResNet-50)"
    SUBTITLE = "Dilated 인코더 → 5분기 병렬 ASPP → 특징 정제 → Pool → 분류"
    FAMILY_TAG = "ATROUS PYRAMID → CLS"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()
        self.intro()

        # -------------------------------------------------- Section 1: Dilated ResNet-50 + Atrous Demo
        out_side = hw(stage(d, "enc_layer4"))
        out_stride = d["image_size"] // out_side
        self.section(f"① Dilated ResNet-50: 해상도 유지({out_side}×{out_side}) + Atrous 팽창 합성곱")

        slabs = [input_slab(d["image_size"])]
        dil = {layer["name"]: layer["dilation"][0] for layer in det["encoder_layers"]}
        for i in range(1, 5):
            st = stage(d, f"enc_layer{i}")
            d_val = dil[f"layer{i}"]
            extra = f"dilation {d_val}" if d_val > 1 else "stride"
            sc = C_CYAN if d_val > 1 else color
            slabs.append(feature_slab(st, sc, f"Stage {i}", f"{extra}\n{shape_text(st)}", label_size=15))

        row = slab_row(slabs, buff=0.60, max_w=10.6, max_h=2.35).move_to(UP * 1.02)
        arrows = slab_arrows(slabs)

        stride_badge = pill(
            f"Output Stride {out_stride} ({out_side}×{out_side} 유지 · 일반 ResNet은 7×7)",
            C_CYAN, size=13,
        ).move_to([2.45, 2.28, 0])

        self.play(FadeIn(slabs[0]), run_time=0.4)
        for s, a in zip(slabs[1:], arrows):
            self.play(GrowArrow(a), FadeIn(s, shift=RIGHT * 0.16), run_time=0.38)
        self.play(FadeIn(stride_badge, shift=DOWN * 0.1), run_time=0.4)
        self.play(neon_pulse(slab_path(slabs), C_CYAN, run_time=1.2))

        # Compact Standard 3x3 (d=1) vs Atrous 3x3 (d=2, d=4) comparison below slabs
        dil_demos = [
            (1, "표준 3×3 (d=1)", "3×3 수용영역", C_FLOW),
            (dil["layer3"], f"Atrous 3×3 (d={dil['layer3']})", f"{2 * dil['layer3'] + 1}×{2 * dil['layer3'] + 1} 수용영역", C_CYAN),
            (dil["layer4"], f"Atrous 3×3 (d={dil['layer4']})", f"{2 * dil['layer4'] + 1}×{2 * dil['layer4'] + 1} 수용영역", C_SKIP),
        ]
        demo_xs = [-3.9, 0.0, 3.9]
        grid_side = 1.44
        cell_step = grid_side / 9.0
        demo_cards = VGroup()
        for x_pos, (rate, title_str, sub_str, col) in zip(demo_xs, dil_demos):
            grid = patch_grid(9, grid_side, color=C_BORDER, stroke=0.9).move_to([x_pos - 0.85, -1.48, 0])
            overlay = atrous_kernel_overlay(grid.get_center(), step=cell_step, rate=rate, color=col, dot_r=0.042)
            lbl = VGroup(
                T(title_str, 14, col, weight="BOLD"),
                T(sub_str, 12, C_TEXT),
                T("동일한 9개 가중치", 11, C_SUB),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06).next_to(grid, RIGHT, buff=0.18)
            demo_cards.add(VGroup(grid, overlay, lbl))

        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in demo_cards], lag_ratio=0.25), run_time=1.35)
        self.caption(
            f"Output stride {out_stride}: Stage 3·4는 해상도({out_side}×{out_side})를 유지한 채 "
            f"커널 사이 간격(dilation {dil['layer3']}·{dil['layer4']})으로 수용영역 확장",
            wait=2.0,
        )

        # -------------------------------------------------- Section 2: 5-Branch Parallel ASPP on REAL Maps
        self.clear_stage()
        self.section("② 5분기 병렬 ASPP: 실제 도로 특징을 5개 스케일로 동시 분석")

        enc_out = stage(d, "enc_layer4")
        enc_card = feature_card(
            act_image(self.ARCH_KEY, "pothole", "enc_layer4", height=1.82, pixelated=True),
            "Stage 4 출력",
            shape_text(enc_out),
            accent=color, font=FONT, title_size=14, sub_size=11,
        ).move_to([-5.25, 0.0, 0])

        self.play(FadeIn(enc_card, shift=RIGHT * 0.2), run_time=0.55)

        branch_ys = [1.90, 0.95, 0.0, -0.95, -1.90]
        branch_groups: list[Group] = []
        branch_boxes: list[Box] = []
        branch_thumbs: list[Group] = []
        fan_arrows = VGroup()

        for i, (b, y_pos) in enumerate(zip(det["aspp_branches"], branch_ys)):
            col = C_ASPP[i % len(C_ASPP)]
            if b["type"] == "1x1":
                title_b, sub_b = "1×1 Conv", f"점별 · {b['out']}ch"
            elif b["type"] == "atrous3x3":
                title_b, sub_b = f"3×3 rate {b['rate']}", f"팽창 · {b['out']}ch"
            else:
                title_b, sub_b = "Image Pool", f"GAP→Up · {b['out']}ch"

            b_box = Box(title_b, sub_b, col, width=2.05, height=0.70, title_size=14, sub_size=11)
            b_img = act_image(self.ARCH_KEY, "pothole", f"aspp_b{i}", height=0.70, pixelated=True)
            b_fr = SurroundingRectangle(b_img, color=col, buff=0.015, stroke_width=1.8)
            b_thumb = Group(b_img, b_fr).next_to(b_box, RIGHT, buff=0.12)
            row_grp = Group(b_box, b_thumb).move_to([-1.65, y_pos, 0])

            branch_groups.append(row_grp)
            branch_boxes.append(b_box)
            branch_thumbs.append(b_thumb)
            fan_arrows.add(
                Arrow(
                    enc_card.frame.get_right(),
                    b_box.get_left(),
                    buff=0.08, color=col, stroke_width=2.0, tip_length=0.11,
                )
            )

        self.play(
            LaggedStart(*[GrowArrow(a) for a in fan_arrows], lag_ratio=0.10),
            LaggedStart(*[FadeIn(g, shift=RIGHT * 0.14) for g in branch_groups], lag_ratio=0.10),
            run_time=1.45,
        )

        # Flash expanding atrous receptive-field footprints (visual scale 1 -> 2 -> 3) over real Stage 4 map
        step_enc = enc_card.img.width / 7.5
        for vis_rate, col in zip((1, 2, 3), (C_ASPP[1], C_ASPP[2], C_ASPP[3])):
            ring = atrous_kernel_overlay(enc_card.img.get_center(), step=step_enc, rate=vis_rate, color=col, dot_r=0.042)
            self.play(Create(ring, run_time=0.28))
            self.play(FadeOut(ring, run_time=0.16))

        # Converge all 5 branches -> ASPP Concat+1x1 (real aspp_project) -> Refine (real refine)
        proj_in, proj_out = det["aspp_project"]
        proj_card = feature_card(
            act_image(self.ARCH_KEY, "pothole", "aspp_project", height=1.32, pixelated=True),
            "Concat → 1×1",
            f"{proj_in}→{proj_out}ch",
            accent=C_CYAN, font=FONT, title_size=14, sub_size=11,
        ).move_to([2.05, 0.55, 0])

        st_ref = stage(d, "refine")
        refine_card = feature_card(
            act_image(self.ARCH_KEY, "pothole", "refine", height=1.32, pixelated=True),
            "Conv3×3 정제",
            shape_text(st_ref),
            accent=C_POOL, font=FONT, title_size=14, sub_size=11,
        ).move_to([5.05, 0.55, 0])

        join_arrows = VGroup(*[
            Arrow(
                th.get_right(),
                proj_card.frame.get_left(),
                buff=0.08, color=C_ASPP[i % len(C_ASPP)], stroke_width=2.0, tip_length=0.11,
            )
            for i, th in enumerate(branch_thumbs)
        ])
        a_ref = Arrow(
            proj_card.frame.get_right(),
            refine_card.frame.get_left(),
            buff=0.10, color=C_POOL, stroke_width=2.4, tip_length=0.13,
        )

        self.play(LaggedStart(*[GrowArrow(a) for a in join_arrows], lag_ratio=0.08), run_time=0.65)
        paths_aspp = [
            polyline([enc_card.frame.get_right(), b_box.get_center(), th.get_center(), proj_card.frame.get_left()])
            for b_box, th in zip(branch_boxes, branch_thumbs)
        ]
        self.play(
            multi_pulse(paths_aspp, color=C_CYAN, run_time=1.05, lag_ratio=0.08),
            FadeIn(proj_card, scale=0.92, run_time=0.65),
        )
        self.play(
            GrowArrow(a_ref, run_time=0.35),
            neon_pulse(polyline([proj_card.frame.get_right(), refine_card.frame.get_left()]), C_POOL, run_time=0.65),
            FadeIn(refine_card, scale=0.92, run_time=0.55),
        )

        # Uncluttered lower-right corner: removed pixel classifier replaced by GAP
        removed = removed_tag(det["removed"], 3.8).move_to([3.55, -1.68, 0])
        gap_note = pill(
            f"대신 {channels(st_ref)}ch → Global Avg Pool",
            C_POOL, size=13,
        ).next_to(removed, UP, buff=0.18)

        self.play(FadeIn(removed[0]), Create(removed[1]), FadeIn(gap_note, shift=UP * 0.1), run_time=0.75)

        atrous_rates = [str(b["rate"]) for b in det["aspp_branches"] if b["type"] == "atrous3x3"]
        self.caption(
            f"5분기(1×1 · rate {'/'.join(atrous_rates)} · Image Pool) 동시 결합({proj_in}→{proj_out}ch) → "
            f"픽셀 분류 Conv 제거 후 {channels(st_ref)}ch 평균 풀링",
            wait=2.2,
        )

        # -------------------------------------------------- Section 3: Real-Image Pass + Ending
        self.real_pass(
            ["enc_layer1", "enc_layer2", "enc_layer4", "aspp_project", "refine"],
            titles=["Stage 1", "Stage 2", "Stage 4 (dilated)", "ASPP 결합", "Conv3×3 정제"],
            mode="aspp",
            op_labels=["Conv", "Down", "Dilated", "ASPP×5", "Refine"],
        )
        self.ending(f"GAP {shape_text(stage(d, 'refine'))}", d["head"]["in"][0])
