"""YOLO11mSeg architecture scene (split from seg.py).

The original Segment head (detect + mask protos) is drawn as removed; the project's
classification path (Backbone -> FPN/PAN Neck -> P3/P4/P5 GAP Concat -> CommonHead)
is shown with real pothole/normal activation maps.
"""

from __future__ import annotations

from manim import (
    DOWN, LEFT, RIGHT, UP, Arrow, Create, FadeIn, FadeOut, Group, GrowArrow,
    LaggedStart, Line, SurroundingRectangle, Transform, VGroup,
)

from common import (
    C_CYAN, C_FLOW, C_HEAD, C_POOL, C_REMOVED, C_SKIP, C_SUB, C_TEXT,
    ArchScene, Box, T, act_image, arrow, channels, hw, multi_pulse, neon_pulse,
    pill, polyline, removed_tag, shape_text, stage, vector_barcode,
)

C_DEC = "#8b5cf6"


def _pyramid_node(
    arch_key: str,
    sid: str,
    title: str,
    sub: str,
    color: str,
    thumb_side: str = "left",
    box_w: float = 1.62,
    box_h: float = 0.78,
    thumb_h: float = 0.74,
) -> Group:
    """Compact pyramid block + real activation thumbnail (Group, never VGroup)."""
    img = act_image(arch_key, "pothole", sid, height=thumb_h, pixelated=True)
    fr = SurroundingRectangle(img, color=color, buff=0.015, stroke_width=1.8)
    thumb = Group(img, fr)
    box = Box(title, sub, color, box_w, box_h, title_size=13, sub_size=11)
    if thumb_side == "left":
        thumb.next_to(box, LEFT, buff=0.08)
    else:
        thumb.next_to(box, RIGHT, buff=0.08)
    g = Group(thumb, box)
    g.box = box
    g.thumb = thumb
    return g


class YOLO11mSeg(ArchScene):
    ARCH_KEY = "yolo11m_seg_full"
    TITLE = "YOLO11m-seg 기반 분류기"
    SUBTITLE = "Backbone + FPN/PAN Neck → P3·P4·P5 각각 풀링 → 결합 → 분류"
    FAMILY_TAG = "MULTI-SCALE NECK → CLS"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()
        dec_color = C_DEC if color != "#4b5563" else color
        layers = det["layers"]

        # Verify JSON topology before animating
        concat_from = {l["idx"]: l["from"] for l in layers if l["type"] == "Concat"}
        expected = {12: [-1, 6], 15: [-1, 4], 18: [-1, 13], 21: [-1, 10]}
        if concat_from != expected or det["neck_indices"] != [16, 19, 22]:
            raise ValueError(f"Unexpected YOLO11 topology: concat={concat_from} neck={det['neck_indices']}")

        L = lambda i: stage(d, f"L{i}")  # noqa: E731
        self.intro()

        # -------------------------------------------------- Section 1: Backbone Pyramid + SPPF & C2PSA
        self.section(f"① Backbone 피라미드 (L0–L{det['n_backbone_layers'] - 1}): 해상도 축소 + SPPF·C2PSA")

        y_stem, y_p3, y_p4, y_p5 = 1.98, 0.88, -0.56, -2.00

        stem_box = Box(
            "Stem (L0–2)", shape_text(L(2)), color,
            width=2.15, height=0.56, title_size=13, sub_size=11,
        ).move_to([-4.65, y_stem, 0])

        c3_node = _pyramid_node(
            self.ARCH_KEY, "L4", "C3 (L3–4)", shape_text(L(4)), color,
            thumb_side="left", box_w=1.62, box_h=0.78, thumb_h=0.74,
        ).move_to([-4.65, y_p3, 0])

        c4_node = _pyramid_node(
            self.ARCH_KEY, "L6", "C4 (L5–6)", shape_text(L(6)), color,
            thumb_side="left", box_w=1.62, box_h=0.78, thumb_h=0.74,
        ).move_to([-4.65, y_p4, 0])

        c5_node = _pyramid_node(
            self.ARCH_KEY, "L10", "C5+SPPF+C2PSA", f"L7–10 · {shape_text(L(10))}", color,
            thumb_side="left", box_w=1.85, box_h=0.78, thumb_h=0.74,
        ).move_to([-4.55, y_p5, 0])

        bb_boxes = [stem_box, c3_node.box, c4_node.box, c5_node.box]
        bb_arrows = VGroup(*[
            Arrow(a.get_bottom(), b.get_top(), buff=0.05, color=color, stroke_width=2.2, tip_length=0.12)
            for a, b in zip(bb_boxes[:-1], bb_boxes[1:])
        ])

        self.play(
            LaggedStart(
                FadeIn(stem_box, shift=DOWN * 0.12),
                FadeIn(c3_node, shift=DOWN * 0.12),
                FadeIn(c4_node, shift=DOWN * 0.12),
                FadeIn(c5_node, shift=DOWN * 0.12),
                lag_ratio=0.18,
            ),
            Create(bb_arrows),
            run_time=1.65,
        )

        bb_path = polyline([b.get_center() for b in bb_boxes])
        sppf_badge = pill(
            "SPPF (다중 풀링 문맥) + C2PSA (공간 어텐션)",
            C_CYAN, size=14,
        ).next_to(c5_node, RIGHT, buff=0.45)

        self.play(
            neon_pulse(bb_path, C_FLOW, run_time=1.25),
            FadeIn(sppf_badge, shift=RIGHT * 0.18, run_time=0.6),
        )
        res_down = f"{hw(L(2))}→{hw(L(4))}→{hw(L(6))}→{hw(L(10))}"
        self.caption(
            f"Backbone: Stride-2 Conv + C3k2로 {res_down} 해상도 피라미드 생성 후 SPPF·C2PSA로 전역 문맥 강화",
            wait=1.4,
        )

        # -------------------------------------------------- Section 2: Bidirectional FPN + PAN Neck
        self.play(FadeOut(sppf_badge, run_time=0.3))
        self.section("② 양방향 Neck: FPN 상향 업샘플 → PAN 하향 재결합")

        fpn_hdr = pill("FPN (Top-Down 업샘플)", dec_color, size=13).move_to([0.0, y_stem, 0])
        pan_hdr = pill("PAN (Bottom-Up 재결합)", C_POOL, size=13).move_to([4.25, y_stem, 0])
        self.play(FadeIn(fpn_hdr, shift=DOWN * 0.1), FadeIn(pan_hdr, shift=DOWN * 0.1), run_time=0.4)

        # FPN column 1: L13 (14x14)
        l13_box = Box(
            "FPN L11–13", shape_text(L(13)), dec_color,
            width=1.72, height=0.78, title_size=13, sub_size=11,
        ).move_to([-1.25, y_p4, 0])

        # FPN column 2: P3 / L16 (28x28)
        p3_node = _pyramid_node(
            self.ARCH_KEY, "L16", "P3 (L16)", shape_text(L(16)), C_FLOW,
            thumb_side="right", box_w=1.42, box_h=0.78, thumb_h=0.74,
        ).move_to([1.65, y_p3, 0])

        # PAN column 3: P4 / L19 (14x14) & P5 / L22 (7x7)
        p4_node = _pyramid_node(
            self.ARCH_KEY, "L19", "P4 (L19)", shape_text(L(19)), C_POOL,
            thumb_side="right", box_w=1.42, box_h=0.78, thumb_h=0.74,
        ).move_to([3.65, y_p4, 0])

        p5_node = _pyramid_node(
            self.ARCH_KEY, "L22", "P5 (L22)", shape_text(L(22)), C_CYAN,
            thumb_side="right", box_w=1.42, box_h=0.78, thumb_h=0.74,
        ).move_to([4.90, y_p5, 0])

        # FPN Step 1: L10 (7x7) upsample + L6 (14x14) Concat -> L13 (14x14)
        a_10_13 = Arrow(c5_node.box.get_right(), l13_box.get_bottom(), buff=0.06, color=dec_color, stroke_width=2.3, tip_length=0.12)
        c_6_13 = Arrow(c4_node.box.get_right(), l13_box.get_left(), buff=0.06, color=C_SKIP, stroke_width=2.4, tip_length=0.12)
        self.play(GrowArrow(a_10_13), GrowArrow(c_6_13), run_time=0.45)
        self.play(
            neon_pulse(Line(c5_node.box.get_right(), l13_box.get_bottom()), dec_color, run_time=0.6),
            neon_pulse(Line(c4_node.box.get_right(), l13_box.get_left()), C_SKIP, run_time=0.6),
            FadeIn(l13_box, scale=0.92, run_time=0.45),
        )

        # FPN Step 2: L13 (14x14) upsample + L4 (28x28) Concat -> P3 (L16, 28x28)
        a_13_16 = Arrow(l13_box.get_top(), p3_node.box.get_bottom(), buff=0.06, color=dec_color, stroke_width=2.3, tip_length=0.12)
        c_4_16 = Arrow(c3_node.box.get_right(), p3_node.box.get_left(), buff=0.06, color=C_SKIP, stroke_width=2.4, tip_length=0.12)
        self.play(GrowArrow(a_13_16), GrowArrow(c_4_16), run_time=0.45)
        self.play(
            neon_pulse(Line(l13_box.get_top(), p3_node.box.get_bottom()), dec_color, run_time=0.6),
            neon_pulse(Line(c3_node.box.get_right(), p3_node.box.get_left()), C_SKIP, run_time=0.6),
            FadeIn(p3_node, scale=0.92, run_time=0.45),
        )

        # PAN Step 1: P3 (L16) Conv s2 + L13 Concat -> P4 (L19, 14x14)
        a_16_19 = Arrow(p3_node.box.get_bottom(), p4_node.box.get_top(), buff=0.06, color=C_POOL, stroke_width=2.3, tip_length=0.12)
        c_13_19 = Arrow(l13_box.get_right(), p4_node.box.get_left(), buff=0.06, color=C_SKIP, stroke_width=2.4, tip_length=0.12)
        self.play(GrowArrow(a_16_19), GrowArrow(c_13_19), run_time=0.45)
        self.play(
            neon_pulse(Line(p3_node.box.get_bottom(), p4_node.box.get_top()), C_POOL, run_time=0.6),
            neon_pulse(Line(l13_box.get_right(), p4_node.box.get_left()), C_SKIP, run_time=0.6),
            FadeIn(p4_node, scale=0.92, run_time=0.45),
        )

        # PAN Step 2: P4 (L19) Conv s2 + L10 Concat -> P5 (L22, 7x7)
        a_19_22 = Arrow(p4_node.box.get_bottom(), p5_node.box.get_top(), buff=0.06, color=C_CYAN, stroke_width=2.3, tip_length=0.12)
        c_10_22 = Arrow(c5_node.box.get_right(), p5_node.box.get_left(), buff=0.06, color=C_SKIP, stroke_width=2.4, tip_length=0.12)
        self.play(GrowArrow(a_19_22), GrowArrow(c_10_22), run_time=0.45)
        self.play(
            neon_pulse(Line(p4_node.box.get_bottom(), p5_node.box.get_top()), C_CYAN, run_time=0.6),
            neon_pulse(Line(c5_node.box.get_right(), p5_node.box.get_left()), C_SKIP, run_time=0.6),
            FadeIn(p5_node, scale=0.92, run_time=0.45),
        )

        self.caption(
            "보라 수평선 = 동일 해상도 Concat (L6→L13, L4→P3, L13→P4, L10→P5): 의미와 경계를 양방향 융합",
            wait=1.8,
        )

        # -------------------------------------------------- Section 3: Head Surgery & Multi-Scale GAP Concat
        self.clear_stage()
        self.section("③ 헤드 교체: Segment 헤드 제거 → P3·P4·P5 다중 스케일 GAP 결합")

        p_specs = [
            (det["neck_names"][0], det["neck_indices"][0], "작은 포트홀", C_FLOW, 1.48),
            (det["neck_names"][1], det["neck_indices"][1], "중간 균열", C_POOL, -0.10),
            (det["neck_names"][2], det["neck_indices"][2], "도로 전체 문맥", C_CYAN, -1.68),
        ]

        map_rows: list[Group] = []
        gap_boxes: list[Box] = []
        barcodes: list[VGroup] = []
        to_gap_arrows = VGroup()
        to_bar_arrows = VGroup()
        dims: list[int] = []

        for idx_r, (pname, lidx, role, col, y_pos) in enumerate(p_specs):
            st = L(lidx)
            ch = channels(st)
            dims.append(ch)

            img = act_image(self.ARCH_KEY, "pothole", f"L{lidx}", height=1.08, pixelated=True)
            fr = SurroundingRectangle(img, color=col, buff=0.015, stroke_width=2.0)
            thumb = Group(img, fr)
            meta = VGroup(
                T(f"{pname} (L{lidx})", 14, col, weight="BOLD"),
                T(shape_text(st), 12, C_TEXT),
                pill(role, col, size=11, pad_x=0.14, pad_y=0.05),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.06).next_to(thumb, RIGHT, buff=0.14)
            m_row = Group(thumb, meta).move_to([-4.70, y_pos, 0])
            map_rows.append(m_row)

            gbox = Box(
                f"GAP {pname}", f"{hw(st)}×{hw(st)} → {ch}D",
                col, width=1.95, height=0.74, title_size=14, sub_size=11,
            ).move_to([-1.15, y_pos, 0])
            gap_boxes.append(gbox)

            b_w = 0.88 if ch == min(dims) and idx_r == 0 else 1.25
            bc = vector_barcode(10 if idx_r == 0 else 14, width=b_w, height=0.34, color=col, seed=31 + idx_r)
            bc_lbl = T(f"{ch}D", 12, col, weight="BOLD").next_to(bc, UP, buff=0.06)
            bc_grp = VGroup(bc, bc_lbl).move_to([1.15, y_pos, 0])
            barcodes.append(bc_grp)

            to_gap_arrows.add(Arrow(m_row.get_right(), gbox.get_left(), buff=0.10, color=col, stroke_width=2.2, tip_length=0.12))
            to_bar_arrows.add(Arrow(gbox.get_right(), bc.get_left(), buff=0.08, color=col, stroke_width=2.2, tip_length=0.12))

        removed = removed_tag("Segment 헤드 (박스·마스크)", 3.1).move_to([4.45, 1.78, 0])

        self.play(
            LaggedStart(*[FadeIn(r, shift=RIGHT * 0.16) for r in map_rows], lag_ratio=0.15),
            run_time=0.95,
        )
        self.play(FadeIn(removed[0]), Create(removed[1]), run_time=0.65)
        self.play(removed.animate.set_opacity(0.42), run_time=0.35)

        self.play(
            Create(to_gap_arrows),
            LaggedStart(*[FadeIn(g, shift=RIGHT * 0.12) for g in gap_boxes], lag_ratio=0.12),
            run_time=0.8,
        )
        self.play(
            Create(to_bar_arrows),
            LaggedStart(*[FadeIn(b) for b in barcodes], lag_ratio=0.12),
            run_time=0.75,
        )

        # Unified Concat box + snapped-together 3-color 1280D barcode at lower/mid right
        concat_box = Box(
            f"Concat {det['concat_dim']}D",
            " + ".join(f"{c}D" for c in dims),
            C_HEAD, width=3.15, height=0.84, title_size=16, sub_size=12,
        ).move_to([4.45, -0.35, 0])

        # Target snapped-together barcode strips directly under concat_box
        snapped_strips = [
            vector_barcode(8, width=0.72, height=0.36, color=C_FLOW, seed=31),
            vector_barcode(12, width=1.12, height=0.36, color=C_POOL, seed=32),
            vector_barcode(12, width=1.12, height=0.36, color=C_CYAN, seed=33),
        ]
        snapped_row = VGroup(*snapped_strips).arrange(RIGHT, buff=0.03).next_to(concat_box, DOWN, buff=0.22)
        snapped_frame = SurroundingRectangle(snapped_row, color=C_HEAD, buff=0.05, stroke_width=2.0, corner_radius=0.06)

        join_arrows = VGroup(*[
            Arrow(bc_grp[0].get_right(), concat_box.get_left(), buff=0.10, color=col, stroke_width=2.2, tip_length=0.12)
            for bc_grp, (_, _, _, col, _) in zip(barcodes, p_specs)
        ])

        ghosts = [bc_grp[0].copy() for bc_grp in barcodes]
        self.add(*ghosts)
        paths_gap = [
            polyline([m_row.get_right(), gbox.get_center(), bc_grp[0].get_center(), concat_box.get_left()])
            for m_row, gbox, bc_grp in zip(map_rows, gap_boxes, barcodes)
        ]

        self.play(
            Create(join_arrows),
            FadeIn(concat_box, scale=0.92),
            multi_pulse(paths_gap, color=C_HEAD, run_time=1.1, lag_ratio=0.12),
            *[Transform(g, target) for g, target in zip(ghosts, snapped_strips)],
            run_time=1.15,
        )
        self.play(Create(snapped_frame), run_time=0.35)
        self.caption(
            f"작은 포트홀(P3)·중간 균열(P4)·전체 도로(P5)를 각각 GAP 후 하나의 {det['concat_dim']}D 벡터로 결합",
            wait=1.8,
        )

        # -------------------------------------------------- Section 4: Real-Image Pass + Ending
        self.real_pass(
            ["L2", "L4", "L16", "L19", "L22"],
            titles=["Stem/L2", "C3 (L4)", "P3 (L16)", "P4 (L19)", "P5 (L22)"],
            mode="pyramid",
            op_labels=["Down", "Down", "FPN→P3", "PAN→P4", "PAN→P5"],
            skip_pairs=[(2, 3), (3, 4)],
        )
        self.ending("P3·P4·P5 GAP Concat", d["head"]["in"][0])
