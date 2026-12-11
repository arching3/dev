"""YOLO11mSeg architecture scene (split from seg.py).

The original segmentation / detection head is drawn as removed; the project's
classification path (pooled features -> CommonHead) is what the scene shows.
"""

from __future__ import annotations

from manim import (
    DOWN, LEFT, RIGHT, UP, ORIGIN, Create, FadeIn, FadeOut, GrowArrow, LaggedStart, Square, VGroup, Arrow,
    Dot, SurroundingRectangle, CurvedArrow,
)

from common import (
    C_FLOW, C_POOL, C_REMOVED, C_SKIP, C_SUB, C_TEXT, C_INPUT, C_HEAD, ArchScene, Box, T, arrow, chain, fit,
    flow_dot, polyline, removed_tag, stage, shape_text, hw, channels, input_slab, feature_slab, slab_row,
    slab_arrows, slab_path,
)

C_DEC = "#8b5cf6"
C_ASPP = ["#38bdf8", "#22d3ee", "#2dd4bf", "#34d399", "#a3e635"]


class YOLO11mSeg(ArchScene):
    ARCH_KEY = "yolo11m_seg_full"
    TITLE = "YOLO11m-seg 기반 분류기"
    SUBTITLE = "Backbone + FPN/PAN Neck → P3·P4·P5 각각 풀링 → 결합 → 분류"

    # Grouping of the 23 kept layers (verified against the JSON 'from' fields below).
    GROUPS = [
        ("Backbone", "Stem", [0, 1, 2]),
        ("Backbone", "C3", [3, 4]),
        ("Backbone", "C4", [5, 6]),
        ("Backbone", "C5 +SPPF +C2PSA", [7, 8, 9, 10]),
        ("Neck", "Top-down 1", [11, 12, 13]),
        ("Neck", "Top-down 2 → P3", [14, 15, 16]),
        ("Neck", "Bottom-up 1 → P4", [17, 18, 19]),
        ("Neck", "Bottom-up 2 → P5", [20, 21, 22]),
    ]

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()
        layers = det["layers"]
        concat_from = {l["idx"]: l["from"] for l in layers if l["type"] == "Concat"}
        expected = {12: [-1, 6], 15: [-1, 4], 18: [-1, 13], 21: [-1, 10]}
        if concat_from != expected or det["neck_indices"] != [16, 19, 22]:
            raise ValueError(f"Unexpected YOLO11 topology: concat={concat_from} neck={det['neck_indices']}")
        self.intro()

        self.section(f"① Backbone (L0–L{det['n_backbone_layers'] - 1}) + Neck (FPN 하향 · PAN 상향)")
        L = lambda i: stage(d, f"L{i}")  # noqa: E731
        # rows by resolution: 28 (P3) / 14 (P4) / 7 (P5); stem sits above P3
        y_of = {56: 2.3, 112: 2.3, 28: 1.0, 14: -0.4, 7: -1.8}
        pos = {**{i: -5.3 for i in range(11)}, **{i: -2.4 for i in (11, 12, 13)}, **{i: 0.4 for i in (14, 15, 16)},
               **{i: 3.0 for i in (17, 18, 19)}, **{i: 5.5 for i in (20, 21, 22)}}
        nodes = {}
        for kind, name, idxs in self.GROUPS:
            last = L(idxs[-1])
            types = "·".join(dict.fromkeys(layers[i]["type"] for i in idxs))
            c = color if kind == "Backbone" else (C_DEC if color != "#4b5563" else color)
            box = Box(f"L{idxs[0]}–{idxs[-1]} {name}", f"{types}\n{shape_text(last)}", c, 2.5, 1.05, 17, 13)
            box.move_to([pos[idxs[-1]], y_of[hw(last)], 0])
            nodes[idxs[-1]] = box
        bb = [2, 4, 6, 10]
        self.play(LaggedStart(*[FadeIn(nodes[i]) for i in bb], lag_ratio=0.2), run_time=1.6)
        a_bb = VGroup(*[arrow(nodes[a], nodes[b], direction="down") for a, b in zip(bb[:-1], bb[1:])])
        self.play(Create(a_bb))
        self.caption("Backbone: Conv(stride 2)와 C3k2 반복으로 28→14→7 해상도 특징 생성, SPPF·C2PSA로 문맥 강화")
        self.wait(2.0)
        neck_edges = [(10, 13, "Upsample"), (13, 16, "Upsample"), (16, 19, "Conv s2"), (19, 22, "Conv s2")]
        cat_edges = [(6, 13), (4, 16), (13, 19), (10, 22)]
        e_main = VGroup(*[Arrow(nodes[a].get_right(), nodes[b].get_left(), buff=0.08, color=C_SUB, stroke_width=2.5,
                                tip_length=0.13) for a, b, _ in neck_edges])
        e_cat = VGroup()
        for a, b in cat_edges:
            pa, pb = nodes[a], nodes[b]
            if abs(pa.get_center()[1] - pb.get_center()[1]) < 0.1:
                start, end = pa.get_right(), pb.get_left()
                e_cat.add(Arrow(start, end, buff=0.08, color=C_SKIP, stroke_width=2.2, tip_length=0.12))
            else:
                e_cat.add(CurvedArrow(pa.get_bottom() if pa.get_center()[1] > pb.get_center()[1] else pa.get_top(),
                                      pb.get_bottom() if pa.get_center()[1] < pb.get_center()[1] else pb.get_top(),
                                      color=C_SKIP, stroke_width=2.2, tip_length=0.12, angle=0.6))
        self.play(LaggedStart(*[FadeIn(nodes[i]) for i in (13, 16, 19, 22)], lag_ratio=0.2), Create(e_main),
                  run_time=1.8)
        self.play(Create(e_cat), run_time=1.2)
        cat_lab = T("보라: Concat 연결 (L12←L6, L15←L4, L18←L13, L21←L10)", 15, C_SKIP).to_edge(DOWN, buff=1.15)
        self.play(FadeIn(cat_lab))
        self.caption("Neck: 상위 특징을 업샘플해 하위와 결합(FPN) → 다시 내려가며 결합(PAN)")
        self.wait(5)

        self.section("② 원래 Segment 헤드 대신 P3·P4·P5를 각각 Global Average Pooling")
        p_names = det["neck_names"]
        removed = removed_tag("Segment 헤드 (박스·마스크)", 2.9).move_to(RIGHT * 4.3 + UP * 2.5)
        self.play(FadeIn(removed))
        self.play(FadeOut(VGroup(cat_lab, e_cat)), *[FadeOut(nodes[i]) for i in bb], FadeOut(a_bb), FadeOut(e_main),
                  nodes[13].animate.set_opacity(0.25), run_time=0.8)
        pools = []
        for name, idx in zip(p_names, det["neck_indices"]):
            st = L(idx)
            gap = Box(f"GAP {name}", f"{shape_text(st)} → {channels(st)}", C_POOL, 2.6, 0.8, 15, 12)
            gap.move_to([-1.0, nodes[idx].get_center()[1], 0])
            pools.append(gap)
        moves = [nodes[idx].animate.move_to([-4.6, nodes[idx].get_center()[1], 0]) for idx in det["neck_indices"]]
        self.play(*moves, FadeOut(nodes[13]), run_time=0.8)
        pa = VGroup(*[arrow(nodes[idx], p) for idx, p in zip(det["neck_indices"], pools)])
        self.play(LaggedStart(*[FadeIn(p) for p in pools], lag_ratio=0.2), Create(pa), run_time=1.2)
        dims = [channels(L(i)) for i in det["neck_indices"]]
        cat = Box("Concat", f"{' + '.join(map(str, dims))} = {det['concat_dim']}", color, 3.0, 1.0, 17, 14)
        cat.move_to(RIGHT * 3.0 + DOWN * 0.4)
        ca = VGroup(*[Arrow(p.get_right(), cat.get_left(), buff=0.08, color=C_SUB, stroke_width=2.2, tip_length=0.12)
                      for p in pools])
        self.play(Create(ca), FadeIn(cat))
        self.play(*[flow_dot(polyline([nodes[i].get_center(), p.get_center(), cat.get_center()]), 1.6)
                    for i, p in zip(det["neck_indices"], pools)])
        self.caption("작은 포트홀(P3 고해상도)부터 큰 문맥(P5)까지 다중 스케일 특징을 하나의 벡터로", wait=4.5)

        self.real_pass(['L2', 'L4', 'L16', 'L19', 'L22'], titles=['Backbone L2', 'Backbone L4', 'P3 (L16)', 'P4 (L19)', 'P5 (L22)'])

        self.ending(f"P3·P4·P5 GAP Concat", d["head"]["in"][0])
