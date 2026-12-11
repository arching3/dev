"""UNetResNet50 architecture scene (split from seg.py).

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


class UNetResNet50(ArchScene):
    ARCH_KEY = "unet_resnet50_full"
    TITLE = "U-Net (ResNet-50 인코더)"
    SUBTITLE = "인코더 → Skip 연결 → 디코더 → Global Pool → 분류 (분할 헤드 제거)"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()
        self.intro()

        self.section("① U자 구조: 인코더 4단계 축소, 디코더 4단계 복원")
        enc_ids, dec_ids = ["s0", "s1", "s2", "s3", "s4"], ["d1", "d2", "d3", "d4"]
        ys = [1.9, 0.95, 0.0, -0.95, -1.9]
        enc = {}
        for sid, y, x in zip(enc_ids, ys, [-5.0, -4.2, -3.4, -2.6, -1.4]):
            st = stage(d, sid)
            enc[sid] = Box(st["label"], shape_text(st), color, 2.2, 0.75, 16, 13).move_to([x, y, 0])
        dec = {}
        for sid, y, x in zip(dec_ids, ys[:4], [3.4, 2.6, 1.8, 1.0]):
            st = stage(d, sid)
            dec[sid] = Box(st["label"], shape_text(st), C_DEC if color != "#4b5563" else color, 2.2, 0.75, 16, 13)
            dec[sid].move_to([x, y, 0])
        down = VGroup(*[arrow(enc[a], enc[b], direction="down") for a, b in zip(enc_ids[:-1], enc_ids[1:])])
        up_order = ["d4", "d3", "d2", "d1"]
        up = VGroup(arrow(enc["s4"], dec["d4"], direction="up"),
                    *[arrow(dec[a], dec[b], direction="up") for a, b in zip(up_order[:-1], up_order[1:])])
        self.play(LaggedStart(*[FadeIn(enc[s]) for s in enc_ids], lag_ratio=0.2), Create(down), run_time=3.0)
        self.caption(f"ResNet-50 인코더: {shape_text(stage(d, 's0'))} → {shape_text(stage(d, 's4'))}")
        self.play(GrowArrow(up[0]), FadeIn(dec["d4"]))
        self.play(LaggedStart(*[FadeIn(dec[s]) for s in up_order[1:]], lag_ratio=0.2), Create(up[1:]), run_time=2.5)
        skips = VGroup()
        for dsid, ssid in det["skips"].items():
            dk = dsid.replace("dec", "d")
            a = Arrow(enc[ssid].get_right(), dec[dk].get_left(), buff=0.08, color=C_SKIP, stroke_width=3,
                      tip_length=0.15)
            skips.add(a)
        skip_lab = T("Skip: 인코더 특징을 디코더에 Concat", 17, C_SKIP).move_to(UP * 1.43 + RIGHT * 0.2)
        self.play(LaggedStart(*[GrowArrow(s) for s in skips], lag_ratio=0.2), FadeIn(skip_lab), run_time=3.0)
        self.wait(2.0)
        self.caption("디코더 블록: Bilinear 업샘플 → Skip Concat → (Conv3×3-BN-ReLU)×2")
        path = polyline([enc[s].get_center() for s in enc_ids] + [dec[s].get_center() for s in up_order])
        self.play(flow_dot(path, 5.0))
        self.wait(2.0)

        removed = removed_tag("1×1 분할 헤드 (픽셀 마스크)", 2.8).move_to(RIGHT * 5.4 + UP * 2.85)
        pool = Box("Global Avg Pool", f"{shape_text(stage(d, 'd1'))} → {stage(d, 'pool')['shape'][0]}", C_POOL,
                   2.6, 0.9, 17, 14).move_to(RIGHT * 5.5 + UP * 0.4)
        self.play(FadeIn(removed))
        self.play(GrowArrow(arrow(dec["d1"], pool)), FadeIn(pool))
        self.caption("원래 U-Net은 픽셀별 마스크를 출력하지만, 여기서는 Dec 1 특징을 평균 풀링해 이미지 분류", wait=5.0)

        self.real_pass(['s1', 's3', 's4', 'd3', 'd1'])

        self.ending(f"GAP {shape_text(stage(d, 'd1'))}", d["head"]["in"][0])
