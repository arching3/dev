"""DeepLabV3ResNet50 architecture scene (split from seg.py).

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


class DeepLabV3ResNet50(ArchScene):
    ARCH_KEY = "deeplabv3_resnet50_full"
    TITLE = "DeepLabV3 (ResNet-50)"
    SUBTITLE = "Dilated 인코더 → 병렬 ASPP → 특징 결합 → Pool → 분류"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()
        self.intro()

        self.section("① Dilated ResNet-50: Stage 3·4는 해상도를 줄이지 않음")
        slabs = [input_slab(d["image_size"])]
        dil = {l["name"]: l["dilation"][0] for l in det["encoder_layers"]}
        for i in range(1, 5):
            st = stage(d, f"enc_layer{i}")
            extra = f"dilation {dil[f'layer{i}']}" if dil[f"layer{i}"] > 1 else "stride"
            slabs.append(feature_slab(st, color, f"Stage {i}", f"{extra}\n{shape_text(st)}"))
        row = slab_row(slabs, buff=0.7, max_w=10.5).move_to(DOWN * 0.1)
        arrows = slab_arrows(slabs)
        self.play(FadeIn(slabs[0]))
        for s, a in zip(slabs[1:], arrows):
            self.play(GrowArrow(a), FadeIn(s, shift=RIGHT * 0.2), run_time=0.5)
        out_side = hw(stage(d, "enc_layer4"))
        self.caption(f"Output stride {d['image_size'] // out_side}: 일반 ResNet은 7×7이지만 "
                     f"여기서는 {out_side}×{out_side} 유지 → 넓은 수용영역을 위해 팽창(atrous) 합성곱")
        self.play(flow_dot(slab_path(slabs), 2.0))
        self.wait(2.5)
        self.play(FadeOut(VGroup(row, arrows)), run_time=0.5)

        self.section("② ASPP: 서로 다른 수용영역 5개를 병렬로")
        enc_out = stage(d, "enc_layer4")
        src = Box("인코더 출력", shape_text(enc_out), color, 2.3, 1.0, 17, 14).move_to(LEFT * 5.6)
        branches = VGroup()
        names = {"1x1": "Conv 1×1", "atrous3x3": "Conv 3×3", "image_pool": "Image Pool"}
        for i, b in enumerate(det["aspp_branches"]):
            sub = f"rate {b['rate']}" if b["type"] == "atrous3x3" else ("GAP → 1×1 → 업샘플" if b["type"] == "image_pool"
                                                                         else "점별")
            branches.add(Box(names[b["type"]], f"{sub} · {b['out']}ch", C_ASPP[i % 5], 2.8, 0.78, 16, 13))
        branches.arrange(DOWN, buff=0.18).move_to(LEFT * 2.3)
        concat = Box("Concat", f"{det['aspp_project'][0]}ch", color, 1.7, 1.0, 17, 14).move_to(RIGHT * 1.0)
        proj = Box("1×1 Conv", f"{det['aspp_project'][0]}→{det['aspp_project'][1]}", color, 1.9, 1.0, 17, 14)
        proj.move_to(RIGHT * 3.1)
        refine = Box("Conv3×3-BN-ReLU", shape_text(stage(d, "refine")), color, 2.2, 1.0, 15, 13).move_to(RIGHT * 5.4)
        self.play(FadeIn(src))
        fan = VGroup(*[Arrow(src.get_right(), b.get_left(), buff=0.08, color=C_SUB, stroke_width=2,
                             tip_length=0.12) for b in branches])
        self.play(LaggedStart(*[FadeIn(b) for b in branches], lag_ratio=0.12), Create(fan), run_time=1.6)
        join = VGroup(*[Arrow(b.get_right(), concat.get_left(), buff=0.08, color=C_SUB, stroke_width=2,
                              tip_length=0.12) for b in branches])
        self.play(Create(join), FadeIn(concat))
        self.play(GrowArrow(arrow(concat, proj)), FadeIn(proj))
        self.play(GrowArrow(arrow(proj, refine)), FadeIn(refine))
        self.play(*[flow_dot(polyline([src.get_center(), b.get_center(), concat.get_center()]), 1.6)
                    for b in branches])
        self.caption("rate가 클수록 같은 3×3 커널이 더 넓은 영역을 봄 — 작은/큰 포트홀을 동시에 포착", wait=3)

        removed = removed_tag(det["removed"], 4.4)
        removed.move_to(RIGHT * 3.9 + DOWN * 2.0)
        self.play(FadeIn(removed))
        self.caption(f"COCO 분할 사전학습 가중치 사용, 마지막 픽셀 분류 Conv만 제거하고 {stage(d, 'refine')['shape'][0]}ch "
                     f"특징을 평균 풀링", wait=4)

        self.real_pass(['enc_layer1', 'enc_layer2', 'enc_layer4', 'aspp_project', 'refine'],
                       titles=['Stage 1', 'Stage 2', 'Stage 4 (dilated)', 'ASPP 결합', 'Conv3×3 정제'])

        self.ending(f"GAP {shape_text(stage(d, 'refine'))}", d["head"]["in"][0])
