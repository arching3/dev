"""ResNet50 architecture scene (split from cnn.py)."""

from __future__ import annotations

from manim import (
    DOWN, LEFT, RIGHT, UP, ORIGIN, Create, FadeIn, FadeOut, GrowArrow, LaggedStart, Square, Transform,
    VGroup, Arrow, Indicate,
)

from common import (
    C_FLOW, C_POOL, C_SKIP, C_SUB, C_TEXT, ArchScene, Box, T, arrow, chain, feature_slab, fit, flow_dot,
    input_slab, patch_grid, polyline, residual_row, slab_arrows, slab_path, slab_row, stage, shape_text,
    fmt_params,
)


C_TEXT_DIM = "#64748b"


class ResNet50(ArchScene):
    ARCH_KEY = "resnet50_full"
    TITLE = "ResNet-50"
    SUBTITLE = "Bottleneck 블록 16개와 잔차 연결(skip connection)"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()
        self.intro()

        self.section("① Stem → Stage 1~4 → Global Average Pooling")
        slabs = [input_slab(d["image_size"]),
                 feature_slab(stage(d, "stem_conv"), color, "Conv 7×7", None),
                 feature_slab(stage(d, "stem_pool"), color, "MaxPool", None)]
        for i, layer in enumerate(det["layers"], start=1):
            st = stage(d, f"layer{i}")
            slabs.append(feature_slab(st, color, f"Stage {i}", f"Bottleneck ×{layer['blocks']}\n{shape_text(st)}"))
        row = slab_row(slabs, buff=0.5).move_to(DOWN * 0.1)
        arrows = slab_arrows(slabs)
        self.play(FadeIn(slabs[0]))
        for s, a in zip(slabs[1:], arrows):
            self.play(GrowArrow(a), FadeIn(s, shift=RIGHT * 0.2), run_time=0.5)
        total_blocks = sum(l["blocks"] for l in det["layers"])
        self.caption(f"Bottleneck {'+'.join(str(l['blocks']) for l in det['layers'])} = {total_blocks}개 "
                     f"(각 3층) + Stem 1층 + 헤드 → 50층 구조")
        self.play(flow_dot(slab_path(slabs), 3.5))
        self.wait(2.0)
        self.play(FadeOut(VGroup(row, arrows)), run_time=0.6)

        self.section("② Bottleneck 블록과 잔차 연결")
        b = det["layers"][0]["bottleneck"]
        in_ch = stage(d, "stem_pool")["shape"][0]
        c1 = Box("Conv 1×1", f"{in_ch}→{b[0]}", color, 1.9, 1.0, 22, 18)
        c2 = Box("Conv 3×3", f"{b[0]}→{b[1]}", color, 1.9, 1.0, 20, 16)
        c3 = Box("Conv 1×1", f"{b[1]}→{b[2]}", color, 1.9, 1.0, 20, 16)
        relu = Box("ReLU", None, color, 1.2, 0.8, 18)
        (main, arrows2), skips, nodes = residual_row([c1, c2, c3, relu], adds=[2], buff=0.45, arc_h=1.2)
        grp = VGroup(main, arrows2, skips)
        inp = Box("x", shape_text(stage(d, "stem_pool")), C_TEXT_DIM, 1.5, 0.8, 18, 14)
        out = Box("출력", shape_text(stage(d, "layer1")), C_TEXT_DIM, 1.5, 0.8, 18, 14)
        whole = VGroup(inp, grp, out)
        inp.next_to(grp, LEFT, buff=0.5).match_y(c1)
        out.next_to(grp, RIGHT, buff=0.5).match_y(c1)
        whole.scale_to_fit_width(12.6)
        whole.move_to(UP * 0.5)
        a_in, a_out = arrow(inp, nodes[0]), arrow(nodes[-1], out)
        self.play(FadeIn(inp), GrowArrow(a_in))
        self.play(LaggedStart(*[FadeIn(n) for n in nodes], lag_ratio=0.15), Create(arrows2), run_time=1.4)
        self.play(GrowArrow(a_out), FadeIn(out))
        self.caption("1×1로 채널 축소 → 3×3 연산 → 1×1로 채널 복원 (BN은 각 Conv 뒤)")
        self.wait(2.0)
        self.play(Create(skips), run_time=1.0)
        self.caption("입력 x를 그대로 더함: y = F(x) + x → 깊어져도 기울기가 잘 전달됨")
        main_path = polyline([inp.get_center()] + [n.get_center() for n in nodes] + [out.get_center()])
        skip_path = skips[0][0].copy()
        self.play(flow_dot(main_path, 2.2), flow_dot(skip_path, 1.4, C_SKIP))
        proj = Box("Conv 1×1 (projection)", "첫 블록: 채널·stride 맞춤", C_SKIP, 3.4, 0.85, 17, 14)
        proj.next_to(skips, UP, buff=0.15)
        self.play(FadeIn(proj, shift=DOWN * 0.2))
        table = VGroup(*[T(f"Stage {i}: ×{l['blocks']}  [{l['bottleneck'][0]}, {l['bottleneck'][1]}, "
                           f"{l['bottleneck'][2]}]  stride {l['first_stride'][0]}", 22, C_SUB)
                         for i, l in enumerate(det["layers"], start=1)]).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        table.next_to(whole, DOWN, buff=0.35)
        self.play(FadeIn(table))
        self.wait(5)

        self.real_pass(['stem_conv', 'layer1', 'layer2', 'layer3', 'layer4'])

        self.ending(f"GAP {shape_text(stage(d, 'layer4'))}", d["head"]["in"][0])
