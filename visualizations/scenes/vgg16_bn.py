"""VGG16BN architecture scene (split from cnn.py)."""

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


class VGG16BN(ArchScene):
    ARCH_KEY = "vgg16_bn_full"
    TITLE = "VGG16-BN"
    SUBTITLE = "3×3 합성곱 13층 + MaxPool 5회: 공간은 줄이고 채널은 늘린다"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()
        self.intro()

        self.section(f"① 합성곱 블록 {len(det['blocks'])}개 — 공간 크기 ↓, 채널 ↑")
        slabs = [input_slab(d["image_size"])]
        for i, blk in enumerate(det["blocks"], start=1):
            st = stage(d, f"block{i}")
            slabs.append(feature_slab(st, color, f"Block {i}", f"Conv×{blk['convs']}\n{shape_text(st)}"))
        row = slab_row(slabs, buff=0.55).move_to(DOWN * 0.1)
        arrows = slab_arrows(slabs)
        self.play(FadeIn(slabs[0]))
        for s, a in zip(slabs[1:], arrows):
            self.play(GrowArrow(a), FadeIn(s, shift=RIGHT * 0.2), run_time=0.55)
        self.caption(f"각 블록 끝의 MaxPool이 가로·세로를 절반으로 줄임: "
                     f"{d['image_size']} → {shape_text(stage(d, 'block5')).split('×')[0]}")
        self.play(flow_dot(slab_path(slabs), 4.0))
        self.wait(2.5)
        self.play(FadeOut(VGroup(row, arrows)), run_time=0.6)

        self.section("② 블록 내부: Conv3×3-BN-ReLU 반복 → MaxPool 2×2")
        self.conv_pool_demo(color)

        self.real_pass(['block1', 'block2', 'block3', 'block4', 'block5'])

        self.ending(f"GAP {shape_text(stage(d, 'block5'))}", d["head"]["in"][0])

    def conv_pool_demo(self, color: str) -> None:
        n = 8
        grid = patch_grid(n, 3.2, color, 1.2).move_to(LEFT * 3.6 + DOWN * 0.2)
        for c in grid:
            c.set_fill(color, 0.15)
        lab1 = T("특징 맵 (예: 8×8)", 18, C_SUB).next_to(grid, DOWN, buff=0.15)
        cell = 3.2 / n
        kernel = Square(cell * 3, stroke_color=C_FLOW, stroke_width=4).move_to(grid[n + 1])
        ktxt = T("3×3 커널", 17, C_FLOW).next_to(kernel, UP, buff=0.08)
        self.play(FadeIn(grid), FadeIn(lab1))
        self.play(Create(kernel), FadeIn(ktxt))
        for idx in (n + 2, n + 3, n + 4, 2 * n + 4, 2 * n + 1):
            self.play(kernel.animate.move_to(grid[idx]), ktxt.animate.next_to(grid[idx], UP, buff=cell * 1.5 + 0.08),
                      run_time=0.6)
        self.caption("Conv 3×3 (padding 1): 공간 크기 유지 · 채널 수 변경 → BatchNorm → ReLU", wait=2.5)
        self.play(FadeOut(kernel), FadeOut(ktxt))

        pooled = patch_grid(n // 2, 1.6, color, 1.2).move_to(RIGHT * 3.4 + DOWN * 0.2)
        for c in pooled:
            c.set_fill(color, 0.35)
        lab2 = T("MaxPool 2×2, stride 2 → 4×4", 18, C_SUB).next_to(pooled, DOWN, buff=0.15)
        win = Square(cell * 2, stroke_color=C_FLOW, stroke_width=4).move_to(
            (grid[0].get_center() + grid[n + 1].get_center()) / 2)
        a = Arrow(grid.get_right(), pooled.get_left(), buff=0.3, color=C_SUB, stroke_width=3)
        self.play(Create(win), GrowArrow(a))
        self.play(FadeIn(pooled), FadeIn(lab2))
        for k, (r, c) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            target = (grid[2 * r * n + 2 * c].get_center() + grid[(2 * r + 1) * n + 2 * c + 1].get_center()) / 2
            self.play(win.animate.move_to(target), Indicate(pooled[r * (n // 2) + c], color=C_FLOW), run_time=0.8)
        self.caption("2×2 영역의 최댓값만 남겨 해상도를 절반으로 — 블록마다 반복", wait=3.0)
        self.play(FadeOut(VGroup(grid, lab1, pooled, lab2, win, a)), run_time=0.5)
