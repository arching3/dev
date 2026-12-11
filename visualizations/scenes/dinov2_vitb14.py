"""DINOv2B14 architecture scene (split from tokens.py)."""

from __future__ import annotations

from manim import (
    DOWN, LEFT, RIGHT, UP, ORIGIN, Create, FadeIn, FadeOut, GrowArrow, LaggedStart, Line, Rectangle,
    Square, Transform, VGroup, Arrow, Indicate, SurroundingRectangle, DashedLine,
)

from common import (
    C_FLOW, C_FROZEN, C_HEAD, C_INPUT, C_NOTE, C_POOL, C_SKIP, C_SUB, C_TEXT, C_TRAIN, ArchScene, Box, T,
    arrow, chain, feature_slab, fit, flow_dot, input_slab, patch_grid, polyline, residual_row, road_image,
    slab_arrows, slab_path, slab_row, stage, shape_text, token_column, transformer_block,
)

C_CLS = "#fb923c"
C_POS = "#a78bfa"
C_TOKMIX = "#38bdf8"
C_CHMIX = "#f472b6"


def boxes_row(items, color, width=1.75, height=1.05, buff=0.42, max_w=12.8):
    boxes = [Box(t, s, c or color, width, height, 18, 15) for t, s, c in items]
    row = VGroup(*boxes).arrange(RIGHT, buff=buff)
    fit(row, max_w)
    return boxes, row


class DINOv2B14(ArchScene):
    ARCH_KEY = "dinov2_vitb14_full"
    TITLE = "DINOv2 ViT-B/14"
    SUBTITLE = "구조는 ViT, 차이는 자기지도 사전학습 — 두 가지를 나눠서 설명"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()
        size, ps = d["image_size"], det["patch_size"][0]
        patch, embed = stage(d, "patch"), stage(d, "embed")
        n_side = patch["shape"][0]
        self.intro()

        self.section("Part A · 구조 ① 14×14 패치 임베딩")
        img = road_image(3.0, f"{size}×{size}×3").move_to(LEFT * 4.4)
        grid = patch_grid(n_side, 3.0, C_FLOW, 0.7).move_to(img[0])
        self.play(FadeIn(img), Create(grid), run_time=1.4)
        boxes, row = boxes_row([
            ("Patch Embed", f"{ps}×{ps} → {det['hidden']}\n{n_side}×{n_side} = {n_side * n_side}개", None),
            ("+CLS +Pos", shape_text(embed), C_POS),
        ], color, width=2.6, height=1.25, max_w=6.2)
        row.move_to(RIGHT * 2.2)
        arrows = VGroup(arrow(img, boxes[0]), arrow(boxes[0], boxes[1]))
        self.play(GrowArrow(arrows[0]), FadeIn(boxes[0]))
        self.play(GrowArrow(arrows[1]), FadeIn(boxes[1]))
        self.caption(f"패치 크기 {ps} → {size}/{ps} = {n_side}, 토큰 {n_side * n_side}+CLS = {embed['shape'][0]}개 "
                     f"(ViT-B/16은 197개)", wait=3.5)
        self.play(FadeOut(VGroup(img, grid, row, arrows)), run_time=0.5)

        self.section(f"Part A · 구조 ② Transformer Block ×{det['num_blocks']} (LayerScale 포함)")
        (main, arr), skips, nodes = transformer_block(det["hidden"], det["heads"], det["mlp"], color,
                                                      layer_scale=det["layer_scale"])
        blk = VGroup(main, arr, skips)
        blk.scale_to_fit_width(12.4).move_to(UP * 0.3)
        badge = T(f"×{det['num_blocks']}", 30, C_FLOW, weight="BOLD").next_to(blk, UP, buff=0.2)
        self.play(LaggedStart(*[FadeIn(n) for n in nodes], lag_ratio=0.1), Create(arr), run_time=1.6)
        self.play(Create(skips), FadeIn(badge))
        self.play(flow_dot(polyline([n.get_center() for n in nodes]), 2.2))
        self.caption("LayerScale: 잔차 가지 출력에 학습 가능한 채널별 계수를 곱해 깊은 학습을 안정화", wait=3.5)
        self.play(FadeOut(VGroup(blk, badge)), run_time=0.5)
        if getattr(self, "_caption", None) is not None:
            self.play(FadeOut(self._caption), run_time=0.3)
            self._caption = None

        self.section("Part B · 사전학습 방식 (Meta가 수행·공개 가중치, 본 프로젝트는 미수행)")
        self.pretrain_diagram(color)

        self.section("본 프로젝트: 사전학습 가중치 로드 → 전체 미세조정")
        p = d["params"]
        line = T(f"LVD-142M 사전학습 ViT-B/14 → {d['image_size']}px 입력 · 학습 파라미터 "
                 f"{p['trainable'] / 1e6:.1f}M / {p['total'] / 1e6:.1f}M · CLS 특징 → 공통 헤드", 24, C_TEXT)
        fit(line, 12.8).move_to(ORIGIN)
        self.play(FadeIn(line))
        self.wait(4.0)

        self.real_pass(['patch', 'embed', 'block0', 'blocks', 'pool'],
                       titles=['Patch Embed', '+CLS +Pos', 'Block 1', 'Block 12', 'CLS 토큰'])

        self.ending(f"CLS 토큰 ({shape_text(stage(d, 'norm'))})", d["head"]["in"][0])

    def pretrain_diagram(self, color: str) -> None:
        img = road_image(1.3, None).move_to(LEFT * 5.6)
        g1 = Square(0.9, stroke_color=C_FLOW, fill_opacity=0).move_to(LEFT * 3.7 + UP * 1.4)
        g2 = Square(0.9, stroke_color=C_FLOW, fill_opacity=0).move_to(LEFT * 3.7 + UP * 0.2)
        l1 = Square(0.5, stroke_color=C_POS, fill_opacity=0).move_to(LEFT * 3.7 + DOWN * 1.0)
        l2 = Square(0.5, stroke_color=C_POS, fill_opacity=0).move_to(LEFT * 3.7 + DOWN * 1.7)
        crops = VGroup(g1, g2, l1, l2)
        clab = VGroup(T("Global crop ×2", 15, C_FLOW).next_to(g1, UP, buff=0.05),
                      T("Local crop ×N", 15, C_POS).next_to(l2, DOWN, buff=0.05))
        teacher = Box("Teacher ViT", "Global crop만 입력", C_FROZEN, 2.6, 1.0, 18, 14).move_to(RIGHT * 0.2 + UP * 1.3)
        student = Box("Student ViT", "모든 crop + 패치 마스킹", color, 2.6, 1.0, 18, 14).move_to(RIGHT * 0.2 + DOWN * 1.3)
        a_ema = Arrow(student.get_top(), teacher.get_bottom(), buff=0.08, color=C_SUB, stroke_width=2.5)
        ema = T("교사 = 학생의 EMA", 16, C_SUB).next_to(a_ema, RIGHT, buff=0.15)
        loss1 = Box("DINO loss", "CLS 출력 일치", C_HEAD, 2.5, 0.9, 17, 14).move_to(RIGHT * 4.6 + UP * 0.9)
        loss2 = Box("iBOT loss", "마스킹 패치 예측", C_HEAD, 2.5, 0.9, 17, 14).move_to(RIGHT * 4.6 + DOWN * 0.4)
        loss3 = Box("KoLeo 정규화", "특징 분산 유지", C_HEAD, 2.5, 0.9, 17, 14).move_to(RIGHT * 4.6 + DOWN * 1.7)
        grp = VGroup(img, crops, clab, teacher, student, loss1, loss2, loss3)
        self.play(FadeIn(img), FadeIn(crops), FadeIn(clab))
        self.play(FadeIn(teacher), FadeIn(student),
                  *[GrowArrow(Arrow(c.get_right(), teacher.get_left() if c in (g1, g2) else student.get_left(),
                                    buff=0.08, color=C_SUB, stroke_width=1.8, tip_length=0.1)) for c in crops])
        self.play(GrowArrow(a_ema), FadeIn(ema))
        self.play(LaggedStart(FadeIn(loss1), FadeIn(loss2), FadeIn(loss3), lag_ratio=0.2))
        self.play(*[GrowArrow(Arrow(src.get_right(), ls.get_left(), buff=0.08, color=C_SUB, stroke_width=2, tip_length=0.12))
                    for src, ls in ((teacher, loss1), (student, loss1), (student, loss2), (student, loss3))])
        self.wait(1.5)
        self.caption("Meta가 레이블 없이 LVD-142M 이미지로 Student가 Teacher 출력을 맞추도록 자기증류 (Oquab et al., 2023)",
                     wait=4.0)
        self.play(*[FadeOut(m) for m in self.mobjects if m not in (self.header, self.legend, self._section)],
                  run_time=0.5)
        self._caption = None
