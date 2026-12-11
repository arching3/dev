"""ViT-B/16 (vit_b16_full) architecture walkthrough — the pilot scene (~55 s)."""

from __future__ import annotations

import math

from manim import (
    DOWN, LEFT, RIGHT, UP, ORIGIN, Circle, Create, FadeIn, FadeOut, GrowArrow, Line, ReplacementTransform,
    Transform, VGroup, Write, LaggedStart, Indicate, TransformFromCopy,
)

from common import (
    C_FLOW, C_HEAD, C_TEXT, C_INPUT, C_NOTE, C_SUB, C_TRAIN, C_FROZEN, C_POOL, ArchScene, Box, T, arrow, chain,
    fit, flow_dot, patch_grid, polyline, road_image, stage, shape_text, through, token_column,
    transformer_block,
)

C_CLS = "#fb923c"
C_POS = "#a78bfa"


class ViTB16(ArchScene):
    ARCH_KEY = "vit_b16_full"
    TITLE = "ViT-B/16"
    SUBTITLE = "패치 임베딩 → Self-Attention ×12 → CLS 특징 → 포트홀 분류"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        size = d["image_size"]
        ps = det["patch_size"]
        n_side = size // ps
        patch = stage(d, "patch")
        embed = stage(d, "embed")
        color = self.stage_color()

        self.intro()

        # 1. patchify -------------------------------------------------------
        self.section("① 패치 분할과 선형 투영")
        img = road_image(3.2, f"{size}×{size}×3").move_to(LEFT * 4.4 + DOWN * 0.1)
        self.play(FadeIn(img))
        grid = patch_grid(n_side, 3.2, C_FLOW, 0.8).move_to(img[0])
        self.play(Create(grid), run_time=1.5)
        self.caption(f"{ps}×{ps} 픽셀 패치로 자르면 {n_side}×{n_side} = {n_side * n_side}개 패치")
        self.wait(1.0)

        proj = Box("Linear Projection", f"{ps}·{ps}·3 = {ps * ps * 3} → {det['hidden']}", color, 3.0, 1.1, 22, 17)
        proj.move_to(LEFT * 0.3 + DOWN * 0.1)
        toks = token_column(8, color, cell=0.32).move_to(RIGHT * 3.0 + DOWN * 0.1)
        tok_label = T(shape_text(patch), 20, C_SUB).next_to(toks, DOWN, buff=0.15)
        picks = VGroup(*[grid[i].copy().set_fill(C_FLOW, 0.6) for i in (0, 1, 2, n_side, n_side + 1, 2 * n_side)])
        self.play(LaggedStart(*[p.animate.move_to(proj.get_left() + LEFT * 0.3) for p in picks], lag_ratio=0.1),
                  FadeIn(proj), run_time=1.4)
        a_proj = arrow(proj, toks)
        self.play(FadeOut(picks), GrowArrow(a_proj), FadeIn(toks), FadeIn(tok_label), run_time=1.0)
        self.caption(f"각 패치를 {det['hidden']}차원 벡터로 투영 → 토큰 {shape_text(patch)}", wait=1.5)

        # 2. CLS + position ---------------------------------------------------
        self.section("② CLS 토큰과 위치 임베딩")
        cls = token_column(1, C_CLS, cell=0.32, ellipsis=False).next_to(toks, UP, buff=0.04)
        cls_lab = T("CLS", 18, C_CLS).next_to(cls, LEFT, buff=0.1)
        self.play(FadeIn(cls, shift=DOWN * 0.3), FadeIn(cls_lab))
        pos = token_column(9, C_POS, cell=0.32).next_to(VGroup(cls, toks), RIGHT, buff=0.9).align_to(cls, UP)
        plus = T("+", 30, C_POS).move_to((VGroup(cls, toks).get_right() + pos.get_left()) / 2)
        pos_lab = T("위치 임베딩", 18, C_POS).next_to(pos, UP, buff=0.1)
        self.play(FadeIn(plus), FadeIn(pos), FadeIn(pos_lab))
        new_lab = T(shape_text(embed), 20, C_TEXT).next_to(toks, DOWN, buff=0.15)
        self.play(Transform(tok_label, new_lab))
        self.caption(f"학습 가능한 CLS 토큰 1개 추가 + 위치 임베딩 {det['pos_embed_stored_tokens']}개 → "
                     f"{shape_text(embed)}", wait=2.0)

        # 3. encoder ----------------------------------------------------------
        self.play(*[FadeOut(m) for m in (img, grid, proj, a_proj, toks, tok_label, cls, cls_lab, pos, plus,
                                          pos_lab)], run_time=0.6)
        self.section(f"③ Transformer Encoder ×{det['num_blocks']}")
        row, skips, nodes = transformer_block(det["hidden"], det["heads"], det["mlp"], color)
        inp = Box("입력 토큰", shape_text(embed), C_INPUT, 1.3, 0.9, 17, 14)
        out = Box("출력 토큰", shape_text(stage(d, "block_last")), C_INPUT, 1.3, 0.9, 17, 14)
        block = VGroup(row, skips)
        fit(block, 10.2)
        block.move_to(UP * 0.6)
        inp.next_to(block, LEFT, buff=0.35).align_to(row, DOWN).shift(UP * 0.0)
        inp.match_y(nodes[0])
        out.next_to(block, RIGHT, buff=0.35).match_y(nodes[-1])
        a_in, a_out = arrow(inp, nodes[0]), arrow(nodes[-1], out)
        badge = T(f"×{det['num_blocks']}", 30, C_FLOW, weight="BOLD").next_to(block, UP, buff=0.2)
        self.play(FadeIn(inp), GrowArrow(a_in))
        self.play(LaggedStart(*[FadeIn(n) for n in nodes], lag_ratio=0.12), Create(row[1]), run_time=1.6)
        self.play(Create(skips), run_time=1.0)
        self.play(GrowArrow(a_out), FadeIn(out), FadeIn(badge))
        self.caption("Pre-LN 구조: LayerNorm → Attention / MLP → 잔차 더하기(+), 블록 12개를 그대로 반복")
        self.play(flow_dot(polyline([inp.get_center()] + [n.get_center() for n in nodes] + [out.get_center()]), 2.4))

        # attention illustration
        self.attention_demo(det["heads"], n_side)
        self.play(FadeOut(VGroup(block, inp, out, a_in, a_out, badge)), run_time=0.6)

        # 4. CLS readout ------------------------------------------------------
        self.section("④ 최종 LayerNorm → CLS 토큰 특징")
        seq = token_column(8, color, cell=0.32, first_color=C_CLS).move_to(LEFT * 3.5)
        ln = Box("LayerNorm", shape_text(stage(d, "norm")), color, 2.6, 1.0, 20, 16).move_to(LEFT * 0.2)
        feat = Box("CLS 특징", f"{d['head']['in'][0]}", C_POOL, 2.2, 1.0, 20, 16).move_to(RIGHT * 3.3)
        self.play(FadeIn(seq), FadeIn(ln), GrowArrow(arrow(seq, ln)))
        cls_copy = seq[0][0].copy()
        self.play(cls_copy.animate.move_to(feat).set_opacity(0), FadeIn(feat), GrowArrow(arrow(ln, feat)))
        self.remove(cls_copy)
        self.caption("패치 토큰은 버리고 CLS 위치의 768차원 벡터만 분류에 사용", wait=1.5)

        self.real_pass(['patch', 'embed', 'block0', 'block_last', 'norm'])

        self.ending("CLS 토큰", d["head"]["in"][0])

    def attention_demo(self, heads: int, n_side: int) -> None:
        """Illustrative attention fan from CLS to patch tokens (not real attention weights)."""
        import random

        rng = random.Random(7)
        toks = VGroup(*[Circle(0.16, stroke_color=C_TRAIN, fill_color=C_TRAIN, fill_opacity=0.4)
                        for _ in range(9)]).arrange(RIGHT, buff=0.35).move_to(DOWN * 2.15)
        cls = Circle(0.2, stroke_color=C_CLS, fill_color=C_CLS, fill_opacity=0.7).next_to(toks, LEFT, buff=0.6)
        cls_lab = T("CLS", 13, C_CLS).next_to(cls, DOWN, buff=0.06)
        lines = VGroup(*[Line(cls.get_top(), t.get_top(), path_arc=-1.2, stroke_color=C_FLOW,
                              stroke_width=1 + 5 * w, stroke_opacity=0.25 + 0.7 * w)
                         for t, w in zip(toks, [rng.random() for _ in toks])])
        tag = T("구조 설명용 예시 (실제 Attention 가중치 아님)", 13, C_SUB).next_to(toks, RIGHT, buff=0.3)
        self.play(FadeIn(toks), FadeIn(cls), FadeIn(cls_lab), FadeIn(tag))
        self.caption(f"Self-Attention: 모든 토큰이 서로를 참조 — {heads}개 헤드가 병렬로 계산")
        self.play(Create(lines), run_time=1.4)
        self.wait(1.2)
        self.play(FadeOut(VGroup(toks, cls, cls_lab, lines, tag)), run_time=0.5)

