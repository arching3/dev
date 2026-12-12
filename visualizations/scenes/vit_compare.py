"""Same ViT-B/16 architecture, five experiments: trainable range, input size, BBox crop."""

from __future__ import annotations

from manim import (
    DOWN, LEFT, RIGHT, UP, ORIGIN,
    AnimationGroup, Arrow, Create, DashedLine, DashedVMobject, FadeIn, FadeOut,
    Group, GrowArrow, LaggedStart, Line, Rectangle, ReplacementTransform,
    RoundedRectangle, Square, SurroundingRectangle, Transform, VGroup,
    rate_functions,
)

from common import (
    C_BORDER, C_CYAN, C_FLOW, C_FROZEN, C_HEAD, C_INPUT, C_NORMAL, C_NOTE, C_PANEL,
    C_POOL, C_POTHOLE, C_REMOVED, C_SKIP, C_SUB, C_TEXT, C_TRAIN,
    ArchScene, Box, T, act_image, fit, fmt_f1, fmt_params, load_activations,
    load_arch, patch_grid, pill, polyline, stage,
)
from mechanics import (
    crop_pil_region, load_pil, neon_pulse, pil_to_image_mob,
)

KEYS = {
    "linear": "vit_b16_linear_probe",
    "last4": "vit_b16_last4",
    "full": "vit_b16_full",
    "r384": "vit_b16_384",
    "bbox": "vit_b16_full_bbox_crop",
}
C_POS = "#a78bfa"


def group_color(info: dict) -> str:
    return {"full": C_TRAIN, "none": C_FROZEN}.get(info["trainable"], C_FLOW)


class ViTExperimentCompare(ArchScene):
    TITLE = "ViT-B/16 실험 비교"
    SUBTITLE = "같은 구조 · 다른 학습 범위 / 입력 크기 / 데이터 증강"
    FAMILY_TAG = "VIT ABLATION STUDY"

    def construct(self) -> None:
        runs = {k: load_arch(v) for k, v in KEYS.items()}
        self.runs = runs
        self.intro()
        self.trainable_range()
        self.resolution()
        self.bbox_crop()
        self.real_probs()
        self.summary()

    # ------------------------------------------------------------------ ① Trainable Range + Backprop Flow
    def trainable_range(self) -> None:
        self.section("① 학습 범위: 역전파 기울기(Gradient) 흐름 비교")
        specs = [
            ("linear", "Linear Probe", 14),  # stops before LN (idx 13), only Head (idx 14) trains
            ("last4", "Last-4 Blocks", 9),   # stops before Block 8 (idx 8), Blocks 9..12 + LN + Head train
            ("full", "Full Fine-tune", 0),   # flows all the way to Emb (idx 0)
        ]

        strips = VGroup()
        labels = VGroup()
        badges = VGroup()
        row_cells_list: list[list] = []

        for key, name, stop_idx in specs:
            d = self.runs[key]
            g = d["groups"]
            cells = [Box("Emb", None, group_color(g["embeddings"]), 0.72, 0.72, 14)]
            cells += [Box(f"{i}", None, group_color(g[f"block{i}"]), 0.56, 0.72, 14) for i in range(1, 13)]
            cells += [
                Box("LN", None, group_color(g["layernorm"]), 0.58, 0.72, 14),
                Box("Head", None, C_HEAD, 0.82, 0.72, 14),
            ]
            strip = VGroup(*cells).arrange(RIGHT, buff=0.05)
            strips.add(strip)
            row_cells_list.append(cells)

            lab = T(name, 19, C_TEXT, weight="BOLD")
            labels.add(lab)

            p = d["params"]
            b_col = C_FLOW if key == "full" else (C_TRAIN if key == "last4" else C_SUB)
            badge = pill(
                f"학습 {fmt_params(p['trainable'])} / {fmt_params(p['total'])}  ·  Test F1 {fmt_f1(d['metrics']['test_f1'])}",
                b_col, size=13, pad_x=0.16, pad_y=0.06,
            )
            badges.add(badge)

        strips.arrange(DOWN, buff=0.72)
        for lab, st, bd in zip(labels, strips, badges):
            lab.next_to(st, LEFT, buff=0.28)
            bd.next_to(st, DOWN, buff=0.09, aligned_edge=RIGHT)

        all_grp = VGroup(labels, strips, badges)
        fit(all_grp, 12.8, 4.7)
        all_grp.move_to(UP * 0.05)

        barriers = VGroup()
        for (key, _, stop_idx), lab, st, bd, cells in zip(specs, labels, strips, badges, row_cells_list):
            self.play(
                FadeIn(lab, shift=RIGHT * 0.15),
                LaggedStart(*[FadeIn(c) for c in st], lag_ratio=0.025),
                run_time=0.65,
            )
            # Backprop gradient pulse right-to-left from Head
            start_pt = cells[-1].get_right() + RIGHT * 0.12
            end_pt = cells[stop_idx].get_left()
            bp_path = Line(start_pt, end_pt)
            bp_color = C_HEAD if stop_idx == 14 else C_CYAN
            anims = [neon_pulse(bp_path, bp_color, run_time=0.85)]

            if stop_idx > 0:
                barrier_x = (cells[stop_idx - 1].get_right()[0] + cells[stop_idx].get_left()[0]) / 2.0
                y_c = st.get_center()[1]
                bar_line = Line(
                    [barrier_x, y_c + st.height * 0.58, 0],
                    [barrier_x, y_c - st.height * 0.58, 0],
                    stroke_color=C_POTHOLE, stroke_width=4.0,
                )
                bar_tag = T("동결", 11, C_POTHOLE, weight="BOLD").next_to(bar_line, UP, buff=0.04)
                bar_grp = VGroup(bar_line, bar_tag)
                barriers.add(bar_grp)
                self.play(*anims)
                self.play(Create(bar_line), FadeIn(bar_tag), FadeIn(bd, shift=UP * 0.1), run_time=0.4)
            else:
                self.play(*anims)
                self.play(FadeIn(bd, shift=UP * 0.1), run_time=0.4)

        self.caption("역전파 기울기가 Head에서 왼쪽으로 흐르며 동결 경계에서 차단 — Full Fine-tune만 전체 갱신", wait=1.8)
        self.clear_stage()

    # ------------------------------------------------------------------ ② 224px vs 384px + Pos-Embed Morph
    def resolution(self) -> None:
        self.section("② 입력 크기 224px vs 384px: 해상도 & 위치 임베딩 보간")
        d224, d384 = self.runs["full"], self.runs["r384"]
        ps = d224["details"]["patch_size"]
        n224 = d224["image_size"] // ps
        n384 = d384["image_size"] // ps

        img_h = 2.45
        # Left: 224px real pothole + 14×14 grid
        im224 = pil_to_image_mob(load_pil(KEYS["full"], "pothole", "input"), height=img_h)
        im224.move_to(LEFT * 4.35 + UP * 0.15)
        grid224 = patch_grid(n224, img_h, C_FLOW, 0.55).move_to(im224)
        frame224 = SurroundingRectangle(im224, color=C_FLOW, buff=0.0, stroke_width=2.0)
        t224 = T(f"224×224 ({n224}×{n224} 패치)", 17, C_TEXT, weight="BOLD").next_to(frame224, UP, buff=0.12)
        sub224 = T(f"{n224 * n224} + CLS = {stage(d224, 'embed')['shape'][0]} 토큰", 14, C_SUB).next_to(frame224, DOWN, buff=0.10)
        stat224 = pill(
            f"F1 {fmt_f1(d224['metrics']['test_f1'])} · {d224['metrics']['infer_ms_per_img']:.2f} ms/img",
            C_TRAIN, size=13,
        ).next_to(sub224, DOWN, buff=0.10)

        # Right: 384px real pothole + 24×24 grid
        im384 = pil_to_image_mob(load_pil(KEYS["r384"], "pothole", "input"), height=img_h)
        im384.move_to(RIGHT * 4.35 + UP * 0.15)
        grid384 = patch_grid(n384, img_h, C_CYAN, 0.35).move_to(im384)
        frame384 = SurroundingRectangle(im384, color=C_CYAN, buff=0.0, stroke_width=2.0)
        t384 = T(f"384×384 ({n384}×{n384} 패치)", 17, C_CYAN, weight="BOLD").next_to(frame384, UP, buff=0.12)
        sub384 = T(f"{n384 * n384} + CLS = {stage(d384, 'embed')['shape'][0]} 토큰", 14, C_SUB).next_to(frame384, DOWN, buff=0.10)
        stat384 = pill(
            f"F1 {fmt_f1(d384['metrics']['test_f1'])} · {d384['metrics']['infer_ms_per_img']:.2f} ms/img",
            C_FLOW, size=13,
        ).next_to(sub384, DOWN, buff=0.10)

        self.play(FadeIn(im224), Create(frame224), FadeIn(t224), run_time=0.6)
        self.play(Create(grid224), FadeIn(sub224), run_time=0.6)
        self.play(FadeIn(im384), Create(frame384), FadeIn(t384), run_time=0.6)
        self.play(Create(grid384), FadeIn(sub384), run_time=0.7)

        # Center: 2D Positional Embedding morph 14×14 -> 24×24
        det384 = d384["details"]
        n0 = int(round((det384["pos_embed_stored_tokens"] - 1) ** 0.5))
        pe0 = patch_grid(n0, 1.55, C_POS, 0.9)
        for c in pe0:
            c.set_fill(C_POS, 0.35)
        pe0.move_to(UP * 0.25)
        pe_top = T(f"위치 임베딩 {n0}×{n0}", 15, C_POS, weight="BOLD").next_to(pe0, UP, buff=0.12)

        pe1 = patch_grid(n384, 1.55, C_POS, 0.45)
        for c in pe1:
            c.set_fill(C_POS, 0.40)
        pe1.move_to(pe0)
        pe_bot = T(f"bicubic 보간 → {n384}×{n384}", 15, C_POS, weight="BOLD").next_to(pe1, DOWN, buff=0.12)
        zero_pill = pill("추가 파라미터 0개 · 토큰 ~3배", C_POS, size=13).next_to(pe_bot, DOWN, buff=0.12)

        self.play(FadeIn(pe0), FadeIn(pe_top), run_time=0.55)
        self.play(ReplacementTransform(pe0, pe1), FadeIn(pe_bot, shift=UP * 0.1), run_time=1.2)
        self.play(FadeIn(zero_pill, shift=UP * 0.1), FadeIn(stat224), FadeIn(stat384), run_time=0.6)
        self.caption(
            f"사전학습 위치 임베딩 {det384['pos_embed_stored_tokens']}개를 실행 시 "
            f"{stage(d384, 'embed')['shape'][0]}개로 보간 — 작은 포트홀을 더 촘촘하게 포착",
            wait=1.8,
        )
        self.clear_stage()

    # ------------------------------------------------------------------ ③ BBox Crop on Real Photo
    def bbox_crop(self) -> None:
        d = self.runs["bbox"]
        prob, (s_lo, s_hi) = d["bbox_crop_prob"], d["bbox_crop_scale"]
        self.section("③ BBox Crop: 실제 도로 사진에서의 대칭 데이터 증강")

        pil_img = load_pil(KEYS["bbox"], "pothole", "input")
        orig_h = 2.85
        orig_mob = pil_to_image_mob(pil_img, height=orig_h).move_to(LEFT * 4.45 + UP * 0.20)
        orig_frame = SurroundingRectangle(orig_mob, color=C_INPUT, buff=0.0, stroke_width=2.2)
        orig_lab = T("학습 이미지 (원본)", 15, C_INPUT, weight="BOLD").next_to(orig_frame, DOWN, buff=0.12)

        # Red pothole BBox positioned over the pothole region
        bbox = Rectangle(
            width=orig_mob.width * 0.30,
            height=orig_mob.height * 0.24,
            stroke_color=C_POTHOLE,
            stroke_width=3.0,
        ).move_to(orig_mob.get_center() + DOWN * 0.28)
        blab = T("포트홀 BBox", 13, C_POTHOLE, weight="BOLD").next_to(bbox, UP, buff=0.05)

        # Dashed yellow random square crop frame
        crop_side = orig_mob.height * 0.56
        crop_sq = DashedVMobject(
            Square(crop_side, stroke_color=C_FLOW, stroke_width=3.0),
            num_dashes=36,
        ).move_to(bbox.get_center())
        clab = T(f"정사각 crop × U({s_lo}, {s_hi})", 13, C_FLOW, weight="BOLD").next_to(orig_frame, UP, buff=0.10)

        # Physically pull out & zoom the real cropped pothole region
        cropped_mob = crop_pil_region(pil_img, (0.22, 0.34, 0.78, 0.90), height=2.25).move_to(LEFT * 0.35 + UP * 0.20)
        cropped_frame = SurroundingRectangle(cropped_mob, color=C_FLOW, buff=0.0, stroke_width=2.4)
        cropped_lab = T(f"resize {d['image_size']}×{d['image_size']}", 15, C_FLOW, weight="BOLD").next_to(cropped_frame, DOWN, buff=0.12)
        arr = Arrow(orig_frame.get_right() + RIGHT * 0.06, cropped_frame.get_left() + LEFT * 0.06,
                    buff=0.06, color=C_FLOW, stroke_width=2.8, tip_length=0.15)

        # 3-bullet symmetry rule card on the right
        bullets = VGroup(
            T("대칭 적용 규칙", 16, C_NOTE, weight="BOLD"),
            T(f"• 학습 split 확률 {prob:.0%}로 적용", 15, C_TEXT),
            T("• 정상 이미지도 대칭 crop", 15, C_TEXT),
            T("  (crop 여부가 정답 단서 방지)", 13, C_SUB),
            T("• 검증·테스트는 원본 그대로", 15, C_TEXT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.13)
        card_bg = RoundedRectangle(
            corner_radius=0.14,
            width=bullets.width + 0.45,
            height=bullets.height + 0.42,
            stroke_color=C_BORDER,
            stroke_width=1.8,
            fill_color=C_PANEL,
            fill_opacity=0.92,
        )
        bullets.move_to(card_bg)
        rule_card = VGroup(card_bg, bullets)
        fit(rule_card, 4.55)
        rule_card.move_to(RIGHT * 3.85 + UP * 0.50)

        full_f1 = self.runs["full"]["metrics"]["test_f1"]
        bb_f1 = d["metrics"]["test_f1"]
        f1_pill = pill(
            f"Test F1: Full {fmt_f1(full_f1)} → BBox {fmt_f1(bb_f1)}",
            C_POTHOLE, size=14,
        ).next_to(rule_card, DOWN, buff=0.22)

        self.play(FadeIn(orig_mob), Create(orig_frame), FadeIn(orig_lab), run_time=0.6)
        self.play(Create(bbox), FadeIn(blab), run_time=0.55)
        self.play(Create(crop_sq), FadeIn(clab), run_time=0.6)
        self.play(
            GrowArrow(arr),
            FadeIn(cropped_mob, shift=RIGHT * 0.35),
            Create(cropped_frame),
            FadeIn(cropped_lab),
            run_time=0.8,
        )
        self.play(
            neon_pulse(Line(crop_sq.get_right(), cropped_frame.get_left()), C_FLOW, run_time=0.7),
            FadeIn(rule_card, shift=LEFT * 0.2),
        )
        self.play(FadeIn(f1_pill, shift=UP * 0.12), run_time=0.45)
        self.caption(
            f"구조·학습 범위는 동일하고 데이터 증강만 추가 — Test F1 {fmt_f1(full_f1)} → {fmt_f1(bb_f1)}",
            wait=1.8,
        )
        self.clear_stage()

    # ------------------------------------------------------------------ ④ Real Photo Probability Race
    def real_probs(self) -> None:
        self.section("④ 실제 사진 2장: 5개 모델 포트홀 확률 레이스")
        names = {"linear": "Linear Probe", "last4": "Last-4", "full": "Full", "r384": "384px", "bbox": "BBox Crop"}
        acts = {k: load_activations(v) for k, v in KEYS.items()}
        samples = (("pothole", "포트홀 사진", C_POTHOLE), ("normal", "정상 사진", C_NORMAL))

        thumbs: list[tuple] = []
        for i, (sample, ko, col) in enumerate(samples):
            img = act_image(KEYS["full"], sample, "input", 1.55, pixelated=False)
            img.move_to([-5.35, 1.05 - i * 2.35, 0])
            fr = SurroundingRectangle(img, color=col, buff=0.0, stroke_width=2.0)
            lab = T(ko, 15, col, weight="BOLD").next_to(fr, DOWN, buff=0.08)
            thumbs.append((Group(img, fr, lab), img))

        bar_w = 5.0
        row_groups: list[VGroup] = []
        bar_targets: list[list[tuple]] = []
        mark_groups: list[VGroup] = []

        for i, (sample, _, _) in enumerate(samples):
            rows = VGroup()
            targets_for_sample = []
            marks_for_sample = VGroup()
            base_y = thumbs[i][1].get_center()[1]
            for idx, k in enumerate(KEYS):
                info = acts[k]["samples"][sample]
                p = float(info["probs"]["pothole"])
                ok = info["pred"] == sample
                y = base_y + (2 - idx) * 0.39

                name = T(names[k], 14, C_TEXT, weight="BOLD" if k == "r384" else "NORMAL")
                name.move_to([-2.75, y, 0])

                bg = Rectangle(
                    width=bar_w, height=0.26,
                    stroke_color=C_BORDER, stroke_width=1.2,
                    fill_color=C_PANEL, fill_opacity=0.85,
                ).move_to([0.55, y, 0])

                bar = Rectangle(
                    width=0.004, height=0.24, stroke_width=0,
                    fill_color=C_POTHOLE if p >= 0.5 else C_NORMAL,
                    fill_opacity=0.88,
                ).align_to(bg, LEFT).shift(RIGHT * 0.01).match_y(bg)

                val = T(f"{p:.3f}", 13, C_TEXT).next_to(bg, RIGHT, buff=0.14)
                val.set_opacity(0.0)

                mark = pill("정답" if ok else "오분류", C_NORMAL if ok else C_REMOVED, size=11, pad_x=0.10, pad_y=0.04)
                mark.next_to(val, RIGHT, buff=0.20)
                marks_for_sample.add(mark)

                rows.add(VGroup(name, bg, bar, val))
                targets_for_sample.append((bar, max(bar_w * p - 0.02, 0.006), bg, val))
            row_groups.append(rows)
            bar_targets.append(targets_for_sample)
            mark_groups.append(marks_for_sample)

        bg0 = row_groups[0][0][1]
        thr_x = bg0.get_left()[0] + bg0.width * 0.5
        thr = DashedLine(
            [thr_x, row_groups[0].get_top()[1] + 0.08, 0],
            [thr_x, row_groups[-1].get_bottom()[1] - 0.08, 0],
            stroke_color=C_FLOW, stroke_width=2.0, dash_length=0.10,
        )
        thr_lab = T("임계값 0.5", 13, C_FLOW, weight="BOLD").next_to(thr, UP, buff=0.05)
        head = T("p(포트홀)", 14, C_SUB, weight="BOLD").next_to(bg0, UP, buff=0.16).align_to(bg0, LEFT)

        self.play(Create(thr), FadeIn(thr_lab), FadeIn(head), run_time=0.45)

        for (thumb_grp, _), rows, targets, marks in zip(thumbs, row_groups, bar_targets, mark_groups):
            self.play(FadeIn(thumb_grp), FadeIn(rows), run_time=0.5)
            grow_anims = []
            for bar, tw, bg, val in targets:
                t_bar = bar.copy()
                t_bar.stretch_to_fit_width(tw)
                t_bar.align_to(bg, LEFT).shift(RIGHT * 0.01)
                grow_anims.append(Transform(bar, t_bar, run_time=0.95, rate_func=rate_functions.ease_out_cubic))
                grow_anims.append(val.animate(run_time=0.65).set_opacity(1.0))
            self.play(AnimationGroup(*grow_anims))
            self.play(LaggedStart(*[FadeIn(m, shift=LEFT * 0.1) for m in marks], lag_ratio=0.08), run_time=0.45)

        self.caption(
            "직접 촬영 사진 (images/" + acts["full"]["samples"]["pothole"]["image"] + ", images/"
            + acts["full"]["samples"]["normal"]["image"] + ")",
            size=14, wait=1.8,
        )
        self.clear_stage()

    # ------------------------------------------------------------------ ⑤ Animated Summary Table
    def summary(self) -> None:
        self.section("⑤ 요약: 5개 ViT-B/16 실험 비교")
        rows = [("실험", "바뀐 요소", "학습 파라미터", "Test F1")]
        desc = {
            "linear": "헤드만 학습",
            "last4": "마지막 4블록 + LN + 헤드",
            "full": "전체 학습 (기준)",
            "r384": "입력 384px (577 토큰)",
            "bbox": f"BBox crop p={self.runs['bbox']['bbox_crop_prob']}",
        }
        for k in ("linear", "last4", "full", "r384", "bbox"):
            d = self.runs[k]
            rows.append((
                d["experiment_key"],
                desc[k],
                fmt_params(d["params"]["trainable"]),
                fmt_f1(d["metrics"]["test_f1"]),
            ))

        widths = [3.6, 3.5, 1.9, 1.6]
        table = VGroup()
        for i, r in enumerate(rows):
            cells = VGroup()
            fill_c = C_PANEL if i == 0 else ("#121826" if i % 2 == 1 else "#0f1420")
            for txt, w in zip(r, widths):
                t = T(txt, 17 if i else 16, C_TEXT if i else C_NOTE, weight="BOLD" if i == 0 else "NORMAL")
                fit(t, w - 0.18)
                cell = Rectangle(
                    width=w, height=0.62,
                    stroke_color=C_BORDER, stroke_width=1.0,
                    fill_color=fill_c, fill_opacity=0.92,
                )
                t.move_to(cell)
                cells.add(VGroup(cell, t))
            cells.arrange(RIGHT, buff=0)
            table.add(cells)
        table.arrange(DOWN, buff=0.04).move_to(LEFT * 0.55 + UP * 0.05)

        best = max(range(1, len(rows)), key=lambda i: float(rows[i][3]) if rows[i][3] != "미측정" else -1)
        hl = SurroundingRectangle(table[best], color=C_FLOW, buff=0.02, stroke_width=3.2, corner_radius=0.06)
        hl_glow = SurroundingRectangle(table[best], color=C_FLOW, buff=0.06, stroke_width=6.0, stroke_opacity=0.22, corner_radius=0.08)
        best_pill = pill("최고 Test F1", C_FLOW, size=13).next_to(hl, RIGHT, buff=0.16)

        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.12) for r in table], lag_ratio=0.12), run_time=1.4)
        self.play(Create(hl), FadeIn(hl_glow), FadeIn(best_pill, shift=LEFT * 0.15), run_time=0.7)
        self.caption("같은 ViT-B/16에서도 학습 범위·해상도·증강 선택에 따라 Test F1이 크게 달라짐", wait=2.5)
