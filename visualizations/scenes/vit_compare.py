"""Same ViT-B/16 architecture, five experiments: trainable range, input size, BBox crop (~60 s)."""

from __future__ import annotations

from manim import (
    DOWN, LEFT, RIGHT, UP, ORIGIN, Create, FadeIn, FadeOut, GrowArrow, LaggedStart, Rectangle, Square,
    Transform, VGroup, Arrow, DashedVMobject, ReplacementTransform,
)

from common import (
    C_FLOW, C_FROZEN, C_HEAD, C_INPUT, C_NOTE, C_POOL, C_POTHOLE, C_SKIP, C_SUB, C_TEXT, C_TRAIN, ArchScene,
    Box, T, arrow, fit, load_activations, act_image, C_NORMAL, C_REMOVED, CLASS_KO, fmt_f1, fmt_params, load_arch, patch_grid, road_image, stage, shape_text,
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

    def construct(self) -> None:
        runs = {k: load_arch(v) for k, v in KEYS.items()}
        self.runs = runs
        self.intro()
        self.trainable_range()
        self.resolution()
        self.bbox_crop()
        self.real_probs()
        self.summary()

    # ------------------------------------------------------------------ A
    def trainable_range(self) -> None:
        self.section("① 학습 범위: Linear Probe / Last-4 / Full")
        self.clear_caption()
        rows = VGroup()
        for key, name in (("linear", "Linear Probe"), ("last4", "Last-4 Blocks"), ("full", "Full Fine-tune")):
            d = self.runs[key]
            g = d["groups"]
            cells = [Box("Emb", None, group_color(g["embeddings"]), 0.8, 0.8, 16)]
            cells += [Box(f"{i}", None, group_color(g[f"block{i}"]), 0.65, 0.8, 16) for i in range(1, 13)]
            cells += [Box("LN", None, group_color(g["layernorm"]), 0.65, 0.8, 16),
                      Box("Head", None, C_HEAD, 0.9, 0.8, 16)]
            strip = VGroup(*cells).arrange(RIGHT, buff=0.06)
            label = T(name, 22, weight="BOLD")
            p = d["params"]
            info = T(f"학습 {fmt_params(p['trainable'])} / {fmt_params(p['total'])}   F1 {fmt_f1(d['metrics']['test_f1'])}",
                     20, C_SUB)
            rows.add(VGroup(label, strip, info))
        for r in rows:
            r[0].set_width(r[0].width)  # keep size
        labels = VGroup(*[r[0] for r in rows])
        strips = VGroup(*[r[1] for r in rows])
        infos = VGroup(*[r[2] for r in rows])
        strips.arrange(DOWN, buff=0.75).move_to(UP * 0.1 + RIGHT * 0.2)
        for lab, st, inf in zip(labels, strips, infos):
            lab.next_to(st, LEFT, buff=0.35)
            inf.next_to(st, DOWN, buff=0.1, aligned_edge=LEFT)
        grp = VGroup(labels, strips, infos)
        fit(grp, 13.2)
        grp.move_to(DOWN * 0.1)
        for lab, st, inf in zip(labels, strips, infos):
            self.play(FadeIn(lab), LaggedStart(*[FadeIn(c) for c in st], lag_ratio=0.04), run_time=1.0)
            self.play(FadeIn(inf), run_time=0.4)
        self.caption("파랑 = 학습, 회색 = 사전학습 가중치 동결 — 구조와 입력은 같고 업데이트 범위만 다름", wait=5.0)
        self.play(FadeOut(grp), run_time=0.5)

    # ------------------------------------------------------------------ B
    def resolution(self) -> None:
        self.section("② 입력 크기 224 vs 384: 토큰 수와 위치 임베딩 보간")
        self.clear_caption()
        cols = VGroup()
        for key in ("full", "r384"):
            d = self.runs[key]
            ps = d["details"]["patch_size"]
            n = d["image_size"] // ps
            grid = patch_grid(n, 2.8, C_FLOW, 0.6)
            title = T(f"{d['image_size']}×{d['image_size']}", 22, weight="BOLD")
            sub = T(f"{n}×{n} 패치 + CLS = {stage(d, 'embed')['shape'][0]} 토큰", 18, C_SUB)
            stat = T(f"F1 {fmt_f1(d['metrics']['test_f1'])} · {d['metrics']['infer_ms_per_img']:.2f} ms/img", 18, C_TEXT)
            cols.add(VGroup(title, grid, sub, stat).arrange(DOWN, buff=0.2))
        cols.arrange(RIGHT, buff=2.4).move_to(DOWN * 0.1)
        self.play(FadeIn(cols[0][0]), Create(cols[0][1]), run_time=1.0)
        self.play(FadeIn(cols[1][0]), Create(cols[1][1]), run_time=1.4)
        self.play(FadeIn(cols[0][2]), FadeIn(cols[1][2]))
        d384 = self.runs["r384"]["details"]
        n0 = int(round((d384["pos_embed_stored_tokens"] - 1) ** 0.5))
        n1 = self.runs["r384"]["image_size"] // d384["patch_size"]
        pe0 = patch_grid(n0, 1.4, C_POS, 1.0)
        for c in pe0:
            c.set_fill(C_POS, 0.35)
        pe0.move_to(cols.get_center() + UP * 0.2)
        pe_lab = T(f"저장된 위치 임베딩 {n0}×{n0}", 16, C_POS).next_to(pe0, UP, buff=0.1)
        self.play(FadeIn(pe0), FadeIn(pe_lab))
        pe1 = patch_grid(n1, 1.4, C_POS, 0.6)
        for c in pe1:
            c.set_fill(C_POS, 0.35)
        pe1.move_to(pe0)
        lab1 = T(f"bicubic 보간 → {n1}×{n1}", 16, C_POS).next_to(pe1, DOWN, buff=0.1)
        self.play(ReplacementTransform(pe0, pe1), FadeIn(lab1), run_time=1.4)
        self.caption(f"사전학습 config(224)의 위치 임베딩 {d384['pos_embed_stored_tokens']}개를 실행 시 "
                     f"{stage(self.runs['r384'], 'embed')['shape'][0]}개로 보간 — 파라미터 수는 동일", wait=1.0)
        self.play(FadeIn(cols[0][3]), FadeIn(cols[1][3]))
        self.wait(5.0)
        self.play(FadeOut(VGroup(cols, pe1, pe_lab, lab1)), run_time=0.5)

    # ------------------------------------------------------------------ C
    def bbox_crop(self) -> None:
        d = self.runs["bbox"]
        prob, (s_lo, s_hi) = d["bbox_crop_prob"], d["bbox_crop_scale"]
        self.section("③ BBox Crop: 구조 변경이 아닌 학습 데이터 증강")
        self.clear_caption()
        img = road_image(3.4, "학습 이미지 (원본)").move_to(LEFT * 4.6 + UP * 0.3)
        hole = img[2]
        bbox = Rectangle(width=hole.width * 1.05, height=hole.height * 1.15, stroke_color=C_POTHOLE,
                         stroke_width=3).move_to(hole)
        blab = T("포트홀 BBox", 15, C_POTHOLE).next_to(bbox, UP, buff=0.05)
        self.play(FadeIn(img))
        self.play(Create(bbox), FadeIn(blab))
        crop = DashedVMobject(Square(bbox.width * 1.9, stroke_color=C_FLOW, stroke_width=3), num_dashes=40)
        crop.move_to(bbox)
        clab = T(f"BBox 크기 × U({s_lo}, {s_hi}) 정사각 crop", 15, C_FLOW).next_to(img[0], DOWN, buff=0.9)
        self.play(Create(crop), FadeIn(clab))
        out = Square(2.4, stroke_color=C_INPUT, stroke_width=3, fill_color="#374151", fill_opacity=1).move_to(RIGHT * 0.2 + UP * 0.3)
        from manim import Ellipse
        out_hole = Ellipse(width=1.3, height=0.68, fill_color="#111827", fill_opacity=1, stroke_color="#6b7280",
                           stroke_width=2).move_to(out)
        olab = T(f"resize {d['image_size']}×{d['image_size']}", 15, C_SUB).next_to(out, DOWN, buff=0.1)
        a = Arrow(img[0].get_right(), out.get_left(), buff=0.15, color=C_SUB, stroke_width=3)
        self.play(GrowArrow(a), FadeIn(out), FadeIn(out_hole), FadeIn(olab))
        rules = VGroup(
            T(f"• 학습 split에서만 확률 {prob:.0%}로 적용", 18, C_TEXT),
            T("• 정상 이미지도 객체/도로 영역을 같은 방식으로 crop", 18, C_TEXT),
            T("   (crop 여부가 정답 단서가 되지 않도록 대칭 적용)", 15, C_SUB),
            T("• 검증·테스트는 원본 전체 이미지", 18, C_TEXT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).next_to(out, RIGHT, buff=0.4)
        fit(rules, 5.0)
        self.play(LaggedStart(*[FadeIn(r) for r in rules], lag_ratio=0.25), run_time=1.6)
        full, bb = self.runs["full"]["metrics"]["test_f1"], d["metrics"]["test_f1"]
        self.caption(f"Test F1: Full {fmt_f1(full)} → BBox Crop {fmt_f1(bb)} (같은 구조·같은 학습 범위)", wait=6.0)
        self.play(FadeOut(VGroup(img, bbox, blab, crop, clab, out, out_hole, olab, a, rules)), run_time=0.5)

    # ------------------------------------------------------------------ summary
    # ------------------------------------------------------------------ real photos
    def real_probs(self) -> None:
        """Same two real photos through the five ViT runs: p(pothole) side by side."""
        self.clear_caption()
        self.section("④ 실제 사진 2장: 실험별 포트홀 확률")
        names = {"linear": "Linear Probe", "last4": "Last-4", "full": "Full", "r384": "384px", "bbox": "BBox Crop"}
        acts = {k: load_activations(v) for k, v in KEYS.items()}
        samples = (("pothole", "포트홀 사진", C_POTHOLE), ("normal", "정상 사진", C_NORMAL))
        thumbs = []
        for i, (sample, ko, color) in enumerate(samples):
            img = act_image(KEYS["full"], sample, "input", 1.6, pixelated=False)
            img.move_to([-5.4, 1.1 - i * 2.5, 0])
            lab = T(ko, 17, color, weight="BOLD").next_to(img, DOWN, buff=0.1)
            thumbs.append((img, lab))
        bar_w = 5.2
        groups = []
        for i, (sample, _, color) in enumerate(samples):
            rows = VGroup()
            for k in KEYS:
                info = acts[k]["samples"][sample]
                p = float(info["probs"]["pothole"])
                ok = info["pred"] == sample
                name = T(names[k], 15, C_TEXT)
                bg = Rectangle(width=bar_w, height=0.28, stroke_color=C_SUB, stroke_width=1)
                bar = Rectangle(width=max(bar_w * p, 0.001), height=0.28, stroke_width=0,
                                fill_color=C_POTHOLE, fill_opacity=0.85)
                val = T(f"{p:.3f}", 14, C_TEXT)
                mark = T("정답" if ok else "오분류", 14, C_NORMAL if ok else C_REMOVED, weight="BOLD")
                y = thumbs[i][0].get_center()[1] + (2 - len(rows)) * 0.42
                name.move_to([-2.6, y, 0])
                bg.move_to([0.6, y, 0])
                bar.align_to(bg, LEFT).match_y(bg)
                val.next_to(bg, RIGHT, buff=0.15)
                mark.next_to(val, RIGHT, buff=0.3)
                rows.add(VGroup(name, bg, bar, val, mark))
            groups.append(rows)
        thr = DashedVMobject(Line_(groups), num_dashes=30).set_stroke(C_FLOW, 2)
        thr_lab = T("임계값 0.5", 13, C_FLOW).next_to(thr, DOWN, buff=0.05)
        head = T("p(포트홀)", 15, C_SUB).next_to(groups[0][0][1], UP, buff=0.2).align_to(groups[0][0][1], LEFT)
        for (img, lab), rows in zip(thumbs, groups):
            self.play(FadeIn(img), FadeIn(lab), run_time=0.4)
            self.play(LaggedStart(*[FadeIn(r) for r in rows], lag_ratio=0.12), run_time=1.2)
        self.play(Create(thr), FadeIn(thr_lab), FadeIn(head))
        self.caption("사진: 직접 촬영 (images/" + acts["full"]["samples"]["pothole"]["image"] + ", images/"
                     + acts["full"]["samples"]["normal"]["image"] + ")", size=14, wait=4.0)
        self.play(*[FadeOut(m) for m in self.mobjects if m not in (self.header, self.legend, self._section)],
                  run_time=0.5)
        self._caption = None

    def summary(self) -> None:
        self.section("요약: 무엇이 달라졌나")
        self.clear_caption()
        rows = [("실험", "바뀐 요소", "학습 파라미터", "Test F1")]
        desc = {
            "linear": "헤드만 학습", "last4": "마지막 4블록+LN+헤드", "full": "전체 학습 (기준)",
            "r384": "입력 384 (577 토큰)", "bbox": f"BBox crop p={self.runs['bbox']['bbox_crop_prob']}",
        }
        for k in ("linear", "last4", "full", "r384", "bbox"):
            d = self.runs[k]
            rows.append((d["experiment_key"], desc[k], fmt_params(d["params"]["trainable"]),
                         fmt_f1(d["metrics"]["test_f1"])))
        widths = [3.8, 3.6, 2.0, 1.6]
        table = VGroup()
        for i, r in enumerate(rows):
            cells = VGroup()
            for txt, w in zip(r, widths):
                t = T(txt, 18 if i else 17, C_TEXT if i else C_NOTE, weight="BOLD" if i == 0 else "NORMAL")
                fit(t, w - 0.15)
                cell = Rectangle(width=w, height=0.6, stroke_width=0).add(t)
                t.move_to(cell)
                cells.add(cell)
            cells.arrange(RIGHT, buff=0)
            table.add(cells)
        table.arrange(DOWN, buff=0.05).move_to(DOWN * 0.1)
        best = max(range(1, len(rows)), key=lambda i: float(rows[i][3]) if rows[i][3] != "미측정" else -1)
        hl = Rectangle(width=sum(widths), height=0.62, stroke_color=C_FLOW, stroke_width=2.5).move_to(table[best])
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in table], lag_ratio=0.15), run_time=2.0)
        self.play(Create(hl))
        self.wait(7.0)


def Line_(groups):
    """Vertical line at p = 0.5 spanning both bar groups."""
    from manim import Line
    bg0 = groups[0][0][1]
    x = bg0.get_left()[0] + bg0.width * 0.5
    return Line([x, groups[0].get_top()[1] + 0.05, 0], [x, groups[-1].get_bottom()[1] - 0.05, 0])
