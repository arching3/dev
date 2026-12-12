"""UNetResNet50 architecture scene (split from seg.py).

The original segmentation head is drawn as removed; the project's
classification path (encoder -> skip-bridge decoder -> GAP -> CommonHead) is shown
using real pothole/normal activation maps.
"""

from __future__ import annotations

from manim import (
    DOWN, LEFT, RIGHT, UP, AnimationGroup, Arrow, Create, FadeIn, FadeOut,
    Group, GrowArrow, LaggedStart, Line, SurroundingRectangle, Transform, VGroup,
)

from common import (
    C_CYAN, C_FLOW, C_HEAD, C_INPUT, C_NOTE, C_POOL, C_REMOVED, C_SKIP, C_SUB,
    C_TEXT, FONT, ArchScene, Box, T, act_image, arrow, channels, feature_card,
    fit, hw, neon_pulse, pill, polyline, removed_tag, shape_text, stage,
    vector_barcode,
)

C_DEC = "#8b5cf6"


def _mini_stage_node(
    arch_key: str,
    sid: str,
    label: str,
    shape_str: str,
    color: str,
    thumb_side: str = "left",
    box_w: float = 1.65,
    box_h: float = 0.66,
    thumb_h: float = 0.62,
) -> Group:
    """Compact Box + real activation thumbnail side-by-side (always Group, never VGroup)."""
    img = act_image(arch_key, "pothole", sid, height=thumb_h, pixelated=True)
    fr = SurroundingRectangle(img, color=color, buff=0.015, stroke_width=1.8)
    thumb = Group(img, fr)
    box = Box(label, shape_str, color, box_w, box_h, title_size=14, sub_size=11)
    if thumb_side == "left":
        thumb.next_to(box, LEFT, buff=0.10)
    else:
        thumb.next_to(box, RIGHT, buff=0.10)
    g = Group(thumb, box)
    g.box = box
    g.thumb = thumb
    return g


class UNetResNet50(ArchScene):
    ARCH_KEY = "unet_resnet50_full"
    TITLE = "U-Net (ResNet-50 인코더)"
    SUBTITLE = "인코더 → Skip 연결 → 디코더 → Global Pool → 분류 (분할 헤드 제거)"
    FAMILY_TAG = "ENCODER-DECODER → CLS"

    def construct(self) -> None:
        d = self.data
        det = d["details"]
        color = self.stage_color()
        dec_color = C_DEC if color != "#4b5563" else color
        self.intro()

        # -------------------------------------------------- Section 1: Real-Image U-Architecture
        self.section("① U자 구조: 인코더 공간 압축 → Skip 다리 디코더 복원")

        enc_ids = ["s0", "s1", "s2", "s3", "s4"]
        dec_up_order = ["d4", "d3", "d2", "d1"]
        ys = [1.85, 0.88, -0.09, -1.06, -2.04]
        enc_xs = [-4.65, -4.15, -3.65, -3.15, 0.0]
        dec_xs = {"d4": 3.15, "d3": 3.65, "d2": 4.15, "d1": 4.65}
        dec_ys = {"d4": ys[3], "d3": ys[2], "d2": ys[1], "d1": ys[0]}

        enc_nodes: dict[str, Group] = {}
        for sid, x, y in zip(enc_ids, enc_xs, ys):
            st = stage(d, sid)
            bw = 1.95 if sid == "s4" else 1.65
            node = _mini_stage_node(
                self.ARCH_KEY, sid, st["label"], shape_text(st), color,
                thumb_side="left", box_w=bw, box_h=0.66, thumb_h=0.60,
            )
            node.move_to([x, y, 0])
            enc_nodes[sid] = node

        dec_nodes: dict[str, Group] = {}
        for sid in dec_up_order:
            st = stage(d, sid)
            node = _mini_stage_node(
                self.ARCH_KEY, sid, st["label"], shape_text(st), dec_color,
                thumb_side="right", box_w=1.65, box_h=0.66, thumb_h=0.60,
            )
            node.move_to([dec_xs[sid], dec_ys[sid], 0])
            dec_nodes[sid] = node

        down_arrows = VGroup(*[
            Arrow(
                enc_nodes[a].box.get_bottom(),
                enc_nodes[b].box.get_top() if b != "s4" else enc_nodes[b].get_left(),
                buff=0.06, color=color, stroke_width=2.3, tip_length=0.13,
            )
            for a, b in zip(enc_ids[:-1], enc_ids[1:])
        ])

        self.play(
            LaggedStart(*[FadeIn(enc_nodes[s], shift=DOWN * 0.15) for s in enc_ids], lag_ratio=0.18),
            Create(down_arrows),
            run_time=1.9,
        )
        res_seq = "→".join(str(hw(stage(d, s))) for s in enc_ids)
        self.caption(
            f"ResNet-50 인코더: 해상도 {res_seq} 압축, "
            f"채널 {channels(stage(d, 's0'))}→{channels(stage(d, 's4'))} 확장"
        )
        enc_path = polyline([enc_nodes[s].box.get_center() for s in enc_ids])
        self.play(neon_pulse(enc_path, C_FLOW, run_time=1.35))

        skip_badge = pill("Skip Concat: 인코더 경계 → 디코더 전달", C_SKIP, size=13).move_to([0.0, 1.38, 0])
        self.play(FadeIn(skip_badge, shift=DOWN * 0.1), run_time=0.35)

        # Bottleneck -> Decoder upward + horizontal Skip pulses
        skip_map = {k.replace("dec", "d"): v for k, v in det["skips"].items()}
        prev_mob = enc_nodes["s4"].box
        for idx, dsid in enumerate(dec_up_order):
            src_enc_id = skip_map[dsid]
            up_start = prev_mob.get_right() if idx == 0 else prev_mob.get_top()
            up_end = dec_nodes[dsid].box.get_bottom()
            up_arr = Arrow(up_start, up_end, buff=0.06, color=dec_color, stroke_width=2.3, tip_length=0.13)
            skip_arr = Arrow(
                enc_nodes[src_enc_id].box.get_right(),
                dec_nodes[dsid].box.get_left(),
                buff=0.08, color=C_SKIP, stroke_width=2.6, tip_length=0.14,
            )
            self.play(GrowArrow(up_arr), GrowArrow(skip_arr), run_time=0.38)
            self.play(
                neon_pulse(Line(up_start, up_end), dec_color, run_time=0.55),
                neon_pulse(Line(enc_nodes[src_enc_id].box.get_right(), dec_nodes[dsid].box.get_left()), C_SKIP, run_time=0.55),
                FadeIn(dec_nodes[dsid], scale=0.92, run_time=0.45),
            )
            prev_mob = dec_nodes[dsid].box

        self.caption(
            f"Skip 연결로 각 해상도({hw(stage(d, 'd4'))}→{hw(stage(d, 'd1'))})의 세부 경계를 디코더에 직접 복원",
            wait=1.4,
        )

        # -------------------------------------------------- Section 2: Inside a Decoder Block
        self.clear_stage()
        self.section("② 디코더 블록 내부: Bilinear 업샘플 + Skip 결합 + Conv3×3×2")

        st_d4 = stage(d, "d4")
        st_s2 = stage(d, "s2")
        st_d3 = stage(d, "d3")
        dec3_info = det["decoder"]["dec3"]

        d4_card = feature_card(
            act_image(self.ARCH_KEY, "pothole", "d4", height=1.12, pixelated=True),
            f"Dec 4 ({hw(st_d4)}×{hw(st_d4)})",
            f"{channels(st_d4)}ch · 거친 의미",
            accent=dec_color, font=FONT, title_size=14, sub_size=11,
        ).move_to([-4.85, -1.05, 0])

        s2_card = feature_card(
            act_image(self.ARCH_KEY, "pothole", "s2", height=1.32, pixelated=True),
            f"Enc s2 ({hw(st_s2)}×{hw(st_s2)})",
            f"{channels(st_s2)}ch · 선명한 경계",
            accent=C_SKIP, font=FONT, title_size=14, sub_size=11,
        ).move_to([-4.85, 1.18, 0])

        self.play(
            FadeIn(d4_card, shift=RIGHT * 0.2),
            FadeIn(s2_card, shift=RIGHT * 0.2),
            run_time=0.75,
        )

        # Step 1: Bilinear 2x Upsample of d4
        up_pos = [-1.65, -0.25, 0]
        up_arr = Arrow(
            d4_card.frame.get_right(), [up_pos[0] - 0.95, up_pos[1] - 0.15, 0],
            buff=0.08, color=dec_color, stroke_width=2.5, tip_length=0.14,
        )
        up_lbl = pill(f"{det['upsample'].title()} ×2", dec_color, size=12).next_to(up_arr, DOWN, buff=0.12)

        d4_up_img = act_image(self.ARCH_KEY, "pothole", "d4", height=1.62, pixelated=True).move_to(up_pos)
        d4_up_fr = SurroundingRectangle(d4_up_img, color=dec_color, buff=0.02, stroke_width=2.4)
        d4_up_layer = Group(d4_up_img, d4_up_fr)

        d4_ghost = Group(d4_card.img.copy(), d4_card.frame.copy())
        self.add(d4_ghost)
        self.play(
            GrowArrow(up_arr),
            FadeIn(up_lbl),
            Transform(d4_ghost, d4_up_layer),
            run_time=1.0,
        )
        self.caption(
            f"1단계: 저해상도 Dec 4 ({hw(st_d4)}×{hw(st_d4)})를 {det['upsample']} 보간으로 "
            f"{hw(st_d3)}×{hw(st_d3)}로 2배 확대"
        )

        # Step 2: Skip s2 glides down and physically laminates (2.5D offset stack) onto upsampled d4
        skip_pos = [up_pos[0] + 0.24, up_pos[1] + 0.24, 0]
        s2_lam_img = act_image(self.ARCH_KEY, "pothole", "s2", height=1.62, pixelated=True).move_to(skip_pos)
        s2_lam_fr = SurroundingRectangle(s2_lam_img, color=C_SKIP, buff=0.02, stroke_width=2.6)
        s2_lam_layer = Group(s2_lam_img, s2_lam_fr)

        skip_arr = Arrow(
            s2_card.frame.get_right(), [skip_pos[0] - 0.95, skip_pos[1] + 0.25, 0],
            buff=0.08, color=C_SKIP, stroke_width=2.5, tip_length=0.14,
        )
        skip_lbl = pill("Skip 전달", C_SKIP, size=12).next_to(skip_arr, UP, buff=0.10)

        s2_ghost = Group(s2_card.img.copy(), s2_card.frame.copy())
        self.add(s2_ghost)
        self.play(
            GrowArrow(skip_arr),
            FadeIn(skip_lbl),
            Transform(s2_ghost, s2_lam_layer),
            run_time=1.05,
        )
        concat_pill = pill(
            f"Skip Concat: {channels(st_d4)}+{channels(st_s2)} = {dec3_info['in']}ch",
            C_SKIP, size=13,
        ).move_to([up_pos[0] + 0.12, -1.65, 0])
        self.play(FadeIn(concat_pill, shift=UP * 0.12), run_time=0.45)

        # Step 3: Conv3x3-BN-ReLU x2 -> reassembled sharp d3
        conv_box = Box(
            "Conv3×3-BN-ReLU",
            f"×2  ({dec3_info['in']}→{dec3_info['out']}ch)",
            dec_color, width=2.45, height=1.15, title_size=15, sub_size=12,
        ).move_to([1.65, -0.10, 0])

        d3_card = feature_card(
            act_image(self.ARCH_KEY, "pothole", "d3", height=1.65, pixelated=True),
            f"Dec 3 ({hw(st_d3)}×{hw(st_d3)})",
            f"{channels(st_d3)}ch · 경계 복원",
            accent=C_FLOW, font=FONT, title_size=14, sub_size=11,
        ).move_to([4.85, -0.10, 0])

        a_to_conv = Arrow(
            [skip_pos[0] + 0.85, -0.10, 0], conv_box.get_left(),
            buff=0.08, color=C_SKIP, stroke_width=2.5, tip_length=0.14,
        )
        a_to_d3 = Arrow(
            conv_box.get_right(), d3_card.frame.get_left(),
            buff=0.08, color=C_FLOW, stroke_width=2.5, tip_length=0.14,
        )
        self.play(GrowArrow(a_to_conv), FadeIn(conv_box, shift=RIGHT * 0.15), run_time=0.6)
        self.play(GrowArrow(a_to_d3), run_time=0.35)
        fuse_path = polyline([
            [skip_pos[0] + 0.85, -0.10, 0],
            conv_box.get_center(),
            d3_card.frame.get_left(),
        ])
        self.play(
            neon_pulse(fuse_path, C_FLOW, run_time=1.0),
            FadeIn(d3_card, scale=0.9, run_time=0.65),
        )
        self.caption(
            f"2단계: 채널 결합({dec3_info['in']}ch) → Conv3×3×2 정제로 포트홀 윤곽이 선명한 {shape_text(st_d3)} 복원",
            wait=1.8,
        )

        # -------------------------------------------------- Section 3: Head Surgery
        self.clear_stage()
        self.section("③ 헤드 교체: 픽셀 분할 헤드 제거 → Global Avg Pool")

        st_d1 = stage(d, "d1")
        pool_dim = stage(d, "pool")["shape"][0]

        d1_card = feature_card(
            act_image(self.ARCH_KEY, "pothole", "d1", height=2.05, pixelated=True),
            f"Dec 1 ({shape_text(st_d1)})",
            "최종 고해상도 복원맵",
            accent=dec_color, font=FONT, title_size=15, sub_size=12,
        ).move_to([-4.25, -0.05, 0])

        removed = removed_tag("1×1 분할 헤드 (픽셀 마스크)", width=3.45).move_to([2.45, 1.38, 0])
        rem_arr = Arrow(
            d1_card.frame.get_right() + UP * 0.45,
            removed[0].get_left(),
            buff=0.10, color=C_REMOVED, stroke_width=2.2, tip_length=0.14,
        )

        gap_box = Box(
            "Global Avg Pool",
            f"{hw(st_d1)}×{hw(st_d1)} 공간 평균",
            C_POOL, width=2.55, height=0.95, title_size=16, sub_size=12,
        ).move_to([0.25, -0.75, 0])
        gap_arr = Arrow(
            d1_card.frame.get_right() + DOWN * 0.35,
            gap_box.get_left(),
            buff=0.10, color=C_POOL, stroke_width=2.6, tip_length=0.14,
        )

        barcode = vector_barcode(20, width=2.85, height=0.46, color=C_POOL, seed=17)
        vec_lbl = T(f"{pool_dim}D 특징 벡터", 16, C_POOL, weight="BOLD").next_to(barcode, UP, buff=0.12)
        vec_sub = T("이미지 분류 입력", 12, C_SUB).next_to(barcode, DOWN, buff=0.10)
        vec_grp = VGroup(vec_lbl, barcode, vec_sub).move_to([4.35, -0.75, 0])
        vec_arr = Arrow(gap_box.get_right(), barcode.get_left(), buff=0.10, color=C_POOL, stroke_width=2.6, tip_length=0.14)

        self.play(FadeIn(d1_card, shift=RIGHT * 0.2), run_time=0.6)
        self.play(GrowArrow(rem_arr), FadeIn(removed[0]), run_time=0.55)
        self.play(Create(removed[1]), run_time=0.45)
        self.play(
            removed.animate.set_opacity(0.45),
            rem_arr.animate.set_opacity(0.35),
            run_time=0.45,
        )

        self.play(GrowArrow(gap_arr), FadeIn(gap_box, shift=UP * 0.15), run_time=0.55)
        self.play(GrowArrow(vec_arr), Create(barcode), FadeIn(vec_lbl), FadeIn(vec_sub), run_time=0.65)
        pool_path = polyline([d1_card.frame.get_right() + DOWN * 0.35, gap_box.get_center(), barcode.get_center()])
        self.play(neon_pulse(pool_path, C_POOL, run_time=1.05))
        self.caption(
            f"원래 U-Net의 {det['removed']}를 제거하고 Dec 1 ({shape_text(st_d1)})을 평균 풀링해 {pool_dim}D 벡터로 압축",
            wait=1.8,
        )

        # -------------------------------------------------- Section 4: Real-Image Pass + Ending
        self.real_pass(
            ["s1", "s3", "s4", "d3", "d1"],
            titles=["Enc s1", "Enc s3", "Bottleneck s4", "Dec d3", "Dec d1"],
            mode="unet",
            op_labels=["Down", "Down", "Down", "Up+Skip", "Up+Skip"],
            skip_pairs=[(2, 4), (1, 5)],
        )
        self.ending(f"GAP {shape_text(stage(d, 'd1'))}", d["head"]["in"][0])
