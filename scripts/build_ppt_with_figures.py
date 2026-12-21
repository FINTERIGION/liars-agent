#!/usr/bin/env python3
"""Insert the supplementary figures into the 5-minute report deck (writes a NEW .pptx).

Adds 1 in-flow slide (training curves, after slide 3) and 2 backup slides at the end,
cloning the deck's own chrome (background, nav, title, footer, card, conclusion bar).
Requires python-pptx (not a project dependency):  uv pip install python-pptx

Usage:
    python scripts/build_ppt_with_figures.py \
        --input 骗子酒馆_大模型训练与对局评估.pptx \
        --output 骗子酒馆_大模型训练与对局评估_补图版.pptx \
        --figures-dir docs/ppt_figures
"""
from __future__ import annotations

import argparse
import copy
import re
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu, Inches

NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "p": "http://schemas.openxmlformats.org/presentationml/2006/main"}
INACTIVE = "858F9B"


def shape_by_id(slide, sid):
    return next(s for s in slide.shapes if s.shape_id == sid)


def set_text(shape, text: str) -> None:
    """Replace text, keeping the first run's formatting."""
    p = shape.text_frame.paragraphs[0]
    runs = p.runs
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


def make_slide(prs, base, card_src, *, title, subtitle, source, page, conclusion, picture,
               active_tab=True, fig_h_in=3.87):
    """Clone `base` chrome (ids 2-17), then add a figure card + conclusion bar copied from `card_src`."""
    new = prs.slides.add_slide(base.slide_layout)
    tree0 = new.shapes._spTree
    for child in list(tree0):
        tree0.remove(child)
    for child in base.shapes._spTree:
        tree0.append(copy.deepcopy(child))
    # also copy the slide background
    base_bg = base._element.cSld.find("p:bg", NS)
    old_bg = new._element.cSld.find("p:bg", NS)
    if old_bg is not None:
        new._element.cSld.remove(old_bg)
    if base_bg is not None:
        new._element.cSld.insert(0, copy.deepcopy(base_bg))

    for s in list(new.shapes):
        if s.shape_id >= 18:
            s._element.getparent().remove(s._element)
    set_text(shape_by_id(new, 11), title)
    set_text(shape_by_id(new, 12), subtitle)
    set_text(shape_by_id(new, 15), source)
    set_text(shape_by_id(new, 17), page)

    if not active_tab:
        for sid in (5, 6):  # tab highlight rect + underline on slide 3
            e = shape_by_id(new, sid)._element
            e.getparent().remove(e)
        tab = shape_by_id(new, 7)
        for rpr in tab._element.iterfind(".//a:rPr", NS):
            rpr.attrib.pop("b", None)
            rpr.find("a:solidFill/a:srgbClr", NS).set("val", INACTIVE)
        for rpr in list(tab._element.iterfind(".//a:rPr", NS))[:1]:
            rpr.set("b", "1")

    tree = new.shapes._spTree
    # card (white rounded rect) + conclusion bar (rect, accent, text) from slide 4
    card = copy.deepcopy(shape_by_id(card_src, 18)._element)
    tree.append(card)
    card_shape = shape_by_id(new, 18)
    card_shape.left, card_shape.top, card_shape.width, card_shape.height = Inches(0.65), Inches(1.9), Inches(12.03), Inches(4.0)
    accent = copy.deepcopy(shape_by_id(card_src, 19)._element)
    tree.append(accent)
    acc = shape_by_id(new, 19)
    acc.left, acc.top, acc.width = Inches(0.87), Inches(1.9), Inches(11.59)
    for sid in (57, 58, 59):
        tree.append(copy.deepcopy(shape_by_id(card_src, sid)._element))
    set_text(shape_by_id(new, 59), conclusion)

    w = Inches(11.79)
    pic = new.shapes.add_picture(str(picture), Inches(0.77), Inches(1.96), width=w)
    pic.name = f"Figure {picture.stem}"
    # keep the conclusion bar on top of nothing: picture was appended last, no overlap with it
    return new


def move_slide(prs, slide, new_index: int) -> None:
    lst = prs.slides._sldIdLst
    el = list(lst)[list(prs.slides).index(slide)]
    lst.remove(el)
    lst.insert(new_index, el)


def renumber(prs, main_total: int) -> None:
    pat = re.compile(r"^\d+ / (10|11)$")
    for idx, slide in enumerate(prs.slides, start=1):
        for sh in slide.shapes:
            if sh.shape_id == 17 and sh.has_text_frame and pat.match(sh.text_frame.text.strip()):
                set_text(sh, f"{idx} / {main_total}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--figures-dir", type=Path, default=Path("docs/ppt_figures"))
    args = ap.parse_args()

    prs = Presentation(str(args.input))
    s3, s4 = prs.slides[2], prs.slides[3]
    fig = args.figures_dir

    a = make_slide(
        prs, s3, s4,
        title="训练过程：SFT 验证损失下降，RL 在线胜率略有抬升",
        subtitle="SFT 共 1,725 步（3 轮）；RL 共 50 步，每步 16 局在线对局，并每 10 步做 32 局验证。",
        source="来源：adaptive_v6 训练记录。SFT 前 3 点为 n=64 子集，其后为全量 n=1000；RL 每步 16 局。",
        page="0 / 11",
        conclusion="SFT 验证 NLL：子集 n=64 为 5.75→3.26，全量 n=1000 为 1.80→1.35。RL 在线胜率前 25 步均值约 29%、后 25 步约 40%；每步仅 16 局、对手混合，仅作趋势参考。",
        picture=fig / "fig_a_training_curves.png")

    b = make_slide(
        prs, s3, s4,
        title="备份｜更大样本复核：RL 比 SFT 高约 9 个百分点",
        subtitle="4 牌风配对评测，每个对手池 45 区块、180 局；“已见”池与训练数据同源分布。",
        source="来源：adaptive_v6 评测汇总；配对 Bootstrap 按区块重采样 10,000 次。",
        page="附 1",
        conclusion="注意：此处为 RL 第 30 步（按门禁选出）；前文固定桌与换对手为 RL-50，后者未在 180 局池评测。RL−SFT 区间不含 0；与小分类器的事后比较差异不显著。",
        picture=fig / "fig_b_five_model_eval.png", active_tab=False)

    c = make_slide(
        prs, s3, s4,
        title="备份｜诈唬判断在该真人身上失准（AUC 0.39，n=153）",
        subtitle="UI 实测 12 局人机对战（1 名真人 + 3 个 RL AI 座位），对比模型局内预测的诈唬概率与实际诈唬率。",
        source="来源：adaptive_v6 真人对局汇总。单一真人测试者、12 局，样本小。",
        page="附 2",
        conclusion="仅作现象说明（1 人 12 局，事件相互关联）：该真人声称 1–2 张时高频诈唬，与模型“张数越多越像诈唬”的先验相反；模型对 AI 对手则预测偏高（48% vs 26%）。",
        picture=fig / "fig_c_human_vs_ai_belief.png", active_tab=False)

    # slide a goes right after the original slide 3 (index 3); b, c stay at the end
    move_slide(prs, a, 3)
    renumber(prs, 11)
    # backup pages keep their own labels
    for slide, label in ((b, "附 1"), (c, "附 2")):
        set_text(shape_by_id(slide, 17), label)

    prs.save(str(args.output))
    print("saved", args.output, "slides:", len(prs.slides))


if __name__ == "__main__":
    main()
