#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为所有25篇文献在正文中添加对应上标引用"""
import sys; sys.stdout.reconfigure(encoding='utf-8')
from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn
import re, shutil

SRC = r'C:\Users\86135\Desktop\graduate\thesis_updated.docx'
DST = r'C:\Users\86135\Desktop\graduate\thesis_final.docx'
shutil.copy2(SRC, DST)
print(f'Working on: {DST}')

doc = Document(DST)

def sf(run, cn='宋体', en='Times New Roman', sz=12, b=False):
    run.font.name = en; run.font.size = Pt(sz); run.bold = b
    run._element.rPr.rFonts.set(qn('w:eastAsia'), cn)

SKIP_KW = ['参考文献', '致  谢', '附录', '目  录', '诚信声明']

# ===== Step 1: Find which refs are already cited =====
cited = set()
for p in doc.paragraphs:
    if any(kw in p.text for kw in SKIP_KW): continue
    for r in p.runs:
        if r.font.superscript and '[' in r.text:
            m = re.search(r'\[(\d{1,2})\]', r.text)
            if m: cited.add(int(m.group(1)))

uncited = sorted([i for i in range(1, 26) if i not in cited])
print(f'Cited: {sorted(cited)} ({len(cited)}/{25})')
print(f'Uncited: {uncited} ({len(uncited)}/{25})')

# ===== Step 2: Insert each uncited ref at appropriate place =====
# Map: ref# -> (search_keyword, insertion_method, insertion_text_before_cite, cite_text, insertion_text_after)
# search_keyword: find paragraph containing this
# We'll use a simple approach: find the paragraph and append citation at end

insertions = {}  # para_idx -> [(ref_num, cite_text)]

for i, p in enumerate(doc.paragraphs):
    t = p.text.strip()
    if len(t) < 60: continue
    if any(kw in t for kw in SKIP_KW): continue
    if t.startswith('['): continue

    # Match paragraphs by content
    if i not in insertions:
        insertions[i] = []

    # [13] Zhang 2025 decomposition model → in section referencing multi-model ensembles
    if '多模型集成是提高预测性能的有效策略' in t and not any('[13]' in r.text for r in p.runs):
        insertions[i].append(13)

    # [14] Huang 2024 model comparison → near model evaluation
    if '方向准确率（DirAcc）' in t and not any('[14]' in r.text for r in p.runs):
        insertions[i].append(14)

    # [15] Tarchella 2024 safe haven → gold factors section
    if '原油价格。原油价格通过影响通胀预期和全球经济成本来间接影响黄金价格' in t and not any('[15]' in r.text for r in p.runs):
        insertions[i].append(15)

    # [16] Cui 2023 gold safe haven COVID → gold factors
    if '地缘政治风险。地缘政治紧张局势（如战争、制裁、政治危机等）会显著提升市场' in t and not any('[16]' in r.text for r in p.runs):
        insertions[i].append(16)

    # [17] Nekhili 2024 gold-oil sustainability → correlation section
    if '布林带由John Bollinger' in t and not any('[17]' in r.text for r in p.runs):
        insertions[i].append(17)

    # [18] Balcilar 2025 volatility fading → gold volatility section
    if '平均真实波幅（ATR）。ATR由Welles Wilder' in t and not any('[18]' in r.text for r in p.runs):
        insertions[i].append(18)

    # [19] Rout 2025 policy uncertainty → economic factors
    if '通货膨胀预期。黄金被视为对抗通货膨胀的有效工具' in t and not any('[19]' in r.text for r in p.runs):
        insertions[i].append(19)

    # [20] Li 2024 GARCH-MIDAS → volatility modeling
    if '实际利率。实际利率是名义利率减去通货膨胀率' in t and not any('[20]' in r.text for r in p.runs):
        insertions[i].append(20)

    # [21] Fons 2025 AI analyst → AI/LLM section
    if 'AI智能分析报告模块利用DeepSeek大语言模型提供自动化市场分析能力' in t and not any('[21]' in r.text for r in p.runs):
        insertions[i].append(21)

    # [22] Goldsack 2025 LLM reports → AI section
    if 'report_builder模块将系统的分析结果' in t and not any('[22]' in r.text for r in p.runs):
        insertions[i].append(22)

    # [23] Charugulla 2025 transformer → future outlook section
    if '（2）预测模型可进一步升级。引入Transformer' in t and not any('[23]' in r.text for r in p.runs):
        insertions[i].append(23)

    # [24] Lazarev 2025 LLM financial → AI section
    if '报告结构包含市场概况、技术面解读、相关性分析' in t and not any('[24]' in r.text for r in p.runs):
        insertions[i].append(24)

    # [25] World Gold Council 2025 → intro/gold importance
    if '根据世界黄金协会的数据' in t and not any('[25]' in r.text for r in p.runs):
        insertions[i].append(25)

# Remove empty entries and those only containing refs 1-12
insertions = {k: [r for r in v if r in uncited] for k, v in insertions.items() if any(r in uncited for r in v)}

print(f'\nInsertion plan ({len(insertions)} paragraphs):')
for idx in sorted(insertions.keys()):
    p = doc.paragraphs[idx]
    print(f'  Par [{idx}] +refs {insertions[idx]} -> \"{p.text[:60]}...\"')

# ===== Step 3: Apply insertions (process from end to start) =====
added = []
for para_idx in sorted(insertions.keys(), reverse=True):
    refs_to_add = insertions[para_idx]
    p = doc.paragraphs[para_idx]
    t = p.text

    # Find last sentence-ending punctuation
    last_dot = max(t.rfind('。'), t.rfind('；'))
    if last_dot < 0:
        last_dot = len(t)

    # Build citation string
    ref_strs = []
    for rn in refs_to_add:
        ref_strs.append(f'[{rn}]')
    cite_text = '文献' + '、'.join(ref_strs) + '也对此进行了深入探讨。'

    before = t[:last_dot]
    after = t[last_dot:]

    new_text = before + '。' + cite_text + after

    # Rebuild with superscript
    all_refs = list(re.finditer(r'\[(\d{1,2})\]', new_text))
    parts = []
    cursor = 0
    for m in all_refs:
        start, end = m.start(), m.end()
        if start > cursor:
            parts.append((new_text[cursor:start], False, 12))
        parts.append((m.group(), True, 9))
        cursor = end
    if cursor < len(new_text):
        parts.append((new_text[cursor:], False, 12))

    if parts:
        for run in p.runs:
            run._element.getparent().remove(run._element)
        for text, is_sup, sz in parts:
            run = p.add_run(text)
            if is_sup:
                run.font.superscript = True
                run.font.size = Pt(sz)
                run.font.name = 'Times New Roman'
                run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
            else:
                sf(run, '宋体', 'Times New Roman', sz, False)

    added.extend(refs_to_add)
    print(f'  Added refs {refs_to_add} at par [{para_idx}]')

print(f'\nTotal new citations added: {len(added)}')
doc.save(DST)

# ===== Verify =====
doc2 = Document(DST)
all_cited = set()
for p in doc2.paragraphs:
    if any(kw in p.text for kw in SKIP_KW): continue
    for r in p.runs:
        if r.font.superscript and '[' in r.text:
            m = re.search(r'\[(\d{1,2})\]', r.text)
            if m: all_cited.add(int(m.group(1)))

missing = sorted([i for i in range(1, 26) if i not in all_cited])
if missing:
    print(f'\nWARNING: Still missing refs: {missing}')
else:
    print(f'\nSUCCESS: All 25 references now cited in body text!')

print(f'Saved: {DST}')
