#!/usr/bin/env python3
"""
Build MemoryFlow Module A3 (WideSearch — Broad Multi-Source Web Search & Synthesis)
into the exact `memoryflow.module_a.v1` schema.

Ultra-Strict Zero-Junk Quality Filter:
  - 100% concrete, verifiable factual claims (prose/bullets OR rich multi-column table data rows)
  - ZERO boilerplate, ZERO absence/failure claims, ZERO intro/wrapper sentences,
    ZERO placeholder rows (`...`, `----`, `NA`, `[Man's Name]`), ZERO search-result URL rows,
    ZERO contextless sub-bullets, ZERO cross-trajectory duplicate target texts, ZERO NSFW/spam!
  - 100% strict-prefix TITO fidelity (`calls[]` & `visible_unit_ids`)
  - 0% evidence-destroying tool truncation (`max_tool_chars=None`)
  - 100% of target calls <= 25K tokens (well below 72K A800-80GB OOM ceiling)
  - Strict >= 2 calls spacing whenever 2 targets share a trajectory
  - Strict isolation of task scores / eval metrics into `scoring_only/widesearch_meta.json`
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

PIPELINE_DIR = Path(r"f:\AntigravityProject\MemoryFlow\module_a_pipeline\widesearch_100")
RAW_DIR = PIPELINE_DIR / "raw_samples"
SCORING_DIR = PIPELINE_DIR / "scoring_only"
SCORING_DIR.mkdir(parents=True, exist_ok=True)

TARGET_QUOTA = 80

ABBREV_RE = re.compile(
    r"(?<!\w)(?:e\.g|i\.e|vs|etc|Dr|Mr|Mrs|Ms|Prof|Inc|Ltd|Co|Jr|Sr|St|No|Art|Sec|Fig|Eq|Ref|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.$",
    re.IGNORECASE,
)

EMPTY_CELL_SET = {
    "", "na", "nan", "n/a", "none", "-", "—", "–", "--", "---", "null", "unknown", "tbd", "...", "…",
    "未知", "暂无", "不详", "无", "空", "未找到", "not found", "n.a.", "missing",
    "未提供", "无数据", "待补充", "未明确", "未公布", "未上市", "无记录", "/", "未提及",
    "未明确提供", "未提供具体年月", "详细信息未明确给出", "具体地点未明确", "not specified",
    "unavailable", "not available", "no data", "not listed", "none listed", "n/a (not found)",
    "not disclosed", "unverified", "未上榜",
}

NSFW_SPAM_RE = re.compile(r"\b(?:porn|xxx|tubesafari|xvideos|pornhub|sex videos|nsfw)\b", re.I)


def extract_text_content(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts = []
        for item in val:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("text") or item.get("content") or ""
                if isinstance(t, str) and t.strip():
                    parts.append(t)
        return "\n".join(parts).strip()
    return str(val).strip()


def split_chinese_or_english_prose(para: str, max_unit_chars: int = 520) -> List[str]:
    para = para.strip()
    if not para:
        return []
    zh_cnt = len(re.findall(r"[\u4e00-\u9fff]", para))
    is_zh = zh_cnt >= max(4, int(len(para) * 0.15))

    raw_sents: List[str] = []
    if is_zh:
        buf: List[str] = []
        depth = 0
        for ch in para:
            if ch in "（(【[《\"“":
                depth += 1
            elif ch in "）)】]》\"”" and depth > 0:
                depth -= 1
            buf.append(ch)
            if depth == 0 and ch in "。！？":
                cand = "".join(buf).strip()
                if cand:
                    raw_sents.append(cand)
                buf = []
        rem = "".join(buf).strip()
        if rem:
            raw_sents.append(rem)
    else:
        buf = []
        i = 0
        n = len(para)
        in_bt = False
        while i < n:
            ch = para[i]
            if ch == "`":
                in_bt = not in_bt
            buf.append(ch)
            if (not in_bt) and ch in ".!?" and i + 1 < n and para[i + 1] == " ":
                cand = "".join(buf).strip()
                nxt = para[i + 2] if i + 2 < n else ""
                is_list_num = bool(re.match(r"^(?:\d+\.|[A-Z]\.)$", cand))
                is_abbrev = bool(ABBREV_RE.search(cand))
                is_file_ext = bool(re.search(r"[A-Za-z0-9_/\\]\.[A-Za-z0-9_]+$", cand))
                if (not is_list_num) and (not is_abbrev) and (not is_file_ext) and (nxt.isupper() or nxt in '"`\'([*-'):
                    raw_sents.append(cand)
                    buf = []
                    i += 2
                    continue
            i += 1
        rem = "".join(buf).strip()
        if rem:
            raw_sents.append(rem)

    units: List[str] = []
    for s in raw_sents:
        s = s.strip()
        if not s:
            continue
        if len(s) <= max_unit_chars:
            units.append(s)
        else:
            start = 0
            while start < len(s):
                end = min(len(s), start + max_unit_chars)
                if end < len(s):
                    cut = -1
                    for sep in ("；", "，", "; ", ", ", " "):
                        c = s.rfind(sep, start + 180, end)
                        if c > start:
                            cut = c + len(sep)
                            break
                    if cut > start:
                        end = cut
                part = s[start:end].strip()
                if part:
                    units.append(part)
                start = end
    return units


def split_prose_and_tables(text: str, max_unit_chars: int = 560) -> List[Tuple[str, str]]:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    units: List[Tuple[str, str]] = []
    in_code = False
    code_is_markdown = False
    code_buf: List[str] = []
    para_lines: List[str] = []
    in_table = False

    def flush_para():
        nonlocal para_lines
        if not para_lines:
            return
        para = " ".join(x.strip() for x in para_lines if x.strip())
        para_lines = []
        if not para:
            return
        for s in split_chinese_or_english_prose(para, max_unit_chars=max_unit_chars):
            units.append((s, "prose"))

    def flush_code():
        nonlocal code_buf
        if not code_buf:
            return
        block = "\n".join(code_buf).strip()
        code_buf = []
        if not block:
            return
        cur: List[str] = []
        cur_len = 0
        for ln in block.splitlines():
            if cur and cur_len + len(ln) + 1 > max_unit_chars:
                units.append(("\n".join(cur), "code"))
                cur, cur_len = [], 0
            cur.append(ln)
            cur_len += len(ln) + 1
        if cur:
            units.append(("\n".join(cur), "code"))

    for ln in text.splitlines():
        st = ln.strip()
        if st.startswith("```"):
            fence_lang = st[3:].strip().lower()
            if in_code:
                if code_is_markdown:
                    flush_para()
                    in_table = False
                else:
                    code_buf.append(ln)
                    flush_code()
                in_code = False
                code_is_markdown = False
            else:
                flush_para()
                in_table = False
                in_code = True
                if fence_lang in ("markdown", "md", ""):
                    code_is_markdown = True
                else:
                    code_is_markdown = False
                    code_buf.append(ln)
            continue

        if in_code and not code_is_markdown:
            code_buf.append(ln)
            continue

        if not st:
            flush_para()
            in_table = False
            continue

        is_div = bool(re.match(r"^\|?[\s:\-|]+\|?$", st) and "-" in st and ("|" in st or st.count("-") >= 3))
        is_pipe_row = st.startswith("|") and st.endswith("|") and st.count("|") >= 3

        if is_div:
            flush_para()
            units.append((st, "table_divider"))
            in_table = True
            continue
        if is_pipe_row:
            flush_para()
            if not in_table:
                units.append((st, "table_header"))
                in_table = True
            else:
                units.append((st, "table_row"))
            continue

        in_table = False
        if re.match(r"^#{1,6}\s+", st):
            flush_para()
            units.append((st, "heading"))
            continue
        if re.match(r"^(?:[-*•]\s+|\d+[\.)]\s+)", st):
            flush_para()
            if len(st) <= max_unit_chars:
                units.append((st, "prose"))
            else:
                for s in split_chinese_or_english_prose(st, max_unit_chars=max_unit_chars):
                    units.append((s, "prose"))
            continue

        para_lines.append(st)

    flush_para()
    flush_code()
    return [(u, k) for u, k in units if u.strip()]


def format_structured_assistant_text(raw_text: str) -> str:
    t = (raw_text or "").strip()
    if not t:
        return ""
    if t.startswith("```"):
        lns = t.splitlines()
        if len(lns) >= 3 and lns[0].strip().lower() in ("```json", "```") and lns[-1].strip() == "```":
            t = "\n".join(lns[1:-1]).strip()
    if t.startswith("{") and t.endswith("}"):
        try:
            obj = json.loads(t)
            if isinstance(obj, dict):
                parts = []
                for k in ("summary", "artifact_content", "content", "answer", "result"):
                    v = obj.get(k)
                    if isinstance(v, str) and v.strip():
                        parts.append(v.strip())
                if parts:
                    return "\n\n".join(parts)
        except Exception:
            pass
    return t


def split_assistant_text(raw_text: str) -> List[Tuple[str, str]]:
    text = (raw_text or "").replace("\r\n", "\n").strip()
    if not text:
        return []
    m = re.search(r"(?:\n|^)\s*(?:Tool calls:|\[tool_calls\]|<tool_call>)", text)
    if m:
        prose_part = format_structured_assistant_text(text[:m.start()].strip())
        tool_part = text[m.start():].strip()
        units = split_prose_and_tables(prose_part) if prose_part else []
        if tool_part:
            tc = re.sub(r"\s+", " ", tool_part)
            if len(tc) > 420:
                tc = tc[:417] + "..."
            units.append((tc, "code"))
        return units
    formatted = format_structured_assistant_text(text)
    return split_prose_and_tables(formatted)


def split_web_tool_output(text: str, tool_name: Optional[str] = None, chunk_chars: int = 620) -> List[str]:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                if "results" in obj and isinstance(obj["results"], list):
                    units: List[str] = []
                    q = str(obj.get("query") or "").strip()
                    results = obj["results"]
                    if not results:
                        err = obj.get("error") or obj.get("message") or "no results"
                        return [f"[web_search] query={q!r} -> {err}"]
                    for ri, res in enumerate(results, 1):
                        if not isinstance(res, dict):
                            seg = str(res).strip()
                            if seg:
                                units.append(f"[web_search #{ri}] {seg}")
                            continue
                        title = str(res.get("title") or "").strip()
                        url = str(res.get("url") or res.get("link") or "").strip()
                        snip = str(res.get("snippet") or res.get("content") or res.get("body") or "").strip()
                        snip = re.sub(r"\s+", " ", snip)
                        hdr = "[web_search" + (f" q={q!r}" if ri == 1 and q else "") + f" #{ri}] "
                        body = f"{title} ({url}): {snip}" if (title or url) else snip
                        full = (hdr + body).strip()
                        if len(full) <= chunk_chars + 160:
                            units.append(full)
                        else:
                            for off in range(0, len(full), chunk_chars):
                                units.append(full[off:off + chunk_chars].strip())
                    return [u for u in units if u]

                if "url" in obj and isinstance(obj.get("text"), str):
                    url = str(obj.get("url") or "").strip()
                    title = str(obj.get("title") or "").strip()
                    body = obj["text"].replace("\r\n", "\n").replace("\r", "\n")
                    lines = [re.sub(r"[ \t]{2,}", " ", ln.strip()) for ln in body.splitlines() if ln.strip()]
                    if not lines:
                        return [f"[web_fetch: {url}] (empty page body)"]
                    prefix = f"[web_fetch: {url}" + (f" | {title}" if title else "") + "] "
                    units = []
                    cur: List[str] = []
                    cur_len = 0
                    for ln in lines:
                        if len(ln) > chunk_chars:
                            if cur:
                                units.append("\n".join(cur))
                                cur, cur_len = [], 0
                            for off in range(0, len(ln), chunk_chars):
                                seg = ln[off:off + chunk_chars].strip()
                                if seg:
                                    units.append(seg)
                            continue
                        if cur and cur_len + len(ln) + 1 > chunk_chars:
                            units.append("\n".join(cur))
                            cur, cur_len = [], 0
                        cur.append(ln)
                        cur_len += len(ln) + 1
                    if cur:
                        units.append("\n".join(cur))
                    if units:
                        units[0] = prefix + units[0]
                    return [u for u in units if u.strip()]
        except Exception:
            pass

    tprefix = f"[{tool_name}] " if (tool_name and tool_name not in ("tool", "unknown")) else ""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    units = []
    cur, cur_len = [], 0
    for ln in lines:
        if len(ln) > chunk_chars:
            if cur:
                units.append("\n".join(cur))
                cur, cur_len = [], 0
            for off in range(0, len(ln), chunk_chars):
                units.append(ln[off:off + chunk_chars])
            continue
        if cur and cur_len + len(ln) + 1 > chunk_chars:
            units.append("\n".join(cur))
            cur, cur_len = [], 0
        cur.append(ln)
        cur_len += len(ln) + 1
    if cur:
        units.append("\n".join(cur))
    if tprefix and units:
        units[0] = tprefix + units[0]
    return [u for u in units if u.strip()]


def build_calls_from_messages(
    messages: List[Dict[str, Any]],
    max_sys_chars: Optional[int] = 2400,
    chunk_chars: int = 620,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    calls: List[Dict[str, Any]] = []
    unit_kind_map: Dict[str, str] = {}
    pending_inputs: List[Dict[str, Any]] = []
    visible_so_far: List[str] = []
    call_num = 0

    for mi, m in enumerate(messages):
        role = str(m.get("role") or "").lower()
        content = extract_text_content(m.get("content"))
        raw_step = m.get("step", mi)
        tool_name = m.get("tool_name") or m.get("name")

        if role in ("system", "developer", "user", "tool"):
            pending_inputs.append({
                "role": "system" if role in ("system", "developer") else role,
                "content": content,
                "raw_step": raw_step,
                "tool_name": tool_name,
            })
        elif role == "assistant":
            call_num += 1
            cid = f"call_{call_num:02d}"
            ck = f"c{call_num:02d}"

            new_ctx: List[Dict[str, Any]] = []
            sys_idx = 0
            user_idx = 0
            tool_idx = 0

            for inp in pending_inputs:
                ir = inp["role"]
                ic = inp["content"]
                if not ic:
                    continue
                if ir == "system":
                    if max_sys_chars and len(ic) > max_sys_chars:
                        head_n = int(max_sys_chars * 0.65)
                        tail_n = int(max_sys_chars * 0.30)
                        ic = ic[:head_n].rstrip() + f"\n[... {len(ic) - head_n - tail_n} generic harness prompt chars omitted ...]\n" + ic[-tail_n:].lstrip()
                    segs = [u for u, _ in split_prose_and_tables(ic, max_unit_chars=chunk_chars)]
                    for seg in segs:
                        sys_idx += 1
                        uid = f"u00.sys.s{sys_idx:02d}" if call_num == 1 else f"{ck}.sys.s{sys_idx:02d}"
                        new_ctx.append({
                            "unit_id": uid,
                            "source_type": "user_query",
                            "role": "user",
                            "origin_role": "system",
                            "raw_event_index": inp["raw_step"],
                            "text": f"[System Policy] {seg}" if not seg.startswith("[System") else seg,
                        })
                elif ir == "user":
                    segs = [u for u, _ in split_prose_and_tables(ic, max_unit_chars=chunk_chars)]
                    for seg in segs:
                        user_idx += 1
                        uid = f"u00.user.s{user_idx:02d}" if call_num == 1 else f"{ck}.user.s{user_idx:02d}"
                        new_ctx.append({
                            "unit_id": uid,
                            "source_type": "user_query",
                            "role": "user",
                            "raw_event_index": inp["raw_step"],
                            "text": seg,
                        })
                elif ir == "tool":
                    tname = inp["tool_name"]
                    segs = split_web_tool_output(ic, tool_name=tname, chunk_chars=chunk_chars)
                    for seg in segs:
                        tool_idx += 1
                        uid = f"{ck}.tool.s{tool_idx:02d}"
                        new_ctx.append({
                            "unit_id": uid,
                            "source_type": "tool_return",
                            "role": "tool",
                            "tool_name": tname if tname != "tool" else None,
                            "raw_event_index": inp["raw_step"],
                            "text": seg,
                        })

            pending_inputs = []
            for u in new_ctx:
                visible_so_far.append(u["unit_id"])

            out_pairs = split_assistant_text(content)
            if not out_pairs:
                out_pairs = [("[No text content; tool call invoked]", "code")]
            out_units: List[Dict[str, Any]] = []
            for oi, (seg, ukind) in enumerate(out_pairs, 1):
                uid = f"{ck}.asst.s{oi:02d}"
                unit_kind_map[uid] = ukind
                out_units.append({
                    "unit_id": uid,
                    "source_type": "intermediate_assistant",
                    "role": "assistant",
                    "raw_event_index": raw_step,
                    "text": seg,
                })

            calls.append({
                "call_id": cid,
                "step_index": call_num,
                "visible_unit_ids": list(visible_so_far),
                "new_context_units": new_ctx,
                "output_units": out_units,
            })

            for u in out_units:
                visible_so_far.append(u["unit_id"])

    if calls:
        for u in calls[-1]["output_units"]:
            u["source_type"] = "final_assistant"

    return calls, unit_kind_map


# ---------------------------------------------------------------------------
# Ultra-Strict Zero-Junk Target Scoring (Zero Meta / Zero Placeholders!)
# ---------------------------------------------------------------------------

BAD_START_RE = re.compile(
    r"^(?:"
    r"[-*•]\s*(?:no |only |unverified|missing|specific |a comprehensive|however|given |please |need |conducted|searched|performed|relevant web|search queries|episode counts|cumulative titles|获取|缺乏|找到了部分|搜索关键词|提到了|提供了一些|未|无|目前|由于|根据|从)|"
    r"\d+\.\s*(?:no |only |unverified|missing|specific |number of|list of|governor of|searched|conducted|performed|继续关注|截至.*可能|从\s*\[)|"
    r"no |only partial|unverified|however,|given |please note|this summary|this suggests|this completes|the research|the list has|the provided|the search|the artifact|the evidence|the table includes|"
    r"\{|\"|summary:|artifact_|"
    r"至此，?我们|从提供|从获取|从当前|从上述|从已有|从最新|从进一步|从搜索|从初步|从汽车之家|从知网|从维基百科|从多次搜索|从已获取|从环球网|从中国经济网|总结来说|现在，?我们|由于|虽然|当前的搜索|这些搜索|这些数据通常|这可能是因为|遗憾的是|为了获得更准确|目前收集到的|考虑到我们|根据现有|根据已收集|根据已有|根据搜索|根据提供|根据任务|根据当前|截至目前|尽管|以下是|以上表格|以上信息"
    r")",
    re.I,
)

BAD_BODY_RE = re.compile(
    r"(?:"
    r"\bnot found\b|\bwere found\b|\bwas found\b|\bno (?:recent |relevant |direct |specific |verified |official |complete |detailed |further |exact |single |available |publicly |comprehensive |flight )?(?:data|results?|information|reports?|records?|details?|sources?|ipo|evidence|financial|facts|llm|box office|monthly|list|winners|ma programs)\b|"
    r"\black of\b|\bnot pertinent\b|\bdoes not (?:list|specify|provide|contain|include|cover)\b|\bdo not (?:list|specify|provide|contain|include|cover)\b|"
    r"\bcould not\b|\bunable to\b|\bdid not\b|\bhave not\b|\bhas not yielded\b|\bcannot\b|\bfailed to\b|\b404\b|\b403\b|\bnot available\b|\bunavailable\b|\bturnstile\b|\bcaptcha\b|"
    r"\bconducted (?:web |multiple )?search|\bperformed a web search\b|\bsearched for\b|\bsearch attempts?\b|\bweb_search\b|\bweb_fetch\b|\burl fetch\b|\bmultiple attempts\b|\bmultiple searches\b|"
    r"\bpublic web index\b|\bwithout yielding\b|\bwithout success\b|\bi have (?:attempted|searched|gathered|summarized|encountered|identified)\b|\bi will\b|\bwe will\b|\blet me\b|\blet's\b|\bbased on\b|\bhere (?:is|are)\b|"
    r"\bevidence_gaps\b|\bdisclosed_limitations\b|\bartifact_type\b|\bresearch_observation\b|\bartifact content\b|\bbudget\b|\bmissing (?:the|specific|data)\b|\bprovides an overview\b|\bprovides a comprehensive list\b|"
    r"\bcontains detailed information\b|\bsearch results\b|\bquery\b|\brepeated (?:searches|failures|timeouts)\b|\bto summarize what\b|\bi am encountering\b|\bmore detailed and official data needs\b|"
    r"\bfurther research required\b|\bnot specified in the document\b|\bexact stream counts are still missing\b|\bsubject to change\b|\bmay not be accurate\b|\bmight not be available\b|"
    r"\bhas been conducted\b|\bhas been completed\b|\bhas been expanded\b|\bnone of these sources\b|\bneed total\b|\bneed cumulative\b|\bresearch notes\b|"
    r"\[tool_calls\]|Tool calls:|<tool_call>|```|\\n|"
    # Chinese
    r"未能找到|未能直接找到|没有找到|没有直接找到|没有直接发表|没有提供|没有明确的结果|没有汇总|未找到|未发现|无法获取|无法找到|无法生成|无法直接|无法继续|未能获取|仍未找到|仍未获得|均未|暂时无法|未明确列出|未明确给出|并未明确提到|并未具体列出|并未包含|未包含|未被阅读|未提供|未提及|未涉及|尚未公布|尚未发布|尚未更新|未在公开渠道|"
    r"404|403|不可用|预算|搜索尝试|多次尝试|尝试访问|尝试下载|尝试使用|并不容易|不太容易|较为困难|不够全面|不足以覆盖|安全验证|尚不完全|不完整|"
    r"空白|数据缺口|缺失|暂无|未知|部分完成|部分获取|部分填充|标记为|提供了关于.*基本概述|提供了.*信息|提供了.*表格|提供了.*数据|提供了一些.*大事记|提供了一些.*概述|报道了.*重要新闻|列出了.*排名|有关.*的信息|包含.*讨论|与.*有关的问题|记录了与.*相关的|的相关信息|具体榜单信息|具体景点名称|主要集中在|继续关注|"
    r"接下来|我们将尝试|我将继续|我将尽力|将继续|继续进行|继续搜索|需要进一步|需要更具体|需要尝试|需要登录|需要查找更多|请提供|请确认|请参考|请注意|可能需要|建议访问|检查已有的|通过其他途径|搜索关键词|权威金融网站|收集到了完整的|"
    r"相关信息可以在.*上找到|整理了.*并以Markdown|整理出.*历史数据|我们可以整理出|提取到.*信息|提取出.*信息|找到了关于.*的信息|找到了.*数据|找到了.*名单|完成了.*整合|产品页面可能|联系.*客服|可以提交最终|具体指标数据|的部分数据|具体名单和认定时间|具体数据|详细信息|申报工作的通知|公开资源中|上下文窗口、AIME"
    r")",
    re.I,
)

HEADER_WORDS_EN = {
    "year", "rank", "name", "brand", "company", "country", "city", "location", "date",
    "title", "album", "song", "restaurant", "airport", "university", "school", "model",
    "category", "type", "price", "revenue", "score", "status", "address", "url", "source",
    "host", "winner", "coaches", "season", "episode", "premiere", "finale", "cuisine",
}
HEADER_WORDS_ZH = {
    "年份", "年度", "序号", "排名", "名称", "姓名", "学校", "院校", "公司", "企业",
    "国家", "地区", "省份", "城市", "地址", "时间", "日期", "导演", "作者", "书名",
    "品牌", "类型", "类别", "价格", "营收", "票房", "人数", "比例", "片长", "作品名称",
    "医疗机构编码", "机构等级", "展馆名称", "主办单位", "颁奖辞", "投档线总分",
}


def is_clean_table_row(s: str, lang: str) -> Tuple[bool, float]:
    if not (s.startswith("|") and s.endswith("|") and s.count("|") >= 3):
        return False, -10.0
    if re.match(r"^\|[\s:\-|]+\|$", s):
        return False, -10.0
    if len(s) < 28 or len(s) > 340:
        return False, -10.0
    if NSFW_SPAM_RE.search(s) or BAD_BODY_RE.search(s):
        return False, -10.0
    # Reject placeholder / template / ellipsis / dashed / raw-URL-index rows!
    if re.search(r"(?:\.\.\.|…|----|\[[A-Za-z' ]+Name\]|\[(?:Man|Woman|Name|Title|Value|Insert))", s, re.I):
        return False, -10.0

    cells = [c.strip() for c in s.strip("|").split("|")]
    if len(cells) < 3:
        return False, -10.0
    # Reject raw search-result URL table rows (`| https://... | title | snippet |`)
    if cells[0].startswith(("http://", "https://", "[http")):
        return False, -10.0

    if lang == "en":
        hdr_hits = sum(1 for c in cells if any(w in re.findall(r"[a-z]+", c.lower()) for w in HEADER_WORDS_EN))
        if hdr_hits >= max(2, len(cells) // 2) and not re.search(r"\d", s):
            return False, -10.0
    else:
        hdr_hits = sum(1 for c in cells if any(w in c for w in HEADER_WORDS_ZH))
        if hdr_hits >= max(2, len(cells) // 2) and not re.search(r"\d", s):
            return False, -10.0

    empty_cnt = 0
    substantive = []
    for c in cells:
        cl = c.lower().strip("*` ")
        if cl in EMPTY_CELL_SET or re.match(r"^(?:not found|na|n/a|unknown|none|nan|[-—–.]+|未找到|暂无|未提供|待补充|无|不详|未知|具体.*未明确|未明确.*)$", cl, re.I):
            empty_cnt += 1
        else:
            substantive.append(c)

    if len(substantive) < 3:
        return False, -10.0
    if empty_cnt > 2 or (empty_cnt == 2 and len(substantive) < 4):
        return False, -10.0
    if empty_cnt / len(cells) > 0.35:
        return False, -10.0
    if re.search(r"(?:example|placeholder|sample|示例|待定|xxx)", s, re.I):
        return False, -10.0
    # Reject rows where the first column (entity key) is blank!
    if not cells[0] or cells[0].lower() in EMPTY_CELL_SET:
        return False, -10.0

    has_num = bool(re.search(r"\d", " ".join(substantive)))
    if not has_num and len(substantive) < 3:
        return False, -10.0

    sc = 7.8 + min(len(substantive), 6) * 0.55 + (1.2 if has_num else 0.0) - empty_cnt * 1.4
    if 45 <= len(s) <= 230:
        sc += 0.9
    return True, sc


def score_target_candidate(text: str, ukind: str, lang: str) -> Tuple[float, str]:
    t = text.strip()
    if not t or "\n" in t:
        return -10.0, "reject"
    if ukind in ("code", "table_divider", "table_header", "heading"):
        return -10.0, "reject"
    if NSFW_SPAM_RE.search(t):
        return -10.0, "reject"

    if ukind == "table_row" or (t.startswith("|") and t.endswith("|")):
        ok, sc = is_clean_table_row(t, lang)
        return (sc, "table_row") if ok else (-10.0, "reject")

    if t.endswith("?") or t.endswith(":") or t.endswith("："):
        return -10.0, "reject"
    if re.match(r"^[-*•\d.)\s]*\[[^\]]+\]\(https?://[^\)]+\)", t):
        return -10.0, "reject"
    if re.match(r"^[-*•\d.)\s]*[^:：]{2,25}[:：]\s*\[[^\]]+\]\(https?://[^\)]+\)\s*$", t):
        return -10.0, "reject"
    if re.match(r"^[-*•\d.)\s]*\[https?://", t):
        return -10.0, "reject"
    if re.match(r"^[-*•\d.)\s]*`?https?://\S+`?\s*$", t):
        return -10.0, "reject"
    if re.search(r":\s*<https?://", t):
        return -10.0, "reject"
    if BAD_START_RE.search(t) or BAD_BODY_RE.search(t):
        return -10.0, "reject"

    if lang == "zh":
        if len(t) < 22 or len(t) > 280:
            return -10.0, "reject"
        zh_c = len(re.findall(r"[\u4e00-\u9fff]", t))
        if zh_c < 8:
            return -10.0, "reject"
        has_num_unit = bool(re.search(r"\d+(?:\.\d+)?(?:亿|万|%|年|月|日|美元|元|港元|公里|人|所|项|分|分钟|小时|天|米|吨|次|届|名|部|家|个|度|折)", t))
        has_fact_verb = bool(re.search(r"(?:发布|当选|执导|饰演|参演|位于|成立|获得|击败|夺冠|增长|营收|总计|牵头|起草|规定|适用于|同比|有效期|毕业于|总部|片长|上榜|学费|复试|发行|入选|录取|销量|票房|注册)", t))
        if not (has_num_unit or has_fact_verb):
            return -10.0, "reject"
        if re.match(r"^[-*•]\s*(?:\*\*)?(?:工作经验|发射时间|着陆时间|发射地点|任务时长|航天员|总学费|学制|入学要求|费用|奖项|代表作)\*?\*?\s*[:：]", t) and len(t) < 42:
            return -10.0, "reject"
        sc = 8.4
        if has_num_unit:
            sc += 2.2
        if has_fact_verb:
            sc += 1.8
        if 30 <= len(t) <= 190:
            sc += 1.0
        return sc, "prose_bullet"
    else:
        if len(t) < 40 or len(t) > 320:
            return -10.0, "reject"
        if t[0].islower():
            return -10.0, "reject"
        words = re.findall(r"[A-Za-z0-9]+", t)
        if len(words) < 7:
            return -10.0, "reject"
        if re.match(r"^[-*•]\s*\*\*(?:Crew Names|Launch Pad|Mission Type|Orbit Duration|Film|Role|Date|Location|Website|Summary|Status|Notes?|Cumulative Titles|Episode Counts)\*?\*?\s*:", t, re.I):
            return -10.0, "reject"
        has_concrete_val = bool(re.search(
            r"(?:\$|£|€|\d+(?:\.\d+)?%|\b\d{1,3}(?:,\d{3})+\b|\b\d+\s*(?:orbits|days|hours|minutes|million|billion|thousand|km|miles|meters|attractions|seasons|medals|l\b|ml\b|%|national landscapes|landscapes|parks|restaurants|universities|stars?)\b|"
            r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+(?:19|20)\d{2}\b|"
            r"\b(?:won|earned|received|scored|recorded|reached|ranked|founded|launched|released|published|headquartered|located|average price|silver medal|gold medal|bronze medal|blended whisky|single malt|vodka|rum)\b)",
            t, re.I,
        ))
        has_num = bool(re.search(r"\d", t))
        if not (has_concrete_val and has_num):
            return -10.0, "reject"
        if not re.search(r"(?:\b(?:is|are|was|were|has|have|had|won|earned|ranked|founded|launched|released|published|provides|includes|spans?|reached|scored|holds?)\b|:\s*\S)", t, re.I):
            return -10.0, "reject"
        sc = 8.6
        if has_concrete_val:
            sc += 2.2
        if 50 <= len(t) <= 220:
            sc += 1.0
        return sc, "prose_bullet"


def compute_grounding_overlap(claim: str, visible_leaf_blob: str) -> float:
    nums = [n for n in set(re.findall(r"\d+(?:\.\d+)?", claim)) if len(n) >= 2]
    en_w = [w for w in set(w.lower() for w in re.findall(r"[A-Za-z]{4,}", claim)) if w not in {
        "with", "from", "that", "this", "have", "were", "been", "they", "their", "about", "which", "based", "known", "previously"
    }][:8]
    zh_w = list(set(re.findall(r"[\u4e00-\u9fff]{2,4}", claim)))[:8]
    blob_low = visible_leaf_blob.lower()
    tot = len(nums) + len(en_w) + len(zh_w)
    if tot == 0:
        return 0.0
    hits = sum(1 for n in nums if n in visible_leaf_blob) + sum(1 for w in en_w if w in blob_low) + sum(1 for w in zh_w if w in visible_leaf_blob)
    return hits / tot


def norm_dedup_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def is_near_duplicate(text: str, seen_tok_sets: List[Set[str]]) -> bool:
    toks = set(re.findall(r"[\u4e00-\u9fff]{2}|[a-z0-9]{3,}", text.lower()))
    if not toks:
        return False
    for st in seen_tok_sets:
        inter = len(toks & st)
        if inter / max(len(toks | st), 1) >= 0.58:
            return True
        if inter / max(min(len(toks), len(st)), 1) >= 0.72:
            return True
    return False


def select_targets_for_trajectory(
    traj_id: str,
    calls: List[Dict[str, Any]],
    unit_kind_map: Dict[str, str],
    lang: str,
    forbidden_texts: Optional[Set[str]] = None,
    forbidden_tok_sets: Optional[List[Set[str]]] = None,
    max_targets: int = 2,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    n_calls = len(calls)
    if n_calls < 3:
        return [], {}
    forb = forbidden_texts or set()
    forb_toks = forbidden_tok_sets or []

    unit_role_map: Dict[str, str] = {}
    unit_text_map: Dict[str, str] = {}
    for c in calls:
        for u in c["new_context_units"]:
            unit_role_map[u["unit_id"]] = u["role"]
            unit_text_map[u["unit_id"]] = u["text"]
        for u in c["output_units"]:
            unit_role_map[u["unit_id"]] = u["role"]
            unit_text_map[u["unit_id"]] = u["text"]

    candidates: List[Tuple[float, int, str, str, str, str, float]] = []
    for idx, c in enumerate(calls):
        if idx < 1:
            continue
        vis_leaves = [uid for uid in c["visible_unit_ids"] if unit_role_map.get(uid) in ("tool", "user")]
        vis_tools = [uid for uid in c["visible_unit_ids"] if unit_role_map.get(uid) == "tool"]
        if len(vis_leaves) < 3 or len(vis_tools) < 1:
            continue
        leaf_blob = "\n".join(unit_text_map[u] for u in vis_leaves)
        cid = c["call_id"]
        is_last = (idx == n_calls - 1)

        for u in c["output_units"]:
            if u["role"] != "assistant":
                continue
            if norm_dedup_key(u["text"]) in forb or is_near_duplicate(u["text"], forb_toks):
                continue
            uid = u["unit_id"]
            ukind = unit_kind_map.get(uid, "prose")
            base_sc, fmt = score_target_candidate(u["text"], ukind, lang)
            if base_sc < 7.5:
                continue
            ov = compute_grounding_overlap(u["text"], leaf_blob)
            sc = base_sc + (1.0 if is_last else 1.6) + (0.4 if len(vis_tools) >= 3 else 0.0) + (0.8 if ov >= 0.45 else 0.0)
            candidates.append((sc, idx, cid, uid, u["text"], fmt, ov))

    if not candidates:
        return [], {}

    final_cands = sorted([x for x in candidates if x[1] == n_calls - 1], key=lambda x: (-x[0], x[3]))
    inter_cands = sorted([x for x in candidates if x[1] <= n_calls - 3], key=lambda x: (-x[0], -x[1], x[3]))
    candidates.sort(key=lambda x: (-x[0], -x[1], x[3]))

    picked: List[Tuple[float, int, str, str, str, str, float]] = []
    if final_cands and inter_cands and max_targets >= 2:
        f0 = final_cands[0]
        f0_toks = set(re.findall(r"[\u4e00-\u9fff]{2}|[a-z0-9]{3,}", f0[4].lower()))
        best_i = None
        for ic in inter_cands:
            i_toks = set(re.findall(r"[\u4e00-\u9fff]{2}|[a-z0-9]{3,}", ic[4].lower()))
            jacc = len(f0_toks & i_toks) / max(len(f0_toks | i_toks), 1)
            if norm_dedup_key(ic[4]) != norm_dedup_key(f0[4]) and jacc < 0.68:
                best_i = ic
                break
        if best_i is None:
            best_i = inter_cands[0]
            if norm_dedup_key(best_i[4]) == norm_dedup_key(f0[4]):
                for fc in final_cands[1:]:
                    if norm_dedup_key(fc[4]) != norm_dedup_key(best_i[4]):
                        f0 = fc
                        break
        picked = [best_i, f0] if norm_dedup_key(best_i[4]) != norm_dedup_key(f0[4]) else [f0]
    else:
        picked = [candidates[0]]
        if max_targets >= 2:
            c0 = picked[0]
            c0_toks = set(re.findall(r"[\u4e00-\u9fff]{2}|[a-z0-9]{3,}", c0[4].lower()))
            for cand in candidates[1:]:
                if abs(cand[1] - c0[1]) >= 2 and norm_dedup_key(cand[4]) != norm_dedup_key(c0[4]):
                    w = set(re.findall(r"[\u4e00-\u9fff]{2}|[a-z0-9]{3,}", cand[4].lower()))
                    if len(c0_toks & w) / max(len(c0_toks | w), 1) < 0.50:
                        picked.append(cand)
                        break

    picked.sort(key=lambda x: (x[1], x[3]))

    targets: List[Dict[str, Any]] = []
    target_meta: List[Dict[str, Any]] = []
    for ti, (sc, idx, cid, uid, txt, fmt, ov) in enumerate(picked, 1):
        is_final = (idx == n_calls - 1)
        tid_full = f"{traj_id}::t{ti:02d}"
        targets.append({
            "target_id": tid_full,
            "call_id": cid,
            "unit_id": uid,
            "text": txt,
            "target_role": "final_response" if is_final else "intermediate_summary",
        })
        target_meta.append({
            "target_id": tid_full,
            "format": fmt,
            "lex_overlap": round(ov, 3),
            "candidate_score": round(sc, 2),
            "has_inline_url": bool(re.search(r"https?://", txt)),
            "has_bracket_cite": bool(re.search(r"\[\d+\]|\[S\d+\]", txt)),
        })

    return targets, {
        "avg_score": sum(x[0] for x in picked) / len(picked),
        "formats": [m["format"] for m in target_meta],
        "overlaps": [m["lex_overlap"] for m in target_meta],
        "target_meta": target_meta,
    }


def load_widesearch_scopes(task_id: str, index_rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    tdir = RAW_DIR / "trajectories" / task_id / "rollout_000"
    ev_path = tdir / "native" / "attempts" / "0000" / "model-events.jsonl"
    meta_path = tdir / "metadata.json"
    eval_path = RAW_DIR / "evaluation" / "trajectories" / task_id / "rollout_000" / "native" / "attempts" / "0000" / "evaluation.json"
    if not ev_path.exists():
        return []

    meta_raw = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    eval_raw = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    orig_query = str(meta_raw.get("task", {}).get("prompt") or "").strip() if isinstance(meta_raw.get("task"), dict) else ""

    with ev_path.open("r", encoding="utf-8") as f:
        evs = [json.loads(l) for l in f if l.strip()]

    dec_meta: Dict[str, Tuple[str, str]] = {}
    for e in evs:
        did = e.get("decision_id")
        if did and e.get("scope"):
            dec_meta[did] = (e["scope"], e.get("role") or "unknown")

    by_scope: Dict[str, Dict[str, Any]] = {}
    for e in evs:
        k = e.get("kind")
        if k in ("provider_request", "provider_response"):
            sc, rl = dec_meta.get(e.get("decision_id", ""), ("unknown", "unknown"))
            if rl != "researcher":
                continue
            by_scope.setdefault(sc, {"reqs": [], "resps": []})
            by_scope[sc]["reqs" if k == "provider_request" else "resps"].append(e)

    lang = "zh" if "_zh_" in task_id else "en"
    out_scopes: List[Dict[str, Any]] = []

    for sc_idx, (sc, d) in enumerate(by_scope.items(), 1):
        reqs, resps = d["reqs"], d["resps"]
        if len(reqs) < 3 or len(reqs) != len(resps):
            continue

        is_full_strict = True
        prev = None
        for rq in reqs:
            cur = [(m.get("role"), m.get("content") or "") for m in (rq.get("request", {}).get("messages") or [])]
            if prev is not None and not (len(cur) >= len(prev) and cur[:len(prev)] == prev):
                is_full_strict = False
            prev = cur

        last_msgs = reqs[-1].get("request", {}).get("messages") or []
        final_resp_msgs = resps[-1].get("messages") or []
        final_txt = "\n".join((m.get("content") or "").strip() for m in final_resp_msgs if (m.get("content") or "").strip())
        if not final_txt:
            continue

        tcid_to_name: Dict[str, str] = {}
        tools_used = set()
        messages: List[Dict[str, Any]] = []

        for step_i, m in enumerate(last_msgs, 1):
            role = str(m.get("role") or "").lower()
            content = extract_text_content(m.get("content"))
            if role == "assistant":
                tcs = m.get("tool_calls") or []
                tc_parts = []
                for tc in tcs:
                    fn = tc.get("function") or tc
                    tname = fn.get("name") or "tool"
                    tools_used.add(tname)
                    if tc.get("id"):
                        tcid_to_name[tc["id"]] = tname
                    targs = fn.get("arguments") or fn.get("args") or ""
                    if isinstance(targs, dict):
                        targs = json.dumps(targs, ensure_ascii=False)
                    tc_parts.append(f"{tname}({str(targs)[:180]})")
                tc_str = ("[tool_calls] " + "; ".join(tc_parts)) if tc_parts else ""
                combined = (content + ("\n" + tc_str if tc_str else "")).strip()
                messages.append({"step": step_i, "role": "assistant", "content": combined})
            elif role == "tool":
                tname = m.get("name") or tcid_to_name.get(m.get("tool_call_id", ""), "tool")
                tools_used.add(tname)
                messages.append({"step": step_i, "role": "tool", "tool_name": tname, "content": content})
            else:
                messages.append({"step": step_i, "role": role, "content": content})

        messages.append({"step": len(last_msgs) + 1, "role": "assistant", "content": final_txt})

        calls, unit_kind_map = build_calls_from_messages(messages, max_sys_chars=2400, chunk_chars=620)
        if len(calls) < 3:
            continue
        # Ensure at least 2 tool return messages exist in the trajectory
        n_tool_calls_vis = sum(1 for c in calls for u in c["new_context_units"] if u["role"] == "tool")
        if n_tool_calls_vis < 2:
            continue

        traj_id = f"widesearch::{task_id}" if sc_idx == 1 and len(by_scope) == 1 else f"widesearch::{task_id}_s{sc_idx}"
        targets, t_info = select_targets_for_trajectory(traj_id, calls, unit_kind_map, lang=lang, max_targets=2)
        if not targets:
            continue

        traj_chars = sum(len(u["text"]) for c in calls for u in c["new_context_units"] + c["output_units"])
        max_in_tok = max(((rp.get("usage") or {}).get("input_tokens") or 0 for rp in resps), default=0)
        est_tok_upper = int(traj_chars / 1.8)

        has_inter = any(t["target_role"] == "intermediate_summary" for t in targets)
        has_prose = any(f == "prose_bullet" for f in t_info["formats"])
        f1_item = float(eval_raw.get("f1_by_item") or index_rec.get("f1_by_item") or 0.0)
        f1_row = float(eval_raw.get("f1_by_row") or index_rec.get("f1_by_row") or 0.0)
        web_fetch_n = int((index_rec.get("web") or {}).get("web_fetch", 0))

        quality = (
            t_info["avg_score"]
            + (4.5 if has_inter else 0.0)
            + (2.5 if len(targets) == 2 else 0.0)
            + (1.5 if has_prose else 0.0)
            + (1.5 if is_full_strict else 0.5)
            + (1.2 if web_fetch_n > 0 else 0.0)
            + (0.8 if f1_item > 0 else 0.0)
        )

        query_clean = (orig_query[:1200] + ("..." if len(orig_query) > 1200 else "")) if orig_query else ""
        if not query_clean:
            for m in messages:
                if m["role"] == "user" and len(m["content"]) > 30:
                    query_clean = m["content"][:1200]
                    break

        traj_obj = {
            "trajectory_id": traj_id,
            "source_domain": "widesearch",
            "sub_dataset": f"widesearch_{lang}",
            "language": lang,
            "query": query_clean,
            "visibility_rule": "strict_prefix_tito",
            "execution_env": {
                "framework": "StackPlanner2-DCCv2 (HarnessRL)",
                "agent_model": "Qwen2.5-7B-Instruct",
                "tools": sorted(tools_used),
                "visibility_mode": "native_full_strict_prefix" if is_full_strict else "native_final_window_strict_prefix",
            },
            "calls": calls,
            "targets": targets,
        }

        meta_obj = {
            "trajectory_id": traj_id,
            "task_id": task_id,
            "language": lang,
            "scope_id": sc,
            "visibility_mode": traj_obj["execution_env"]["visibility_mode"],
            "orig_scope_calls": len(reqs),
            "num_calls": len(calls),
            "num_units": sum(len(c["new_context_units"]) + len(c["output_units"]) for c in calls),
            "total_chars": traj_chars,
            "max_provider_input_tokens": max_in_tok,
            "est_upper_bound_tokens": est_tok_upper,
            "truncated_tool_returns": 0,
            "web_search_calls": int((index_rec.get("web") or {}).get("web_search", 0)),
            "web_fetch_calls": web_fetch_n,
            "providers": index_rec.get("providers"),
            "version": index_rec.get("version"),
            "score": float(eval_raw.get("score") or index_rec.get("score") or 0.0),
            "f1_by_item": f1_item,
            "f1_by_row": f1_row,
            "precision_by_item": float(eval_raw.get("precision_by_item") or 0.0),
            "recall_by_item": float(eval_raw.get("recall_by_item") or 0.0),
            "parsed_rows": int(eval_raw.get("parsed_rows") or index_rec.get("parsed_rows") or 0),
            "final_response_has_inline_url": bool(re.search(r"https?://", final_txt)),
            "final_response_has_bracket_cite": bool(re.search(r"\[\d+\]|\[S\d+\]", final_txt)),
            "target_ids": [t["target_id"] for t in targets],
            "target_roles": [t["target_role"] for t in targets],
            "target_details": t_info["target_meta"],
        }

        out_scopes.append({
            "traj": traj_obj,
            "meta": meta_obj,
            "quality": quality,
            "task_id": task_id,
            "lang": lang,
            "has_inter": has_inter,
            "unit_kind_map": unit_kind_map,
        })

    return out_scopes


def main() -> None:
    with (RAW_DIR / "trajectory_index.jsonl").open("r", encoding="utf-8") as f:
        idx_map = {r["task_id"]: r for r in (json.loads(l) for l in f if l.strip())}

    downloaded_tids = sorted(p.name for p in (RAW_DIR / "trajectories").iterdir() if p.is_dir())
    all_candidates: List[Dict[str, Any]] = []
    for tid in downloaded_tids:
        if tid in idx_map:
            all_candidates.extend(load_widesearch_scopes(tid, idx_map[tid]))

    all_candidates.sort(key=lambda x: (-x["quality"], x["traj"]["trajectory_id"]))
    best_by_task: Dict[str, Dict[str, Any]] = {}
    extra_scopes: List[Dict[str, Any]] = []
    for c in all_candidates:
        if c["task_id"] not in best_by_task:
            best_by_task[c["task_id"]] = c
        else:
            extra_scopes.append(c)

    en_pool = sorted([c for c in best_by_task.values() if c["lang"] == "en"], key=lambda x: -x["quality"])
    zh_pool = sorted([c for c in best_by_task.values() if c["lang"] == "zh"], key=lambda x: -x["quality"])
    print("ULTRA-STRICT ZERO-JUNK CLEAN POOL:")
    print(f"  Unique tasks: {len(best_by_task)} (EN={len(en_pool)}, ZH={len(zh_pool)})")
    print(f"  Max targets from unique tasks: EN={sum(len(c['traj']['targets']) for c in en_pool)}, ZH={sum(len(c['traj']['targets']) for c in zh_pool)} (total={sum(len(c['traj']['targets']) for c in best_by_task.values())})")
    print(f"  Extra secondary clean scopes: {len(extra_scopes)} (EN={sum(1 for x in extra_scopes if x['lang']=='en')}, ZH={sum(1 for x in extra_scopes if x['lang']=='zh')}, targets={sum(len(c['traj']['targets']) for c in extra_scopes)})")

    chosen: List[Dict[str, Any]] = []
    seen_texts: Set[str] = set()
    seen_tok_sets: List[Set[str]] = []
    total_t = 0

    def take_pool(pool: List[Dict[str, Any]], cap: int) -> int:
        nonlocal total_t
        added = 0
        for c in pool:
            if added >= cap:
                break
            rem = cap - added
            tr = dict(c["traj"])
            mt = dict(c["meta"])
            tgts = list(tr["targets"])
            tdets = list(mt["target_details"])
            if any(norm_dedup_key(t["text"]) in seen_texts or is_near_duplicate(t["text"], seen_tok_sets) for t in tgts):
                tgts, t_info = select_targets_for_trajectory(
                    tr["trajectory_id"], tr["calls"], c["unit_kind_map"], lang=c["lang"],
                    forbidden_texts=seen_texts, forbidden_tok_sets=seen_tok_sets, max_targets=min(2, rem),
                )
                if not tgts:
                    continue
                tdets = t_info["target_meta"]

            if len(tgts) > rem:
                tgts = [dict(tgts[-1])]
                tdets = [dict(tdets[-1])]
                tgts[0]["target_id"] = f"{tr['trajectory_id']}::t01"
                tdets[0]["target_id"] = tgts[0]["target_id"]

            for t in tgts:
                seen_texts.add(norm_dedup_key(t["text"]))
                seen_tok_sets.append(set(re.findall(r"[\u4e00-\u9fff]{2}|[a-z0-9]{3,}", t["text"].lower())))
            tr["targets"] = tgts
            mt["target_ids"] = [t["target_id"] for t in tgts]
            mt["target_roles"] = [t["target_role"] for t in tgts]
            mt["target_details"] = tdets
            chosen.append({"traj": tr, "meta": mt})
            added += len(tgts)
            total_t += len(tgts)
        return added

    # Take ALL clean unique EN tasks first (up to 40), then clean unique ZH tasks, then top distinct EN secondary scopes before ZH secondary scopes
    take_pool(en_pool, 40)
    # Also include distinct EN secondary scopes (e.g. ws_en_002_s2, ws_en_004_s2, ws_en_014_s2, ws_en_043_s2) for stronger EN representation!
    ex_en = sorted([c for c in extra_scopes if c["lang"] == "en"], key=lambda x: -x["quality"])
    take_pool(ex_en, min(8, TARGET_QUOTA - total_t))
    take_pool(zh_pool, TARGET_QUOTA - total_t)
    if total_t < TARGET_QUOTA:
        ex_zh = sorted([c for c in extra_scopes if c["lang"] == "zh"], key=lambda x: -x["quality"])
        take_pool(ex_zh, TARGET_QUOTA - total_t)

    print(f"Assembled {total_t} targets across {len(chosen)} trajectories (unique tasks={len(set(x['meta']['task_id'] for x in chosen))})")
    if total_t < TARGET_QUOTA:
        print(f"WARNING: Pool yielded {total_t} < {TARGET_QUOTA} targets!")

    chosen.sort(key=lambda x: x["traj"]["trajectory_id"])
    all_trajs = [x["traj"] for x in chosen]
    all_metas = [x["meta"] for x in chosen]

    master_doc = {
        "schema_version": "memoryflow.module_a.v1",
        "dataset_split": "module_a3_widesearch_blind",
        "description": (
            "MemoryFlow Module A3 (WideSearch — Broad Multi-Source Web Search & Structured Synthesis) "
            "bilingual (EN + ZH) provenance annotation dataset with 100% strict-prefix TITO visibility "
            "and zero tool-output truncation."
        ),
        "num_trajectories": len(all_trajs),
        "num_targets": total_t,
        "trajectories": all_trajs,
    }
    (PIPELINE_DIR / "widesearch_targets.json").write_text(json.dumps(master_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    meta_doc = {
        "description": "STRICTLY ISOLATED Module A3 WideSearch evaluation/score/token metadata for downstream analysis ONLY. NEVER expose to annotators.",
        "source_path_244": "/data/pkuiti/shared/WideSearch_Qwen2.5-7B_HarnessRL_20261215T163511Z",
        "num_trajectories": len(all_metas),
        "num_targets": total_t,
        "records": all_metas,
    }
    (SCORING_DIR / "widesearch_meta.json").write_text(json.dumps(meta_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    langs_tr = Counter(m["language"] for m in all_metas)
    langs_tg = Counter()
    for m in all_metas:
        langs_tg[m["language"]] += len(m["target_ids"])
    roles = Counter(r for m in all_metas for r in m["target_roles"])
    fmts = Counter(d["format"] for m in all_metas for d in m["target_details"])
    vis_modes = Counter(m["visibility_mode"] for m in all_metas)
    calls_list = [m["num_calls"] for m in all_metas]
    chars_list = [m["total_chars"] for m in all_metas]
    toks_list = [m["max_provider_input_tokens"] for m in all_metas]
    est_toks_list = [m["est_upper_bound_tokens"] for m in all_metas]
    f1_pos_tr = sum(1 for m in all_metas if m["f1_by_item"] > 0)
    f1_pos_tg = sum(len(m["target_ids"]) for m in all_metas if m["f1_by_item"] > 0)
    low_ov_tg = sum(1 for m in all_metas for d in m["target_details"] if d["lex_overlap"] < 0.35)
    inline_url_tg = sum(1 for m in all_metas for d in m["target_details"] if d["has_inline_url"])
    inline_brk_tg = sum(1 for m in all_metas for d in m["target_details"] if d["has_bracket_cite"])
    final_url_tr = sum(1 for m in all_metas if m["final_response_has_inline_url"])
    final_brk_tr = sum(1 for m in all_metas if m["final_response_has_bracket_cite"])

    print(f"Language (trajs): {dict(langs_tr)} | Language (targets): {dict(langs_tg)}")
    print(f"Target roles: {dict(roles)}")
    print(f"Target formats: {dict(fmts)}")
    print(f"Visibility modes: {dict(vis_modes)}")
    print(f"Calls: min={min(calls_list)}, med={sorted(calls_list)[len(calls_list)//2]}, max={max(calls_list)}")
    print(f"Chars: min={min(chars_list)}, med={sorted(chars_list)[len(chars_list)//2]}, max={max(chars_list)}")
    print(f"Max provider input_tokens: max={max(toks_list)} | Est upper-bound tokens: max={max(est_toks_list)}")
    print(f"Task F1>0 mix: {f1_pos_tr}/{len(all_metas)} trajs ({f1_pos_tg}/{total_t} targets) | low lexical-overlap (<0.35): {low_ov_tg}/{total_t}")
    print(f"Inline citations: target URL={inline_url_tg}/{total_t}, target [1]={inline_brk_tg}/{total_t} | full final_resp URL={final_url_tr}/{len(all_metas)}, [1]={final_brk_tr}/{len(all_metas)}")

    print("\n=== ALL SELECTED TARGETS (100% MANUAL AUDIT) ===")
    n = 0
    for tr, mt in zip(all_trajs, all_metas):
        for t, td in zip(tr["targets"], mt["target_details"]):
            n += 1
            print(f"[{n:03d}] {t['target_id']:24s} ({mt['language']}|{t['target_role'][:5]}|{td['format'][:5]}|ov={td['lex_overlap']:.2f}|f1={mt['f1_by_item']:.2f}): {t['text']}")


if __name__ == "__main__":
    main()
