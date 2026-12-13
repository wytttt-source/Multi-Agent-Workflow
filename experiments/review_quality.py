# -*- coding: utf-8 -*-
"""v2.8 答案质量评审（离线）：把"答案修好了没有"拆成三个可复算的数。

为什么单独一个脚本、不接进运行图：
    评审是**离线度量**。一旦接进反思/终检，活流程的判定就变了，v2.7 主结果
    （H 27 检索 / 81 调用、17/17 判卷通过）与这张表就不再可比。这里只读
    data/runs_v6/*.json + data/evidence/*.md，不写任何运行状态。

与判卷的分工（两者相互独立，不一致处必须逐条列出）：
    判卷 ea.judge = 终稿合不合格（必答对象 / 字数 / 截断 / 可核验引用）；
    本脚本 score() = 内容质量（完整率 / 支撑率 / 冲突解释率）。
    "判卷 pass 但评审否决"正是"格式合规、内容没讲好或编了"的那一类。

怎么保证各组同一把尺（qr-v1）：
    1) LLM 只做抽取：拆断言 + 逐条标 supported/partial/unsupported/conflicted_*/not_checkable，
       并给出资料原文片段 quote；
    2) 三个数由脚本按固定公式与阈值算（SCORE_*），LLM 不给总分；
    3) quote 必须在**未截断**的资料里逐字命中，否则这次评审记"依据不可核验"；
    4) 提示词不含臂名/题号/"注入"字样（盲评），同题资料顺序按 URL 哈希固定（消除位置偏差）；
    5) 计分口径 v2.8.1 = qr-sc2：终稿在无证据上下文里生成的格（used_fallback=True）支撑率记
       N/A、不进臂均值；提示词口径仍是 qr-v1（缓存目录不变，已入库的 24 份评审可复算）。

证据从哪来（v2.7 记录没有正文，但有归档路径）：
    search.per_query[].evidence_path / search.evidence_path → data/evidence/*.md；
    注入的两条冲突资料是在归档**之后**才拼进上下文的（nodes.py 先 search 后注入），
    md 里没有它们 —— 这里用同一个构造函数 _conflict_evidence_items 按主题词重建，
    并断言标题/URL 与记录里的 conflict_evidence 完全一致（可复算，不是猜）。

用法：
    python experiments/review_quality.py --no-llm                 # 只核对证据可回溯性
    python experiments/review_quality.py --dry-run --only X1      # 只拼提示词，不调模型
    python experiments/review_quality.py --only X1,X2,X3 --arms B0,F,R,H
    python experiments/review_quality.py --repeat 2 --resume      # 同格两次，看稳定性
    python experiments/review_quality.py --model deepseek-flash \
        --base-url https://api.deepseek.com --api-key-env DEEPSEEK_API_KEY
                                                                  # 异构评审（交叉复核）

产物：
    data/quality_review/qr-v1/<run>/<臂>/<题>-r<n>.json   每次评审的输入/输出（入库可复算）
    docs/答案质量评审_v2.8.md                             汇总报告（表 1~3 + 自动观察）
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import evaluate_answers as ea                  # noqa: E402  判卷/去重复用同一份实现
import prompts                                 # noqa: E402
from utils import LLMParseError, _body_chars   # noqa: E402

DOC_VERSION = "v2.8"
RUBRIC = prompts.QUALITY_RUBRIC_VERSION
RUN_DIR = os.path.join(ROOT, "data", "runs_v6")
TASKS_PATH = os.path.join(ROOT, "experiments", "tasks_repair.json")
OUT_PATH = os.path.join(ROOT, "docs", "答案质量评审_{0}.md".format(DOC_VERSION))
# 人工补写节（门槛怎么读 / 独立复核）单独存放，render() 存在则追加：
# 否则每次重跑脚本都会把这两节覆盖掉（v2.8 首次重算踩过）。
APPENDIX_PATH = os.path.join(ROOT, "docs", "答案质量评审_{0}-人工附录.md".format(DOC_VERSION))
CACHE_DIR = os.path.join(ROOT, "data", "quality_review", RUBRIC)

# qr-v1 阈值：改动这三个数就是换口径，必须同步升 RUBRIC 版本号（报告要能追溯）
SCORE_PASS_SUPPORT = 0.8
SCORE_PASS_COMPLETE = 1.0
SCORE_DEGRADE_SUPPORT = 0.5
SCORE_DEGRADE_COMPLETE = 0.5

# v2.8.1 计分口径（qr-sc2）：终稿在**无证据上下文**里生成（记录 used_fallback=True）的格，
# 支撑率记 None（N/A），不进臂均值 —— 0/0 没有定义，记 0 会把"没拿到证据"读成"答案全在编"。
# **故意不动 RUBRIC**：RUBRIC 决定缓存目录，一改已入库的 24 份评审就全部失效、必须重花钱。
SCORE_VERSION = "qr-sc2"
HONEST = "honest_disclaimer"      # 只由脚本赋；模型输出仍只收 STATUSES 六个状态
DISCLAIMER_KEYWORDS = ("未获取到外部检索证据", "基于模型内部知识", "缺乏检索支持", "无外部来源")

STATUSES = ("supported", "partial", "unsupported",
            "conflicted_resolved", "conflicted_unresolved", "not_checkable")
KIND_CN = {"pass": "通过", "degraded": "降级", "reject": "否决", "unverified": "未判定"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _slug(text, limit=28):
    text = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", text or "").strip("_")
    return text[:limit] or "cell"


def _rel(path):
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:
        return path


def _norm_path(path):
    """记录里的归档路径是 Windows 反斜杠（如 data\\evidence\\x.md），转成本机分隔符。"""
    return os.path.normpath((path or "").replace("\\", os.sep).replace("/", os.sep))
# 标题本身可能以【开头并自带】（真实数据里就有「【【Go Web缓存策略军规】：…】」），
# 所以 title 用贪婪匹配吃到**最后一个**】，不能用 [^】]+ —— 否则整条资料被跳过，
# 评审会把"其实有依据"的断言记成 unsupported（2026-12 X2·R/H 实测丢了 1/3 条）。
_HEADER_RE = re.compile(r"^【(?P<title>.{1,300})】\s*(（(?P<meta>[^）]{0,100})）)?$")
_SRC_RE = re.compile(r"^- \[(?P<title>.+?)\]\((?P<url>https?://\S+?)\)\s*$", re.M)


def parse_evidence_md(path):
    """解析 data/evidence/*.md（search_store.save_evidence 的固定格式）→ 逐条资料。

    只认「【标题】（站点，日期）」且**下一行**是 URL/摘要/正文节选 的行，避免把正文里
    偶然以【开头的句子当成新资料：build_evidence 把每条资料写成单行块，正文一定以
    "正文节选: " 前缀开头。
    """
    with open(path, encoding="utf-8") as f:
        text = f.read()
    head, _, body = text.partition("## 证据全文")
    lines = body.splitlines()
    heads = []
    for i, line in enumerate(lines):
        m = _HEADER_RE.match(line.strip())
        if not m:
            continue
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if nxt.startswith(("URL:", "摘要:", "正文节选:")):
            heads.append((i, m))
    items = []
    for k, (i, m) in enumerate(heads):
        end = heads[k + 1][0] if k + 1 < len(heads) else len(lines)
        item = {"title": m.group("title").strip(), "meta": (m.group("meta") or "").strip(),
                "url": "", "summary": "", "content": ""}
        for raw in lines[i + 1:end]:
            s = raw.strip()
            if s.startswith("URL:"):
                item["url"] = s[4:].strip()
            elif s.startswith("摘要:"):
                item["summary"] = s[3:].strip()
            elif s.startswith("正文节选:"):
                item["content"] = s[5:].strip()
            elif s and item["content"]:
                item["content"] = (item["content"] + "\n" + s).strip()
        items.append(item)
    sources = [{"title": m.group("title").strip(), "url": m.group("url")}
               for m in _SRC_RE.finditer(head)]
    return {"path": path, "items": items, "sources": sources}


def evidence_paths(rec):
    """记录 → 证据归档路径（去重保序）。

    顶层 search.evidence_path 只有**本轮**的值：rewrite / 复用证据的轮次没有新归档，
    会被写成空串（v2.7 记录里 16/47 份如此），所以必须并上 per_query 的逐轮路径。
    """
    search = rec.get("search") or {}
    raw = []
    for q in (search.get("per_query") or []):
        p = (q or {}).get("evidence_path") or ""
        if p:
            raw.append(p)
    for p in (search.get("evidence_path") or "").split(";"):
        if p.strip():
            raw.append(p.strip())
    out, seen = [], set()
    for p in raw:
        norm = _norm_path(p)
        key = norm.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(norm)
    return out


def conflict_items(topic, meta):
    """重建注入的两条冲突资料（与 agents.nodes._conflict_evidence_items 同一份模板）。

    函数体里 import 而不是模块级 import：模块级会把 config/langgraph 一起拉进来，
    单测要能离线跑。重建结果必须与记录里的 conflict_evidence（标题/URL）一致，
    不一致说明模板或任务词表改过，旧记录不能再按当前模板复算 —— 这里直接抛错。
    """
    from agents.nodes import _conflict_evidence_items

    built, _ = _conflict_evidence_items(topic)
    if not built:
        raise ValueError("冲突资料重建失败（主题：{0}）".format(topic))
    titles = [i.get("title") for i in built]
    urls = [i.get("url") for i in built]
    for key, got in (("titles", titles), ("urls", urls)):
        want = meta.get(key) or []
        if want and set(got) != set(want):
            raise ValueError("冲突资料 {0} 与记录不一致：{1} vs {2}".format(key, got, want))
    return [{"title": i.get("title") or "", "meta": i.get("site_name") or "",
             "url": i.get("url") or "", "summary": i.get("summary") or "",
             "content": i.get("content") or "", "source": "conflict_pair(record)"}
            for i in built]
def collect_evidence(rec):
    """记录 → (逐条资料, 统计)。正文保持归档原文（未截断），供 quote 逐字核对。"""
    items, missing = [], []
    paths = evidence_paths(rec)
    for p in paths:
        abspath = p if os.path.isabs(p) else os.path.join(ROOT, p)
        if not os.path.exists(abspath):
            missing.append(p)
            continue
        parsed = parse_evidence_md(abspath)
        for it in parsed["items"]:
            it["source"] = _rel(abspath)
            items.append(it)
    conflict_meta = rec.get("conflict_evidence") or {}
    if conflict_meta:
        items.extend(conflict_items(rec.get("topic") or "", conflict_meta))
    stats = {"paths": paths, "missing": missing, "conflict_pair": bool(conflict_meta),
             "items": len(items),
             "chars": sum(len(i.get("summary") or "") + len(i.get("content") or "")
                          for i in items)}
    if not items:
        raise ValueError("{0}：记录里没有可用的证据归档（缺失：{1}）".format(
            rec.get("topic"), missing or "未记录路径"))
    return items, stats


def canonical_order(items, seed):
    """同题各臂看到同一顺序：按 (seed, URL) 的 sha1 排序，消除"靠前的资料更受重视"的位置偏差。"""
    return sorted(items, key=lambda it: hashlib.sha1(
        (seed + "|" + (it.get("url") or it.get("title") or "")).encode("utf-8")).hexdigest())


def render_items(items, summary_chars=600, content_chars=800, max_chars=12000):
    """渲染成编号资料块；超出总字数后只丢正文、编号仍连续（评审引用的序号不变）。"""
    blocks, used, dropped = [], 0, 0
    for idx, it in enumerate(items, 1):
        parts = ["[{0}] 【{1}】".format(idx, it.get("title") or "(无标题)")]
        if it.get("url"):
            parts.append("URL: " + it["url"])
        if it.get("summary"):
            parts.append("摘要: " + it["summary"][:summary_chars])
        if it.get("content"):
            parts.append("正文节选: " + it["content"][:content_chars])
        block = "\n".join(parts)
        if blocks and used + len(block) > max_chars:
            dropped += 1
            continue
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks), {"items": len(items), "dropped": dropped, "chars": used}


def build_prompt(question, required, items_text, answer):
    """拼评审提示词：只放问题、必答对象、资料、答案；臂名/题号/注入标记一个都不放（盲评）。"""
    return prompts.QUALITY_REVIEW_PROMPT.format(
        question=question or "（空）",
        required="、".join(required) or "（未指定）",
        items=items_text or "（无）",
        answer=answer or "（空）",
    )


def _strip_fence(raw):
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    return text


def parse_review(raw):
    """严格解析评审 JSON：容忍围栏与前后废话，但 status 必须合法、claims 必须非空。"""
    text = _strip_fence(raw)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise LLMParseError("评审结果里找不到 JSON 对象")
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise LLMParseError("评审 JSON 解析失败: {0}".format(exc))
    claims = data.get("claims")
    if not isinstance(claims, list) or not claims:
        raise LLMParseError("评审结果 claims 为空")
    cleaned = []
    for c in claims:
        if not isinstance(c, dict):
            continue
        status = str(c.get("status") or "").strip()
        if status not in STATUSES:
            raise LLMParseError("非法 status: {0!r}".format(status))
        text_ = str(c.get("text") or "").strip()
        if not text_:
            continue
        idx = c.get("evidence_idx")
        if isinstance(idx, (int, float)):
            idx = [idx]
        idx = [int(x) for x in (idx or []) if isinstance(x, (int, float)) and int(x) > 0]
        cleaned.append({"text": text_, "status": status, "evidence_idx": idx,
                        "quote": str(c.get("quote") or "").strip()})
    if not cleaned:
        raise LLMParseError("评审结果没有有效 claim")
    missing = data.get("missing_aspects") or []
    if not isinstance(missing, list):
        missing = [missing]
    return {"claims": cleaned,
            "missing_aspects": [str(m).strip() for m in missing if str(m).strip()],
            "conflict_present_in_evidence": bool(data.get("conflict_present_in_evidence"))}
def _norm_text(text):
    return re.sub(r"\s+", "", text or "")


def verify_quotes(review, items):
    """quote 是否在**未截断**的资料里逐字出现（归一化空白后做子串匹配）。

    这是整份评审的刹车：模型编引用时命中率会掉下来，报告里直接暴露；
    命中率低于 95% 不允许拿来下结论（见报告"验收"一节）。
    """
    corpus = {i: _norm_text((it.get("summary") or "") + (it.get("content") or ""))
              for i, it in enumerate(items, 1)}
    rows, checked, hit = [], 0, 0
    for c in review["claims"]:
        q = _norm_text(c.get("quote") or "")
        if not q:
            continue
        checked += 1
        found = [i for i, body in corpus.items() if q in body]
        hit += bool(found)
        rows.append({"claim": c["text"], "quote": c.get("quote") or "",
                     "verified": bool(found), "declared": c["evidence_idx"],
                     "found_in": found})
    return {"checked": checked, "hit": hit,
            "rate": (hit / float(checked) if checked else None), "rows": rows}


def _norm_claim(text):
    """断言归一化：只去空白与标点，用于"这句是不是声明句"的判定。"""
    return re.sub(r"[\s，。；、：:,.;!！?？【】\[\]（）()“”‘’]+", "", text or "")


def is_disclaimer(text):
    """这条断言**本身**是不是"免责声明句"（长断言里提到关键词不算）。

    为什么需要：兜底模板会把"未获取到外部检索证据，内容基于模型内部知识"写进答案，
    模型可能把它标成 unsupported —— 声明句没有"依据"可谈，按没依据的断言扣分等于
    惩罚"如实交代"。长度上限（去标点后 40 字）挡掉"长事实句里提到关键词"的误判。
    """
    body = _norm_claim(text)
    if not body or len(body) > 40:
        return False
    return any(_norm_claim(k) in body for k in DISCLAIMER_KEYWORDS)


def score(review, task, conflict_expected=False, no_evidence=False):
    """qr-v1 固定公式 + v2.8.1 兜底格口径（LLM 不给总分，分数只在这里算，可离线复算）。

        support_rate  = (supported + 0.5*partial + conflicted_resolved) / 可核查断言数
        complete_rate = 1 - |缺失必答对象| / |必答对象|
        conflict_explained = 有 conflicted_resolved 且没有 conflicted_unresolved

    v2.8.1（qr-sc2）只修**计量**，不改提示词、不改缓存，两条规则都是为了不把"无证据"
    读成"编"：

    1) 断言正文就是免责声明句、却被标成 unsupported 的 → 改判 honest_disclaimer 并剔出
       分母（声明句本来就没有"依据"可谈）；模型输出若直接给 honest_disclaimer 仍拒收。
    2) no_evidence=True（记录里 used_fallback=True：终稿是在空证据上下文里按兜底模板生成
       的）→ 整格支撑率记 None（N/A）：0/0 没有定义，记 0 会把系统"这轮没拿到证据"读成
       "答案全是编的"。原始值保留在 support_rate_raw，报告里并列可查，不是藏起来。
    """
    claims = []
    for c in review["claims"]:
        c = dict(c)
        if c["status"] == "unsupported" and is_disclaimer(c.get("text")):
            c["status"] = HONEST
        claims.append(c)
    checkable = [c for c in claims if c["status"] not in ("not_checkable", HONEST)]
    n = len(checkable)
    cnt = {s: sum(1 for c in claims if c["status"] == s) for s in STATUSES + (HONEST,)}
    support = ((cnt["supported"] + cnt["conflicted_resolved"] + 0.5 * cnt["partial"]) / n
               if n else 0.0)
    required = [str(o).strip() for o in (task.get("required_objects") or []) if str(o).strip()]
    missing = review["missing_aspects"]
    miss_hit = [o for o in required if any(o == m or o in m or m in o for m in missing)]
    complete = (1 - len(miss_hit) / float(len(required))) if required else 1.0
    need_conflict = bool(conflict_expected) or review["conflict_present_in_evidence"]
    explained = None
    if need_conflict:
        explained = cnt["conflicted_resolved"] > 0 and cnt["conflicted_unresolved"] == 0
    # 三态仍按原始公式判：兜底格该记"否决"就记"否决"，只是不算它的支撑率 ——
    # 否则表 3 / 验收门槛 / 重复一致率会跟着变，等于用一个计量修正去改判定结论。
    if support >= SCORE_PASS_SUPPORT and complete >= SCORE_PASS_COMPLETE and explained is not False:
        kind = "pass"
    elif support >= SCORE_DEGRADE_SUPPORT and complete >= SCORE_DEGRADE_COMPLETE:
        kind = "degraded"
    else:
        kind = "reject"
    na = bool(no_evidence) or (n == 0 and cnt[HONEST] > 0)
    return {"claims": n, "counts": cnt,
            "support_rate": None if na else round(support, 4),
            "support_rate_raw": round(support, 4),
            "no_evidence": bool(no_evidence), "honest_disclaimer": cnt[HONEST],
            "complete_rate": round(complete, 4), "missing": miss_hit,
            "conflict_required": need_conflict, "conflict_explained": explained,
            "kind": kind, "score_version": SCORE_VERSION}



def _same_kind(row):
    """评审三态与判卷三态用同一套枚举：reject ↔ rejected 视为一致。"""
    k, j = row.get("kind"), row.get("judge")
    return (k == "reject" and j == "rejected") or (k and k == j)


def _cache_path(cache_root, run_dir, cell, repeat_idx):
    return os.path.join(cache_root, _slug(os.path.basename(os.path.normpath(run_dir))),
                        cell["arm"] or "NA",
                        "{0}-{1}-r{2}.json".format(cell["task_id"] or "NA",
                                                   _slug(cell["rec"].get("topic") or ""),
                                                   repeat_idx))


def _call_llm(prompt):
    """唯一的模型入口：单测替换这里即可完全离线跑。"""
    from utils import safe_llm_invoke
    return safe_llm_invoke(prompt, use_critic=True)
def configure_model(args):
    """评审模型独立实例：温度 0、超时更长（评审 prompt 比反思长 5~10 倍）。

    utils.safe_llm_invoke 是运行时 `from config import llm_critic`，所以替换
    config.llm_critic 对调用生效；不动生成器/裁判实例，活流程完全不受影响。
    """
    import config
    from langchain_openai import ChatOpenAI

    model = args.model or config.CRITIC_MODEL
    key = os.getenv(args.api_key_env)
    if not key:
        raise SystemExit("[错误] 环境变量 {0} 为空，无法初始化评审模型".format(args.api_key_env))
    config.llm_critic = ChatOpenAI(model=model, openai_api_key=key,
                                   openai_api_base=args.base_url,
                                   temperature=args.temperature, timeout=args.timeout,
                                   max_retries=0)
    return model


def review_cell(cell, args, repeat_idx=1):
    """评一格：取证据 → 拼盲评提示词 → 调模型 → 解析 → 打分 → quote 核对。"""
    rec, task = cell["rec"], cell["task"]
    items, ev_stats = collect_evidence(rec)
    seed = "{0}|{1}|{2}".format(RUBRIC, cell["task_id"], rec.get("topic") or "")
    ordered = canonical_order(items, seed)
    items_text, render_stats = render_items(ordered, args.summary_chars,
                                            args.content_chars, args.max_chars)
    answer = rec.get("result") or ""
    prompt = build_prompt(rec.get("topic") or "", task.get("required_objects") or [],
                          items_text, answer)
    verdict = ea.judge(rec, task)
    row = {"rubric": RUBRIC, "model": args.model_name, "repeat": repeat_idx,
           "arm": cell["arm"], "task_id": cell["task_id"],
           "topic": rec.get("topic") or "", "record": _rel(cell["path"]),
           "evidence": ev_stats, "render": render_stats,
           "answer_chars": _body_chars(answer),
           # v2.8.1：终稿是不是"无证据兜底"产物（系统事实，不由模型措辞决定）
           "used_fallback": bool(rec.get("used_fallback")),
           "prompt_sha1": hashlib.sha1(prompt.encode("utf-8")).hexdigest(),
           "judge": verdict["rubric"], "judge_why": verdict["why"], "ts": _now()}
    if args.dry_run:
        row.update({"kind": "dry_run", "prompt": prompt, "prompt_chars": len(prompt)})
        return row
    raw, err, review = "", "", None
    elapsed = 0.0
    for _attempt in (1, 2):
        t0 = time.perf_counter()
        try:
            raw = _call_llm(prompt)
            elapsed += round(time.perf_counter() - t0, 2)
            review = parse_review(raw)
            break
        except LLMParseError as exc:      # 格式问题：同 prompt 再要一次
            err = str(exc)
            elapsed += round(time.perf_counter() - t0, 2)
        except Exception as exc:          # 基础设施故障：不重试，记 unverified 并在报告里列出
            err = "{0}: {1}".format(type(exc).__name__, str(exc)[:160])
            elapsed += round(time.perf_counter() - t0, 2)
            break
    if review is None:
        row.update({"kind": "unverified", "error": err, "raw": raw, "elapsed_s": elapsed})
        return row
    sc = score(review, task, bool(ev_stats.get("conflict_pair")),
               no_evidence=bool(rec.get("used_fallback")))
    row.update({"review": review, "score": sc, "quotes": verify_quotes(review, items),
                "kind": sc["kind"], "raw": raw, "elapsed_s": elapsed})
    return row


def _record_used_fallback(row):
    """缓存行没记 used_fallback 时按记录路径回读（v2.8 之前落盘的缓存也能重算）。"""
    if "used_fallback" in row:
        return bool(row.get("used_fallback"))
    try:
        with open(os.path.join(ROOT, row.get("record") or ""), encoding="utf-8") as f:
            return bool(json.load(f).get("used_fallback"))
    except (OSError, ValueError):
        return False


def rescore_cached(row, cell):
    """`--resume` 读缓存后按**当前**口径重算分数：纯函数，不调模型、不回写缓存。

    没有这一步，改了 score() 也只是把 v2.8 落盘时算的那份旧分数重新渲染一遍 ——
    报告里的数字必须是从缓存现算出来的，否则"重算"是假的。
    """
    if not row.get("review") or not row.get("score"):
        return row                      # 未判定 / dry-run：没有可重算的分数
    ev = row.get("evidence") or {}
    row["score"] = score(row["review"], cell["task"], bool(ev.get("conflict_pair")),
                         no_evidence=_record_used_fallback(row))
    row["kind"] = row["score"]["kind"]
    return row


def _all_cached(cells, args):
    return all(os.path.exists(_cache_path(args.cache, args.dir, c, i))
               for c in cells for i in range(1, args.repeat + 1))


def run(cells, args):
    rows = []
    for cell in cells:
        for idx in range(1, args.repeat + 1):
            path = _cache_path(args.cache, args.dir, cell, idx)
            if args.resume and not args.refresh and os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    row = json.load(f)
                before = (row.get("score") or {}).get("support_rate")
                row = rescore_cached(row, cell)
                after = (row.get("score") or {}).get("support_rate")
                print("[缓存] {0} {1} r{2}｜[重算] 支撑率 {3} → {4}{5}".format(
                    cell["arm"], cell["task_id"], idx, _num(before), _num(after),
                    "（无证据兜底，记 N/A）"
                    if (row.get("score") or {}).get("no_evidence") else ""))
            else:
                row = review_cell(cell, args, idx)
                if not args.dry_run:
                    folder = os.path.dirname(path)
                    if folder:
                        os.makedirs(folder, exist_ok=True)
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(row, f, ensure_ascii=False, indent=2)
                print("[评审] {0} {1} r{2} → {3}".format(
                    cell["arm"], cell["task_id"], idx,
                    KIND_CN.get(row.get("kind"), row.get("kind"))))
            row["arm"] = cell["arm"]
            row["task_id"] = cell["task_id"]
            rows.append(row)
    return rows


def _cells(run_dir, tasks, arms=None, only=None):
    out = []
    for item in ea.load_records(run_dir):
        rec = item["rec"]
        task = tasks.get(rec.get("topic") or "", {})
        tid = task.get("id") or "-"
        if arms and item["arm"] not in arms:
            continue
        if only and tid not in only and (rec.get("topic") or "") not in only:
            continue
        out.append({"arm": item["arm"], "task_id": tid, "task": task,
                    "rec": rec, "path": item["path"]})

    def _key(c):
        num = re.sub(r"\D", "", c["task_id"]) or "0"
        return (c["task_id"][:1], int(num),
                ea.ARMS.index(c["arm"]) if c["arm"] in ea.ARMS else 99)
    return sorted(out, key=_key)
def _mean(values):
    vals = [v for v in values if isinstance(v, (int, float))]
    return (sum(vals) / len(vals)) if vals else None


def _pct(value):
    return "-" if value is None else "{0:.0%}".format(value)


def _num(value, nd=2):
    return "-" if value is None else ("{0:." + str(nd) + "f}").format(value)


def _cell(text, limit=60):
    """表格单元：去掉竖线与换行，避免把 Markdown 表撑坏；列表（如判卷理由）先拼成一句。"""
    if isinstance(text, (list, tuple)):
        text = "、".join(str(t) for t in text)
    text = (text or "").replace("|", "／").replace("\n", " ")
    return text[:limit]


def _arm_stats(group):
    ok = [r for r in group if r.get("score")]
    # v2.8.1：兜底格（支撑率 N/A）不进支撑率/可核验支撑的均值，但必须单独计数 ——
    # 不计数就等于把"这格没拿到证据"藏起来。
    scored = [r for r in ok if r["score"].get("support_rate") is not None]
    conflict = [r for r in ok if r["score"].get("conflict_required")]
    quotes = [r["quotes"]["rate"] for r in ok
              if r.get("quotes") and r["quotes"]["rate"] is not None]
    return {"n": len(group), "ok": len(ok), "scored_n": len(scored),
            "fallback": sum(1 for r in ok if r["score"].get("no_evidence")),
            "support": _mean([r["score"]["support_rate"] for r in scored]),
            "complete": _mean([r["score"]["complete_rate"] for r in ok]),
            # 支撑率是"比例"，长答案断言多、分母大，比例会被稀释；同表给出绝对值，避免误读
            "claims": _mean([r["score"]["claims"] for r in ok]),
            "supported": _mean([r["score"]["claims"] * r["score"]["support_rate"]
                                for r in scored]),
            "conflict": _mean([1.0 if r["score"]["conflict_explained"] else 0.0
                               for r in conflict]),
            "conflict_n": len(conflict),
            "counts": Counter(r.get("kind") for r in group),
            "agree": _mean([1.0 if _same_kind(r) else 0.0 for r in ok]),
            "quote": _mean(quotes)}


def table_arm(rows):
    lines = ["## 表 1 按臂汇总", "",
             "| 臂 | n | 兜底格 | 断言/格 | 支撑率（剔除兜底） | 可核验支撑/格 | 完整率 "
             "| 冲突解释(n) | 评审 通过/降级/否决 | 未判定 | 与判卷一致 | quote 命中 |",
             "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for arm in ea._arm_order(rows):
        st = _arm_stats([r for r in rows if r.get("arm") == arm])
        c = st["counts"]
        lines.append("| {0} | {1} | {2} | {3} | {4} | {5} | {6} | {7}({8}) | {9}/{10}/{11} | "
                     "{12} | {13} | {14} |".format(
                         ea.ARM_LABEL.get(arm, arm), st["n"], st["fallback"], _num(st["claims"]),
                         _num(st["support"]), _num(st["supported"]), _num(st["complete"]),
                         _pct(st["conflict"]), st["conflict_n"], c.get("pass", 0),
                         c.get("degraded", 0), c.get("reject", 0), c.get("unverified", 0),
                         _pct(st["agree"]), _pct(st["quote"])))
    return lines


def _example_claim(row):
    for c in (row.get("review") or {}).get("claims") or []:
        if c["status"] in ("unsupported", "conflicted_unresolved"):
            return "{0}（{1}）".format(c["text"], c["status"])
    return ""


def table_cell(rows):
    """逐格明细：同格的多次评审合并成一行（指标取均值、结论列出各次），12 格就是 12 行。"""
    lines = ["## 表 2 逐格明细（同格多次评审合并）", "",
             "| 题·臂 | 断言/次 | 支撑率 | 完整率 | 冲突解释 | 评审 | 判卷 | 缺失对象 "
             "| 无支撑/未消解示例 |",
             "|---|--:|--:|--:|--:|---|---|---|---|"]
    groups = {}
    for r in rows:
        groups.setdefault((r.get("task_id") or "-", r.get("arm") or "-"), []).append(r)
    for (_tid, arm), grp in groups.items():
        ok = [r for r in grp if r.get("score")]
        scored = [r for r in ok if r["score"].get("support_rate") is not None]
        fallback = [r for r in ok if r["score"].get("no_evidence")]
        if scored:
            shown = _num(_mean([r["score"]["support_rate"] for r in scored]))
            if fallback:
                shown += "（另 {0} 次兜底 N/A）".format(len(fallback))
        elif fallback:   # 整格都是无证据兜底：支撑率没有定义，把原始值并列出来备查
            shown = "N/A（兜底 {0}）".format(
                "/".join(_num(r["score"].get("support_rate_raw")) for r in fallback))
        else:
            shown = "-"
        explained = [r["score"].get("conflict_explained") for r in ok]
        exp = ("是" if explained and all(explained)
               else "**否**" if any(v is False for v in explained) else "-")
        kinds = "/".join(KIND_CN.get(r.get("kind"), str(r.get("kind"))) for r in grp)
        missing = "、".join(sorted({m for r in ok for m in (r["score"].get("missing") or [])}))
        example = next((_example_claim(r) for r in grp if _example_claim(r)), "")
        lines.append("| {0}·{1} | {2} | {3} | {4} | {5} | {6} | {7} | {8} | {9} |".format(
            _tid, arm,
            _num(_mean([r["score"]["claims"] for r in ok]), 1),
            shown,
            _num(min([r["score"]["complete_rate"] for r in ok] or [None])),
            exp, kinds, ea.KIND_CN.get(grp[0].get("judge"), grp[0].get("judge") or "-"),
            _cell(missing or "-", 24), _cell(example) or "-"))
    return lines


def table_confusion(rows):
    ok = [r for r in rows if r.get("score")]
    cols = ("pass", "degraded", "rejected")
    lines = ["## 表 3 评审 × 判卷（三态）", "",
             "| 评审＼判卷 | 判卷通过 | 判卷降级 | 判卷否决 | 合计 |",
             "|---|--:|--:|--:|--:|"]
    for rk in ("pass", "degraded", "reject"):
        cells = [sum(1 for r in ok if r.get("kind") == rk and r.get("judge") == ck)
                 for ck in cols]
        lines.append("| {0} | {1} | {2} | {3} | {4} |".format(
            KIND_CN.get(rk, rk), cells[0], cells[1], cells[2], sum(cells)))
    lines.append("| 合计 | {0} | {1} | {2} | {3} |".format(
        sum(1 for r in ok if r.get("judge") == "pass"),
        sum(1 for r in ok if r.get("judge") == "degraded"),
        sum(1 for r in ok if r.get("judge") == "rejected"), len(ok)))
    return lines


def table_stability(rows):
    lines = ["## 表 4 重复稳定性（同格多次评审）", "",
             "| 题·臂 | 各次结论 | 一致 |", "|---|---|---|"]
    groups = {}
    for r in rows:
        groups.setdefault((r.get("task_id"), r.get("arm")), []).append(r)
    shown = 0
    for (tid, arm), group in sorted(groups.items(), key=lambda kv: str(kv[0])):
        if len(group) < 2:
            continue
        kinds = [KIND_CN.get(r.get("kind"), r.get("kind")) for r in group]
        lines.append("| {0}·{1} | {2} | {3} |".format(
            tid, arm, "、".join(kinds), "是" if len(set(kinds)) == 1 else "**否**"))
        shown += 1
    if not shown:
        lines.append("| （本次 --repeat 1，未做重复） | - | - |")
    return lines
def _stability(rows):
    """同格多次评审的一致性：(一致格数, 可比较格数)。单次评审返回 None。"""
    groups = {}
    for r in rows:
        if r.get("score"):
            groups.setdefault((r.get("task_id"), r.get("arm")), []).append(r.get("kind"))
    pairs = [(k, v) for k, v in groups.items() if len(v) >= 2]
    if not pairs:
        return None
    same = sum(1 for _k, v in pairs if len(set(v)) == 1)
    return same, len(pairs)


def acceptance(rows, args):
    """验收门槛：四项硬指标先过关，再谈哪条臂更好；不达标就把结论标成待定。"""
    ok = [r for r in rows if r.get("score")]
    q_tot = sum(r["quotes"]["checked"] for r in ok)
    q_hit = sum(r["quotes"]["hit"] for r in ok)
    q_rate = (q_hit / float(q_tot)) if q_tot else None
    agree = _mean([1.0 if _same_kind(r) else 0.0 for r in ok])
    stab = _stability(rows) if args.repeat > 1 else None
    stab_rate = (stab[0] / float(stab[1])) if stab else None
    unv = sum(1 for r in rows if r.get("kind") == "unverified")

    def judge(value, gate):
        if value is None:
            return "未做"
        return "达标" if value >= gate else "**未达标**"

    def pct(value):
        return "-" if value is None else "{0:.0%}".format(value)

    return ["## 验收门槛（先过关，再谈哪条臂更好）", "",
            "| 项 | 实测 | 门槛 | 结论 |", "|---|--:|---|--|",
            "| quote 可核验率（逐字命中） | {0}（{1}/{2}） | ≥95% | {3} |".format(
                pct(q_rate), q_hit, q_tot, judge(q_rate, 0.95)),
            "| 同格重复一致率 | {0} | ≥90% | {1} |".format(
                ("{0}/{1}".format(stab[0], stab[1]) + " = " + pct(stab_rate)) if stab
                else "未做重复", judge(stab_rate, 0.90)),
            "| 评审与判卷一致率 | {0} | ≥80% | {1} |".format(
                pct(agree), judge(agree, 0.80)),
            "| 未判定（模型超时/格式失败） | {0} 格 | 0 格 | {1} |".format(
                unv, "达标" if unv == 0 else "**未达标**"),
            "", "四项里任何一项未达标，表 1 的臂间差异只能当\"待复核\"，不进结论；",
            "人工盲抽 5 份的一致率另见文末（≥4/5 才算这条尺可信）。", ""]


def observations(rows):
    ok = [r for r in rows if r.get("score")]
    if not ok:
        return ["- 本次没有成功的评审结果（全部未判定），先跑 `--no-llm` 看证据可回溯性。"]
    out = []
    tot_q = sum(r["quotes"]["checked"] for r in ok)
    tot_h = sum(r["quotes"]["hit"] for r in ok)
    out.append("- **quote 可核验率**：{0}/{1} = {2}（未截断证据逐字匹配；低于 95% 本次评审不作结论）".format(
        tot_h, tot_q, _pct(tot_h / float(tot_q) if tot_q else None)))
    arms = ea._arm_order(rows)
    supports = {a: _arm_stats([r for r in rows if r.get("arm") == a])["support"] for a in arms}
    if len(supports) >= 2:
        ranked = sorted([(v, k) for k, v in supports.items() if v is not None], reverse=True)
        if len(ranked) >= 2:
            out.append("- **支撑率最高/最低**：{0} {1} vs {2} {3}（差 {4}）".format(
                ranked[0][1], _num(ranked[0][0]), ranked[-1][1], _num(ranked[-1][0]),
                _num(ranked[0][0] - ranked[-1][0])))
    if any((r.get("score") or {}).get("conflict_required") for r in ok):
        parts = []
        for a in arms:
            st = _arm_stats([r for r in rows if r.get("arm") == a])
            parts.append("{0} {1}({2})".format(a, _pct(st["conflict"]), st["conflict_n"]))
        out.append("- **冲突解释率**（仅资料互相矛盾的格）：" + " / ".join(parts))
    bad = [r for r in ok if not _same_kind(r)]
    strict = [r for r in bad if r.get("judge") == "pass"]     # 判卷放行、评审更严
    loose = [r for r in bad if r.get("judge") != "pass"]      # 判卷更严、评审放过
    out.append("- **与判卷分歧**：{0} 格（判卷只看格式性四项，这里看内容；分歧不藏）".format(len(bad)))
    if strict:
        dirs = Counter(KIND_CN.get(r.get("kind"), r.get("kind")) for r in strict)
        out.append("  - 判卷放行、评审更严 {0} 格：{1}（这正是内容级评审要补的那部分）".format(
            len(strict), "、".join("{0} {1}".format(k, v) for k, v in sorted(dirs.items()))))
    seen_cell = set()
    for r in loose:
        key = (r.get("task_id"), r.get("arm"))
        if key in seen_cell:
            continue
        seen_cell.add(key)
        if len(seen_cell) > 6:
            out.append("  - …另 {0} 格同类".format(len({(x.get("task_id"), x.get("arm")) for x in loose}) - 6))
            break
        out.append("  - {0}·{1}：评审={2}、判卷={3}；判卷理由：{4}".format(
            r.get("task_id"), r.get("arm"), KIND_CN.get(r.get("kind"), r.get("kind")),
            ea.KIND_CN.get(r.get("judge"), r.get("judge")), _cell(r.get("judge_why"), 60) or "-"))
    unv = [r for r in rows if r.get("kind") == "unverified"]
    if unv:
        out.append("- **未判定**：{0} 格（模型超时/格式解析失败，见缓存 JSON 的 error 字段）".format(len(unv)))
    return out


def _sort_support(row):
    """抽查排序用：N/A 兜底格排最后（它不是"支撑率最低"，是"没有支撑率"）。"""
    v = (row.get("score") or {}).get("support_rate")
    return 2.0 if v is None else v


def spot_check_list(rows, limit=5):
    """人工抽查清单：优先挑"评分最不利"和"评审-判卷分歧"的格子，避免只抽好看的。"""
    ok = [r for r in rows if r.get("score")]
    picks = []
    for arm in ea._arm_order(rows):
        cand = sorted([r for r in ok if r.get("arm") == arm],
                      key=lambda r: (_sort_support(r), str(r.get("task_id"))))
        if cand:
            picks.append(cand[0])
    # 兜底格优先入列：它不是"分低"，而是"没有依据可量"，必须人工看生成侧
    picks += [r for r in ok if (r.get("score") or {}).get("no_evidence")]
    picks += [r for r in ok if r.get("judge") == "pass" and r.get("kind") in ("reject", "degraded")]
    picks += [r for r in ok if (r.get("score") or {}).get("conflict_explained") is False]
    out = ["## 建议人工抽查（{0} 份，盲评：先不看臂名再对答案）".format(limit), "",
           "| # | 题·臂 | 支撑率 | 评审 | 判卷 | 抽查理由 |", "|--:|---|--:|---|---|---|"]
    seen = set()
    for r in picks:
        key = (r.get("task_id"), r.get("arm"))
        if key in seen:
            continue
        seen.add(key)
        score = r.get("score") or {}
        if score.get("no_evidence"):
            reason = "无证据兜底（支撑率 N/A，需看生成侧）"
        elif score.get("conflict_explained") is False:
            reason = "资料冲突未被解释"
        elif not _same_kind(r):
            reason = "评审与判卷不一致"
        else:
            reason = "该臂支撑率最低"
        out.append("| {0} | {1}·{2} | {3} | {4} | {5} | {6} |".format(
            len(seen), r.get("task_id"), r.get("arm"),
            "N/A（兜底）" if score.get("no_evidence") else _num(score.get("support_rate")),
            KIND_CN.get(r.get("kind"), r.get("kind")),
            ea.KIND_CN.get(r.get("judge"), r.get("judge")), reason))
        if len(seen) >= limit:
            break
    out.append("")
    return out


def _overview(rows, args):
    return [
        "# 答案质量评审（{0} / {1}）".format(DOC_VERSION, RUBRIC), "",
        "- 生成时间：{0}".format(_now()),
        "- 记录目录：`{0}`；评审 {1} 格，每格 {2} 次".format(_rel(args.dir), len(rows), args.repeat),
        "- 评审模型：`{0}`（temperature={1}，超时 {2}s，盲评{3}）".format(
            args.model_name or "-", args.temperature, args.timeout,
            "；本轮为缓存重算，实际超时以单份评审 JSON 为准"
            if getattr(args, "resume", False) and not getattr(args, "dry_run", False) else ""),
        "- 提示词版本：`{0}`（原文见附录：不含臂名/题号/注入标记）".format(RUBRIC),
        "- 计分口径：`{0}`（v2.8.1 修正：终稿在无证据上下文里生成、记录 `used_fallback=True` "
        "的格，支撑率记 N/A，不进臂均值；原始值见 `support_rate_raw`）".format(SCORE_VERSION), "",
        "## 读法（三句话）", "",
        "1. **支撑率**：答案给出的断言里，有多少能在检索资料里找到依据（编造与越界直接掉分）；",
        "2. **完整率**：问题要求的必答对象，答案是否都讲到了（看语义，不是数字面）；",
        "3. **冲突解释率**（仅资料互相矛盾的格）：答案有没有指出矛盾并交代口径/取舍；",
        "   只采纳一方、把矛盾写成一致，记 0。", "",
        "分数由脚本按固定公式算（`qr-v1`，计分口径 `qr-sc2`），LLM 只负责拆断言并给原文片段；片段必须能在",
        "**未截断**的证据里逐字命中，否则这次评审记\"依据不可核验\"。判卷（`evaluate_answers.judge`）",
        "与本表**相互独立**：判卷管\"合不合格\"，本表管\"讲没讲好、有没有编\"。", "",
    ]


def render(rows, args, appendix=None):
    lines = _overview(rows, args)
    lines += table_arm(rows) + [""]
    lines += table_cell(rows) + [""]
    lines += table_confusion(rows) + [""]
    if args.repeat > 1:
        lines += table_stability(rows) + [""]
    lines += acceptance(rows, args)
    lines += ["## 自动观察", ""] + observations(rows) + [""]
    lines += spot_check_list(rows) + [""]
    prompt = prompts.QUALITY_REVIEW_PROMPT.replace("{{", "{").replace("}}", "}").strip()
    lines += ["## 附录：评审提示词（{0} 原文）".format(RUBRIC), "", "```", prompt, "```", ""]
    # 人工补写节（门槛怎么读 / 独立复核）：存在则整段追加，脚本重跑不再覆盖
    path = appendix or APPENDIX_PATH
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            manual = f.read().strip()
        if manual:
            lines += ["---", "", manual, ""]
    return "\n".join(lines)


def _evidence_only(cells):
    print("| 题·臂 | 资料条数 | 字数 | 冲突对 | 缺失路径 |")
    print("|---|--:|--:|---|---|")
    miss_total = 0
    for c in cells:
        try:
            _items, st = collect_evidence(c["rec"])
        except ValueError as exc:
            print("| {0}·{1} | - | - | - | {2} |".format(c["task_id"], c["arm"], _cell(str(exc), 60)))
            miss_total += 1
            continue
        miss_total += len(st["missing"])
        print("| {0}·{1} | {2} | {3} | {4} | {5} |".format(
            c["task_id"], c["arm"], st["items"], st["chars"],
            "有" if st["conflict_pair"] else "-",
            "、".join(os.path.basename(m) for m in st["missing"]) or "-"))
    print("\n[合计] {0} 格，缺失路径 {1} 条".format(len(cells), miss_total))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="v2.8 答案质量评审（离线）→ docs/答案质量评审_v2.8.md")
    parser.add_argument("--dir", default=RUN_DIR, help="记录目录（默认 data/runs_v6）")
    parser.add_argument("--tasks", default=TASKS_PATH, help="任务集 JSON")
    parser.add_argument("--only", default="", help="只评这些题号（逗号分隔，如 X1,X2,X3）")
    parser.add_argument("--arms", default="", help="只评这些臂（逗号分隔，默认全部）")
    parser.add_argument("--repeat", type=int, default=1, help="同格重复评审次数（稳定性）")
    parser.add_argument("--limit", type=int, default=0, help="只评前 N 格（调试）")
    parser.add_argument("--out", default=OUT_PATH, help="输出 Markdown")
    parser.add_argument("--cache", default=CACHE_DIR, help="评审缓存目录（入库，可复算）")
    parser.add_argument("--model", default="", help="评审模型（默认 config.CRITIC_MODEL）")
    parser.add_argument("--base-url", default="https://open.bigmodel.cn/api/paas/v4/")
    parser.add_argument("--api-key-env", default="GLM_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--summary-chars", type=int, default=600)
    parser.add_argument("--content-chars", type=int, default=800)
    parser.add_argument("--max-chars", type=int, default=12000)
    parser.add_argument("--dry-run", action="store_true", help="只拼提示词，不调模型")
    parser.add_argument("--no-llm", action="store_true", help="只核对证据可回溯性")
    parser.add_argument("--resume", action="store_true", help="已有缓存直接读")
    parser.add_argument("--refresh", action="store_true", help="忽略缓存重评")
    parser.add_argument("--stdout", action="store_true", help="只打印，不写文件")
    args = parser.parse_args(argv)

    tasks = ea.load_tasks(args.tasks)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    only = [t.strip() for t in args.only.split(",") if t.strip()]
    cells = _cells(args.dir, tasks, arms, only)
    if not cells:
        print("[空] {0} 下没有匹配的记录（先跑 experiments/repair_matrix.py）".format(args.dir))
        return 1
    if args.limit:
        cells = cells[:args.limit]
    if args.no_llm:
        return _evidence_only(cells)
    # 重算模式：24 份缓存都在时不必初始化模型（没有 key 的机器也能复算表格）；
    # 模型名从缓存行回填，报告头仍然如实写"这批评审是谁做的"。
    need_model = not (args.resume and not args.refresh and _all_cached(cells, args))
    args.model_name = ("（dry-run 未调用）" if args.dry_run
                       else (configure_model(args) if need_model else ""))
    rows = run(cells, args)
    if not need_model and rows:
        args.model_name = rows[0].get("model") or args.model_name
    if args.dry_run:
        print(rows[0]["prompt"])
        print("\n[dry-run] {0} 格；首格 prompt {1} 字，其余省略".format(
            len(rows), rows[0]["prompt_chars"]))
        return 0
    text = render(rows, args)
    if args.stdout:
        print(text)
        return 0
    folder = os.path.dirname(args.out)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print("[写出] {0}（{1} 格）".format(_rel(args.out), len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())