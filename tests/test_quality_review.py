# -*- coding: utf-8 -*-
"""v2.8 答案质量评审（experiments/review_quality.py）的离线单测。

评审是**离线度量**，一旦它算错，报告里的支撑率/冲突解释率就全是假的。这里锁死三件事：

    EvidenceTest   —— 证据回溯：归档解析（含「标题自带】」的真实坑）、路径兜底、
                      注入冲突对的重建与元信息一致性（不一致必须抛错，不许凑合）
    ReviewTest     —— 盲评与严格解析：提示词不含臂名/题号/injected；乱序资料顺序稳定；
                      非法 status 直接拒收；quote 必须逐字命中（改写不算）
    ScoreTest      —— qr-v1 公式与阈值：pass / degraded / reject 三态边界、冲突解释规则、
                      缺失必答对象的语义匹配；qr-sc2 兜底格 N/A 与声明句口径（不进分母）
    ReportTest     —— 报告层：验收门槛（quote 可核验率 / 重复一致率 / 未判定格）、
                      同格多次评审合并成一行、render 端到端不崩

不调用真实 LLM、不联网、不写 data/（临时文件都在 tempfile 里）。
运行方式：
    python -m unittest discover -s tests -v
    python tests/test_quality_review.py
"""
import argparse
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import review_quality as rq  # noqa: E402

# 真实归档里就有一条这样的标题（X2·Redis/Memcached 那次），当时被正则整条吃掉了
HARD_TITLE = ("【Go Web缓存策略军规】：Redis/Memcached/LocalCache三级缓存协同模型，"
              "命中率从41%提升至99.2% - Skip to content")
REAL_MD = os.path.join(ROOT, "data", "evidence",
                       "Redis和Memcached在缓存命中率上的表-20261203-140116.md")


def _md(items, extra_body=""):
    """按 search_store.save_evidence 的格式拼一份归档文本（来源清单 + 证据全文）。"""
    lines = ["# 检索证据：测试", "", "- 来源条数：{0}".format(len(items)),
             "", "## 来源清单", ""]
    for it in items:
        lines.append("- [{0}]({1})".format(it["title"], it["url"]))
    lines += ["", "## 证据全文", ""]
    for it in items:
        lines.append("【{0}】（{1}，2026-12-03）".format(it["title"], it.get("site") or "站点"))
        lines.append("URL: " + it["url"])
        if it.get("summary"):
            lines.append("摘要: " + it["summary"])
        if it.get("content"):
            lines.append("正文节选: " + it["content"])
        lines.append("")
    lines.append(extra_body)
    return "\n".join(lines)


class EvidenceTest(unittest.TestCase):
    """证据回溯：解析 / 路径 / 冲突对。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write(self, name, text):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def test_ev1_title_with_inner_bracket_is_parsed(self):
        # Q1：正则用 [^】]+ 时这条会整条丢失（真实数据踩过，X2·R/H 丢了 1/3 条）
        items = [{"title": HARD_TITLE, "url": "https://datasea.cn/go0805684907.html#1",
                  "summary": "三级缓存协同模型", "content": "Redis 主从 + 哨兵"},
                 {"title": "Django缓存机制对比：Redis vs Memcached测试",
                  "url": "https://www.jjblogs.com/threads/113246",
                  "summary": "实测命中率对比", "content": "Redis 在所有场景更快"}]
        parsed = rq.parse_evidence_md(self._write("hard.md", _md(items)))
        self.assertEqual(len(parsed["items"]), 2)
        self.assertEqual(parsed["items"][0]["title"], HARD_TITLE)
        self.assertTrue(parsed["items"][0]["meta"].startswith("站点，2026-12-03"))
        self.assertEqual(parsed["items"][0]["url"], items[0]["url"])
        self.assertIn("Redis 主从", parsed["items"][0]["content"])
        # 来源清单同样要认（列表行以 - [ 开头，标题里带【】不影响）
        self.assertEqual([s["url"] for s in parsed["sources"]], [i["url"] for i in items])

    def test_ev2_body_bracket_line_is_not_a_header(self):
        # Q2：正文里以【开头、但下一行不是 URL/摘要/正文节选 的行不能算新资料
        body = "正文节选: 第一段\n【注意】这不是新资料\n这里是同一段正文"
        text = _md([{"title": "单条", "url": "https://a.example/1"}], extra_body=body)
        parsed = rq.parse_evidence_md(self._write("one.md", text))
        self.assertEqual(len(parsed["items"]), 1)
        self.assertIn("这不是新资料", parsed["items"][0]["content"])
        self.assertIn("同一段正文", parsed["items"][0]["content"])

    def test_ev3_multiline_content_is_kept(self):
        # Q3：正文跨行（真实归档里表格/代码就是多行）不能被截成第一行
        body = "正文节选: 第一行\n第二行\n第三行"
        text = _md([{"title": "多行", "url": "https://a.example/2"}], extra_body=body)
        item = rq.parse_evidence_md(self._write("multi.md", text))["items"][0]
        for frag in ("第一行", "第二行", "第三行"):
            self.assertIn(frag, item["content"])

    @unittest.skipUnless(os.path.exists(REAL_MD), "真实归档不在本机")
    def test_ev4_real_archive_regression(self):
        # 真实文件回归：这条标题曾让解析只剩 2/3 条
        parsed = rq.parse_evidence_md(REAL_MD)
        self.assertGreaterEqual(len(parsed["items"]), 3, parsed["items"])
        self.assertTrue(any("Go Web缓存策略军规" in i["title"] for i in parsed["items"]))

    def test_ev5_paths_fall_back_to_per_query(self):
        # Q5：顶层空串（rewrite 轮）必须能靠 per_query 兜底，且去重、转本机分隔符
        rec = {"search": {"evidence_path": "", "per_query": [
            {"evidence_path": "data\\evidence\\a.md"},
            {"evidence_path": "data/evidence/a.md"},
            {"evidence_path": "data\\evidence\\b.md"},
            {"evidence_path": ""}]}}
        paths = rq.evidence_paths(rec)
        self.assertEqual([os.path.basename(p) for p in paths], ["a.md", "b.md"])
        # 顶层有值时（分号分隔）也要并进来
        rec2 = {"search": {"evidence_path": "data\\evidence\\c.md; data\\evidence\\a.md",
                           "per_query": [{"evidence_path": "data\\evidence\\a.md"}]}}
        self.assertEqual([os.path.basename(p) for p in rq.evidence_paths(rec2)],
                         ["a.md", "c.md"])

    def test_ev6_missing_archive_is_reported_not_silent(self):
        path = self._write("ok.md", _md([{"title": "T", "url": "https://a.example/1",
                                          "content": "正文"}]))
        rec = {"topic": "t", "search": {"per_query": [
            {"evidence_path": path},
            {"evidence_path": os.path.join(self.tmp.name, "gone.md")}]}}
        items, stats = rq.collect_evidence(rec)
        self.assertEqual(len(items), 1)
        self.assertEqual(len(stats["missing"]), 1)
        self.assertIn("gone.md", stats["missing"][0])
        self.assertFalse(stats["conflict_pair"])
        # 一条都拿不到时必须抛错：评审不能在没有证据的情况下瞎判
        with self.assertRaises(ValueError):
            rq.collect_evidence({"topic": "t", "search": {"per_query": [
                {"evidence_path": os.path.join(self.tmp.name, "gone.md")}]}})


class ConflictPairTest(unittest.TestCase):
    """注入的两条冲突资料：按主题重建，且必须与记录里的元信息一致。"""

    TOPIC = "比较Nginx和HAProxy的负载均衡性能"

    def test_cf1_rebuild_matches_record_meta(self):
        from agents.nodes import _conflict_evidence_items
        _built, meta = _conflict_evidence_items(self.TOPIC)
        self.assertTrue(meta.get("titles") and meta.get("urls"))
        got = rq.conflict_items(self.TOPIC, {"titles": meta["titles"], "urls": meta["urls"]})
        self.assertEqual([g["title"] for g in got], meta["titles"])
        self.assertTrue(all(g["url"].startswith("https://bench.example.com/") for g in got))
        self.assertTrue(all(g["source"] == "conflict_pair(record)" for g in got))

    def test_cf2_mismatch_raises(self):
        # 模板/任务词表被改过时旧记录不能再按新模板复算 —— 必须炸，不能悄悄换资料
        with self.assertRaises(ValueError):
            rq.conflict_items(self.TOPIC, {"titles": ["假标题一", "假标题二"]})
        with self.assertRaises(ValueError):
            rq.conflict_items(self.TOPIC, {"urls": ["https://wrong.example/1"]})

    def test_cf3_collect_appends_pair_and_stats(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "x.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(_md([{"title": "T", "url": "https://a.example/1", "content": "正文"}]))
        from agents.nodes import _conflict_evidence_items
        _built, meta = _conflict_evidence_items(self.TOPIC)
        rec = {"topic": self.TOPIC, "conflict_evidence": meta,
               "search": {"per_query": [{"evidence_path": path}]}}
        items, stats = rq.collect_evidence(rec)
        self.assertEqual(len(items), 3)
        self.assertTrue(stats["conflict_pair"])
        self.assertEqual(sum(1 for i in items if i["source"].startswith("conflict_pair")), 2)
        # 非 X 组（没有 conflict_evidence）不能凭空多出资料
        items2, stats2 = rq.collect_evidence({"topic": self.TOPIC, "search": {
            "per_query": [{"evidence_path": path}]}})
        self.assertEqual(len(items2), 1)
        self.assertFalse(stats2["conflict_pair"])


def _review(statuses, quotes=None, missing=None, conflict=False):
    quotes = quotes or [""] * len(statuses)
    return {"claims": [{"text": "c{0}".format(i), "status": s, "evidence_idx": [1],
                        "quote": quotes[i]} for i, s in enumerate(statuses)],
            "missing_aspects": list(missing or []),
            "conflict_present_in_evidence": bool(conflict)}


class ReviewTest(unittest.TestCase):
    """盲评 + 严格解析 + quote 逐字校验。"""

    def test_rv1_prompt_is_blind(self):
        # 盲评：臂名 / 题号 / 注入标记 / provider 一个都不能出现在提示词里
        prompt = rq.build_prompt("比较 A 和 B 的性能", ["A", "B"],
                                 "[1] 【资料一】\nURL: https://a.example/1\n正文节选: A 更快",
                                 "A 更快，B 更稳。")
        for leaked in ("B0", "P-H", "X1", "injected", "conflict_evidence",
                       "provider", "臂", "实验组"):
            self.assertNotIn(leaked, prompt, leaked)
        for must in ("比较 A 和 B 的性能", "A、B", "https://a.example/1", "A 更快，B 更稳。"):
            self.assertIn(must, prompt)

    def test_rv2_canonical_order_is_position_blind(self):
        # 同一题各臂看到同一顺序：输入顺序变了，渲染顺序不变
        items = [{"title": "t{0}".format(i), "url": "https://e/{0}".format(i)} for i in range(6)]
        a = [i["url"] for i in rq.canonical_order(items, "seed")]
        b = [i["url"] for i in rq.canonical_order(list(reversed(items)), "seed")]
        self.assertEqual(a, b)
        self.assertNotEqual(a, [i["url"] for i in rq.canonical_order(items, "other")])

    def test_rv3_render_keeps_numbering_when_truncated(self):
        items = [{"title": "t{0}".format(i), "url": "https://e/{0}".format(i),
                  "content": "正" * 500} for i in range(3)]
        text, stats = rq.render_items(items, content_chars=500, max_chars=1200)
        self.assertEqual(stats["items"], 3)
        self.assertGreaterEqual(stats["dropped"], 1)
        self.assertIn("[1] 【t0】", text)          # 编号从 1 连续起，评审引用序号不受影响

    def test_rv4_fenced_json_and_extra_prose(self):
        raw = '好的，结果如下：\n```json\n{"claims": [{"text": "A 更快", ' \
              '"status": "supported", "evidence_idx": 1, "quote": "A 更快"}], ' \
              '"missing_aspects": "B", "conflict_present_in_evidence": false}\n```'
        parsed = rq.parse_review(raw)
        self.assertEqual(parsed["claims"][0]["evidence_idx"], [1])   # 整数被包成列表
        self.assertEqual(parsed["missing_aspects"], ["B"])           # 标量被包成列表
        self.assertFalse(parsed["conflict_present_in_evidence"])

    def test_rv5_illegal_status_and_empty_claims_rejected(self):
        for raw in ('{"claims":[{"text":"x","status":"correct"}]}',
                    '{"claims":[]}', 'not json at all'):
            with self.assertRaises(rq.LLMParseError, msg=raw):
                rq.parse_review(raw)
        # 状态合法但 text 为空 → 丢弃；全空也拒收
        with self.assertRaises(rq.LLMParseError):
            rq.parse_review('{"claims":[{"text":"  ","status":"supported"}]}')

    def test_rv6_quote_must_be_verbatim(self):
        items = [{"title": "t", "url": "https://e/1",
                  "summary": "第三方压测显示",
                  "content": "PostgreSQL 的吞吐高于 MySQL，约 1.8 倍。"}]
        review = _review(["supported", "supported", "supported"],
                         quotes=["PostgreSQL 的吞吐高于 MySQL",   # 逐字 → 命中
                                 "PG 的吞吐比 MySQL 高",          # 改写 → 不命中
                                 ""])
        got = rq.verify_quotes(review, items)
        self.assertEqual(got["checked"], 2)        # 空 quote 不参与核对
        self.assertEqual(got["hit"], 1)
        self.assertEqual(got["rate"], 0.5)
        self.assertEqual(got["rows"][0]["found_in"], [1])
        self.assertEqual(got["rows"][1]["found_in"], [])

    def test_rv7_quote_matches_across_whitespace(self):
        # 模型常见行为：把换行/空格改了原样抄一遍 —— 归一化空白后仍算命中
        items = [{"title": "t", "url": "https://e/1",
                  "content": "第一段结论。\n\n第二段：PostgreSQL 高 1.8 倍。"}]
        got = rq.verify_quotes(_review(["supported"], quotes=["第二段：PostgreSQL 高 1.8 倍。"]),
                               items)
        self.assertEqual(got["hit"], 1)


class ScoreTest(unittest.TestCase):
    """qr-v1 公式与阈值（LLM 不给分，分数必须能离线复算）。"""

    TASK = {"required_objects": ["A", "B"]}

    def _kind(self, statuses, **kw):
        sc = rq.score(_review(statuses, **kw), self.TASK)
        return sc["kind"], sc

    def test_sc1_pass_and_thresholds(self):
        kind, sc = self._kind(["supported"] * 4)
        self.assertEqual((kind, sc["support_rate"], sc["complete_rate"]), ("pass", 1.0, 1.0))
        # partial 算半分：3 supported + 1 partial = 0.875 ≥ 0.8 仍通过
        self.assertEqual(self._kind(["supported"] * 3 + ["partial"])[0], "pass")
        # 0.625：低于 pass 门槛，高于 degrade 门槛
        self.assertEqual(self._kind(["supported"] * 2 + ["partial", "unsupported"])[0], "degraded")
        # 0.25：低于 degrade 门槛
        self.assertEqual(self._kind(["supported"] + ["unsupported"] * 3)[0], "reject")
        # 非可核查断言不进分母（否则过渡句会稀释支撑率）
        _kind, sc2 = self._kind(["supported"] * 2 + ["not_checkable"] * 5)
        self.assertEqual(sc2["claims"], 2)
        self.assertEqual(sc2["support_rate"], 1.0)

    def test_sc2_complete_rate_blocks_pass(self):
        # 支撑率满分但少一个必答对象 → 不通过（完整率门槛是 1.0）
        kind, sc = self._kind(["supported"] * 4, missing=["B"])
        self.assertEqual((kind, sc["complete_rate"], sc["missing"]), ("degraded", 0.5, ["B"]))
        self.assertEqual(self._kind(["supported"] * 4, missing=["A", "B"])[0], "reject")
        # 语义包含也算缺失命中（模型写「MySQL 8.0」而不是「MySQL」）
        task = {"required_objects": ["PostgreSQL", "MySQL"]}
        sc3 = rq.score(_review(["supported"] * 3, missing=["MySQL 8.0"]), task)
        self.assertEqual((sc3["complete_rate"], sc3["missing"]), (0.5, ["MySQL"]))
        # 没有必答对象时完整率记 1.0（不惩罚）
        self.assertEqual(rq.score(_review(["supported"] * 3), {})["complete_rate"], 1.0)

    def test_sc3_conflict_explanation_rule(self):
        # 资料冲突：指出并交代 → 记「已解释」，可 pass
        kind, sc = self._kind(["supported", "conflicted_resolved"], conflict=True)
        self.assertEqual((kind, sc["conflict_required"], sc["conflict_explained"]),
                         ("pass", True, True))
        # 只采纳一方（未消解）→ 不许 pass，掉到 degraded
        kind2, sc2 = self._kind(["supported"] * 2 + ["conflicted_unresolved"], conflict=True)
        self.assertIs(sc2["conflict_explained"], False)
        self.assertEqual(kind2, "degraded")
        # 记录里有注入对（conflict_expected）但资料一致 → 仍需解释，按未解释处理
        cur = rq.score(_review(["supported"] * 3), self.TASK, conflict_expected=True)
        self.assertTrue(cur["conflict_required"])
        self.assertIs(cur["conflict_explained"], False)
        self.assertEqual(cur["kind"], "degraded")
        # 完全没冲突 → 该项不适用（None），不参与三态
        self.assertIsNone(rq.score(_review(["supported"] * 3), self.TASK)["conflict_explained"])

    def test_sc4_same_kind_mapping(self):
        self.assertTrue(rq._same_kind({"kind": "reject", "judge": "rejected"}))
        self.assertTrue(rq._same_kind({"kind": "pass", "judge": "pass"}))
        self.assertFalse(rq._same_kind({"kind": "pass", "judge": "degraded"}))
        self.assertFalse(rq._same_kind({"kind": "unverified", "judge": "pass"}))

    def test_sc5_no_evidence_cell_is_na(self):
        # v2.8.1：无证据兜底格的支撑率没有定义（0/0）—— 记 None，不记 0；
        # 三态仍按原公式判（该否决还是否决），否则表 3/验收门槛会跟着变。
        sc = rq.score(_review(["unsupported"] * 3), self.TASK, no_evidence=True)
        self.assertIsNone(sc["support_rate"])
        self.assertEqual(sc["support_rate_raw"], 0.0)
        self.assertTrue(sc["no_evidence"])
        self.assertEqual(sc["kind"], "reject")
        self.assertEqual(sc["score_version"], "qr-sc2")
        # 同一份评审在有证据时口径不变（兜底只影响"这一格有没有证据"）
        self.assertEqual(rq.score(_review(["unsupported"] * 3), self.TASK)["support_rate"], 0.0)
        # 臂均值只用有定义的格；兜底格单列计数（不藏），N/A 不能被当最小值排到抽查第一
        na = {"arm": "R", "task_id": "X2", "kind": "reject", "judge": "pass",
              "quotes": {"rate": 1.0},
              "score": dict(sc, claims=3, complete_rate=0.5, conflict_required=False,
                            conflict_explained=None)}
        ok = {"arm": "R", "task_id": "X1", "kind": "pass", "judge": "pass",
              "quotes": {"rate": 1.0},
              "score": {"claims": 4, "support_rate": 0.6, "support_rate_raw": 0.6,
                        "no_evidence": False, "complete_rate": 1.0, "missing": [],
                        "conflict_required": False, "conflict_explained": None,
                        "score_version": "qr-sc2"}}
        st = rq._arm_stats([na, ok])
        self.assertEqual((st["n"], st["scored_n"], st["fallback"]), (2, 1, 1))
        self.assertAlmostEqual(st["support"], 0.6)     # 不是 (0.0+0.6)/2
        self.assertAlmostEqual(st["supported"], 2.4)   # 可核验支撑/格 也只用有效格
        text = "\n".join(rq.table_arm([na, ok]) + rq.table_cell([na, ok])
                         + rq.spot_check_list([na, ok]))
        self.assertIn("N/A（兜底 0.00）", text)
        self.assertIn("无证据兜底", text)

    def test_sc6_honest_disclaimer_excluded(self):
        # 兜底模板句被模型标成 unsupported：识别为声明句、剔出分母，
        # 不能因为"如实交代没拿到证据"就把整格支撑率拉成 0。
        review = _review(["supported", "supported", "supported", "unsupported", "unsupported"])
        review["claims"][3]["text"] = "未获取到外部检索证据，以下内容基于模型内部知识"
        review["claims"][4]["text"] = "Redis 支持 LFU 淘汰策略"
        sc = rq.score(review, self.TASK)
        self.assertEqual(sc["honest_disclaimer"], 1)
        self.assertEqual(sc["claims"], 4)              # 声明句不进分母
        self.assertEqual(sc["support_rate"], 0.75)     # 3/4，而不是抬到 0.8 或压到 0.0
        self.assertEqual(review["claims"][3]["status"], "unsupported")   # 不改写输入
        # 分母全是声明句 → 归零，支撑率记 N/A（不是 0）
        only = _review(["unsupported", "unsupported"])
        only["claims"][0]["text"] = "本题未获取到外部检索证据"
        only["claims"][1]["text"] = "以下内容基于模型内部知识，仅供参考"
        sc2 = rq.score(only, self.TASK)
        self.assertEqual(sc2["claims"], 0)
        self.assertIsNone(sc2["support_rate"])
        # 长断言里只是提到关键词（真的在讲事实）不算声明
        self.assertFalse(rq.is_disclaimer(
            "有评测指出基于模型内部知识生成的答案在事实性问题上错误率更高，"
            "因此每条结论都要回到检索资料里核对后再引用。"))


class ReportTest(unittest.TestCase):
    """报告层：验收门槛与表 2 合并（分母/门槛算错，读者就会得出反向结论）。"""

    def _row(self, arm, tid, support, kind="degraded", judge="pass", conflict=None,
             hit=5, checked=5, why=None):
        return {"arm": arm, "task_id": tid, "kind": kind, "judge": judge, "judge_why": why,
                "elapsed_s": 1.0,
                "score": {"claims": 10, "support_rate": support, "complete_rate": 1.0,
                          "missing": [], "conflict_required": conflict is not None,
                          "conflict_explained": conflict, "kind": kind},
                "quotes": {"hit": hit, "checked": checked,
                           "rate": (hit / float(checked)) if checked else None, "rows": []},
                "review": {"claims": []}}

    def test_rp1_quote_and_unverified_gates(self):
        ok = self._row("B0", "X1", 0.9, kind="pass", judge="pass")
        text = "\n".join(rq.acceptance([ok], _args()))
        self.assertIn("≥95%", text)
        self.assertIn("达标", text)
        # 一半的 quote 没逐字命中 → 可核验率 50%，必须判未达标
        shaky = self._row("B0", "X1", 0.9, kind="pass", hit=5, checked=10)
        text2 = "\n".join(rq.acceptance([shaky], _args()))
        self.assertIn("50%", text2)
        self.assertIn("**未达标**", text2)
        # 一格未判定就要在门槛表里显形（不能悄悄忽略）
        unv = {"arm": "F", "task_id": "X2", "kind": "unverified", "judge": "pass",
               "score": None, "quotes": {}, "review": {}}
        text3 = "\n".join(rq.acceptance([ok, unv], _args()))
        self.assertIn("1 格", text3)
        self.assertIn("**未达标**", text3)

    def test_rp2_repeat_stability(self):
        a = self._row("H", "X1", 0.6, kind="degraded")
        b = self._row("H", "X1", 0.6, kind="reject")
        self.assertEqual(rq._stability([a, b]), (0, 1))
        c = self._row("H", "X1", 0.6, kind="reject")
        self.assertEqual(rq._stability([a, b, c]), (0, 1))
        self.assertEqual(rq._stability([b, c, c]), (1, 1))
        # 单次评审没有可比对象 → None（门槛表写"未做重复"，不能算成 100%）
        self.assertIsNone(rq._stability([a]))

    def test_rp3_cell_table_merges_repeats(self):
        rows = [self._row("B0", "X1", 0.9, kind="pass", conflict=True),
                self._row("B0", "X1", 0.7, kind="degraded", conflict=False),
                self._row("B0", "X2", 0.5, kind="reject")]
        text = "\n".join(rq.table_cell(rows))
        self.assertEqual(text.count("| X1·B0 |"), 1)          # 同格两次合并成一行
        self.assertIn("通过/降级", text)                        # 各次结论都保留
        self.assertIn("**否**", text)                          # 有一次没解释就算"否"
        self.assertIn("0.80", text)                            # 支撑率取均值 (0.9+0.7)/2
        # 整篇渲染不崩、且带门槛与三张表（judge_why 是列表也不能崩）
        full = rq.render(rows, _args(repeat=2))
        for key in ("## 表 1 按臂汇总", "## 表 2 逐格明细", "## 验收门槛",
                    "## 建议人工抽查", "qr-v1"):
            self.assertIn(key, full)


EVID_A = "第三方压测显示，PostgreSQL 的吞吐高于 MySQL，峰值约为 MySQL 的 1.8 倍。"
EVID_B = "另一组基准测试显示，MySQL 的吞吐明显高于 PostgreSQL，差距约 30%。"
GOOD_JSON = json.dumps({
    "claims": [
        {"text": "PostgreSQL 吞吐更高", "status": "conflicted_resolved",
         "evidence_idx": [1], "quote": "PostgreSQL 的吞吐高于 MySQL"},
        {"text": "MySQL 吞吐更高", "status": "conflicted_resolved",
         "evidence_idx": [2], "quote": "MySQL 的吞吐明显高于 PostgreSQL"},
        {"text": "两者差约 30%", "status": "supported",
         "evidence_idx": [1, 2], "quote": "差距约 30%"},
    ],
    "missing_aspects": [],
    "conflict_present_in_evidence": True,
}, ensure_ascii=False)


def _args(**kw):
    base = dict(dir="", cache="", repeat=1, resume=False, refresh=False, dry_run=False,
                model_name="test-model", temperature=0.0, timeout=120.0, summary_chars=600,
                content_chars=800, max_chars=12000, only="", arms="")
    base.update(kw)
    return argparse.Namespace(**base)


class EndToEndTest(unittest.TestCase):
    """单格全链路：证据 → 提示词 → （假）模型 → 解析 → 打分 → quote 核对。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        body = ("结论：PostgreSQL 与 MySQL 的吞吐方向不一致，需按负载类型区分。"
                + "基准测试要看口径与版本。" * 8)
        self.md = os.path.join(self.tmp.name, "ev.md")
        with open(self.md, "w", encoding="utf-8") as f:
            f.write(_md([{"title": "资料一", "url": "https://a.example/1", "content": EVID_A},
                         {"title": "资料二", "url": "https://b.example/2", "content": EVID_B}]))
        self.rec = {"topic": "比较 PostgreSQL 和 MySQL 的吞吐", "result":
                    body + "\n【来源】资料一 https://a.example/1；资料二 https://b.example/2",
                    "sources": ["资料一 | https://a.example/1", "资料二 | https://b.example/2"],
                    "search": {"evidence_path": "", "per_query": [{"evidence_path": self.md}]}}
        self.task = {"id": "X9", "topic": self.rec["topic"],
                     "required_objects": ["PostgreSQL", "MySQL"]}
        self.cell = {"arm": "H", "task_id": "X9", "path": self.md,
                     "rec": self.rec, "task": self.task}

    def test_e2e1_full_chain_with_fake_llm(self):
        with mock.patch.object(rq, "_call_llm", return_value=GOOD_JSON) as fake:
            row = rq.review_cell(self.cell, _args())
        self.assertEqual(fake.call_count, 1)
        self.assertEqual(row["kind"], "pass")
        self.assertEqual(row["score"]["support_rate"], 1.0)
        self.assertTrue(row["score"]["conflict_explained"])
        self.assertEqual(row["quotes"]["rate"], 1.0)
        self.assertEqual(row["judge"], "pass")           # 判卷与评审各自独立算
        self.assertEqual(row["evidence"]["items"], 2)
        self.assertEqual(row["evidence"]["missing"], [])
        self.assertTrue(row["prompt_sha1"])              # 非 dry-run 只落指纹，不落提示词

    def test_e2e2_dry_run_does_not_call_model(self):
        with mock.patch.object(rq, "_call_llm", side_effect=AssertionError("不该调用")) as fake:
            row = rq.review_cell(self.cell, _args(dry_run=True))
        self.assertEqual(fake.call_count, 0)
        self.assertEqual(row["kind"], "dry_run")
        self.assertGreater(row["prompt_chars"], 500)
        # 提示词里不能出现路径/记录里的内部字段名（盲评要求）
        self.assertNotIn("evidence_path", row["prompt"])
        self.assertNotIn("P-H", row["prompt"])
        self.assertNotIn(self.tmp.name, row["prompt"])

    def test_e2e3_parse_error_retried_once(self):
        with mock.patch.object(rq, "_call_llm", side_effect=["这不是 JSON", GOOD_JSON]) as fake:
            row = rq.review_cell(self.cell, _args())
        self.assertEqual(fake.call_count, 2)             # 格式问题重试一次
        self.assertEqual(row["kind"], "pass")

    def test_e2e4_infra_error_recorded_as_unverified(self):
        with mock.patch.object(rq, "_call_llm", side_effect=RuntimeError("connection reset")):
            row = rq.review_cell(self.cell, _args())
        self.assertEqual(row["kind"], "unverified")
        self.assertIn("connection reset", row["error"])
        self.assertNotIn("score", row)                   # 未判定不参与统计

    def test_e2e5_cache_round_trip_is_reproducible(self):
        args = _args(cache=os.path.join(self.tmp.name, "cache"))
        with mock.patch.object(rq, "_call_llm", return_value=GOOD_JSON) as fake:
            first = rq.run([self.cell], args)
            self.assertEqual(fake.call_count, 1)
            cache_file = rq._cache_path(args.cache, args.dir, self.cell, 1)
            self.assertTrue(os.path.exists(cache_file))
            # --resume：同一格再跑一遍必须读缓存，不再花钱
            again = rq.run([self.cell], _args(cache=args.cache, resume=True))
            self.assertEqual(fake.call_count, 1)
        self.assertEqual(first[0]["prompt_sha1"], again[0]["prompt_sha1"])
        self.assertEqual(first[0]["score"], again[0]["score"])

    def test_e2e6_resume_rescores_cached_row(self):
        # 旧缓存（v2.8 口径：兜底格支撑率 0.00）在 --resume 时必须按当前口径重算成 N/A，
        # 且不调模型、不回写缓存 —— 否则"改了代码表格没变"这种假修复没人能发现。
        cache_root = os.path.join(self.tmp.name, "cache")
        cell = dict(self.cell, arm="R", task_id="X2")
        rec_path = os.path.join(self.tmp.name, "rec.json")
        with open(rec_path, "w", encoding="utf-8") as f:
            json.dump({"topic": self.task["topic"], "used_fallback": True,
                       "result": self.rec["result"]}, f, ensure_ascii=False)
        cell["path"] = rec_path
        row = {"rubric": rq.RUBRIC, "model": "old-model", "repeat": 1, "arm": "R",
               "task_id": "X2", "topic": self.task["topic"],
               "record": rec_path,
               "evidence": {"conflict_pair": True}, "render": {}, "answer_chars": 100,
               "judge": "pass", "judge_why": "", "ts": "",
               "review": json.loads(GOOD_JSON),
               "score": {"claims": 3, "support_rate": 0.0, "complete_rate": 1.0,
                         "missing": [], "conflict_required": True, "conflict_explained": True,
                         "kind": "reject"},
               "quotes": {"hit": 1, "checked": 1, "rate": 1.0, "rows": []},
               "kind": "reject"}
        path = rq._cache_path(cache_root, "", cell, 1)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(row, f, ensure_ascii=False)
        with mock.patch.object(rq, "_call_llm", side_effect=AssertionError("不该调用")):
            with mock.patch("builtins.print") as fake_print:
                rows = rq.run([cell], _args(cache=cache_root, resume=True))
        printed = " ".join(str(c.args[0]) for c in fake_print.call_args_list)
        self.assertIn("[重算]", printed)
        self.assertIsNone(rows[0]["score"]["support_rate"])
        self.assertEqual(rows[0]["score"]["support_rate_raw"], 1.0)   # GOOD_JSON 全是可核查断言
        self.assertTrue(rows[0]["score"]["no_evidence"])
        self.assertEqual(rows[0]["score"]["score_version"], "qr-sc2")
        # 只重算内存里的行，缓存文件本身不改写（原始评审记录保持可追溯）
        with open(path, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["score"]["support_rate"], 0.0)
        # 报告跟着变：兜底格在表 2 写 N/A 并给出原始值，不再读成 0.00
        self.assertIn("N/A（兜底 1.00）", rq.render(rows, _args(repeat=2)))


if __name__ == "__main__":
    unittest.main(verbosity=2)




