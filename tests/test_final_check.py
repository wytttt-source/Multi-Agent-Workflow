# -*- coding: utf-8 -*-
"""v2.6 终检与停止原因（final_check / stop_reason）的离线单测。

这一步改的是"账怎么记"，不是"判得准不准"，所以测试分两组：

    FinalCheckRulerTest   —— 唯一一把尺（utils.final_check）：三态判据与 v2.5 判卷逐条等价
                             （F1~F6），且判卷脚本 / 回放脚本确实**调用**它（F7~F8）
    StopReasonTest        —— 过程字段（nodes.stop_reason_of / final_check_node）：枚举互斥、
                             与终检结果**相互独立**（S1~S10）

关键约束（论文里要能自证的两条）：
    1) final_check_node **不回写 error_type**：系统终态必须保持独立，否则误判率被构造性抹成 0；
    2) `final_check.kind` 与 `process.stop_reason` 不能互相推导：
       "撞上限 + 终稿合格"（S9）必须能同时成立。

不调用真实 LLM、不联网、不写 data/。
运行方式：
    python -m unittest discover -s tests -v
    python tests/test_final_check.py
"""
import copy
import os
import sys
import unittest
from unittest import mock

import agents.nodes as nodes
from config import REPAIR_MAX_ROUNDS
from utils import final_check, FINAL_CHECK_RULER

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# 正文 > PASS_MIN_CHARS(120) 且不含可得性声明句
BODY = "细胞膜控制物质进出，细胞核储存遗传信息。" * 8
SOURCES = ["细胞结构 | https://a.com/1"]


def _ans(body: str = BODY, cite: bool = True, url: str = "https://a.com/1") -> str:
    """拼一份终稿：cite=False 模拟"正文够长、一个可核验 URL 都没写"。"""
    return body + (f"\n【来源】细胞结构 {url}" if cite else "")


class FinalCheckRulerTest(unittest.TestCase):
    """一把尺：三态 + 四类硬项 + requires_citation 开关。"""

    def test_f1_good_answer_passes(self):
        fc = final_check(_ans(), SOURCES, ["细胞膜"])
        self.assertEqual(fc["kind"], "pass")
        self.assertEqual(fc["why"], [])
        self.assertEqual(fc["gate"]["cited_count"], 1)
        self.assertTrue(fc["gate"]["len_ok"])
        self.assertFalse(fc["gate"]["truncated"])

    def test_f2_no_citation_degrades_only_when_required(self):
        # A2/B3 就属于这一类：不要求引用 → pass；否则 degraded（不再是"节点否决、判卷通过"）
        text = _ans(cite=False)
        self.assertEqual(final_check(text, SOURCES, ["细胞膜"], True)["kind"], "degraded")
        self.assertEqual(final_check(text, SOURCES, ["细胞膜"], False)["kind"], "pass")
        self.assertEqual(final_check(text, SOURCES, ["细胞膜"], True)["why"],
                         ["可读但无引用"])

    def test_f3_truncation_is_hard_reject(self):
        fc = final_check(_ans(BODY + "以及"), SOURCES, ["细胞膜"])
        self.assertEqual(fc["kind"], "rejected")
        self.assertIn("截断", fc["why"])

    def test_f4_missing_object_is_hard_reject(self):
        fc = final_check(_ans(), SOURCES, ["细胞膜", "线粒体"])
        self.assertEqual(fc["kind"], "rejected")
        self.assertEqual(fc["missing"], ["线粒体"])
        self.assertIn("缺必答对象:线粒体", fc["why"])

    def test_f5_substantive_vs_literal_two_rulers(self):
        # 判卷口径（实质覆盖）剔掉"资料未提供 Kafka"这类声明句；对照尺不剔。
        # 这正是回放里分"收严↓"与"硬项不符"的依据，两把尺必须由同一个函数给出。
        text = _ans(
            "RabbitMQ 在仲裁队列上有改进，吞吐受队列类型影响。" * 4
            + "但资料未提供Kafka的吞吐或基准测试数据，需补充证据后再作比较。")
        strict = final_check(text, SOURCES, ["Kafka", "RabbitMQ"], True, substantive=True)
        literal = final_check(text, SOURCES, ["Kafka", "RabbitMQ"], True, substantive=False)
        self.assertEqual(strict["kind"], "rejected")
        self.assertEqual(strict["missing"], ["Kafka"])
        self.assertEqual(literal["kind"], "pass")
        self.assertEqual(literal["missing"], [])

    def test_f6_ruler_is_versioned_and_self_describing(self):
        fc = final_check(_ans(), SOURCES, [])
        self.assertEqual(fc["ruler"], FINAL_CHECK_RULER)
        # 记录里要能直接读出"这一条是按什么口径判的"
        for key in ("kind", "why", "gate", "cover", "missing",
                    "substantive", "requires_citation"):
            self.assertIn(key, fc)
        self.assertTrue(fc["substantive"])


class JudgeSharesRulerTest(unittest.TestCase):
    """判卷 / 回放必须**调用**同一把尺，而不是各写一份靠人工同步（v2.6 的合并点）。"""

    def _cases(self):
        return [
            (_ans(), ["细胞膜"], True),
            (_ans(cite=False), ["细胞膜"], True),
            (_ans(cite=False), ["细胞膜"], False),
            (_ans(), ["细胞膜", "线粒体"], True),
            (_ans(BODY + "以及"), ["细胞膜"], True),
        ]

    def test_f7_judge_equals_ruler(self):
        import evaluate_answers as ev
        for text, required, needs_cite in self._cases():
            rec = {"result": text, "sources": SOURCES}
            task = {"required_objects": required, "requires_citation": needs_cite}
            want = final_check(text, SOURCES, required, needs_cite)
            got = ev.judge(rec, task)
            self.assertEqual(got["rubric"], want["kind"], (text[:12], required, needs_cite))
            # 判卷仍要给出依据，不能只剩一个标签
            self.assertEqual(sorted(got["why"]), sorted(want["why"]))
            self.assertEqual(got["comp"]["missing"], want["missing"])

    def test_f8_replay_equals_ruler_both_rulers(self):
        import replay_final_check as rp
        for text, required, needs_cite in self._cases():
            rec = {"result": text, "sources": SOURCES}
            task = {"required_objects": required, "requires_citation": needs_cite}
            for substantive in (True, False):
                got = rp.final_check(rec, task, substantive=substantive)
                want = final_check(text, SOURCES, required, needs_cite,
                                   substantive=substantive)
                self.assertEqual(got["rubric"], want["kind"])
                self.assertEqual(got["ruler"], FINAL_CHECK_RULER)
                # 回放专用字段仍在：成因分类要用两把尺各自的覆盖明细
                self.assertIn("hit", got["literal"])
                self.assertIn("hit", got["strict"])


def _proc_state(error_type: str, rounds=None, replan: int = 0,
                llm_fail: int = 0, result: str = "") -> dict:
    return {
        "topic": "生物细胞的结构",
        "result": result or _ans(),
        "sources": SOURCES,
        "error_type": error_type,
        "replan_count": replan,
        "llm_fail_count": llm_fail,
        "run_stats": {"repair": {"rounds": rounds or []}},
    }


class StopReasonTest(unittest.TestCase):
    """过程字段：枚举互斥、语义单一、与终检结果互不推导。"""

    def test_s1_pass(self):
        self.assertEqual(nodes.stop_reason_of(_proc_state("通过")), "pass")

    def test_s2_degraded(self):
        state = _proc_state("降级通过", rounds=[{"verdict": "降级通过",
                                                "decision_source": "llm"}])
        self.assertEqual(nodes.stop_reason_of(state), "degraded")

    def test_s3_round_limit(self):
        state = _proc_state("内容不合格", replan=REPAIR_MAX_ROUNDS)
        self.assertEqual(nodes.stop_reason_of(state), "round_limit")

    def test_s4_free_done_is_not_round_limit(self):
        # 自由反思跑完仍否决：撞不撞上限都不能记成 round_limit（那是另一种失败）
        rounds = [{"verdict": "内容不合格", "path": "free",
                   "decision_source": "free_reflection", "reason": "补检索成功，改判否决"}]
        state = _proc_state("内容不合格", rounds=rounds, replan=1)
        self.assertEqual(nodes.stop_reason_of(state), "free_done")

    def test_s5_free_infra(self):
        rounds = [{"verdict": "降级通过", "path": "free",
                   "decision_source": "free_reflection",
                   "reason": "自由反思 LLM 不可用，保留上一轮结果：timeout"}]
        state = _proc_state("降级通过", rounds=rounds, replan=1)
        self.assertEqual(nodes.stop_reason_of(state), "free_infra")

    def test_s6_llm_circuit_vs_rejected(self):
        self.assertEqual(nodes.stop_reason_of(_proc_state("系统繁忙", llm_fail=3)),
                         "llm_circuit")
        self.assertEqual(nodes.stop_reason_of(_proc_state("系统繁忙", llm_fail=1)),
                         "rejected")

    def test_s7_baseline_when_reflection_disabled(self):
        with mock.patch.object(nodes, "ENABLE_REFLECTION", False):
            self.assertEqual(nodes.stop_reason_of(_proc_state("通过")), "baseline")

    def test_s8_node_only_writes_run_stats(self):
        # 不许回写 error_type：系统终态必须独立于判卷，否则误判率会被抹成 0
        state = _proc_state("内容不合格", replan=REPAIR_MAX_ROUNDS)
        before = copy.deepcopy(state)
        with mock.patch.object(nodes, "REQUIRED_OBJECTS", ["细胞膜"]), \
                mock.patch.object(nodes, "REQUIRES_CITATION", True):
            out = nodes.final_check_node(state)
        self.assertEqual(set(out), {"run_stats"})
        self.assertEqual(state, before)                      # 输入 state 未被就地改写
        self.assertEqual(out["run_stats"]["final_check"]["kind"], "pass")
        self.assertEqual(out["run_stats"]["process"]["stop_reason"], "round_limit")

    def test_s9_kind_and_stop_reason_are_independent(self):
        # 撞上限 + 终稿合格：两个字段必须能同时成立（合并成一个字段就丢这一格）
        state = _proc_state("内容不合格", replan=REPAIR_MAX_ROUNDS)
        with mock.patch.object(nodes, "REQUIRED_OBJECTS", ["细胞膜"]), \
                mock.patch.object(nodes, "REQUIRES_CITATION", True):
            out = nodes.final_check_node(state)["run_stats"]
        self.assertTrue(out["process"]["hit_limit"])
        self.assertEqual(out["final_check"]["kind"], "pass")
        # 反方向：判定通过、但终稿其实不合格（截断）—— 同样必须能同时成立
        state2 = _proc_state("通过", result=BODY + "以及")
        with mock.patch.object(nodes, "REQUIRED_OBJECTS", ["细胞膜"]):
            out2 = nodes.final_check_node(state2)["run_stats"]
        self.assertEqual(out2["process"]["stop_reason"], "pass")
        self.assertEqual(out2["final_check"]["kind"], "rejected")

    def test_s10_requires_citation_reaches_final_check(self):
        # 注入 "0" 的题（A2/B3）不得被终检判 degraded —— 曾是"假错位"的来源
        state = _proc_state("通过", result=BODY)
        with mock.patch.object(nodes, "REQUIRED_OBJECTS", ["细胞膜"]), \
                mock.patch.object(nodes, "REQUIRES_CITATION", False):
            out = nodes.final_check_node(state)["run_stats"]
        self.assertEqual(out["final_check"]["kind"], "pass")
        self.assertFalse(out["final_check"]["requires_citation"])
        with mock.patch.object(nodes, "REQUIRES_CITATION", True):
            out2 = nodes.final_check_node(state)["run_stats"]
        self.assertEqual(out2["final_check"]["kind"], "degraded")


if __name__ == "__main__":
    unittest.main(verbosity=2)
