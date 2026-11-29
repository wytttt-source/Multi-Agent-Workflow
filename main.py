#程序入口组装图并运行
import os
import sys
import time

from langgraph.graph import StateGraph, END
from config import State, ENABLE_RUN_ARCHIVE, EXP_GROUP, REPAIR_MAX_ROUNDS, RUN_RECORD_DIR
from agents.nodes import (planner_node, executor_node, reflection_node,
                          free_reflection_node, final_check_node)
from utils import reset_llm_calls

# ================= 6. 路由函数 =================
# v2.3：判定层（nodes._decide_next）已经把"走哪条修复路径"算好并写进 state.repair_path，
# 路由只做查表。这样三条路径的差异是显式配置（REPAIR_POLICY），而不是靠 error_type 猜。
_PATH_EDGE = {"free": "free_reflection", "global": "replan_global",
              "local": "replan_local",
              # v2.5：rewrite 不是新节点，而是在 executor 里"跳过检索、用已有证据重写"，
              # 所以直接回 executor 走一轮（executor 读 repair_path 决定要不要检索）
              "rewrite": "executor"}


def route_after_reflection(state: State):
    if state["error_type"] in ("通过", "降级通过"):
        return "end"
    if state["error_type"] == "系统繁忙":
        if state.get("llm_fail_count", 0) >= 3:
            print("  -> LLM 连续故障达 3 次，强制结束")
            return "end"
        print("  -> LLM 系统繁忙，触发【局部】重试")
        return "replan_local"
    if state["replan_count"] >= REPAIR_MAX_ROUNDS:
        print(f"  -> 达到最大修复轮次（{REPAIR_MAX_ROUNDS}），强制结束。")
        return "end"
    path = state.get("repair_path") or ""
    if path in _PATH_EDGE:
        return _PATH_EDGE[path]
    # 兼容：没有 repair_path 的旧记录/旧调用（E1 基线直接判通过，不会走到这里）
    if state["error_type"] == "证据不足":
        return "free_reflection"
    if state.get("replan_scope") == "全局":
        return "replan_global"
    return "replan_local"

# ================= 7. 组装状态图 =================
workflow = StateGraph(State)
workflow.add_node("planner", planner_node)
workflow.add_node("executor", executor_node)
workflow.add_node("reflection", reflection_node)
workflow.add_node("free_reflection", free_reflection_node)
# v2.6：终检节点是所有出口的唯一收口（含基线不判的情况），它只记账、不改判定
workflow.add_node("final_check", final_check_node)

workflow.set_entry_point("planner")
workflow.add_edge("planner", "executor")
workflow.add_edge("executor", "reflection")

workflow.add_conditional_edges(
    "reflection",
    route_after_reflection,
    {
        # v2.6：原来这里直接 END；现在一律先过终检，四条出口才能用同一把尺记账
        "end": "final_check",
        "free_reflection": "free_reflection",
        "replan_global": "planner",
        "replan_local": "executor",
        # rewrite 直接回 executor：同一个节点，靠 state.repair_path 区分是否检索
        "executor": "executor",
    },
)

# 自由反思是终态（唯一一次机会）：同样收口到终检，且**从这里没有回边**，
# 所以 R4_repeat / R6_conflict 落到 free 之后不可能再被送回 free（不会原地打转）。
workflow.add_edge("free_reflection", "final_check")
workflow.add_edge("final_check", END)
app = workflow.compile()

def _print_report(result: dict) -> None:
    print("\n" + "=" * 40)
    print("=== 最终执行结果 ===")
    print(result["result"])

    if result.get("sources"):
        print("\n=== 引用来源 ===")
        for s in result["sources"]:
            # rsplit：标题自身可能含 " | "，URL 永远在最后一个分隔符之后
            if " | " in s:
                title, url = s.rsplit(" | ", 1)
                print(f"- {title}\n  {url}")
            else:
                print(f"- {s}")

    if result.get("evidence"):
        print(f"\n=== 检索证据：{len(result['evidence'])} 条（原始响应见 data/search_cache/）===")
        for i, r in enumerate(result["evidence"], 1):
            score = r.get("rerank_score")
            score_text = f"rerank={score:.2f}" if isinstance(score, (int, float)) else "rerank=-"
            print(f"{i}. [{r.get('provider', '?')}/{score_text}] {r.get('title', '')[:50]}")
            print(f"   {r.get('url', '')}")

    if result.get("subtasks"):
        print(f"\n=== 子任务拆解 ===\n{result['subtasks']}")

    # 降级通过：回答可读但无外部证据支撑，不计入合格样本
    if result.get("error_type") == "降级通过":
        print("\n[注意] 反思判定为「降级通过」：回答可读但无外部证据支撑，"
              "不计入合格样本，详见 data/runs/*.json 的 reflection.verdict。")

    # 无证据兜底：保留原有提示（与上面的降级通过不冲突，二者可同时出现）
    if result.get("used_fallback"):
        print("\n[注意] 本次结果未获取到外部检索证据，基于模型内部知识生成。")

    print(f"\n总共进行了 {result['replan_count']} 次重规划")

    # v2.6：把终检（结果指标）与停止原因（过程指标）分开打印，二者互不推导
    stats = result.get("run_stats") or {}
    fc = stats.get("final_check") or {}
    proc = stats.get("process") or {}
    if fc:
        print(f"\n=== 终检（{fc.get('ruler', '?')}，只看终稿）：{fc.get('kind')} ===")
        print(f"    正文 {fc.get('body_chars')} 字 / 可核验引用 {fc.get('cited_count')} 条 / "
              f"截断 {'是' if fc.get('truncated') else '否'} / "
              f"要求引用 {'是' if fc.get('requires_citation') else '否'}")
        if fc.get("why"):
            print(f"    依据：{'；'.join(fc['why'])}")
    if proc:
        print(f"=== 过程（只看怎么停的）：{proc.get('stop_reason')} "
              f"（{proc.get('stop_label')}）===")
        print(f"    修复轮次 {proc.get('replan_count')}/{proc.get('repair_max_rounds')} / "
              f"撞上限 {'是' if proc.get('hit_limit') else '否'} / "
              f"末轮来源 {proc.get('last_decision_source') or '—'} / "
              f"末轮路径 {proc.get('last_round_path') or '—'}")

if __name__ == "__main__":
    print("=== 欢迎使用多智能体工作流系统 ===")
    if len(sys.argv) > 1:
        user_topic = " ".join(sys.argv[1:]).strip()
        print(f"检测到命令行主题：{user_topic}")
    else:
        user_topic = input("请输入你想检索并生成摘要的主题（例如：量子计算、大语言模型）：\n> ")
    if not user_topic.strip():
        user_topic = "LangGraph多智能体"
        print(f"检测到空输入，默认使用主题：{user_topic}")

    initial_state = {
        "topic": user_topic.strip(),
        "subtasks": [],
        "replan_count": 0,
        "reflection_history": [],
        "sources": [],
        "evidence": [],
        "run_stats": {},
        "used_fallback": False,
        "llm_fail_count": 0,
    }

    if ENABLE_RUN_ARCHIVE:
        # 全链路日志与结构化运行记录：以文本存档替代终端截图
        from run_store import run_log, save_run_record
        t0 = time.perf_counter()
        print(f"  -> [实验组] {EXP_GROUP}（记录写入 {RUN_RECORD_DIR}/{EXP_GROUP}/）")
        reset_llm_calls()   # P2-2：llm_calls 按"单次运行"计数
        with run_log(user_topic.strip()) as log_path:
            print(f"\n=== 开始运行工作流，当前主题：{user_topic} ===")
            result = app.invoke(initial_state)
            elapsed = time.perf_counter() - t0
            _print_report(result)
            save_run_record(user_topic.strip(), result, log_path, elapsed)
            print(f"  -> [日志] {os.path.relpath(log_path)}")
    else:
        print(f"\n=== 开始运行工作流，当前主题：{user_topic} ===")
        reset_llm_calls()
        result = app.invoke(initial_state)
        _print_report(result)