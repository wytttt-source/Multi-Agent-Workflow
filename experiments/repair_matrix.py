# -*- coding: utf-8 -*-
"""修复路径对照执行器（默认 5 臂 × 任务集；v2.6 主结果 46 格）。

用法：
    python experiments/repair_matrix.py --dry-run                # 只打印将执行的命令（默认 20 题 × 5 臂 = 100 条）
    python experiments/repair_matrix.py --arms H                 # 只跑 hybrid 臂（预跑筛题）
    python experiments/repair_matrix.py --tasks D1,D2,D3         # 只跑指定任务（v2.5 的 D 组专测 rewrite）
    python experiments/repair_matrix.py --arms F,R --skip-existing
    python experiments/repair_matrix.py --out-dir data/runs_v5 --arms H,H0
                                                                 # v2.6：rewrite 消融（H 开 / H0 关，同批跑）
    python experiments/repair_matrix.py --out-dir data/runs_v6 --arms B0,F,R,H --tasks X1,X2,X3
                                                                 # v2.7：X 组按"证据级冲突"重跑（12 格）
    python experiments/repair_matrix.py --timeout 1200

四臂只靠环境变量区分（代码零改动），因此"同一份代码跑出四臂"可复现：
    B0  ENABLE_REFLECTION=0        无反思基线（判据直接判通过，缺陷不会被修）
    F   REPAIR_POLICY=fixed        固定类型映射：只按错误类型修，永不换检索式重写
    R   REPAIR_POLICY=free         自由反思：一律补检索+重写，不做定向修复
    H   REPAIR_POLICY=hybrid       本文方法：有确定性依据走定向，判断不清走自由反思

除臂开关外，每个任务还会注入三项**任务级**变量（各臂完全一致，比较才公平）：
    INJECT_FAULT     首轮受控缺陷（none/short/no_cite/truncate/one_side/conflict），只作用于第 0 轮
                     conflict 是 X 组用：v2.7 起改为**检索层**注入两条"同指标结论相反"的资料
                     （agents/nodes._conflict_evidence_items，provider=injected，URL 用
                     bench.example.com），答案一个字不改；判定入口是 utils.evidence_conflict
                     的比较句极性检测，run_stats 记 conflict:evidence_pair 与
                     conflict_evidence{a,b,metric,titles,urls}；
    REQUIRED_OBJECTS tasks_repair.json 的 required_objects —— 判定与判卷共用的必答对象，
                     覆盖率终判因此看"答案有没有讲到"，而不是"子任务串能不能在证据里逐字命中"
    REQUIRES_CITATION tasks_repair.json 的 requires_citation（v2.6）—— 终检与判卷共用的
                     "该题要不要可核验引用"。A2/B3 声明为 false，注入 "0"；其余任务注入 "1"。
                     不注入就会"节点判 degraded、判卷判 pass"，凭空多出一格假错位。

结果写入 data/runs_v5/P-<臂>/（v2.6 起的新口径目录；**不写 v2 的 data/runs_v2/**，
v2.4 及更早的 48 份记录已归档到 data/runs_v3_pre_v25/，v2.5 的 68 份留在 data/runs_v4/，
判定口径变了不可混表），
汇总表用 `python experiments/evaluate_answers.py --dir data/runs_v5 --out docs/修复路径对照_v2.6.md` 生成。
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_DIR = os.path.join(ROOT, "data", "runs_v5")
TASKS_PATH = os.path.join(ROOT, "experiments", "tasks_repair.json")

# 基线环境：v2.6 的新记录一律进 data/runs_v5；温度归零，避免抖动影响"路径选择"这一被解释变量
BASE_ENV = {
    "RUN_RECORD_DIR": os.path.join("data", "runs_v5"),
    "LLM_TEMPERATURE": "0",
    "REPAIR_MAX_ROUNDS": "3",
}

ARMS = {
    "B0": {"ENABLE_REFLECTION": "0", "REPAIR_POLICY": "hybrid"},
    "F": {"REPAIR_POLICY": "fixed"},
    "R": {"REPAIR_POLICY": "free"},
    "H": {"REPAIR_POLICY": "hybrid"},
    # v2.6 消融臂：H 关掉 rewrite 路径 = 回到 v2.4 的 R2→local。
    # 与 H 必须**同批**跑（同一天、同一批检索缓存/模型版本），否则两列之差无法只归因于这一个开关。
    "H0": {"REPAIR_POLICY": "hybrid", "ENABLE_REWRITE_PATH": "0"},
}
ARM_DESC = {
    "B0": "无反思基线",
    "F": "固定类型修复",
    "R": "自由反思",
    "H": "混合（本文）",
    "H0": "混合·关 rewrite",
}


def load_tasks() -> list:
    with open(TASKS_PATH, encoding="utf-8") as f:
        return json.load(f)["tasks"]


def _record_for(out_dir: str, group: str, topic: str) -> dict:
    """按主题精确匹配取该组最新一份记录（文件名排序不可靠：中文主题与运行顺序无关）。"""
    files = glob.glob(os.path.join(out_dir, group, "*.json"))
    best, best_ts = {}, ""
    for path in files:
        try:
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if rec.get("topic") != topic:
            continue
        if (rec.get("ts") or "") >= best_ts:
            best, best_ts = rec, rec.get("ts") or ""
    return best


def _plan(arms: list, tasks: list) -> list:
    return [(arm, task) for task in tasks for arm in arms]


def run_one(arm: str, task: dict, out_dir: str = None, timeout: int = 1200,
            dry_run: bool = False) -> bool:
    group = f"P-{arm}"
    out_dir = out_dir or RUN_DIR
    env_over = {**ARMS[arm], "INJECT_FAULT": task["inject"],
                # v2.4：判定用与判卷同源的必答对象，覆盖率终判才不会被"子任务串匹配"污染
                "REQUIRED_OBJECTS": ",".join(task.get("required_objects") or []),
                # v2.6：终检也要知道"该题要不要可核验引用"。判卷读任务集的 requires_citation，
                # 节点侧若恒为默认 True，A2/B3（requires_citation=false）就会被节点判 degraded、
                # 被判卷判 pass，凭空多出一格"假错位"。用 "0" 而不是 False：config._flag 只认
                # "0/false/no/off/空" 为关闭。
                "REQUIRES_CITATION": "1" if task.get("requires_citation", True) else "0"}
    # v2.6：任务级 env 覆盖（任务集里写 "env": {...} 才生效；没写 = 与之前逐字一致）。
    # 为什么要这一层：冲突组要靠"这道题自己"触发判定链（例如让裁判真看到互相打架的来源），
    # 触发条件写进题面就够了 —— 一旦改成全局开关（DISABLE_CONTENT_GATE 等），
    # 所有历史记录的口径都跟着变，A/B 就不再是同一把尺。放在最外层合并 = 题目说了算，
    # 且 --dry-run 会把它打印出来，能当场核对这道题到底带了哪些变量。
    env_over.update({str(k): str(v) for k, v in (task.get("env") or {}).items()})
    cmd = [sys.executable, "main.py", task["topic"]]
    print(f"\n[RUN] {group} | {task['id']} | {task['topic']}")
    print("      env: " + " ".join(f"{k}={v}" for k, v in env_over.items()))
    if dry_run:
        print(f"      cmd: {' '.join(cmd)}")
        return True

    env = {**os.environ, **BASE_ENV, **env_over, "EXP_GROUP": group,
           # 记录目录跟着 --out-dir 走，不能再用 BASE_ENV 里写死的 runs_v4
           "RUN_RECORD_DIR": os.path.relpath(out_dir, ROOT)}
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace",
                          timeout=timeout)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f"      [失败] returncode={proc.returncode}，stderr 末尾：")
        print("      " + (proc.stderr or "")[-800:].replace("\n", "\n      "))
        return False

    rec = _record_for(out_dir, group, task["topic"])
    refl = rec.get("reflection") or {}
    repair = rec.get("repair") or {}
    # v2.6：终检（结果）与停止原因（过程）分开打印 —— 两个字段互不推导，现场就要能看见
    fc = rec.get("final_check") or {}
    proc_info = rec.get("process") or {}
    # 打印「判定/路径」链路与运行时注入标记：
    # 注入失败（任务写着 truncate 但没真注入）在跑的时候就该看见，而不是事后对表才发现
    rounds = repair.get("rounds") or []
    chain = " → ".join(
        f"{x.get('verdict')}{('/' + x['path']) if x.get('path') else ''}" for x in rounds) or "-"
    print(f"      [完成] {elapsed:.1f}s | outcome={repair.get('outcome')} | {chain} "
          f"| 注入={rec.get('injected')} | replan={rec.get('replan_count')} "
          f"| llm_calls={refl.get('llm_calls')}")
    # v2.7：修复时到底换成了什么检索词，必须在跑的时候就打印（论文要引，事后翻日志太慢）
    sq = rec.get("search") or {}
    retry_queries = [q.get("retry_query") for q in (sq.get("per_query") or [])
                     if q.get("retry_query")]
    if sq.get("retry_query"):
        retry_queries.append(sq["retry_query"])
    if retry_queries:
        print("      [换式] " + "；".join(dict.fromkeys(retry_queries)))
    # 终检与停止原因分两行打印：一眼能看出"终稿过没过"和"是不是撞上限收场"
    print(f"      [终检] kind={fc.get('kind')} why={fc.get('why')} "
          f"正文={fc.get('body_chars')}字 引用={fc.get('cited_count')} "
          f"要求引用={fc.get('requires_citation')}")
    print(f"      [过程] stop_reason={proc_info.get('stop_reason')} "
          f"hit_limit={proc_info.get('hit_limit')} "
          f"round={proc_info.get('replan_count')}/{proc_info.get('repair_max_rounds')}")
    return True


def _select(ids: str, tasks: list) -> list:
    wanted = [x.strip().upper() for x in (ids or "").split(",") if x.strip()]
    if not wanted:
        return tasks
    picked = [t for t in tasks if t["id"].upper() in wanted]
    missing = sorted(set(wanted) - {t["id"].upper() for t in picked})
    if missing:
        print(f"[警告] 任务集里没有这些编号：{', '.join(missing)}")
    return picked


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="修复路径对照执行器（v2.6 主结果：A~D 17 题 × H/H0 + X 3 题 × 4 臂）")
    parser.add_argument("--arms", default=",".join(ARMS),
                        help="逗号分隔，默认 B0,F,R,H,H0")
    parser.add_argument("--tasks", default="", help="逗号分隔任务编号，如 A1,B2,X3；留空=任务集全部（v2.6 含 X1~X3，共 20 条）")
    parser.add_argument("--timeout", type=int, default=1200, help="单次运行超时（秒）")
    parser.add_argument("--dry-run", action="store_true", help="只打印将执行的命令")
    parser.add_argument("--skip-existing", action="store_true",
                        help="该臂该题已有记录则跳过（重跑前先删旧记录，避免混入两次结果）")
    parser.add_argument("--out-dir", default=RUN_DIR,
                        help="记录根目录（默认 data/runs_v5；v2.5 对照用 --out-dir data/runs_v4）")
    args = parser.parse_args(argv)

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        parser.error(f"未知臂：{', '.join(unknown)}（可选 {','.join(ARMS)}）")
    tasks = _select(args.tasks, load_tasks())
    plan = _plan(arms, tasks)

    print(f"[计划] {len(tasks)} 任务 × {len(arms)} 臂 = {len(plan)} 次运行")
    print(f"[记录] {os.path.relpath(out_dir, ROOT)}/P-<臂>/   "
          f"温度={BASE_ENV['LLM_TEMPERATURE']} 轮次上限={BASE_ENV['REPAIR_MAX_ROUNDS']}")
    for arm in arms:
        print(f"        {arm:<3} {ARM_DESC[arm]:<10} {ARMS[arm]}")

    ok = skipped = 0
    for arm, task in plan:
        if args.skip_existing and not args.dry_run and \
                _record_for(out_dir, f"P-{arm}", task["topic"]):
            print(f"[SKIP] P-{arm} | {task['id']} 已有记录")
            skipped += 1
            continue
        try:
            ok += 1 if run_one(arm, task, out_dir=out_dir, timeout=args.timeout,
                               dry_run=args.dry_run) else 0
        except subprocess.TimeoutExpired:
            print(f"      [超时] 超过 {args.timeout}s，跳过")

    if args.dry_run:
        print(f"\n[干跑] 共 {len(plan)} 条命令，未执行。去掉 --dry-run 即开始跑。")
    else:
        print(f"\n[汇总] 成功 {ok} / 计划 {len(plan)}，跳过 {skipped}")
        print(f"       下一步：python experiments/evaluate_answers.py --dir "
              f"{os.path.relpath(out_dir, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
