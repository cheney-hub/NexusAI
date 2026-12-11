r"""NexusAI + SO-101 桌面分拣上料（可离线仿真）。

真实需求：来料区有小零件时，机械臂抓取并放入成品托盘；无料待机；异常可恢复。
本脚本默认使用 SimArm 仿真，不需要任何硬件/外部依赖。

演示 NexusAI 的价值：
- Graph/Job 将 detect->plan->execute->verify 编排为可审计 DAG
- JsonCheckpointStore 为每件落盘，崩溃后 --resume 续跑（不重复已完成件）
- 适配器隔离：把 SimArm 换成 So101LeRobotArm 即可接真机（见 so101_adapter.py）

运行（仓库根目录）：
  python -B ./实践/pick_place_nexus.py --simulate --parts 3
  python -B ./实践/pick_place_nexus.py --simulate --parts 3 --crash-after 1
  python -B ./实践/pick_place_nexus.py --simulate --parts 3 --resume
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict

# 允许从仓库根目录直接运行本文件
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nexus import Contract, FieldSpec, FunctionInstr, Job, JsonCheckpointStore, Plan
from so101_adapter import (
    GRASP, HOME, PICK, PICK_APPROACH, PLACE, PLACE_APPROACH, RELEASE, SAFE, SimArm,
)


def build_part_job(arm: Any, *, fail_rate: float = 0.0, rng: random.Random) -> Job:
    """构建“处理单个零件”的 NexusAI Job。

    输入: {"part_id": str, "slot": int}
    输出: {"part_id": str, "slot": int, "status": str, "pose": str, "moves": int}
    """
    contract = Contract(
        "pick-place-part",
        inputs=[FieldSpec("part_id", "str"), FieldSpec("slot", "int")],
        outputs=[FieldSpec("part_id", "str"), FieldSpec("status", "str")],
    )

    def detect(value: Dict[str, Any]) -> Dict[str, Any]:
        # 真实系统：这里接 OpenCV/YOLO，返回像素/位姿与置信度
        confidence = round(0.92 - (value["slot"] * 0.01), 3)
        found = rng.random() >= fail_rate
        return {**value, "found": found, "confidence": confidence}

    def plan_motion(value: Dict[str, Any]) -> Dict[str, Any]:
        if not value["found"]:
            return {**value, "action": "skip", "reason": "no-part-detected"}
        # 真实系统：像素->机械臂基座坐标->逆运动学/waypoints
        return {
            **value,
            "action": "pick_place",
            "waypoints": [
                HOME.name, PICK_APPROACH.name, PICK.name, GRASP.name,
                PLACE_APPROACH.name, PLACE.name, RELEASE.name, SAFE.name,
            ],
        }

    def execute(value: Dict[str, Any]) -> Dict[str, Any]:
        if value["action"] != "pick_place":
            arm.move_to(SAFE)
            return {**value, "status": "skipped", "pose": arm.state()["pose"], "moves": arm.state()["moves"]}

        arm.move_to(HOME)
        arm.move_to(PICK_APPROACH)
        arm.move_to(PICK)
        arm.grasp(value["part_id"])
        arm.move_to(GRASP)
        arm.move_to(PLACE_APPROACH)
        arm.move_to(PLACE)
        arm.release()
        arm.move_to(RELEASE)
        arm.move_to(SAFE)
        return {**value, "status": "placed", "pose": arm.state()["pose"], "moves": arm.state()["moves"]}

    def verify(value: Dict[str, Any]) -> Dict[str, Any]:
        # 真实系统：二次拍照确认托盘槽位占用/夹爪空
        ok = value["status"] in ("placed", "skipped") and arm.state()["holding"] is None
        return {
            "part_id": value["part_id"],
            "slot": value["slot"],
            "status": value["status"],
            "verified": ok,
            "pose": value["pose"],
            "moves": value["moves"],
            "confidence": value.get("confidence"),
            "reason": value.get("reason"),
        }

    plan = Plan.sequence(
        "pick-place-part",
        [
            FunctionInstr(detect, name="detect"),
            FunctionInstr(plan_motion, name="plan_motion"),
            FunctionInstr(execute, name="execute"),
            FunctionInstr(verify, name="verify"),
        ],
        contract=contract,
    )
    return Job("pick-place-part", contract, plan=plan)


def load_summary(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"completed": [], "failed": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_summary(path: Path, summary: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NexusAI + SO-101 分拣上料仿真")
    parser.add_argument("--parts", type=int, default=3, help="要处理的零件数量")
    parser.add_argument("--simulate", action="store_true", help="使用仿真机械臂（默认）")
    parser.add_argument("--resume", action="store_true", help="从 checkpoint/summary 续跑")
    parser.add_argument("--crash-after", type=int, default=None,
                        help="处理完 N 件后模拟崩溃（用于演示恢复）")
    parser.add_argument("--fail-rate", type=float, default=0.0, help="模拟检测失败概率 0-1")
    parser.add_argument("--seed", type=int, default=7, help="随机种子")
    parser.add_argument("--state-dir", default=str(Path(__file__).resolve().parent / "demo"),
                        help="checkpoint/汇总输出目录")
    args = parser.parse_args(argv)

    if args.parts < 1:
        print("error: --parts must be >= 1", file=sys.stderr)
        return 2

    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    summary_path = state_dir / "summary.json"
    ckpt_store = JsonCheckpointStore()
    rng = random.Random(args.seed)

    arm = SimArm()  # 真机：替换为 So101LeRobotArm(port="COMx")
    arm.connect()
    job = build_part_job(arm, fail_rate=args.fail_rate, rng=rng)

    summary = load_summary(summary_path) if args.resume else {"completed": [], "failed": []}
    done_ids = {item["part_id"] for item in summary["completed"]}

    print(f"[nexus] arm={arm.name} parts={args.parts} resume={args.resume} state_dir={state_dir}")
    for i in range(args.parts):
        part_id = f"part-{i + 1:03d}"
        slot = i % 2
        if args.resume and part_id in done_ids:
            print(f"[skip] {part_id} already completed (checkpoint)")
            continue

        ckpt_path = state_dir / f"{part_id}.json"
        # NexusAI Job checkpoint：保存本次执行状态；resume=True 时可从检查点恢复。
        # 只有该件自己的 checkpoint 存在时才 resume；否则正常执行并新建 checkpoint。
        resume_this = bool(args.resume and ckpt_path.exists())
        result = job.run(
            {"part_id": part_id, "slot": slot},
            checkpoint=str(ckpt_path),
            checkpoint_store=ckpt_store,
            resume=resume_this,
        )

        payload = result.value if isinstance(result.value, dict) else {"value": result.value}
        record = {"part_id": part_id, "ok": result.ok, **payload}
        (summary["completed"] if result.ok else summary["failed"]).append(record)
        save_summary(summary_path, summary)

        status = payload.get("status", "?")
        print(f"[done] {part_id} slot={slot} status={status} ok={result.ok} moves={payload.get('moves')}")

        if args.crash_after is not None and len(summary["completed"]) >= args.crash_after:
            save_summary(summary_path, summary)
            print(f"[crash] simulated crash after {len(summary['completed'])} completed part(s). "
                  f"Re-run with --resume to continue.")
            return 3

    print("[summary] " + json.dumps({
        "completed": len(summary["completed"]),
        "failed": len(summary["failed"]),
        "arm_moves": arm.state()["moves"],
        "holding": arm.state()["holding"],
        "summary_file": str(summary_path),
    }, ensure_ascii=False))
    arm.disconnect()
    return 0 if not summary["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
