"""SO-101 机械臂适配层。

把“业务动作”（回零/抓取/放置）与“具体驱动”解耦：
- SimArm: 纯内存仿真，任何机器可跑（默认）。
- So101LeRobotArm: 真机占位，按 LeRobot SO-101 API 接入（需要 lerobot + 硬件）。

这样 NexusAI 的 Graph/Job 不需要改动，只换适配器即可从仿真切到真机。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import time


@dataclass
class Pose:
    """一个命名位姿（关节角度，弧度/归一化均可；此处用归一化 0-1 便于仿真）。"""
    name: str
    joints: List[float]
    gripper: float  # 0=闭合, 1=张开


# SO-101 follower 6 关节：shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
HOME = Pose("home", [0.0, -0.3, 0.6, 0.5, 0.0, 0.0], gripper=1.0)
PICK_APPROACH = Pose("pick_approach", [0.25, 0.1, 0.4, 0.2, 0.0, 0.0], gripper=1.0)
PICK = Pose("pick", [0.25, 0.25, 0.35, 0.1, 0.0, 0.0], gripper=1.0)
GRASP = Pose("grasp", [0.25, 0.25, 0.35, 0.1, 0.0, 0.0], gripper=0.15)
PLACE_APPROACH = Pose("place_approach", [-0.25, 0.1, 0.4, 0.2, 0.0, 0.0], gripper=0.15)
PLACE = Pose("place", [-0.25, 0.25, 0.35, 0.1, 0.0, 0.0], gripper=0.15)
RELEASE = Pose("release", [-0.25, 0.25, 0.35, 0.1, 0.0, 0.0], gripper=1.0)
SAFE = Pose("safe", [0.0, -0.2, 0.5, 0.4, 0.0, 0.0], gripper=1.0)


class SimArm:
    """仿真机械臂：记录动作轨迹，不驱动硬件。"""

    name = "sim-so101"

    def __init__(self) -> None:
        self.pose = HOME.name
        self.gripper = HOME.gripper
        self.holding: Optional[str] = None
        self.log: List[Dict[str, Any]] = []
        self.connected = True

    def connect(self) -> None:
        self.connected = True
        self._record("connect", ok=True)

    def disconnect(self) -> None:
        self._record("disconnect", ok=True)
        self.connected = False

    def move_to(self, pose: Pose, *, dwell: float = 0.0) -> Dict[str, Any]:
        if not self.connected:
            raise RuntimeError("arm not connected")
        if dwell:
            time.sleep(min(dwell, 0.01))  # 仿真里不真的等
        self.pose = pose.name
        self.gripper = pose.gripper
        event = self._record("move_to", pose=pose.name, gripper=pose.gripper)
        return event

    def grasp(self, part_id: str) -> Dict[str, Any]:
        self.holding = part_id
        return self._record("grasp", part_id=part_id, holding=self.holding)

    def release(self) -> Dict[str, Any]:
        released = self.holding
        self.holding = None
        return self._record("release", released=released, holding=None)

    def state(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "pose": self.pose,
            "gripper": self.gripper,
            "holding": self.holding,
            "moves": len([x for x in self.log if x["action"] == "move_to"]),
        }

    def _record(self, action: str, **detail: Any) -> Dict[str, Any]:
        event = {"action": action, **detail}
        self.log.append(event)
        return event


class So101LeRobotArm:
    """SO-101 真机适配器（LeRobot）。

    需要：pip install lerobot，并完成 SO-101 校准。
    本类只做最小封装；真实位姿应替换为你标定后的关节角度。

    参考：https://huggingface.co/docs/lerobot/so101
    """

    name = "so101-lerobot"

    def __init__(self, port: str, robot_id: str = "so101_follower",
                 camera_index: Optional[int] = None) -> None:
        self.port = port
        self.robot_id = robot_id
        self.camera_index = camera_index
        self.robot = None
        self._holding: Optional[str] = None

    def connect(self) -> None:
        # 延迟导入，保证仿真环境不依赖 lerobot
        from lerobot.common.robot_devices.robots.utils import make_robot_from_config  # type: ignore
        # 实际使用时按 lerobot 版本选择正确的 config / factory API。
        # 这里给出占位结构：用户应按本机 lerobot 版本替换为官方示例的构造方式。
        raise NotImplementedError(
            "请按本机 lerobot 版本接入：创建 SO101 follower 配置并 connect()。"
            "参考 https://huggingface.co/docs/lerobot/so101 ，"
            "接通后把 move_to() 映射为 robot.send_action(关节角度字典)。"
        )

    def disconnect(self) -> None:
        if self.robot is not None and hasattr(self.robot, "disconnect"):
            self.robot.disconnect()

    def move_to(self, pose: Pose, *, dwell: float = 0.2) -> Dict[str, Any]:
        """把命名位姿映射为 SO-101 关节动作。

        真机接入时，把 pose.joints 映射为 lerobot 的 action dict，例如：
            action = {
                "shoulder_pan.pos": ..., "shoulder_lift.pos": ...,
                "elbow_flex.pos": ..., "wrist_flex.pos": ...,
                "wrist_roll.pos": ..., "gripper.pos": pose.gripper,
            }
            self.robot.send_action(action)
        """
        raise NotImplementedError("接入 lerobot 后在此发送关节角度")
        # time.sleep(dwell)
        # return {"action": "move_to", "pose": pose.name}

    def grasp(self, part_id: str) -> Dict[str, Any]:
        self._holding = part_id
        return {"action": "grasp", "part_id": part_id}

    def release(self) -> Dict[str, Any]:
        released = self._holding
        self._holding = None
        return {"action": "release", "released": released}

    def state(self) -> Dict[str, Any]:
        return {"name": self.name, "port": self.port, "holding": self._holding}
