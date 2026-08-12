"""
Agent工具集
- parse_log: 日志解析（正则+模板提取设备型号/告警码/时间戳/症状）
- validate_params: 参数校验（检查方案是否含可执行步骤）
- generate_command: 根据方案生成配置/查看命令
"""
import re
from langchain.tools import tool
from pydantic import BaseModel, Field

# ============ 日志解析 ============

MODEL_PATTERNS = [
    re.compile(r"(ZXR10[\s_-]?\d{3,4}[A-Za-z]*)", re.IGNORECASE),
    re.compile(r"(Quidway[\s_-]?[A-Z]?\d{3,4}[A-Za-z-]*)", re.IGNORECASE),
    re.compile(r"\b(S\d{4}[A-Za-z-]*)\b"),
    re.compile(r"\b(NE\d{2,4}[A-Za-z]*)\b"),
    re.compile(r"\b(AR\d{2,4}[A-Za-z-]*)\b"),
    re.compile(r"\b(ZXG10[\s_-]?[A-Za-z0-9-]+)\b", re.IGNORECASE),
]
ALARM_PATTERN = re.compile(r"(?:ERR|ALM|ALARM)[-_]?0x[0-9A-Fa-f]+", re.IGNORECASE)
TIMESTAMP_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}[\sT]\d{2}:\d{2}:\d{2}")

# 症状关键词模板
SYMPTOM_TEMPLATES = [
    (["cpu", "cpu占用", "cpu usage"], "CPU占用过高"),
    (["memory", "内存", "oom", "out of memory"], "内存不足"),
    (["interface", "端口", "接口", "link", "down"], "接口/链路Down"),
    (["vlan"], "VLAN配置异常"),
    (["ospf"], "OSPF邻居异常"),
    (["bgp"], "BGP邻居异常"),
    (["stp", "生成树"], "STP拓扑异常"),
    (["acl"], "ACL访问控制异常"),
    (["ping", "丢包", "timeout", "超时"], "网络连通性问题/丢包"),
    (["power", "电源", "fan", "风扇", "temperature", "温度"], "硬件/环境告警"),
    (["reboot", "重启", "crash", "崩溃"], "设备异常重启"),
    (["config", "配置丢失", "configuration"], "配置丢失/异常"),
]


@tool
def parse_log(log_text: str) -> dict:
    """解析设备日志，提取设备型号、告警码、时间戳和故障症状。
    输入：原始日志文本。
    输出：包含 device_model, alarm_code, timestamp, symptom 的字典。
    """
    result = {
        "device_model": None,
        "alarm_code": None,
        "timestamp": None,
        "symptom": None,
        "raw_excerpt": log_text[:500],
    }

    # 设备型号
    for pat in MODEL_PATTERNS:
        m = pat.search(log_text)
        if m:
            result["device_model"] = m.group(1).upper().replace(" ", "")
            break

    # 告警码
    m = ALARM_PATTERN.search(log_text)
    if m:
        result["alarm_code"] = m.group(0).upper()

    # 时间戳
    m = TIMESTAMP_PATTERN.search(log_text)
    if m:
        result["timestamp"] = m.group(0)

    # 症状匹配
    log_lower = log_text.lower()
    for keywords, symptom in SYMPTOM_TEMPLATES:
        if any(kw in log_lower for kw in keywords):
            result["symptom"] = symptom
            break

    return result


# ============ 参数校验 ============

class ValidateInput(BaseModel):
    device_model: str = Field(description="设备型号，如 S5700")
    alarm_code: str = Field(default="", description="告警码，如 ALM_0x0001")
    solution: str = Field(description="待校验的处置方案文本")


@tool(args_schema=ValidateInput)
def validate_params(device_model: str, solution: str, alarm_code: str = "") -> dict:
    """校验处置方案的完整性和可执行性。
    检查：设备型号是否非空、方案是否包含具体步骤关键词、是否有配置命令。
    输入：device_model 设备型号, solution 处置方案, alarm_code 告警码（可选）。
    输出：{valid: bool, issues: list, score: int}
    """
    issues = []
    score = 0

    if not device_model or device_model == "unknown":
        issues.append("缺少设备型号，方案可能不适用于具体设备")
    else:
        score += 20

    # 检查步骤关键词
    step_keywords = ["步骤", "1.", "2.", "3.", "第一步", "执行", "配置", "输入", "运行"]
    has_steps = any(kw in solution for kw in step_keywords)
    if not has_steps:
        issues.append("方案缺少具体操作步骤")
    else:
        score += 30

    # 检查是否包含命令
    cmd_keywords = ["display", "show", "system-view", "configure", "interface",
                    "ping", "reboot", "undo", "set", "vlan", "acl"]
    has_cmds = any(kw in solution.lower() for kw in cmd_keywords)
    if not has_cmds:
        issues.append("方案未包含具体配置/查看命令")
    else:
        score += 25

    # 检查方案长度
    if len(solution) < 50:
        issues.append("方案内容过于简短，可能不够完整")
    else:
        score += 15

    # 检查是否有验证步骤
    verify_keywords = ["验证", "确认", "检查", "查看", "verify", "check"]
    if any(kw in solution for kw in verify_keywords):
        score += 10
    else:
        issues.append("建议添加验证步骤确认故障已恢复")

    return {
        "valid": score >= 60 and len(issues) <= 1,
        "issues": issues,
        "score": score,
    }


# ============ 命令生成 ============

class CommandInput(BaseModel):
    action: str = Field(description="操作类型：view(查看) / config(配置) / reboot(重启) / diagnose(诊断)")
    device_model: str = Field(description="设备型号")
    target: str = Field(default="", description="操作目标，如 interface GigabitEthernet0/0/1, alarm, cpu")


@tool(args_schema=CommandInput)
def generate_command(action: str, device_model: str, target: str = "") -> str:
    """根据操作类型和设备型号生成对应命令（华为VRP / 中兴ZXROS风格）。
    输入：action 操作类型(view/config/reboot/diagnose), device_model 设备型号, target 操作目标。
    输出：命令字符串。
    """
    model_upper = device_model.upper().replace("-", "").replace("_", "").replace(" ", "")
    is_zte = "ZXR" in model_upper or "ZXG" in model_upper

    if is_zte:
        # 中兴 ZXROS
        commands = {
            "view": {
                "alarm": "show alarm",
                "cpu": "show cpu",
                "memory": "show memory",
                "interface": f"show interface {target}" if target else "show interface",
                "log": "show logging",
                "version": "show version",
                "config": "show running-config",
                "vlan": "show vlan",
                "acl": "show access-list",
                "ospf": "show ip ospf neighbor",
                "bgp": "show ip bgp summary",
                "route": "show ip route",
                "": "show running-config",
            },
            "diagnose": {
                "ping": f"ping {target}" if target else "ping <目标IP>",
                "tracert": f"traceroute {target}" if target else "traceroute <目标IP>",
                "": "show diagnostic",
            },
            "config": {
                "vlan": "configure terminal",
                "interface": f"configure terminal\ninterface {target}" if target else "configure terminal",
                "acl": "configure terminal",
                "": "configure terminal",
            },
            "reboot": {
                "": "reload",
            },
        }
    else:
        # 华为 VRP
        commands = {
            "view": {
                "alarm": "display alarm active",
                "cpu": "display cpu-usage",
                "memory": "display memory-usage",
                "interface": f"display interface {target}" if target else "display interface",
                "log": "display logbuffer",
                "version": "display version",
                "config": "display current-configuration",
                "vlan": "display vlan",
                "acl": "display acl all",
                "ospf": "display ospf peer",
                "bgp": "display bgp peer",
                "route": "display ip routing-table",
                "": "display current-configuration",
            },
            "diagnose": {
                "ping": f"ping {target}" if target else "ping <目标IP>",
                "tracert": f"tracert {target}" if target else "tracert <目标IP>",
                "": "display diagnostic-information",
            },
            "config": {
                "vlan": "system-view",
                "interface": f"system-view\ninterface {target}" if target else "system-view",
                "acl": "system-view",
                "": "system-view",
            },
            "reboot": {
                "": "reboot",
            },
        }

    action_cmds = commands.get(action, commands["view"])
    target_lower = target.lower()
    # 精确匹配target关键词
    for key in sorted(action_cmds.keys(), key=len, reverse=True):
        if key and key in target_lower:
            return action_cmds[key]
    return action_cmds.get("", "请指定具体操作目标")


# 工具列表（供Agent使用）
TOOL_LIST = [parse_log, validate_params, generate_command]
