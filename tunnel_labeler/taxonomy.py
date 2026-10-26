"""Traffic taxonomy and auditable Qwen decisions, without detector priors."""
from __future__ import annotations

import json
import re
from typing import Any


VERSION = "qwen_verify_classify_8class_temporal_v5"
# Explicit legacy taxonomy: old class-review runs retain their broad van rule.
BROAD_VAN_CLASSES = [
    {"id": 0, "name": "car", "definition": "轿车、SUV、普通家用MPV、掀背车与旅行车。"},
    {"id": 1, "name": "van", "definition": "微型面包车、厢式轻客、轻型客货厢式车，以及皮卡、轻型篷布小货车。皮卡/轻型篷布货车有独立货斗也归van。"},
    {"id": 2, "name": "truck", "definition": "独立硬质货厢货车、中重型货车、重型篷布货车、牵引车、罐车、自卸车；不包含皮卡和轻型篷布小货车。"},
    {"id": 3, "name": "bus", "definition": "中大型客车与长途大巴。"},
    {"id": 4, "name": "person", "definition": "行人，包括道路工作人员。"},
]
DEFAULT_CLASSES = [
    {"id": 0, "name": "bus", "definition": "中大型客车、城市公交车与长途大巴。"},
    {"id": 1, "name": "bicycle", "definition": "自行车本体，包括有人骑行的自行车；不包含骑行者人体。"},
    {"id": 2, "name": "car", "definition": "轿车、SUV、普通家用MPV、面包型小客车等小型乘用汽车；不包含以货斗或货厢载货的车辆。"},
    {"id": 3, "name": "motorcycle", "definition": "摩托车或机动踏板车本体；不包含骑行者人体。"},
    {"id": 4, "name": "person", "definition": "行人、站立或行走的人与道路工作人员；骑自行车或摩托车的人归rider。"},
    {"id": 5, "name": "rider", "definition": "骑自行车或摩托车的人体，包括骑乘者；以人体为框主体，车辆本体分别归bicycle或motorcycle。"},
    {"id": 6, "name": "train", "definition": "有轨列车、火车或有轨电车；不包含普通公路车辆。"},
    {"id": 7, "name": "truck", "definition": "载货汽车，包括皮卡、独立硬质货厢货车、轻型篷布货车、中重型货车、牵引车、罐车、自卸车。"},
]

# Retained from the successful later semantic-review workflow. No original
# detector category, detector confidence or previous answer is given to Qwen.
BROAD_VAN_PROMPT = """你在核对图片中央的单一交通目标。原始类别和其他模型判断均未提供。按以下本数据集定义判断：
car：轿车、SUV、普通家用MPV。
van：微型面包车、厢式轻客、轻型客货厢式车，以及皮卡、轻型篷布小货车。本数据集把皮卡和轻型篷布货车统一归van；即使驾驶室与货斗分离，也不要将这两种小型车辆归truck。
truck：独立硬质货厢货车、中重型货车、重型篷布货车、牵引车、罐车、自卸车。大货车有篷布仍归truck，不能把所有篷布车都归van。
bus：中大型客车、长途大巴。person：行人。
只看目标真实可见的结构。用驾驶室、车身形态、货斗/货厢区分；明暗、颜色、车身高或方本身不决定类别。车头很像面包车的小型篷布货车属于van，但带独立硬质箱体的货车仍属truck。无辨认依据时class为unknown，不要臆造。
只输出一个JSON对象，按以下顺序输出字段：class、body_type、readability、alternative、evidence。
class只能是car、van、truck、bus、person、unknown其中一个字符串；body_type用最接近的车型英文名称（例如sedan,suv,family_mpv,microvan,light_passenger_van,panel_van,pickup,light_tarp_truck,light_box_truck,heavy_box_truck,heavy_tarp_truck,semi_trailer,tanker,dump_truck,coach,medium_bus,person,unknown）；readability只能是clear、limited或unreadable；alternative为另一个难区分的类别或none，只写一个值；evidence用不超过14个英文单词描述可见依据。不要输出竖线分隔的多个值。"""


def validate_classes(class_specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not class_specs:
        raise ValueError("At least one class is required")
    definitions = {s["name"]: s["definition"] for s in BROAD_VAN_CLASSES + DEFAULT_CLASSES}
    result = []
    for index, spec in enumerate(class_specs):
        if not isinstance(spec, dict):
            raise ValueError("Each class must provide id, name and definition")
        identifier = spec.get("id", index)
        if isinstance(identifier, bool) or not isinstance(identifier, int) or identifier < 0:
            raise ValueError("Class IDs must be nonnegative integers")
        name = str(spec.get("name", "")).strip()
        if not name or name in ("unknown", "none") or any(c in name for c in "\n\r"):
            raise ValueError("Class names must be nonempty; unknown/none are reserved")
        definition = str(spec.get("definition", definitions.get(name, name))).strip()
        if not definition:
            raise ValueError(f"Missing semantic definition for {name}")
        result.append({**spec, "id": identifier, "name": name, "definition": definition})
    if len({s["id"] for s in result}) != len(result):
        raise ValueError("Class IDs must be unique")
    if len({s["name"] for s in result}) != len(result):
        raise ValueError("Class names must be unique")
    if {s["id"] for s in result} != set(range(len(result))):
        raise ValueError("YOLO class IDs must be contiguous from 0")
    return sorted(result, key=lambda s: s["id"])


def uses_default_semantics(class_specs: list[dict[str, Any]]) -> bool:
    """Changing names, IDs or definitions creates an explicit custom prompt."""
    return all(
        {key: value.get(key) for key in ("id", "name", "definition")} == default
        for value, default in zip(class_specs, DEFAULT_CLASSES)
    ) and len(class_specs) == len(DEFAULT_CLASSES)


def uses_broad_van_semantics(class_specs: list[dict[str, Any]]) -> bool:
    return all(
        {key: value.get(key) for key in ("id", "name", "definition")} == default
        for value, default in zip(class_specs, BROAD_VAN_CLASSES)
    ) and len(class_specs) == len(BROAD_VAN_CLASSES)


def build_prompt(class_specs: list[dict[str, Any]], mode: str = "class_review") -> str:
    if mode not in ("class_review", "verify_classify"):
        raise ValueError("semantic.mode must be class_review or verify_classify")
    if mode == "class_review" and uses_broad_van_semantics(class_specs):
        return BROAD_VAN_PROMPT
    names = [s["name"] for s in class_specs]
    definitions = "\n".join(f'{s["name"]}：{s["definition"]}' for s in class_specs)
    if mode == "verify_classify":
        return (
            "你要验证一个自动检测候选框是否对应真实交通目标，然后独立判断它的类别。"
            "原始类别、其他模型判断和上次答案均未提供。检测框可能是误检，不要默认框里一定有车或人。\n"
            "严格只判断指定候选框的主体：第一幅是候选框的紧裁剪，后续若有绿色框，则绿色框定位同一候选。"
            "不能把框外附近车辆、框内占很小一部分的其他车辆，或路面远处小车当成这个大框的主体。"
            "若框主体是道路、洞壁、路牌、护栏、灯具、树木、阴影等背景设施，且无法与一个实际交通目标对应，"
            "target_presence为no；即使背景大框偶然包含很小的车，也不能把整个大框当成车。"
            "正常目标框内有背景边缘或车辆部分遮挡不构成删除理由。"
            "暗、模糊、小或遮挡导致无法判断时为uncertain，不要把看不清误判为背景。\n"
            "看不到车轮、车灯或轮廓不等于背景证据。no必须明确辨认出路牌文字/杆、连续路面车道线、"
            "护栏栏杆、洞壁纹理等实际背景结构；仅凭黑色、模糊、没有清晰车辆结构必须uncertain。\n"
            "target_presence=yes表示框的主体确实是以下某一种交通目标；no表示明确识别为背景或非本任务目标；"
            "uncertain表示主体存在性或类别无法确定。按以下定义选择最终类别：\n"
            + definitions
            + "\n只依据可见真实结构判断；颜色、亮度本身不决定类别。只需一级类别，不要求精确车型。"
            "readability=limited表示仍可依据局部结构判断，不能仅因小或暗就填写备选类别；"
            "确有两种类别无法区分才给alternative，否则none。背景no时class必须unknown，alternative必须none。"
            "无法确定类别时class=unknown且target_presence=uncertain。"
            "只输出一个JSON对象，字段顺序：target_presence、class、body_type、readability、alternative、evidence。"
            "target_presence只能为yes、no或uncertain；"
            f"class只能取{json.dumps(names + ['unknown'], ensure_ascii=False)}中的一个字符串；"
            "body_type为目标或背景主体的简短英文名称；readability只能为clear、limited或unreadable；"
            f"alternative只能取{json.dumps(names + ['none'], ensure_ascii=False)}中的一个不同类别或none；"
            "evidence用不超过18个英文单词说明可见结构或明确背景依据。不要输出多个候选拼接值。"
        )
    return (
        "你在核对图片中央的单一目标。原始类别和其他模型判断均未提供。"
        "只依据目标真实可见的结构，严格按下列定义判断：\n"
        + definitions
        + "\n明暗、颜色、尺寸本身不能替代类别结构依据；不可辨认时输出unknown，不要臆造。"
        "只输出一个JSON对象，字段顺序为class、body_type、readability、alternative、evidence。"
        f"class只能取{json.dumps(names + ['unknown'], ensure_ascii=False)}中的一个字符串；"
        "body_type为可见目标形态的简短英文描述；readability只能为clear、limited或unreadable；"
        f"alternative只能取{json.dumps(names + ['none'], ensure_ascii=False)}中的一个不同类别或none；"
        "evidence用不超过14个英文单词描述可见依据。不要输出多个候选拼接的值。"
    )


DEFAULT_PROMPT = build_prompt(DEFAULT_CLASSES, "verify_classify")


def normalized_result(raw: str, class_names: list[str] | None = None,
                      broad_van: bool = True, mode: str = "class_review") -> dict[str, Any]:
    names = class_names or [s["name"] for s in DEFAULT_CLASSES]
    # Accept the model's optional markdown wrapper, but require exactly one JSON
    # object rather than silently taking one of several contradictory answers.
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise ValueError("No JSON response")
    data = json.loads(match.group(0))
    if not isinstance(data, dict) or data.get("class") not in names + ["unknown"]:
        raise ValueError("Invalid primary class")
    category = data["class"]
    body = str(data.get("body_type", "unknown")).lower().strip()
    body = {"light_van": "light_passenger_van", "box_truck": "light_box_truck",
            "large_bus": "coach", "heavy_truck": "heavy_box_truck"}.get(body, body)
    taxonomy_mapping = None
    if broad_van and "van" in names and body in ("pickup", "light_tarp_truck"):
        if category != "van":
            taxonomy_mapping = f"{category}->van ({body}, configured broad van definition)"
        category = "van"
    warnings = []
    alternative = data.get("alternative", "none")
    if alternative not in names + ["none"] or alternative == category:
        alternative = "none"
        warnings.append("alternative_normalized")
    readability = data.get("readability", "limited")
    if readability not in ("clear", "limited", "unreadable"):
        readability = "limited"
        warnings.append("readability_normalized")
    # Missing fields are observable: a truncated answer must not pass the clear,
    # unambiguous change rule just because default values were filled in.
    warnings.extend(f"missing_{key}" for key in ("body_type", "readability", "alternative", "evidence")
                    if key not in data)
    result = {"class_name": category, "body_type": body, "readability": readability,
            "alternative": alternative, "evidence": str(data.get("evidence", ""))[:400],
            "format_warnings": warnings, "taxonomy_mapping": taxonomy_mapping}
    if mode == "verify_classify":
        presence = data.get("target_presence")
        if presence not in ("yes", "no", "uncertain"):
            warnings.append("invalid_target_presence")
            presence = "uncertain"
        if presence == "yes" and category == "unknown":
            warnings.append("target_yes_without_class")
            presence = "uncertain"
        if presence == "no" and category != "unknown":
            warnings.append("target_no_with_class")
            presence = "uncertain"
        result["target_presence"] = presence
        if "same_target" in data:
            same = data["same_target"]
            if same in ("yes", "true"):
                same = True
            elif same in ("no", "false"):
                same = False
            elif same is not True and same is not False:
                same = "uncertain"
            result["same_target"] = same
            result["continuity_evidence"] = str(data.get("continuity_evidence", ""))[:400]
            result["candidate_coverage"] = data.get("candidate_coverage", "uncertain")
            if result["candidate_coverage"] not in ("whole_object", "part_of_object", "background", "uncertain"):
                result["candidate_coverage"] = "uncertain"
    elif mode != "class_review":
        raise ValueError("semantic.mode must be class_review or verify_classify")
    return result


def negative_is_structural(result: dict[str, Any]) -> bool:
    """A negative needs visible background, never just absent vehicle detail.

    These checks are vetoes on model explanations, not a substitute classifier.
    Keep the raw answer so every downgraded negative remains auditable.
    """
    evidence = str(result.get("evidence", "")).lower()
    body = str(result.get("body_type", "")).lower().replace("_", " ")
    if re.search(r"too dark|darkness|dark (?:region|area|patch|blob)|blurr|unclear|indistinct|"
                 r"no clear|not clear|cannot|can.not|unreadable|unrecogniz|unidentifi|"
                 r"not discern|low.resolution|insufficient|no visible|lacks? (?:clear|visible)|"
                 r"看不清|无法|模糊|太暗|不清晰|缺乏细节", evidence):
        return False
    structures = (r"sign|letter|text|pole|post|guardrail|railing|lane|asphalt|pavement|"
                  r"road surface|roadway|road marking|road section|concrete|wall|brick|"
                  r"arch|curb|barrier|fence|traffic cone|bollard|tree|foliage|vegetation|lamp|"
                  r"路牌|文字|立杆|护栏|车道线|路面|沥青|洞壁|墙|植被")
    # A vague body_type like background/shadow cannot validate an explanation
    # that only says no vehicle. Require a named visible structure in evidence.
    return bool(re.search(structures, evidence)) and not (
        body in ("unknown", "darkness", "shadow", "dark area", "dark region")
    )


def verify_reliable(result: dict[str, Any]) -> bool:
    """A readable structural answer, not a calibrated probability threshold."""
    return (result.get("target_presence") in ("yes", "no")
            and result.get("readability") in ("clear", "limited")
            and result.get("alternative") == "none"
            and bool(str(result.get("evidence", "")).strip())
            and result.get("body_type") not in (None, "", "unknown")
            and not result.get("parse_error") and not result.get("format_warnings")
            and ((result["target_presence"] == "yes" and result.get("class_name") not in (None, "unknown"))
                 or (result["target_presence"] == "no" and result.get("class_name") == "unknown"
                     and negative_is_structural(result))))


def decide_verified(original: str, primary: dict[str, Any],
                    recheck: dict[str, Any] | None = None) -> tuple[str, str | None, str]:
    """Require two corroborating views of one model, never independent votes."""
    if recheck is None or not verify_reliable(primary) or not verify_reliable(recheck):
        return "uncertain", None, "目标存在性或类别证据不足，隔离到疑难候选，不作为千问已确认目标。"
    if primary["target_presence"] == recheck["target_presence"] == "no":
        return "delete", None, "千问紧框初查与定位复核均明确判定为背景或非任务目标，删除候选框。"
    if (primary["target_presence"] == recheck["target_presence"] == "yes"
            and primary["class_name"] == recheck["class_name"]):
        proposed = recheck["class_name"]
        return ("keep" if proposed == original else "change"), proposed, "千问两次确认真实目标且类别一致，最终类别采用千问判断。"
    return "uncertain", None, "千问两次存在性或类别判断冲突，隔离到疑难候选，不强制删除或改类。"


def build_temporal_prompt(class_specs: list[dict[str, Any]]) -> str:
    definitions = "\n".join(f'{s["name"]}：{s["definition"]}' for s in class_specs)
    names = [s["name"] for s in class_specs]
    return (
        "你在核对隧道监控视频中同一个自动检测候选。第一幅是当前候选紧裁剪，后续是通过连续"
        "光流关联得到的前后帧候选局部，时间偏移在图片说明中给出。所有局部均以该候选为主体。"
        "原始检测类别和上次答案均未提供。先确认后续图像是否真是同一主体（same_target）；"
        "相似颜色不构成同一主体证据，须依据连续外形、驾驶室/车身关系、方向与背景相对变化。"
        "关联仍可能失败；若换成邻车、背景或不同主体，same_target=false或uncertain，不能借邻车判当前框。"
        "绿色框严格定义待判断的候选边界，并不是让你在里面随便寻找一辆车。"
        "必须判断整个绿色框是否对应一个目标的完整可见外轮廓；框中或框外路过的局部小车不能代表整个框。"
        "如果绿色框一直覆盖同一隧道拱门/洞口/路面，而内部有小车经过，该候选仍是背景，"
        "不能输出car，也不能把洞口轮廓的连续性解释成车辆连续性。"
        "若绿色框只覆盖车灯、车轮或车身一小部分，即使识别出所属车辆，也应candidate_coverage=part_of_object，"
        "不能假装这是完整车辆框。whole_object指包围当前可见目标的合理完整范围，不要求看见车辆背面、"
        "被遮挡部位或正面视角下不可见的车轮；正常遮挡但框已覆盖目标实际可见外轮廓不算仅部件。"
        "若同一车辆从暗区进入较亮处，可以利用清楚邻帧确定暗帧目标的存在与一级类别，"
        "不要求每一帧都看清，不要因当前暗帧缺少车轮细节否定整段连续车辆。\n"
        "target_presence=yes：同一候选是下列真实交通目标之一；no：同一候选明确是可辨认的"
        "非目标背景结构；uncertain：存在性、主体关联或类别仍无法判断。"
        "暗、小、模糊、遮挡、看不到轮廓或车轮都不是no的证据；no必须描述实际可见的路牌杆、"
        "连续车道线、护栏栏杆、洞壁等背景结构。大框中偶然包含小车不能认成整个大框是车。\n"
        + definitions + "\n优先用较清楚邻帧里的可见车身/驾驶室/货厢结构判一级类别，不需具体车型。"
        "提亮和放大不新增真实细节，多张图是同一模型的补充证据，不是独立模型投票。"
        "只输出一个JSON对象，字段顺序：same_target、target_presence、class、body_type、readability、"
        "alternative、evidence、continuity_evidence、candidate_coverage。same_target只能为true、false或uncertain字符串；"
        "target_presence只能yes、no或uncertain；"
        f"class只能{json.dumps(names + ['unknown'], ensure_ascii=False)}；"
        "no或uncertain时class=unknown；body_type为简短英文主体名称；readability取clear、limited或unreadable，"
        "按整段可见证据填写；alternative取另一个类别或none，确实不能区分才填写备选；"
        "evidence用不超过18个英文单词描述实际结构，continuity_evidence用不超过14个英文单词说明同一主体依据。"
        "candidate_coverage只能whole_object（完整可见目标）、part_of_object（仅目标部件）、background（背景主体）、uncertain。"
    )


def clear_wide_background(primary: dict[str, Any], recheck: dict[str, Any] | None) -> bool:
    """Large scene boxes need two structural negatives, at least one clear."""
    groups = (r"sign|letter|text|路牌|文字", r"pole|post|立杆", r"guardrail|railing|barrier|护栏",
              r"lane|road marking|white line|车道线", r"asphalt|pavement|road surface|roadway|road,|路面|沥青",
              r"wall|arch|concrete|brick|洞壁|墙|拱", r"curb|curbstone|路缘", r"tree|foliage|vegetation|植被")
    return all(r is not None and verify_reliable(r) and r["target_presence"] == "no"
               and sum(bool(re.search(g, str(r.get("evidence", "")).lower())) for g in groups) >= 2
               for r in (primary, recheck)) and any(
                   r is not None and r.get("readability") == "clear" for r in (primary, recheck))


def vehicle_structure_evidence(result: dict[str, Any]) -> bool:
    """Veto light-only temporal recoveries despite a claimed whole-object box.

    A semantic label or generic dark silhouette is not visible body evidence.
    This is a consistency gate on the explanation, not an extra classifier or
    proof that the pixels contain the described component.
    """
    evidence = str(result.get("evidence", "")).lower()
    components = (r"\b(?:grille|grill|windshield|windscreen|mirrors?|cab|cabin|cargo|trailer|"
                  r"tanker|doors?|roof|hood|bonnet|fenders?|windows?|flatbed|pickup bed|cargo bed|box body)\b"
                  r"|挡风玻璃|后视镜|格栅|驾驶室|货厢|车门|车窗|车顶|引擎盖")
    for clause in re.split(r"[,.;]|\bbut\b", evidence):
        if re.search(r"\b(?:no|without|lack|lacks|lacking|cannot|unidentifiable|indistinct|unclear|unreadable|blurry|blurred)\b"
                     r"|not (?:visible|discernible|identifiable)"
                     r"|看不清|无法|没有|不清晰", clause):
            continue
        if re.search(components, clause):
            return True
    return False


def decide_temporal(original: str, primary: dict[str, Any], recheck: dict[str, Any] | None,
                    temporal_primary: dict[str, Any] | None,
                    temporal_recheck: dict[str, Any] | None, *,
                    reliable_association: bool, risky: bool,
                    stationary_association: bool = False,
                    wide_background: bool = False) -> tuple[str, str | None, str]:
    """Use matched temporal structure; ambiguity never becomes a deletion."""
    base = decide_verified(original, primary, recheck)
    if wide_background and clear_wide_background(primary, recheck):
        return "delete", None, "宽大候选两次均明确呈现多种背景结构且至少一次清晰，截边本身不构成疑难，删除背景框。"
    if stationary_association and reliable_association and base[0] == "delete":
        return "delete", None, "当前两次均明确识别背景结构，连续关联框的位置与尺度基本不变；框内路过车辆不代表整个背景候选，禁止借车改类。"
    temporal = (temporal_primary, temporal_recheck)
    coherent = (reliable_association and all(r is not None and verify_reliable(r)
                and r.get("same_target") is True and bool(r.get("continuity_evidence")) for r in temporal))
    if coherent:
        first, second = temporal
        if (first["target_presence"] == second["target_presence"] == "yes"
                and first["class_name"] == second["class_name"]):
            if stationary_association and base[0] not in ("keep", "change"):
                return "uncertain", None, "连续关联框基本静止且当前帧未独立确认目标，邻帧阳性无法排除框内路过车辆；保留疑难，不把静止本身当作背景删除依据。"
            if any(r.get("candidate_coverage") != "whole_object" for r in (first, second)):
                return "uncertain", None, "时序显示可能属于真实目标，但候选框仅覆盖部件或完整范围不明确；保留几何疑难，不作为完整目标训练框。"
            if (base[0] not in ("keep", "change") and second["class_name"] in ("car", "truck", "bus")
                    and not all(vehicle_structure_evidence(r) for r in (first, second))):
                return "uncertain", None, "当前帧未确认目标，时序回答未同时提供车窗、格栅、驾驶室或货厢等明确实体结构；仅灯光和模糊轮廓不能确认完整车辆框，保留疑难。"
            proposed = second["class_name"]
            return ("keep" if proposed == original else "change"), proposed, (
                "连续关联的前后帧两次核验确认同一真实目标及一致类别；采用千问时序判类，不以当前暗帧看不清作为删除依据。")
        if first["target_presence"] == second["target_presence"] == "no" and base[0] == "delete":
            return "delete", None, "当前框与可靠关联前后帧均可辨认出明确背景结构，千问两次时序核验一致，删除背景候选。"
        return "uncertain", None, "前后帧存在性或类别证据冲突，保留疑难候选供核对，不作删除。"
    if base[0] == "delete" and risky:
        return "uncertain", None, "暗区、小目标或截边候选缺少可靠且明确的时序背景确认，禁止仅凭单帧否定删除。"
    if base[0] in ("keep", "change"):
        # A failed association cannot overturn two readable current-frame
        # positives; a reliably associated contradictory positive must be held.
        if reliable_association and any(r and r.get("same_target") is True and verify_reliable(r)
                and (r.get("target_presence") == "no" or r.get("class_name") != base[1]) for r in temporal):
            return "uncertain", None, "当前框与关联邻帧语义冲突，暂列疑难而不强行判类。"
        return base
    return base


def reliable(result: dict[str, Any]) -> bool:
    return (result.get("class_name") not in (None, "unknown")
            and result.get("readability") == "clear"
            and result.get("alternative") in (None, "none")
            and not result.get("parse_error") and not result.get("format_warnings"))


def needs_recheck(original: str, primary: dict[str, Any]) -> bool:
    return primary.get("class_name") != original or not reliable(primary)


def decide(original: str, primary: dict[str, Any],
           recheck: dict[str, Any] | None = None) -> tuple[str, str | None, str]:
    """Return decision, proposed name, reason; no calibrated confidence claim."""
    if recheck is None:
        if reliable(primary) and primary["class_name"] == original:
            return "keep", original, "千问初查清晰且无备选类别，保留原类别。"
        return "uncertain", None, "需要多视图复核，当前证据不足，保留原标注并登记疑难。"
    if reliable(recheck) and recheck["class_name"] == original:
        return "keep", original, "原色和上下文复核支持原类别，保留原标注。"
    if (reliable(primary) and reliable(recheck)
            and primary["class_name"] == recheck["class_name"]):
        return "change", recheck["class_name"], "千问原色初查与多视图复核一致且清晰，生成改类建议。"
    return "uncertain", None, "千问两次判断不一致或图像仍不清晰，保留原标注并登记疑难。"
