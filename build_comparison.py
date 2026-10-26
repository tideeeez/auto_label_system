"""Create a read-only visual comparison of detector labels and Qwen proposals.

Usage: python build_comparison.py --run PATH_TO_EXPORTED_RUN [--baseline PREVIOUS_RUN]
Requires Pillow only. All generated files are confined to RUN/comparison.
The source images, original labels and accepted labels are never modified.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageFont, ImageOps


COLORS = {"bus": "#ff92cf", "bicycle": "#efbf72", "car": "#55df9d", "motorcycle": "#d49dff",
          "person": "#fff080", "rider": "#9ae0ef", "train": "#b2a7f5", "truck": "#69baff", "van": "#c9a3ff"}
STATUS_ZH = {"change": "改类", "keep": "保留原类", "delete": "删除误检", "uncertain": "待确定", "unchecked": "尚未审核"}


def read_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else default


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def font(size):
    for name in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def annotate(image, objects, after=False, final_mode=False):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    label_font = font(max(15, round(image.width / 85)))
    line_width = max(2, round(image.width / 550))
    occupied = []
    for obj in objects:
        if after and final_mode and not obj["retained"]:
            continue
        name = obj["suggested"] if after else obj["original"]
        status = obj["decision"]
        color = "#ffb454" if after and status == "uncertain" and not final_mode else "#ff7575" if after and name != obj["original"] else COLORS.get(name, "#ffffff")
        x1, y1, x2, y2 = obj["box"]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        label = f'#{obj["index"]} {name}'
        if after and name != obj["original"]:
            label += f' <- {obj["original"]}'
        elif after and status == "uncertain":
            label += " [?]"
        bound = draw.textbbox((0, 0), label, font=label_font)
        tw, th = bound[2] - bound[0] + 8, bound[3] - bound[1] + 8
        left = max(0, min(x1, image.width - tw))
        top = max(0, y1 - th - 2)
        # Displace overlapping labels without moving their object boxes.
        for _ in range(len(occupied) + 1):
            rect = (left, top, left + tw, top + th)
            if not any(rect[0] < r[2] and rect[2] > r[0] and rect[1] < r[3] and rect[3] > r[1] for r in occupied):
                break
            top = max(0, top - th - 2) if top >= th + 2 else min(image.height - th, y2 + 2)
        occupied.append((left, top, left + tw, top + th))
        draw.rectangle(occupied[-1], fill="#10202c", outline=color)
        draw.text((left + 4, top + 4 - bound[1]), label, font=label_font, fill=color)
        if abs(top - (y1 - th - 2)) > th:
            draw.line((left, top + th, x1, y1), fill=color, width=1)
    return canvas


def pair_image(before, after, title, subtitle, width=1920, final_mode=False, baseline=False):
    gap, padding, title_h = 12, 16, 80
    panel_w = (width - 2 * padding - gap) // 2
    panel_h = round(panel_w * before.height / before.width)
    canvas = Image.new("RGB", (width, panel_h + title_h + padding), "#101c29")
    draw = ImageDraw.Draw(canvas)
    draw.text((padding, 8), title, fill="#eef5ff", font=font(21))
    draw.text((padding, 35), subtitle, fill="#a8bbcd", font=font(16))
    before_title = "优化前 Qwen / 实际最终标签" if baseline else "GroundingDINO + SAM2 / 审核前"
    draw.text((padding, 59), before_title, fill="#73b9ff", font=font(15))
    after_title = "优化后 Qwen / 实际最终标签" if baseline else "Qwen / 最终标签（仅保留已确定目标）" if final_mode else "Qwen / 类别建议（未人工采纳）"
    draw.text((padding + panel_w + gap, 59), after_title, fill="#b8a1ff", font=font(15))
    canvas.paste(before.resize((panel_w, panel_h), Image.Resampling.LANCZOS), (padding, title_h))
    canvas.paste(after.resize((panel_w, panel_h), Image.Resampling.LANCZOS), (padding + panel_w + gap, title_h))
    return canvas


def load_quality_review(run):
    value = read_json(run / "quality_review.json")
    if value is None:
        return None
    if not isinstance(value, dict) or not isinstance(value.get("findings", []), list):
        raise ValueError("quality_review.json must be an object with an optional findings list")
    value = dict(value, findings=value.get("findings", []))
    if any(not isinstance(item, dict) for item in value["findings"]):
        raise ValueError("Each quality-review finding must be an object")
    return value


def frame_path(run, frame):
    path = Path(frame["image_path"])
    if not path.is_absolute():
        path = run / path
    if not path.exists():
        path = run / "images" / path.name
    if not path.is_file():
        raise FileNotFoundError(f"Missing frame: {frame['id']}: {path}")
    return path


def load_baseline(run):
    if run is None:
        return None
    run = Path(run).resolve()
    info = read_json(run / "run.json", {})
    config = info.get("config", {})
    semantic = config.get("semantic", {})
    if semantic.get("mode") != "verify_classify" and semantic.get("apply_policy") != "qwen_final":
        raise ValueError("--baseline must be an exported Qwen final-label run")
    definitions = config.get("classes") or read_json(run / "class_definitions.json", [])
    names = {int(c["id"]): c["name"] for c in definitions}
    frames = read_jsonl(run / "manifest.jsonl")
    if len({f["id"] for f in frames}) != len(frames):
        raise ValueError("Duplicate frame IDs in baseline manifest")
    grouped = defaultdict(list)
    for obj in read_jsonl(run / "annotations.jsonl"):
        grouped[obj["image_id"]].append(obj)
    by_frame = {}
    for frame in frames:
        objects = []
        for ordinal, record in enumerate(grouped.get(frame["id"], []), 1):
            status = record.get("final_status")
            retained = record.get("retained")
            if status not in {"retained", "deleted", "uncertain", "duplicate", "unchecked"} or type(retained) is not bool or retained != (status == "retained"):
                raise ValueError(f"Invalid baseline final status: {record['id']}")
            detection = record["detection"]
            original = names[int(detection["class_id"])]
            if retained:
                final_id = record.get("class_id")
                if final_id is None or names.get(int(final_id)) != record.get("class_name"):
                    raise ValueError(f"Invalid baseline exported final class: {record['id']}")
            elif record.get("class_id") is not None or record.get("class_name") is not None:
                raise ValueError(f"Non-retained baseline candidate has final class: {record['id']}")
            objects.append({"index": ordinal, "id": record["id"], "box": detection["box_xyxy"],
                            "original": original, "suggested": record.get("class_name"),
                            "decision": (record.get("semantic") or {}).get("decision", "unchecked"),
                            "retained": retained, "final_status": status,
                            "final_reason": record.get("final_reason"), "semantic": record.get("semantic")})
        if frame.get("final_objects") != sum(o["retained"] for o in objects):
            raise ValueError(f"Inconsistent baseline final object count: {frame['id']}")
        by_frame[frame["id"]] = {"frame": frame, "objects": objects}
    return {"run": run, "frames": by_frame, "quality_review": load_quality_review(run)}


def match_baseline(baseline, frame, image_path):
    """Only compare identical IDs and verified image bytes, never nearest frames."""
    if baseline is None:
        return None
    old = baseline["frames"].get(frame["id"])
    if old is None:
        return {"matched": False, "reason": "旧版中没有同一 image_id，未进行版间比较"}
    expected = frame.get("image_sha256")
    previous = old["frame"].get("image_sha256")
    if not expected or not previous or expected != previous:
        return {"matched": False, "reason": "前后版本缺少或不一致的 image_sha256，未进行版间比较"}
    old_path = frame_path(baseline["run"], old["frame"])
    actual = hashlib.sha256(image_path.read_bytes()).hexdigest()
    old_actual = hashlib.sha256(old_path.read_bytes()).hexdigest()
    if actual != expected or old_actual != expected:
        return {"matched": False, "reason": "实际图片内容与记录的 SHA256 不一致，未进行版间比较"}
    return {"matched": True, "image_sha256": expected, "objects": old["objects"],
            "final_objects": old["frame"]["final_objects"],
            "training_ready": old["frame"].get("training_ready"),
            "counts": dict(Counter(o["final_status"] for o in old["objects"]))}


def attach_temporal_assets(run, out, semantic):
    """Copy only recorded evidence below this run's temporal_evidence directory."""
    semantic = semantic or {}
    temporal = semantic.get("temporal_inference") or semantic.get("temporal") or {}
    evidence = temporal.get("evidence") or semantic.get("temporal_evidence") or {}
    if not temporal and not evidence:
        return None
    result = {"used": bool(semantic.get("temporal_used")), "status": evidence.get("status", "unknown"),
              "reliable": bool(temporal.get("reliable", evidence.get("reliable", False))),
              "trigger": temporal.get("trigger", []), "risk": evidence.get("risk", {}),
              "primary": temporal.get("primary"), "recheck": temporal.get("recheck"),
              "rejected": evidence.get("rejected", []), "trace": evidence.get("trace", {}),
              "views": [], "asset_errors": [], "available_neighbors": len(evidence.get("views", [])),
              "view_selection": "selected_neighbors" if "selected_neighbors" in temporal else "recorded_evidence",
              "stationary_association": temporal.get("stationary_association"),
              "wide_background_geometry": temporal.get("wide_background_geometry"),
              "exact_bounds_marked": temporal.get("exact_bounds_marked")}
    evidence_root = (run / "temporal_evidence").resolve()
    selected_views = temporal.get("selected_neighbors", evidence.get("views", []))
    for view in selected_views:
        copied = dict(view)
        for kind in ("image", "context", "marked_image"):
            raw_path = view.get(kind + "_path")
            if not raw_path:
                continue
            path = Path(raw_path)
            path = (path if path.is_absolute() else run / path).resolve()
            try:
                relative = path.relative_to(evidence_root)
            except ValueError:
                result["asset_errors"].append(f"拒绝读取 run/temporal_evidence 以外的证据：{path.name}")
                continue
            if not path.is_file():
                result["asset_errors"].append(f"证据文件不存在：{relative}")
                continue
            expected = view.get(kind + "_sha256")
            if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                result["asset_errors"].append(f"证据文件哈希不一致：{relative}")
                continue
            target = out / "temporal" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            copied[kind + "_url"] = target.relative_to(out).as_posix()
        result["views"].append(copied)
    return result


VERSION_HTML = r'''<style>
.version-strip{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:12px 0;padding:10px 13px;border:1px solid #45678a;border-radius:7px;background:#132b42}.version-history{margin:10px 0;padding:10px 13px;background:#1b2c3b;border-left:3px solid #7399bf;font-size:12px}.temporal-panel{grid-column:1 / -1;border-top:1px solid #354c62;padding-top:12px}.temporal-view{padding:8px;background:#0b1723;border:1px solid #2d455b;border-radius:5px;margin:8px 0}.temporal-images{display:grid;grid-template-columns:1fr 1fr;gap:6px}.temporal-images img{width:100%;max-height:210px;object-fit:contain;background:#020811;cursor:zoom-in}.temporal-caption{font-size:11px;color:#aec4d8;overflow-wrap:anywhere}.trace{font-size:11px;color:#9fb6ca;max-height:180px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere}.baseline-cell{font-size:11px;color:#b1c9df}.version-change{color:#78dfab}.version-protected{color:#ffb454}
</style><script>
const baselineData=data.baseline, versionSummary=data.summary.baseline;
let comparisonMode=baselineData?'baseline':'detector';
const readableStatus=o=>!o?'无对应候选':(labels[o.final_status]||o.final_status)+(o.retained?' '+o.suggested:'');
function openEvidence(url){$('modalImage').src=url;$('modal').showModal()}
function historicalFindings(x){return (baselineData?.quality_review?.findings||[]).filter(f=>f.image_id!=null?String(f.image_id)===String(x.id):f.frame_index!=null&&String(f.frame_index)===String(x.frame_index))}
function versionControls(){
 if(!baselineData)return;
 const strip=document.createElement('div');strip.className='version-strip';strip.id='versionStrip';
 strip.innerHTML=`<b>对比视图</b><select id="comparisonMode" aria-label="对比视图"><option value="baseline">优化前千问最终标签 → 优化后最终标签</option><option value="detector">DINO＋SAM2 候选 → 优化后最终标签</option></select><span class="muted">同帧图片与 SHA256 双重核对：${versionSummary.match_counts.matched_images||0} / ${data.images.length} 张</span>`;
 $('notice').after(strip);$('comparisonMode').onchange=e=>{comparisonMode=e.target.value;render()};
 const stats=document.createElement('div');stats.className='stats';stats.id='versionStats';
 stats.innerHTML=stat(versionSummary.final_statuses.retained||0,'优化前最终目标')+stat(data.summary.final_objects,'优化后最终目标')+stat(versionSummary.deleted_to_retained||0,'原删除 → 确认保留')+stat(versionSummary.deleted_to_uncertain||0,'原删除 → 待确定');strip.after(stats);
 if(baselineData.quality_review){const qa=baselineData.quality_review,box=document.createElement('div');box.id='baselineQuality';box.className='version-history';box.innerHTML=`<b>历史复查发现 · 仅描述优化前版本</b><div>${esc(qa.summary||'')}</div><div class="muted">该结论不作为优化后版本的质量结论；新版判断见当前质量复查及逐目标证据。</div>`;stats.after(box)}
 const beforeHeading=$('before').previousElementSibling;beforeHeading.id='beforeTitle';
 const frameHistory=document.createElement('div');frameHistory.id='frameHistory';frameHistory.className='version-history';frameHistory.hidden=true;$('frameQuality').after(frameHistory);
 const baselineColumn=document.createElement('th');baselineColumn.id='baselineColumn';baselineColumn.textContent='优化前';document.querySelector('#objects').closest('table').querySelector('thead tr').append(baselineColumn);
 for(const [filter,title] of [['restored','原删除 → 保留'],['protected','原删除 → 待定'],['temporal','有邻帧证据']]){const button=document.createElement('button');button.dataset.filter=filter;button.textContent=title;button.onclick=()=>{mode=filter;renderFilter()};$('filterCount').before(button)}
}
const baseMatches=matches;
matches=function(o,filter){if(filter==='restored')return o.version_transition==='deleted -> retained';if(filter==='protected')return o.version_transition==='deleted -> uncertain';if(filter==='temporal')return Boolean(o.temporal);return baseMatches(o,filter)};
const baseEvidence=evidence;
evidence=function(value,title){let html=baseEvidence(value,title);if(value){const coverage={whole_object:'完整目标',part_of_object:'目标局部',background:'背景范围',uncertain:'无法确定'},more=(value.same_target!=null||value.continuity_evidence?`<p>同一目标：${esc(value.same_target??'未给出')}</p>${value.continuity_evidence?`<p>连续性依据：${esc(value.continuity_evidence)}</p>`:''}`:'')+(value.candidate_coverage!=null?`<p>候选框覆盖：${esc(coverage[value.candidate_coverage]||value.candidate_coverage)}</p>`:'');if(more)html=html.replace(/<\/div>$/,more+'</div>')}return html};
function temporalDetail(t){
 if(!t)return '';
 const views=t.views||[],rejects=t.rejected||[],risk=Object.entries(t.risk||{}).map(([k,v])=>k+': '+(typeof v==='object'?JSON.stringify(v):v)).join(' · '),triggers=Array.isArray(t.trigger)?t.trigger.join('、'):JSON.stringify(t.trigger);
 const yesNo=value=>value==null?'未记录':value?'是':'否';
 let html=`<div class="temporal-panel"><h3>前后帧目标证据</h3><div class="reason">状态：${esc(t.status)} · 关联可靠：${t.reliable?'是':'未确认'} · 用于判读：${t.used?'是':'否'}<br>${t.view_selection==='selected_neighbors'?`显示实际选用 ${views.length} / 可用 ${t.available_neighbors} 张邻帧`:'显示记录中的关联证据'}<br>关联框近乎固定：${yesNo(t.stationary_association)} · 大范围背景几何：${yesNo(t.wide_background_geometry)}<br>实际输入标有精确候选边界：${yesNo(t.exact_bounds_marked)}${t.exact_bounds_marked?'<br>邻帧送入千问前先放大，再标注精确绿色边框；原色裁剪和定位图供核对，复核输入还可能提亮。':''}<br>触发：${esc(triggers||'—')}<br>${esc(risk)}</div>`;
 if(!views.length)html+='<div class="model orange">未找到可用的可靠邻帧。关联失败不能作为当前帧没有目标的证据。</div>';
 for(const view of views){const offset=Number(view.offset_seconds),s=Number.isFinite(offset)?(offset>=0?'+':'')+offset.toFixed(2)+' 秒':'时间未知';html+=`<div class="temporal-view"><b>帧 ${esc(view.frame_index??'—')} · ${s}</b><div class="temporal-images">${view.image_url?`<div><img src="${esc(view.image_url)}" data-evidence="${esc(view.image_url)}" alt="邻帧目标原色裁剪"><div class="zoom-label">原色裁剪（输入处理前）</div></div>`:''}${view.marked_image_url?`<div><img src="${esc(view.marked_image_url)}" data-evidence="${esc(view.marked_image_url)}" alt="邻帧精确候选绿框示意"><div class="zoom-label">精确候选绿框示意</div></div>`:''}${view.context_url?`<div><img src="${esc(view.context_url)}" data-evidence="${esc(view.context_url)}" alt="邻帧绿色定位框"><div class="zoom-label">邻帧位置与绿色关联框</div></div>`:''}</div><div class="temporal-caption">关联分数 ${Number.isFinite(Number(view.association_score))?Number(view.association_score).toFixed(3):'—'} · 清晰度评分 ${Number.isFinite(Number(view.quality_score))?Number(view.quality_score).toFixed(3):'—'}<br>关联框：[${(view.box_xyxy||[]).map(v=>Number(v).toFixed(1)).join(', ')}]<br>${esc(view.association_method||'')}</div></div>`}
 html+=evidence(t.primary,'邻帧千问判读')+evidence(t.recheck,'邻帧千问复核');
 if(rejects.length)html+=`<details><summary class="orange">${rejects.length} 条未采用或关联失败说明</summary><div class="trace">${esc(rejects.map(r=>JSON.stringify(r)).join('\n'))}</div></details>`;
 if(t.asset_errors?.length)html+=`<div class="model orange">证据显示问题：${esc(t.asset_errors.join('；'))}</div>`;
 if(t.trace&&Object.keys(t.trace).length)html+=`<details><summary>查看连续跟踪记录</summary><div class="trace">${esc(JSON.stringify(t.trace,null,2))}</div></details>`;
 return html+'</div>';
}
const baseRenderDetail=renderDetail;
renderDetail=function(){
 baseRenderDetail();const x=filtered[index],o=x?.objects[selected];if(!o)return;
 if(baselineData){const b=o.baseline_match,old=b?.matched?b.object:null,info=document.createElement('div');info.className='version-history';info.innerHTML=`<b>版间变化</b><div>优化前：${esc(readableStatus(old))} → 优化后：${esc(readableStatus(o))}</div>${!b?.matched?`<div class="orange">${esc(b?.reason||x.baseline?.reason||'未完成严格匹配，不比较对象去向')}</div>`:''}`;$('detail').prepend(info);
  if(comparisonMode==='baseline'&&x.baseline?.matched){const zoomLabels=$('detail').querySelectorAll('.zoom-label');if(zoomLabels.length>=2){zoomLabels[0].textContent='优化前最终输出';zoomLabels[1].textContent='优化后最终输出'}const token=++imageToken,img=new Image();img.onload=()=>{if(token!==imageToken)return;const canvas=$('zoomBefore');if(old)drawZoom(canvas,img,old,true);else if(canvas){const ctx=canvas.getContext('2d');ctx.fillStyle='#020811';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#ffb454';ctx.font='14px sans-serif';ctx.fillText('无严格匹配候选，不进行对象级对比',8,30)}drawZoom($('zoomAfter'),img,o,true)};img.src=x.source}
 }
 if(o.temporal){$('detail').insertAdjacentHTML('beforeend',temporalDetail(o.temporal));$('detail').querySelectorAll('[data-evidence]').forEach(img=>img.onclick=()=>openEvidence(img.dataset.evidence))}
};
const baseRender=render;
render=function(){
 baseRender();if(!baselineData)return;const x=filtered[index];if(!x){$('frameHistory').hidden=true;return}
 const b=x.baseline,versions=comparisonMode==='baseline';$('beforeTitle').textContent=versions?'优化前 · Qwen 实际最终标签':'审核前 · GroundingDINO + SAM2 全部候选';$('afterTitle').textContent='优化后 · Qwen 实际最终标签';
 $('before').src=versions?(b?.matched?b.image:x.source):x.before;
 $('before').alt=versions?'优化前千问最终标签':'DINO和SAM2原始候选';
 const history=historicalFindings(x);$('frameHistory').hidden=!(history.length||(versions&&!b?.matched));$('frameHistory').innerHTML=(versions&&!b?.matched?`<b class="orange">未进行版间比较</b><div>${esc(b?.reason||'没有可用旧版记录')}；左侧仅显示原图。</div>`:'')+(history.length?'<b>优化前本帧的历史发现</b>'+history.map(f=>`<div>${esc(f.message||'')}</div>`).join('')+'<div class="muted">这些是旧版问题，是否解决请看新版结果和新版质量复查。</div>':'');
 document.querySelectorAll('[data-object]').forEach(row=>{const o=x.objects[Number(row.dataset.object)],cell=document.createElement('td');cell.className='baseline-cell';cell.textContent=o.baseline_match?.matched?readableStatus(o.baseline_match.object):'未匹配';row.append(cell)});
 document.querySelectorAll('.thumb').forEach(t=>{const frame=filtered[Number(t.dataset.index)];t.querySelector('img').src=versions&&frame.baseline?.matched?frame.baseline.image:frame.before});
 $('notice').innerHTML=versions?'左侧为<b>优化前的实际最终标签</b>，右侧为<b>本次优化后的实际最终标签</b>。两版仅绘 retained=true 的目标。<span class="orange">待确定保存在候选与证据记录中，不等于“不是目标”，也不视为已完成标签。</span> 图像与对象对应关系经过严格核对。':'左侧为 DINO＋SAM2 全部候选，右侧为优化后的实际最终标签。<span class="orange">待确定不删除原始候选，但暂不导出为确定标签；待定图片不视为空背景或已通过。</span>';
};
versionControls();renderFilter();
</script>'''


HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>隧道视频 · 标注与语义审核对比</title>
<style>
:root{color-scheme:dark;--bg:#09121d;--panel:#111f2d;--border:#283c50;--muted:#9eb1c4;--text:#edf4fc;--blue:#79bfff;--orange:#ffb454;--red:#ff7575}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif}header{padding:22px 28px 14px;background:#101d2b;border-bottom:1px solid var(--border)}h1{font-size:23px;margin:0 0 4px;font-weight:650}.subtitle,.muted{color:var(--muted)}.stats{display:flex;gap:10px;flex-wrap:wrap;margin:17px 0 12px}.stat{border:1px solid var(--border);border-radius:9px;padding:8px 17px;background:#132333;min-width:105px}.stat strong{font-size:22px;display:block;line-height:1.25}.stat span{color:var(--muted);font-size:12px}.notice{font-size:13px;color:#cad8e7}.orange{color:var(--orange)}.red{color:var(--red)}nav{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:16px 0 3px}button,select{font:inherit;background:#1a2c3f;color:var(--text);border:1px solid #39536a;padding:7px 12px;border-radius:6px;cursor:pointer}button:hover{background:#26415b}button.active{border-color:#75b8ff;background:#1f4263}button:disabled{opacity:.4;cursor:default}.spacer{flex:1}main{padding:16px 22px;display:grid;grid-template-columns:minmax(0,1fr) 355px;gap:16px}.panel{background:var(--panel);border:1px solid var(--border);border-radius:10px;overflow:hidden}.panel-head{padding:12px 15px;border-bottom:1px solid var(--border)}.frame-title{font-size:16px;font-weight:650;overflow-wrap:anywhere}.frame-meta{font-size:12px;color:var(--muted);margin-top:4px;overflow-wrap:anywhere}.views{display:grid;grid-template-columns:1fr 1fr;gap:10px;padding:10px}.view{min-width:0;background:#030911;border-radius:5px;overflow:hidden}.view h2{font-size:13px;font-weight:500;margin:0;padding:9px 10px;background:#16283a}.view img{width:100%;display:block;cursor:zoom-in}.legend{padding:0 13px 12px;color:var(--muted);font-size:12px}.object-wrap{max-height:355px;overflow:auto}table{border-collapse:collapse;width:100%;font-size:12px}th{text-align:left;position:sticky;top:0;background:#172a3c;color:var(--muted);font-weight:500}th,td{padding:8px 7px;border-bottom:1px solid #24374a}tbody tr{cursor:pointer}tbody tr:hover,tbody tr.selected{background:#24405a}.badge{font-size:11px;white-space:nowrap;color:#a7dfb6}.badge.change{color:var(--red)}.badge.uncertain{color:var(--orange)}.detail{padding:12px 14px}.detail h3{font-size:14px;margin:0 0 7px}.model{padding:9px 10px;background:#0b1723;border-radius:6px;margin:8px 0;font-size:12px;overflow-wrap:anywhere}.model b{color:#c9dff6}.model p{margin:3px 0}.reason{font-size:12px;color:var(--muted)}.zoom-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px}.zoom-grid canvas{width:100%;background:#020811;border:1px solid #2d455d}.zoom-label{font-size:11px;color:var(--muted)}.thumbs{display:grid;grid-template-columns:repeat(auto-fill,minmax(125px,1fr));gap:8px;margin-top:12px}.thumb{background:#111f2d;border:1px solid #283c50;border-radius:6px;padding:4px;cursor:pointer;text-align:left}.thumb.active{border-color:#79bfff}.thumb img{width:100%;aspect-ratio:4/3;object-fit:contain;background:#020811;display:block}.thumb .cap{font-size:11px;padding:4px 3px;color:var(--muted)}footer{padding:7px 26px 24px;font-size:12px;color:var(--muted)}a{color:#8dc5ff}.empty{padding:30px;color:var(--muted)}dialog{background:#07121c;color:white;border:1px solid #3c5570;border-radius:8px;max-width:98vw;max-height:97vh;padding:12px}dialog::backdrop{background:#000c}dialog img{max-width:94vw;max-height:85vh;display:block}dialog button{margin:0 0 8px}.filter-count{font-size:13px;color:var(--muted)}@media(max-width:1100px){main{grid-template-columns:1fr}.object-wrap{max-height:250px}.detail{display:grid;grid-template-columns:1fr 1fr;gap:12px}.views{gap:6px}}@media(max-width:650px){header{padding:16px}main{padding:10px}.views,.detail{grid-template-columns:1fr}.stat{min-width:80px;padding:6px 10px}.stat strong{font-size:19px}h1{font-size:19px}}
</style></head><body>
<header><h1>隧道视频 · 标注与语义审核对比</h1><div class="subtitle">GroundingDINO + SAM2 检测与分割 → Qwen 独立语义初查与复核</div><div id="stats" class="stats"></div><div id="qualityReview" hidden style="margin:12px 0;padding:13px 16px;border:2px solid #e78179;border-radius:8px;background:#34232b"></div><div id="notice" class="notice"></div>
<nav><button data-filter="all" class="active">全部图片</button><button id="changeFilter" data-filter="change">有改类建议</button><button id="deleteFilter" data-filter="deleted">有删除误检</button><button id="duplicateFilter" data-filter="duplicate">有去重目标</button><button data-filter="uncertain">有待确定目标</button><span id="filterCount" class="filter-count"></span><span class="spacer"></span><button id="prev">← 上一张</button><select id="jump" aria-label="选择图片"></select><button id="next">下一张 →</button></nav></header>
<main><section><div class="panel"><div class="panel-head"><div id="frameTitle" class="frame-title"></div><div id="frameMeta" class="frame-meta"></div><div id="readiness" style="margin-top:8px;font-weight:650"></div><div id="frameQuality" hidden style="margin-top:10px;padding:10px 13px;border-left:4px solid #ef8b78;background:#35232a"></div></div><div id="views" class="views"><div class="view"><h2>审核前 · GroundingDINO + SAM2 全部候选</h2><img id="before" alt="GroundingDINO与SAM2原始标注"></div><div class="view"><h2 id="afterTitle">审核后 · Qwen 类别建议</h2><img id="after" alt="千问审核结果"></div></div><div class="legend">点击大图查看原尺寸；点击右侧目标行查看同一目标的放大及判断依据。键盘 ← / → 切换图片。</div></div><div id="thumbs" class="thumbs"></div></section>
<aside class="panel"><div class="panel-head"><b>当前图片的全部候选与去向</b><div class="muted" style="font-size:12px">目标编号与图上 # 编号一致，未保留候选也可查询</div></div><div class="object-wrap"><table><thead><tr><th>目标</th><th>原类</th><th id="classColumn">建议显示</th><th>结论</th></tr></thead><tbody id="objects"></tbody></table></div><div id="detail" class="detail"></div></aside></main>
<footer id="footer"></footer><dialog id="modal"><button id="closeModal">关闭（Esc）</button><img id="modalImage" alt="标注原尺寸图"></dialog>
<script id="payload" type="application/json">__PAYLOAD__</script><script>
'use strict';
const data=JSON.parse(document.getElementById('payload').textContent),$=id=>document.getElementById(id),finalMode=Boolean(data.final_mode),labels={change:'改类',keep:'保留',delete:'删除误检',deleted:'删除误检',duplicate:'去重',retained:'保留',uncertain:'待确定',unchecked:'未审核'};
const colors={bus:'#ff92cf',bicycle:'#efbf72',car:'#55df9d',motorcycle:'#d49dff',person:'#fff080',rider:'#9ae0ef',train:'#b2a7f5',truck:'#69baff',van:'#c9a3ff'};
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let mode='all',filtered=data.images,index=0,selected=0,imageToken=0;
function stat(value,label){return `<div class="stat"><strong>${value}</strong><span>${label}</span></div>`}
const qa=data.quality_review,qaStatuses={needs_improvement:'需要改进 · 当前试跑未通过质量复查',failed:'未通过质量复查',passed:'质量复查通过',in_progress:'质量复查进行中'},severityLabels={error:'错误',warning:'注意',info:'说明'};
if(qa){$('qualityReview').hidden=false;$('qualityReview').innerHTML=`<strong style="font-size:17px">质量复查：${esc(qaStatuses[qa.status]||qa.status||'已提供记录')}</strong><div style="margin-top:5px">${esc(qa.summary||'')}</div><div class="muted" style="font-size:12px;margin-top:5px">${qa.findings.length} 条逐帧发现；复查说明独立于模型结果，不修改框、标签、统计或 ready 状态。ready 表示流程状态，不表示复查通过。</div>`;if(qa.status==='passed'){$('qualityReview').style.borderColor='#69bfa0';$('qualityReview').style.background='#16332b'}}
function renderFrameQuality(x){const findings=x?(qa?.findings||[]).filter(f=>f.image_id!=null?String(f.image_id)===String(x.id):f.frame_index!=null&&String(f.frame_index)===String(x.frame_index)):[];$('frameQuality').hidden=!findings.length;$('frameQuality').innerHTML=findings.length?'<b>本帧质量复查发现</b>'+findings.map(f=>`<div style="margin-top:5px"><span class="${f.severity==='error'?'red':'orange'}">[${esc(severityLabels[f.severity]||f.severity||'说明')}]</span> ${esc(f.message||'')}</div>`).join(''):''}
$('stats').innerHTML=finalMode?stat(data.summary.images,'试跑图片')+stat(data.summary.objects,'输入候选')+stat(data.summary.final_objects,'最终目标')+stat(data.summary.changed_objects,'最终改类')+stat(data.summary.deleted_objects,'删除误检')+stat(data.summary.duplicate_objects,'去重')+stat(data.summary.uncertain_objects+data.summary.unchecked_objects,'待确定 / 未审核'):stat(data.summary.images,'试跑图片')+stat(data.summary.objects,'检测目标')+stat(data.summary.decisions.keep||0,'保留原类')+stat(data.summary.decisions.change||0,'建议改类')+stat(data.summary.decisions.uncertain||0,'疑难保留')+stat(data.summary.changed_images,'含改类建议的图片');
$('notice').innerHTML=finalMode?'右侧是导出文件中的<b>最终标签</b>，仅绘制 retained=true 的目标。千问验证目标是否存在并决定类别；<span class="red">红框＝最终改类</span>。误检、重复和待确定候选不画入最终标签，但完整保留在右侧记录中。<span class="orange">有待确定候选的图片暂未纳入 ready，不视为空背景或已通过。</span>':'右侧为模型的<b>类别建议</b>，不是人工确认结果。前后目标框坐标完全相同；<span class="red">红框＝建议改类</span>，<span class="orange">橙框＝疑难，仍保留原类</span>。千问不在此步骤补框或删除目标。';
$('afterTitle').textContent=finalMode?'审核后 · Qwen 最终标签':'审核后 · Qwen 类别建议';$('classColumn').textContent=finalMode?'最终类别':'建议显示';$('changeFilter').textContent=finalMode?'有最终改类':'有改类建议';$('deleteFilter').hidden=!finalMode;$('duplicateFilter').hidden=!finalMode;
$('footer').textContent=`生成时间：${data.generated_at}。${finalMode?'最终标签是当前自动流程的实际输出，尚不等于人工核准或精度评估。':'此报告仅展示模型输出，不代表精度评估。'}未检测出的目标不会出现在语义审核列表。`;
function effectiveStatus(o){return finalMode?(o.final_status==='retained'&&o.suggested!==o.original?'change':o.final_status):o.decision}
function matches(o,filter){const status=effectiveStatus(o);return status===filter||(filter==='uncertain'&&status==='unchecked')}
function imageCounts(x){return finalMode?`最终 ${x.final_objects} · 改类 ${x.counts.change||0}<br>删除 ${x.counts.deleted||0} · 去重 ${x.counts.duplicate||0}<br><span class="orange">待确定 ${(x.counts.uncertain||0)+(x.counts.unchecked||0)}${x.training_ready?'':' · 未 ready'}</span>`:`<span class="red">改类 ${x.counts.change||0}</span> · <span class="orange">疑难 ${x.counts.uncertain||0}</span>`}
function renderFilter(){filtered=data.images.filter(x=>mode==='all'||x.objects.some(o=>matches(o,mode)));index=0;document.querySelectorAll('[data-filter]').forEach(x=>x.classList.toggle('active',x.dataset.filter===mode));$('filterCount').textContent=`当前 ${filtered.length} / ${data.images.length} 张`;$('jump').innerHTML=filtered.map((x,i)=>`<option value="${i}">${i+1} / ${filtered.length} · 第 ${x.number} 张</option>`).join('');$('thumbs').innerHTML=filtered.map((x,i)=>`<button class="thumb" data-index="${i}"><img loading="lazy" src="${esc(x.before)}" alt="第${x.number}张"><div class="cap">#${x.number} · ${x.objects.length} 候选<br>${imageCounts(x)}</div></button>`).join('');document.querySelectorAll('.thumb').forEach(x=>x.onclick=()=>{index=Number(x.dataset.index);render();window.scrollTo({top:0,behavior:'smooth'})});render()}
function render(){const x=filtered[index];renderFrameQuality(x);$('prev').disabled=index<=0;$('next').disabled=index>=filtered.length-1;$('jump').value=index;document.querySelectorAll('.thumb').forEach(t=>t.classList.toggle('active',Number(t.dataset.index)===index));if(!x){$('frameTitle').textContent='当前筛选没有图片';$('frameMeta').textContent='';$('readiness').textContent='';$('views').style.display='none';$('objects').innerHTML='';$('detail').innerHTML='<div class="empty">没有对应结果</div>';return}$('views').style.display='grid';$('frameTitle').textContent=`第 ${x.number} 张 / ${data.images.length} · ${x.id}`;$('frameMeta').textContent=`${x.width} × ${x.height} ｜ 来源：${x.source_video||'图片输入'} ｜ 帧 ${x.frame_index??'—'} ｜ ${x.timestamp_seconds==null?'':Number(x.timestamp_seconds).toFixed(2)+' 秒'}`;$('readiness').className=x.training_ready?'muted':'orange';$('readiness').textContent=!finalMode?'':!x.training_ready?'待确定 / 未审核候选尚未解决：本图暂未纳入 ready；右侧无框不表示空背景或通过。':x.final_objects===0?'本图已进入 ready；最终标签为空。仅表示当前候选已处理，不是人工确认无漏检。':`本图已进入 ready · 最终保留 ${x.final_objects} 个目标`;$('before').src=x.before;$('after').src=x.after;$('objects').innerHTML=x.objects.map((o,i)=>{const status=effectiveStatus(o);return `<tr data-object="${i}"><td>#${o.index}</td><td>${esc(o.original)}</td><td>${finalMode&&!o.retained?'—':esc(o.suggested)}</td><td><span class="badge ${status==='uncertain'||status==='unchecked'?'uncertain':status==='change'||status==='deleted'?'change':''}">${labels[status]||esc(status)}</span></td></tr>`}).join('');selected=Math.max(0,x.objects.findIndex(o=>effectiveStatus(o)==='change'));document.querySelectorAll('[data-object]').forEach(t=>t.onclick=()=>{selected=Number(t.dataset.object);renderDetail()});renderDetail()}
function evidence(value,title){if(!value)return `<div class="model"><b>${title}</b><p class="muted">未触发 / 无记录</p></div>`;return `<div class="model"><b>${title}：${esc(value.class_name||value.class||'unknown')}</b>${value.target_presence!=null?`<p>目标存在性：${esc(value.target_presence)}</p>`:''}<p>形态：${esc(value.body_type||'—')} · 可辨性：${esc(value.readability||'—')}</p><p>备选：${esc(value.alternative||'none')}</p><p>${esc(value.evidence||value.parse_error||'无文字依据')}</p>${value.format_warnings?.length?`<p class="orange">格式提示：${esc(value.format_warnings.join(', '))}</p>`:''}</div>`}
function renderDetail(){const x=filtered[index],o=x?.objects[selected];document.querySelectorAll('[data-object]').forEach(t=>t.classList.toggle('selected',Number(t.dataset.object)===selected));if(!o){$('detail').innerHTML='<div class="empty">此图没有 DINO 候选。语义审核未进行全图漏检补标。</div>';return}const s=o.semantic,status=effectiveStatus(o),rightName=finalMode?(o.retained?o.suggested:labels[status]):o.suggested;$('detail').innerHTML=`<div><h3>#${o.index} · ${esc(o.original)} → ${esc(rightName)}</h3><div class="zoom-grid"><div><div class="zoom-label">审核前</div><canvas id="zoomBefore" width="360" height="300"></canvas></div><div><div class="zoom-label">${finalMode?'最终输出':'审核建议'}</div><canvas id="zoomAfter" width="360" height="300"></canvas></div></div><p class="reason">${esc(o.final_reason||s?.reason||'无语义审核记录')}<br>${s?.target_presence!=null?'目标存在性：'+esc(s.target_presence)+'。':''}${o.duplicate_of?'重复于 '+esc(o.duplicate_of)+'。':''}<br>原框：[${o.box.map(v=>Number(v).toFixed(1)).join(', ')}]。${finalMode&&!o.retained?'右侧不绘制此候选；它仍保留在审核记录中。':'两侧使用同一原图与同一框。'}</p></div><div>${evidence(s?.primary,'千问初查')}${evidence(s?.recheck,'千问复核')}<div class="reason">${finalMode?'最终去向：'+esc(labels[status]||status)+'。显示与导出标签一致。':'人工采纳状态：'+esc(o.review_action||'尚未人工确认')+'。本页右侧始终展示建议，不代替正式标签。'}</div></div>`;const token=++imageToken,img=new Image();img.onload=()=>{if(token!==imageToken)return;drawZoom($('zoomBefore'),img,o,false);drawZoom($('zoomAfter'),img,o,true)};img.src=x.source}
function drawZoom(canvas,img,o,after){if(!canvas)return;const ctx=canvas.getContext('2d'),b=o.box,bw=b[2]-b[0],bh=b[3]-b[1],cw=Math.min(img.width,Math.max(140,bw*1.65)),ch=Math.min(img.height,Math.max(110,bh*1.65)),x=Math.max(0,Math.min((b[0]+b[2]-cw)/2,img.width-cw)),y=Math.max(0,Math.min((b[1]+b[3]-ch)/2,img.height-ch)),scale=Math.min(canvas.width/cw,(canvas.height-30)/ch),dw=cw*scale,dh=ch*scale,dx=(canvas.width-dw)/2,dy=30+(canvas.height-30-dh)/2;ctx.fillStyle='#020811';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.drawImage(img,x,y,cw,ch,dx,dy,dw,dh);if(after&&finalMode&&!o.retained){ctx.fillStyle='#ffb454';ctx.font='16px sans-serif';ctx.fillText(labels[o.final_status]+' · 无最终框',8,21);return}const name=after?o.suggested:o.original,color=after&&!finalMode&&o.decision==='uncertain'?'#ffb454':after&&o.suggested!==o.original?'#ff7575':(colors[name]||'#ffffff');ctx.strokeStyle=color;ctx.lineWidth=2;ctx.strokeRect(dx+(b[0]-x)*scale,dy+(b[1]-y)*scale,bw*scale,bh*scale);ctx.fillStyle=color;ctx.font='16px sans-serif';ctx.fillText('#'+o.index+' '+name+(after&&!finalMode&&o.decision==='uncertain'?' [?]':''),8,21)}
function move(delta){if(index+delta<0||index+delta>=filtered.length)return;index+=delta;render()}
document.querySelectorAll('[data-filter]').forEach(x=>x.onclick=()=>{mode=x.dataset.filter;renderFilter()});$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);$('jump').onchange=e=>{index=Number(e.target.value);render()};document.addEventListener('keydown',e=>{if($('modal').open||['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))return;if(e.key==='ArrowLeft'){e.preventDefault();move(-1)}if(e.key==='ArrowRight'){e.preventDefault();move(1)}});for(const id of ['before','after'])$(id).onclick=()=>{$('modalImage').src=$(id).src;$('modal').showModal()};$('closeModal').onclick=()=>$('modal').close();renderFilter();
</script></body></html>'''


def build(run, baseline=None):
    run = Path(run).resolve()
    run_info = read_json(run / "run.json", {})
    quality_review = load_quality_review(run)
    baseline = load_baseline(baseline)
    manifest = read_jsonl(run / "manifest.jsonl")
    annotations = read_jsonl(run / "annotations.jsonl")
    config = run_info.get("config", {})
    semantic_config = config.get("semantic", {})
    final_mode = semantic_config.get("mode") == "verify_classify" or semantic_config.get("apply_policy") == "qwen_final"
    if baseline is not None and not final_mode:
        raise ValueError("Version comparison requires final-label mode in both runs")
    definitions = config.get("classes") or read_json(run / "class_definitions.json", [])
    names = {int(c["id"]): c["name"] for c in definitions}
    if not names:
        raise ValueError("Missing class names in run.json or class_definitions.json")
    out = run / "comparison"
    folders = ("before", "after", "pairs", "source", "baseline", "version_pairs")
    for folder in folders:
        (out / folder).mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    for obj in annotations:
        grouped[obj["image_id"]].append(obj)
    images = []
    global_counts = Counter()
    final_counts = Counter()
    original_classes, suggested_classes, transitions = Counter(), Counter(), Counter()
    version_transitions, baseline_counts = Counter(), Counter()
    version_match_counts = Counter()
    for number, frame in enumerate(manifest, 1):
        image_path = frame_path(run, frame)
        baseline_match = match_baseline(baseline, frame, image_path)
        objects = []
        frame_counts = Counter()
        for ordinal, obj in enumerate(grouped.get(frame["id"], []), 1):
            detection = obj["detection"]
            semantic = obj.get("semantic")
            original = names[int(detection["class_id"])]
            decision = semantic.get("decision", "unchecked") if semantic else "unchecked"
            if decision not in STATUS_ZH:
                raise ValueError(f"Unknown semantic decision: {decision}")
            suggested = original
            final_status, retained, final_reason, duplicate_of = None, True, None, None
            if final_mode:
                final_status = obj.get("final_status")
                if final_status not in {"retained", "deleted", "uncertain", "duplicate", "unchecked"}:
                    raise ValueError(f"Missing/invalid exported final_status: {obj['id']}")
                retained = obj.get("retained")
                if type(retained) is not bool or retained != (final_status == "retained"):
                    raise ValueError(f"Inconsistent retained/final_status: {obj['id']}")
                if retained:
                    final_id = obj.get("class_id")
                    if final_id is None or names.get(int(final_id)) != obj.get("class_name"):
                        raise ValueError(f"Invalid exported final class: {obj['id']}")
                    suggested = obj["class_name"]
                    if original != suggested:
                        transitions[f"{original} -> {suggested}"] += 1
                else:
                    suggested = None
                    if obj.get("class_id") is not None or obj.get("class_name") is not None:
                        raise ValueError(f"Non-retained candidate must not have final class: {obj['id']}")
                final_reason, duplicate_of = obj.get("final_reason"), obj.get("duplicate_of")
                final_counts[final_status] += 1
            elif decision == "change":
                proposed_id = semantic.get("proposed_class_id")
                if proposed_id is None or int(proposed_id) not in names:
                    raise ValueError(f"Invalid class-change proposal for {obj['id']}")
                suggested = names[int(proposed_id)]
                if suggested == original:
                    raise ValueError(f"Change has same original and proposed class for {obj['id']}")
                transitions[f"{original} -> {suggested}"] += 1
            objects.append({"index": ordinal, "id": obj["id"], "box": detection["box_xyxy"],
                            "original": original, "suggested": suggested, "decision": decision,
                            "semantic": semantic, "review_action": obj.get("review_action"),
                            "retained": retained, "final_status": final_status,
                            "final_reason": final_reason, "duplicate_of": duplicate_of,
                            "detection": detection,
                            "temporal": attach_temporal_assets(run, out, semantic)})
            display_status = ("change" if retained and suggested != original else final_status) if final_mode else decision
            frame_counts[display_status] += 1
            global_counts[decision] += 1
            original_classes[original] += 1
            if retained:
                suggested_classes[suggested] += 1
        final_objects = sum(o["retained"] for o in objects)
        if final_mode:
            if type(frame.get("training_ready")) is not bool or frame.get("final_objects") != final_objects:
                raise ValueError(f"Missing/inconsistent exported training_ready/final_objects: {frame['id']}")
            training_ready = frame["training_ready"]
            unresolved = frame_counts["uncertain"] + frame_counts["unchecked"]
            if training_ready and unresolved:
                raise ValueError(f"Ready frame has unresolved candidates: {frame['id']}")
        else:
            training_ready = None
        frame_transitions = Counter()
        if baseline_match and baseline_match["matched"]:
            version_match_counts["matched_images"] += 1
            baseline_counts.update(baseline_match["counts"])
            old_by_id = {o["id"]: o for o in baseline_match["objects"]}
            if len(old_by_id) != len(baseline_match["objects"]):
                raise ValueError(f"Duplicate object IDs in baseline image: {frame['id']}")
            matched_ids = set()
            for obj in objects:
                old = old_by_id.get(obj["id"])
                if old is None or old["original"] != obj["original"] or len(old["box"]) != len(obj["box"]) or any(abs(float(a)-float(b)) > 1e-4 for a, b in zip(old["box"], obj["box"])):
                    obj["baseline_match"] = {"matched": False, "reason": "未找到同 ID、原类和完全相同坐标的候选，不统计目标级版间变化"}
                    version_match_counts["unmatched_new_objects"] += 1
                    continue
                matched_ids.add(obj["id"])
                obj["baseline_match"] = {"matched": True, "object": old}
                transition = old["final_status"] + " -> " + obj["final_status"]
                obj["version_transition"] = transition
                frame_transitions[transition] += 1
                version_transitions[transition] += 1
                version_match_counts["matched_objects"] += 1
            version_match_counts["unmatched_old_objects"] += len(old_by_id) - len(matched_ids)
        elif baseline_match:
            version_match_counts["unmatched_images"] += 1
        safe_name = f"{number:03d}"
        with Image.open(image_path) as opened:
            source = ImageOps.exif_transpose(opened).convert("RGB")
            width, height = source.size
            for obj in objects:
                x1, y1, x2, y2 = obj["box"]
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    raise ValueError(f"Invalid bounding box: {obj['id']}: {obj['box']}")
            before = annotate(source, objects, False, final_mode)
            after = annotate(source, objects, True, final_mode)
            source.save(out / "source" / (safe_name + ".jpg"), quality=95)
            before.save(out / "before" / (safe_name + ".jpg"), quality=94)
            after.save(out / "after" / (safe_name + ".jpg"), quality=94)
            title = f"#{number:02d}  {frame['id']}"
            if final_mode:
                state = "已进入 ready" if training_ready else "待确定，未进入 ready"
                subtitle = f"{len(objects)} 候选 → {final_objects} 最终 · 改类 {frame_counts['change']} · 删除 {frame_counts['deleted']} · 去重 {frame_counts['duplicate']} · {state}"
            else:
                subtitle = f"{len(objects)} 个目标 · {frame_counts['change']} 个改类建议 · {frame_counts['uncertain']} 个疑难（保留原类）"
            pair_image(before, after, title, subtitle, final_mode=final_mode).save(out / "pairs" / (safe_name + ".jpg"), quality=92)
            if baseline_match and baseline_match["matched"]:
                for obj in baseline_match["objects"]:
                    x1, y1, x2, y2 = obj["box"]
                    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                        raise ValueError(f"Invalid baseline bounding box: {obj['id']}")
                old_final = annotate(source, baseline_match["objects"], True, True)
                old_final.save(out / "baseline" / (safe_name + ".jpg"), quality=94)
                version_subtitle = f"最终目标 {baseline_match['final_objects']} → {final_objects} · 原删除→保留 {frame_transitions['deleted -> retained']} · 原删除→待定 {frame_transitions['deleted -> uncertain']} · 同一原图 SHA256 已核对"
                pair_image(old_final, after, title, version_subtitle, final_mode=True, baseline=True).save(out / "version_pairs" / (safe_name + ".jpg"), quality=92)
                baseline_match["image"] = f"baseline/{safe_name}.jpg"
                baseline_match["pair"] = f"version_pairs/{safe_name}.jpg"
                baseline_match["transitions"] = dict(frame_transitions)
        images.append({"number": number, "id": frame["id"], "width": width, "height": height,
                       "source_video": frame.get("source_video") or frame.get("source_path") or frame.get("source"),
                       "frame_index": frame.get("source_frame", frame.get("frame_index", frame.get("original_frame_index"))),
                       "timestamp_seconds": frame.get("timestamp_seconds", frame.get("time_seconds")),
                       "before": f"before/{safe_name}.jpg", "after": f"after/{safe_name}.jpg",
                       "pair": f"pairs/{safe_name}.jpg", "source": f"source/{safe_name}.jpg",
                       "objects": objects, "counts": dict(frame_counts), "metadata": frame,
                       "training_ready": training_ready, "final_objects": final_objects,
                       "baseline": baseline_match})
    unknown = set(grouped) - {f["id"] for f in manifest}
    if unknown:
        raise ValueError(f"Annotations refer to missing manifest frames: {sorted(unknown)}")
    summary = {"images": len(images), "objects": len(annotations), "decisions": dict(global_counts),
               "changed_images": sum(bool(f["counts"].get("change")) for f in images),
               "uncertain_images": sum(bool(f["counts"].get("uncertain")) for f in images),
               "empty_images": sum(not f["objects"] for f in images),
               "original_classes": dict(original_classes), "suggested_classes": dict(suggested_classes),
               "transitions": dict(transitions), "boxes_unchanged": True,
               "display_policy": "Only change decisions use proposed classes. Uncertain keeps original. No human acceptance implied.",
               "run_path": str(run)}
    if final_mode:
        summary.update({"final_objects": final_counts["retained"], "changed_objects": sum(transitions.values()),
                        "deleted_objects": final_counts["deleted"], "duplicate_objects": final_counts["duplicate"],
                        "uncertain_objects": final_counts["uncertain"], "unchecked_objects": final_counts["unchecked"],
                        "ready_images": sum(f["training_ready"] for f in images),
                        "pending_images": sum(not f["training_ready"] for f in images),
                        "final_empty_ready_images": sum(f["training_ready"] and f["final_objects"] == 0 for f in images),
                        "final_classes": dict(suggested_classes), "final_statuses": dict(final_counts),
                        "display_policy": "Actual exported final labels: draw only retained=true with exported class_name. Deleted, duplicate and uncertain/unchecked candidates remain in records. Unresolved frames are not ready or verified negatives."})
    if baseline is not None:
        summary["baseline"] = {"run_path": str(baseline["run"]), "match_counts": dict(version_match_counts),
                               "final_statuses": dict(baseline_counts), "transitions": dict(version_transitions),
                               "deleted_to_retained": version_transitions["deleted -> retained"],
                               "deleted_to_uncertain": version_transitions["deleted -> uncertain"],
                               "comparison_policy": "Frames require identical ID and actual SHA256 matching both manifests. Object transitions require identical ID, original class and box coordinates. Baseline QA describes historical findings only."}
    data = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "summary": summary, "classes": definitions, "images": images, "final_mode": final_mode,
            "quality_review": quality_review,
            "baseline": {"run_path": str(baseline["run"]), "quality_review": baseline["quality_review"]} if baseline is not None else None}
    write_json(out / "data.json", data)
    write_json(out / "summary.json", summary)
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    html = HTML.replace("__PAYLOAD__", payload).replace("</body></html>", VERSION_HTML + "</body></html>")
    (out / "index.html").write_text(html, encoding="utf-8")
    for page in range(math.ceil(len(images) / 6)):
        selected = images[page * 6:(page + 1) * 6]
        thumbs = []
        for item in selected:
            with Image.open(out / item["pair"]) as pair:
                thumb = pair.copy()
                thumb.thumbnail((1200, 600), Image.Resampling.LANCZOS)
                thumbs.append(thumb)
        tile_h = max(t.height for t in thumbs)
        sheet = Image.new("RGB", (2424, 80 + 3 * (tile_h + 12)), "#09121d")
        draw = ImageDraw.Draw(sheet)
        comparison_title = "Qwen 最终标签" if final_mode else "Qwen 类别建议"
        draw.text((16, 12), f"标注 / {comparison_title}对比 · 第 {page+1} 页 · {len(images)} 张试跑", font=font(27), fill="#edf4fc")
        overview_note = "每组左：全部原候选；右：实际最终标签。删除/去重/待定不绘框；待定图未进入 ready，不等于空背景。" if final_mode else "每组左：原标注；右：语义建议。红色：改类；橙色：疑难保留。建议尚未人工确认。"
        draw.text((16, 49), overview_note, font=font(17), fill="#acbfd0")
        for i, thumb in enumerate(thumbs):
            sheet.paste(thumb, (8 + (i % 2) * 1208, 80 + (i // 2) * (tile_h + 12)))
        sheet.save(out / f"overview_{page+1:02d}.jpg", quality=92)
        if baseline is not None:
            version_sheet = Image.new("RGB", sheet.size, "#09121d")
            draw = ImageDraw.Draw(version_sheet)
            draw.text((16, 12), f"优化前 / 优化后最终标签 · 第 {page+1} 页 · {len(images)} 张试跑", font=font(27), fill="#edf4fc")
            draw.text((16, 49), "同一帧图片哈希核对后比较；右侧仅绘实际保留目标，待定保存在记录中，不能作为无目标结论。", font=font(17), fill="#acbfd0")
            for i, item in enumerate(selected):
                if item["baseline"] and item["baseline"].get("matched"):
                    with Image.open(out / item["baseline"]["pair"]) as pair:
                        thumb = pair.copy()
                        thumb.thumbnail((1200, 600), Image.Resampling.LANCZOS)
                        version_sheet.paste(thumb, (8 + (i % 2) * 1208, 80 + (i // 2) * (tile_h + 12)))
                else:
                    draw.text((20 + (i % 2) * 1208, 110 + (i // 2) * (tile_h + 12)), f"#{item['number']} 未通过同图匹配，未进行版间比较", font=font(22), fill="#ffb454")
            version_sheet.save(out / f"version_overview_{page+1:02d}.jpg", quality=92)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--baseline", type=Path, help="Previous final-label run; compare only exact matching frames")
    args = parser.parse_args()
    print(json.dumps(build(args.run, args.baseline), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
