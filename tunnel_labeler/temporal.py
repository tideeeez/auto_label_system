"""Traceable neighbouring-video evidence; never assigns classes or deletes boxes.

Associations are continuous KLT tracks with forward/backward and RANSAC gates.
A broken track is stopped, never re-detected at a nearby vehicle. All reported
boxes remain in the extracted image's crop coordinate system. RGB evidence is
decoded from the original video, not generated or enhanced.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw


def _key(path):
    return str(Path(path).resolve()).casefold()


def _bounds(box, width, height, pad=0.0):
    x1, y1, x2, y2 = map(float, box)
    dx, dy = (x2-x1)*pad, (y2-y1)*pad
    return [max(0, math.floor(x1-dx)), max(0, math.floor(y1-dy)),
            min(width, math.ceil(x2+dx)), min(height, math.ceil(y2+dy))]


def _patch(image, box):
    x1, y1, x2, y2 = _bounds(box, image.shape[1], image.shape[0])
    return image[y1:y2, x1:x2]


def _similarity(a, b):
    if a.size == 0 or b.size == 0:
        return -1.0
    a = cv2.resize(a, (32, 32)).astype(np.float32)
    b = cv2.resize(b, (32, 32)).astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    norm = float(np.linalg.norm(a)*np.linalg.norm(b))
    return float((a*b).sum()/norm) if norm > 1e-6 else 0.0


class _VideoWindow:
    """Bounded RGB crop cache with exact sequential frame numbering.

    Some supplied surveillance MP4s advertise false frame counts. We count
    successful grabs instead of trusting duration, CAP_PROP_POS_FRAMES or seeks.
    A backward cache miss restarts decoding, but normal ascending batches reuse
    the shared window and decode the input only once.
    """
    def __init__(self, meta, maximum=512):
        self.meta = meta
        self.maximum = maximum
        self.cache = OrderedDict()
        self.capture = None
        self.position = -1
        self.eof = False
        self._open()

    def _open(self):
        if self.capture is not None:
            self.capture.release()
        self.capture = cv2.VideoCapture(self.meta['source_path'])
        if not self.capture.isOpened():
            raise RuntimeError('Cannot open temporal source video')
        self.position = -1
        self.eof = False

    def get(self, index):
        if index < 0:
            return None
        if index in self.cache:
            return self.cache[index]
        if index <= self.position:
            self._open()
        # Keep the look-back window while advancing. Never decode irrelevant
        # RGB frames far before the first requested temporal window.
        while self.position < index and not self.eof:
            if not self.capture.grab():
                self.eof = True
                break
            self.position += 1
            if self.position < index-self.maximum+1:
                continue
            ok, bgr = self.capture.retrieve()
            if not ok:
                raise RuntimeError(f'Cannot decode temporal frame {self.position}')
            x1, y1, x2, y2 = self.meta['crop_xyxy']
            if x1 < 0 or y1 < 0 or x2 > bgr.shape[1] or y2 > bgr.shape[0]:
                raise ValueError('Temporal crop lies outside source video')
            rgb = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            target = (int(self.meta['width']), int(self.meta['height']))
            if (rgb.shape[1], rgb.shape[0]) != target:
                rgb = cv2.resize(rgb, target, interpolation=cv2.INTER_AREA)
            self.cache[self.position] = rgb
            while len(self.cache) > self.maximum:
                self.cache.popitem(last=False)
        return self.cache.get(index)

    def close(self):
        if self.capture is not None:
            self.capture.release()
        self.capture = None
        self.cache.clear()


class TemporalEvidenceProvider:
    """CPU-only evidence provider used by SemanticReviewer.

    ``config`` may be the temporal submapping, a semantic mapping containing
    ``temporal``, or the whole pipeline config. ``frame_meta_by_imagepath`` is
    an image-path -> extraction metadata mapping (manifest rows also work).
    ``for_item`` only consumes id/image_path/box_xyxy/optional mask_rle; it
    deliberately does not consume the detector class or confidence.
    """
    def __init__(self, config, frame_meta_by_imagepath, output_dir):
        if 'semantic' in config:
            config = config['semantic']
        config = config.get('temporal', config)
        self.config = {
            'enabled': True, 'offset_seconds': [.4, .8, 1.6, 2.4, 3.2],
            'step_frames': 2, 'max_views_per_direction': 2,
            'small_short_side': 48, 'small_area_fraction': .015,
            'dark_mean': 85, 'max_box_area_fraction': .20,
            'min_points': 5, 'max_fb_error': 1.2,
            'min_inlier_fraction': .55, 'min_local_ncc': .35,
            'max_total_scale': 4.0, 'min_total_scale': .30,
            'max_rotation_degrees': 9, 'max_cache_frames': 512,
            'crop_padding': .20, 'context_padding': .8,
            **config,
        }
        offsets = self.config['offset_seconds']
        if not isinstance(offsets, (list, tuple)) or not offsets or not all(
                isinstance(value, (int, float)) and math.isfinite(value) and value > 0 for value in offsets):
            raise ValueError('temporal.offset_seconds must be a nonempty list of positive seconds')
        for key in ('step_frames', 'max_views_per_direction', 'min_points', 'max_cache_frames'):
            if not isinstance(self.config[key], int) or self.config[key] < 1:
                raise ValueError(f'temporal.{key} must be a positive integer')
        self.meta = {_key(k): dict(v) for k, v in frame_meta_by_imagepath.items()}
        self.root = Path(output_dir) / 'temporal_evidence'
        self.windows = OrderedDict()
        self.results = {}
        self.signature = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()

    def _window(self, meta):
        key = (_key(meta['source_path']), tuple(meta['crop_xyxy']), meta['width'], meta['height'])
        if key not in self.windows:
            # Only two clips can be live; the pipeline processes frame ids in
            # source order. Closing a reader never affects existing evidence.
            while len(self.windows) >= 2:
                self.windows.popitem(last=False)[1].close()
            maximum = max(int(self.config['max_cache_frames']),
                          math.ceil(float(meta['source_fps'])*max(self.config['offset_seconds'])*3))
            self.windows[key] = _VideoWindow(meta, maximum)
        return self.windows[key]

    def _risk(self, item):
        with Image.open(item['image_path']) as opened:
            rgb = np.asarray(opened.convert('RGB'))
        box = list(map(float, item['box_xyxy']))
        p = _patch(rgb, box)
        w, h = box[2]-box[0], box[3]-box[1]
        area_fraction = w*h/(rgb.shape[0]*rgb.shape[1])
        mean = float(cv2.cvtColor(p, cv2.COLOR_RGB2GRAY).mean()) if p.size else 0
        return {'small': min(w, h) < self.config['small_short_side'] or area_fraction < self.config['small_area_fraction'],
                'dark': mean < self.config['dark_mean'],
                'truncated': box[0] < 2 or box[1] < 2 or box[2] > rgb.shape[1]-2 or box[3] > rgb.shape[0]-2,
                'mean_luminance': round(mean, 3), 'area_fraction': round(area_fraction, 6),
                'short_side_pixels': round(min(w, h), 3)}, rgb

    def _features(self, gray, box, mask_rle=None):
        mask = np.zeros(gray.shape, np.uint8)
        x1, y1, x2, y2 = _bounds(box, gray.shape[1], gray.shape[0])
        inset = 1 if min(x2-x1, y2-y1) > 12 else 0
        mask[y1+inset:y2-inset, x1+inset:x2-inset] = 255
        if mask_rle:
            try:
                from pycocotools import mask as mask_utils
                candidate_mask = mask_utils.decode(mask_rle)
                if candidate_mask.shape == gray.shape:
                    masked = mask & (candidate_mask.astype(np.uint8)*255)
                    if np.count_nonzero(masked) > 20:
                        mask = masked
            except (ValueError, TypeError, ImportError):
                pass
        return cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=.005,
                                      minDistance=2, mask=mask, blockSize=3)

    def _track_direction(self, window, item, meta, direction):
        start = int(meta['source_frame'])
        fps = float(meta['source_fps'])
        current_rgb = window.get(start)
        if current_rgb is None:
            return [], [{'direction': direction, 'reason': 'source_frame_unreadable'}], []
        previous = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2GRAY)
        box = np.asarray(item['box_xyxy'], dtype=np.float64)
        original_box = box.copy()
        points = self._features(previous, box, item.get('mask_rle'))
        minimum = int(self.config['min_points'])
        if points is None or len(points) < minimum:
            return [], [{'direction': direction, 'reason': 'insufficient_initial_features',
                         'points': 0 if points is None else len(points)}], []
        initial_count = len(points)
        targets = sorted(set(max(1, round(float(seconds)*fps)) for seconds in self.config['offset_seconds']))
        maximum = targets[-1]
        distances = sorted(set(range(int(self.config['step_frames']), maximum+1, int(self.config['step_frames']))) | set(targets))
        current_index, trace, candidates, rejected = start, [], [], []
        chain_score = 1.0
        for distance in distances:
            index = start + direction*distance
            if index < 0:
                rejected.append({'direction': direction, 'frame_index': index, 'reason': 'before_video_start'})
                break
            rgb = window.get(index)
            if rgb is None:
                rejected.append({'direction': direction, 'frame_index': index, 'reason': 'video_end_or_decode_unavailable'})
                break
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            next_points, status, _ = cv2.calcOpticalFlowPyrLK(
                previous, gray, points, None, winSize=(15, 15), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
            if next_points is None:
                rejected.append({'direction': direction, 'frame_index': index, 'reason': 'optical_flow_failed'})
                break
            back_points, back_status, _ = cv2.calcOpticalFlowPyrLK(
                gray, previous, next_points, None, winSize=(15, 15), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
            if back_points is None:
                rejected.append({'direction': direction, 'frame_index': index, 'reason': 'backward_flow_failed'})
                break
            fb = np.linalg.norm(points[:, 0]-back_points[:, 0], axis=1)
            valid = (status[:, 0] == 1) & (back_status[:, 0] == 1) & (fb <= self.config['max_fb_error'])
            old = points[valid, 0]
            new = next_points[valid, 0]
            if len(old) < minimum:
                rejected.append({'direction': direction, 'frame_index': index,
                                 'reason': 'lost_forward_backward_features', 'remaining_points': len(old)})
                break
            transform, inliers = cv2.estimateAffinePartial2D(
                old, new, method=cv2.RANSAC, ransacReprojThreshold=1.5,
                maxIters=500, confidence=.995, refineIters=10)
            if transform is None or inliers is None:
                rejected.append({'direction': direction, 'frame_index': index, 'reason': 'inconsistent_local_motion'})
                break
            inliers = inliers[:, 0].astype(bool)
            fraction = float(inliers.mean())
            if int(inliers.sum()) < minimum or fraction < self.config['min_inlier_fraction']:
                rejected.append({'direction': direction, 'frame_index': index, 'reason': 'insufficient_motion_consensus',
                                 'inlier_fraction': fraction})
                break
            scale = float(np.hypot(transform[0, 0], transform[1, 0]))
            rotation = float(abs(np.degrees(np.arctan2(transform[1, 0], transform[0, 0]))))
            if not .86 <= scale <= 1.16 or rotation > self.config['max_rotation_degrees']:
                rejected.append({'direction': direction, 'frame_index': index, 'reason': 'implausible_step_scale_or_rotation',
                                 'step_scale': scale, 'rotation_degrees': rotation})
                break
            # Preserve an axis-aligned tight crop without accumulating rotation
            # inflation: rotate center, scale original width and height.
            center = np.array([(box[0]+box[2])/2, (box[1]+box[3])/2, 1]) @ transform.T
            w, h = (box[2]-box[0])*scale, (box[3]-box[1])*scale
            new_box = np.array([center[0]-w/2, center[1]-h/2, center[0]+w/2, center[1]+h/2])
            total_scale = float(w/(original_box[2]-original_box[0]))
            displacement = float(np.linalg.norm(center-(box[:2]+box[2:])/2))
            # Consecutive evidence cannot teleport to another nearby vehicle.
            if displacement > max(8.0, min(w, h)*.42) or not self.config['min_total_scale'] <= total_scale <= self.config['max_total_scale']:
                rejected.append({'direction': direction, 'frame_index': index, 'reason': 'displacement_or_total_scale_gate',
                                 'displacement': displacement, 'total_scale': total_scale})
                break
            visible = _bounds(new_box, gray.shape[1], gray.shape[0])
            visible_fraction = max(0, visible[2]-visible[0])*max(0, visible[3]-visible[1])/(w*h)
            if visible_fraction < .85:
                rejected.append({'direction': direction, 'frame_index': index, 'reason': 'track_leaves_crop'})
                break
            ncc = _similarity(_patch(previous, box), _patch(gray, new_box))
            if ncc < self.config['min_local_ncc']:
                rejected.append({'direction': direction, 'frame_index': index, 'reason': 'appearance_discontinuity', 'local_ncc': ncc})
                break
            score = min(fraction, max(0.0, (ncc+1)/2), max(0.0, 1-float(np.median(fb[valid][inliers]))/3))
            chain_score = min(chain_score, score)
            flow = np.median(new[inliers]-old[inliers], axis=0)
            trace.append({'frame_index': index, 'previous_frame_index': current_index,
                          'box_xyxy': [round(float(v), 3) for v in new_box],
                          'feature_count': int(inliers.sum()), 'initial_feature_count': initial_count,
                          'inlier_fraction': round(fraction, 4), 'median_fb_error': round(float(np.median(fb[valid][inliers])), 4),
                          'local_ncc': round(ncc, 4), 'step_scale': round(scale, 4),
                          'flow_xy': [round(float(v), 3) for v in flow], 'chain_score': round(chain_score, 4)})
            points = new[inliers].reshape(-1, 1, 2).astype(np.float32)
            # No feature replenishment: every surviving feature originates
            # inside this candidate, so a failed chain cannot jump tracks.
            previous, box, current_index = gray, new_box, index
            if distance in targets:
                patch = _patch(gray, box)
                sharpness = float(cv2.Laplacian(patch, cv2.CV_64F).var()) if patch.size else 0
                brightness = float(patch.mean()) if patch.size else 0
                area = float((box[2]-box[0])*(box[3]-box[1]))
                # Choose legible larger/lighter evidence, without interpreting
                # whether it is a vehicle or treating motion as presence proof.
                quality = (math.log1p(area)*.45 + math.log1p(sharpness)*.30 +
                           min(brightness, 160)/160*.25)*chain_score
                candidates.append({'frame_index': index, 'offset_seconds': round((index-start)/fps, 4),
                                   'box_xyxy': [round(float(v), 3) for v in box],
                                   'association_score': round(chain_score, 4),
                                   'association_method': 'continuous_klt_forward_backward_ransac_ncc',
                                   'quality_score': round(quality, 4), 'mean_luminance': round(brightness, 3),
                                   'sharpness': round(sharpness, 3), 'trace_steps': len(trace),
                                   'total_scale': round(total_scale, 4),
                                   'displacement_from_original': round(float(np.linalg.norm((box[:2]+box[2:])/2-(original_box[:2]+original_box[2:])/2)), 3)})
        return candidates, rejected, trace

    def _save_view(self, window, item, meta, view, folder):
        rgb = window.get(view['frame_index'])
        if rgb is None:
            raise RuntimeError('Temporal evidence frame disappeared')
        image = Image.fromarray(rgb)
        crop_box = _bounds(view['box_xyxy'], *image.size, self.config['crop_padding'])
        context_box = _bounds(view['box_xyxy'], *image.size, self.config['context_padding'])
        crop = image.crop(crop_box)
        context = image.crop(context_box)
        b = view['box_xyxy']
        ImageDraw.Draw(context).rectangle((b[0]-context_box[0], b[1]-context_box[1],
                                           b[2]-context_box[0], b[3]-context_box[1]), outline=(0, 255, 80), width=1)
        name = f"f{view['frame_index']:09d}"
        crop_path, context_path = folder/(name+'_crop.png'), folder/(name+'_context.png')
        crop.save(crop_path)
        context.save(context_path)
        image.close()
        crop.close()
        context.close()
        view.update(image_path=str(crop_path.resolve()), context_path=str(context_path.resolve()),
                    image_sha256=hashlib.sha256(crop_path.read_bytes()).hexdigest(),
                    context_sha256=hashlib.sha256(context_path.read_bytes()).hexdigest(),
                    source_frame_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                    crop_xyxy=crop_box, context_xyxy=context_box,
                    source_path=meta['source_path'], source_fps=meta['source_fps'],
                    source_frame_crop_xyxy=meta['crop_xyxy'], target_id=item['id'],
                    resized_image_dimensions=[meta['width'], meta['height']],
                    enhancement='none', original_class_supplied=False)
        return view

    def for_item(self, item: dict[str, Any]):
        cache_key = (str(item['id']), _key(item['image_path']), tuple(item['box_xyxy']))
        if cache_key in self.results:
            return self.results[cache_key]
        risk, _ = self._risk(item)
        result = {'version': 1, 'status': 'unavailable', 'reliable': False, 'views': [], 'risk': risk,
                  'rejected': [], 'trace': {}, 'signature': self.signature,
                  'target_id': item['id'], 'original_class_supplied': False,
                  'association_is_semantic_confirmation': False,
                  'association_score_is_probability': False,
                  'stationary_is_non_target': False}
        meta = self.meta.get(_key(item['image_path']))
        reason = None
        if not self.config['enabled']:
            reason = 'temporal_disabled'
        elif meta is None:
            reason = 'frame_metadata_missing'
        elif not all(k in meta for k in ('source_path', 'source_frame', 'source_fps', 'crop_xyxy', 'width', 'height')) or not meta.get('source_fps'):
            reason = 'video_source_metadata_unavailable'
        elif risk['area_fraction'] > self.config['max_box_area_fraction']:
            reason = 'large_background_candidate_not_tracked'
        elif risk['short_side_pixels'] < 6:
            reason = 'candidate_too_small_for_identity_association'
        if reason:
            result['rejected'].append({'reason': reason})
        else:
            try:
                source = Path(meta['source_path'])
                if not source.is_file():
                    raise FileNotFoundError('Temporal source video is unavailable')
                stat = source.stat()
                if meta.get('source_size') is not None and stat.st_size != meta['source_size']:
                    raise ValueError('Temporal source size differs from extraction record')
                if meta.get('source_mtime_ns') is not None and stat.st_mtime_ns != meta['source_mtime_ns']:
                    raise ValueError('Temporal source mtime differs from extraction record')
                window = self._window(meta)
                # Prime the full look-back so backward processing uses cache.
                window.get(int(meta['source_frame']))
                chosen = []
                for direction, name in [(-1, 'before'), (1, 'after')]:
                    candidates, rejected, trace = self._track_direction(window, item, meta, direction)
                    result['trace'][name] = trace
                    result['rejected'].extend(rejected)
                    ranked = sorted(candidates, key=lambda v: (-v['quality_score'], -abs(v['offset_seconds'])))
                    selected = []
                    for candidate in ranked:
                        if all(abs(candidate['offset_seconds']-v['offset_seconds']) >= .39 for v in selected):
                            selected.append(candidate)
                        if len(selected) >= int(self.config['max_views_per_direction']):
                            break
                    chosen.extend(selected)
                if chosen:
                    safe_id = hashlib.sha256(str(item['id']).encode()).hexdigest()[:12]
                    folder = self.root / safe_id
                    folder.mkdir(parents=True, exist_ok=True)
                    result['views'] = [self._save_view(window, item, meta, v, folder)
                                       for v in sorted(chosen, key=lambda v: v['frame_index'])]
                    result['status'] = 'available'
                    result['reliable'] = all(v['association_score'] >= .55 for v in result['views'])
                    result['source_path'] = meta['source_path']
                    result['source_frame'] = meta['source_frame']
                    result['source_fps'] = meta['source_fps']
                else:
                    result['status'] = 'association_unavailable'
            except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                result['rejected'].append({'reason': 'temporal_error', 'detail': str(exc)})
                result['status'] = 'unavailable'
        self.root.mkdir(parents=True, exist_ok=True)
        safe_id = hashlib.sha256(str(item['id']).encode()).hexdigest()[:12]
        record_path = self.root / (safe_id+'.json')
        result['record_path'] = str(record_path.resolve())
        record_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        self.results[cache_key] = result
        return result

    def close(self):
        for window in self.windows.values():
            window.close()
        self.windows.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
