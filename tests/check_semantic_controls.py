"""Optional real-Qwen integration controls; deliberately injected initial labels.

This is a branch/functionality check, not a detection accuracy benchmark.
Input images and existing dataset annotations are never changed.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tunnel_labeler.common import APP_ROOT, load_config, write_json
from tunnel_labeler.semantic import SemanticReviewer


def main():
    from PIL import Image
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', action='append', required=True)
    p.add_argument('--expected', action='append', required=True)
    p.add_argument('--original', action='append', help='Injected initial class per image; defaults to car')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if len(args.image) != len(args.expected):
        p.error('Each image needs one expected category')
    cfg = load_config(APP_ROOT / 'configs/default.yaml')
    originals = args.original or ['car'] * len(args.image)
    if len(originals) != len(args.image):
        p.error('Each image needs one --original when provided')
    ids = {c['name']: c['id'] for c in cfg['classes']}
    items = []
    for index, filename in enumerate(args.image):
        with Image.open(filename) as image:
            box = [0, 0, image.width, image.height]
        items.append(dict(id=f'control_{index}', image_path=str(Path(filename).resolve()),
                          box_xyxy=box, class_id=ids[originals[index]], class_name=originals[index]))
    reviewer = SemanticReviewer(cfg['semantic'], cfg['classes'])
    try:
        results = reviewer.review(items)
    finally:
        reviewer.close()
    names = {c['id']: c['name'] for c in cfg['classes']}
    passed = []
    for result, expected, original in zip(results, args.expected, originals):
        result['expected_for_diagnostic'] = expected
        passed.append(result['decision'] == ('keep' if expected == original else 'change')
                      and names.get(result['proposed_class_id']) == expected)
    record = dict(ok=all(passed), purpose='real Qwen branch verification, not an accuracy benchmark',
                  original_class_is_injected_for_control=True, source_labels_modified=False,
                  checks_passed=passed, results=results)
    write_json(args.output, record)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0 if record['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
