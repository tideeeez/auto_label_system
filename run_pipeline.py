"""One entry point: extract -> GroundingDINO -> SAM2 -> Qwen -> review/export."""
import argparse
import json
from pathlib import Path

from tunnel_labeler.common import APP_ROOT, load_config, validate_config
from tunnel_labeler.pipeline import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=APP_ROOT / 'configs/default.yaml')
    parser.add_argument('--input', action='append', help='Video, image, or recursive directory. Repeat for multiple inputs.')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--stride', type=int)
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--crop', nargs=4, type=float, metavar=('LEFT', 'TOP', 'RIGHT', 'BOTTOM'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stage', choices=['all', 'extract', 'detect', 'review', 'export'], default='all')
    parser.add_argument('--check', action='store_true', help='Validate paths/config only; do not load models')
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.input:
        cfg['inputs'] = [{'path': str(Path(p).resolve())} for p in args.input]
    if args.output:
        cfg['output'] = str(args.output.resolve())
    for key in ['stride', 'max_frames']:
        if getattr(args, key) is not None:
            cfg['sampling'][key] = getattr(args, key)
    if args.crop:
        cfg['sampling']['crop_xyxy'] = args.crop
    if args.check:
        validate_config(cfg, check_inputs=bool(cfg['inputs']))
        print(json.dumps({'valid': True, 'config': cfg}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(run(cfg, resume=args.resume, stage=args.stage), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
