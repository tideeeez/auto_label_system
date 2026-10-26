"""Local pipeline console and class-change review. Binds loopback only."""
from __future__ import annotations

import argparse
import atexit
import json
import mimetypes
import os
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from tunnel_labeler.common import APP_ROOT, RunLock, connect, counts, load_config, validate_config, write_json
from tunnel_labeler.exporter import export_run, save_decisions


class Console:
    def __init__(self, output=None):
        self.output = Path(output).resolve() if output else None
        self.process = None
        self.log = None
        self.mutex = threading.RLock()
        self.export_mutex = threading.Lock()
        self.export_error = None
        self.flushing = False
        self.threads = []
        self.closed = False

    def cfg(self):
        if not self.output or not (self.output / 'run.json').is_file():
            raise ValueError('请先开始任务，或打开已有任务目录')
        return json.loads((self.output / 'run.json').read_text(encoding='utf-8'))['config']

    def running(self):
        if self.process and self.process.poll() is None:
            return True
        if self.output and (self.output / '.pipeline.lock').exists():
            try:
                with RunLock(self.output / '.pipeline.lock'):
                    pass
            except RuntimeError:
                return True
        return False

    def status(self):
        result = dict(application='tunnel-autolabel-v1', output=str(self.output) if self.output else '', running=self.running(),
                      progress={}, summary={}, pending_flush=0, flushing=self.flushing,
                      export_error=self.export_error)
        if self.output:
            if (self.output / 'run.json').is_file():
                result['semantic_mode'] = self.cfg()['semantic'].get('mode', 'class_review')
                result['apply_policy'] = self.cfg()['semantic'].get('apply_policy', 'review')
            for name in ['progress', 'summary']:
                p = self.output / (name + '.json')
                if p.is_file():
                    result[name] = json.loads(p.read_text(encoding='utf-8'))
            if result['running'] and result['progress'].get('updated_at'):
                age = max(0, time.time() - result['progress']['updated_at'])
                result['progress']['elapsed_seconds'] = result['progress'].get('elapsed_seconds', 0) + age
            if (self.output / 'state.sqlite3').is_file():
                con = connect(self.output)
                try:
                    result['summary'].update(counts(con))
                    seq = con.execute('SELECT coalesce(max(seq),0) FROM audit').fetchone()[0]
                    row = con.execute('SELECT value FROM settings WHERE key=?', ('exported_audit_seq',)).fetchone()
                    result['pending_flush'] = seq - (int(row[0]) if row else 0)
                finally:
                    con.close()
        if self.process and self.process.poll() not in [None, 0]:
            result['process_exit_code'] = self.process.returncode
            if result['progress'].get('status') != 'failed':
                result['progress'].update(status='failed', message='子进程异常退出，请查看 pipeline.log')
        return result

    def launch(self, config_path, resume=False):
        if self.log:
            self.log.close()
        env = dict(os.environ, PYTHONUTF8='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        # Do not inherit paths to previous CLIP/Qwen experiments.
        env.pop('PYTHONPATH', None)
        args = [sys.executable, '-X', 'utf8', '-u', str(APP_ROOT / 'run_pipeline.py'), '--config', str(config_path)]
        if resume:
            args.append('--resume')
        self.output.mkdir(parents=True, exist_ok=True)
        self.log = (self.output / 'pipeline.log').open('ab')
        # The log is intentionally created before the subprocess. Pipeline
        # allows this single launcher-owned file in a brand-new output folder.
        self.process = subprocess.Popen(args, cwd=APP_ROOT, env=env, stdin=subprocess.DEVNULL,
                                        stdout=self.log, stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))

    def start(self, payload):
        with self.mutex:
            if self.running() or self.flushing:
                raise ValueError('当前任务仍在运行或保存，请完成后再切换')
            if self.output and self.status()['pending_flush']:
                self.flush(blocking=True)
                if self.export_error:
                    raise ValueError(self.export_error)
            cfg = load_config(APP_ROOT / 'configs/default.yaml')
            paths = payload.get('inputs', '').strip().splitlines()
            cfg['inputs'] = [{'path': str(Path(p.strip().strip('"')).resolve())} for p in paths if p.strip()]
            if not payload.get('output', '').strip():
                raise ValueError('请填写输出目录')
            cfg['output'] = str(Path(payload['output'].strip().strip('"')).resolve())
            for key in ['stride', 'max_frames']:
                cfg['sampling'][key] = int(payload.get(key, cfg['sampling'][key]))
            cfg['sampling']['crop_xyxy'] = payload.get('crop')
            cfg['sampling']['crop_aspect'] = payload.get('crop_aspect')
            if payload.get('classes'):
                cfg['classes'] = payload['classes']
            validate_config(cfg)
            out = Path(cfg['output'])
            if out.exists() and any(out.iterdir()):
                raise ValueError('输出目录非空。继续旧任务请点「打开已有任务」再点「继续」。')
            jobs = APP_ROOT / 'jobs'
            jobs.mkdir(exist_ok=True)
            config_path = jobs / f'job_{time.time_ns()}.json'
            write_json(config_path, cfg)
            self.output = out
            self.launch(config_path)
            write_json(APP_ROOT / 'server_state.json', {'output': str(out)})
            return {'ok': True, 'output': str(out)}

    def open(self, payload):
        with self.mutex:
            out = Path(payload['output']).resolve()
            if self.output == out:
                return {'ok': True, 'output': str(out)}
            if self.running() or self.flushing:
                raise ValueError('当前任务运行或保存中，不能切换')
            if not (out / 'run.json').is_file():
                raise ValueError('该目录没有本系统的 run.json')
            if self.output and self.status()['pending_flush']:
                self.flush(blocking=True)
                if self.export_error:
                    raise ValueError(self.export_error)
            self.output = out
            self.process = None
            self.cfg()
            write_json(APP_ROOT / 'server_state.json', {'output': str(out)})
            if not self.running() and self.status()['pending_flush']:
                self.flush()
            return {'ok': True, 'output': str(out)}

    def resume(self):
        with self.mutex:
            if self.running() or self.flushing:
                raise ValueError('当前任务运行或保存中')
            cfg = self.cfg()
            stop = self.output / 'STOP'
            if stop.exists():
                stop.unlink()
            path = APP_ROOT / 'jobs' / f'resume_{time.time_ns()}.json'
            write_json(path, cfg)
            self.launch(path, resume=True)
            return {'ok': True}

    def review(self):
        if not self.output or not (self.output / 'state.sqlite3').is_file():
            return {'item': None, 'pending': 0}
        if self.running():
            return {'item': None, 'pending': 0, 'message': '自动审核完成后开放人工复核'}
        cfg = self.cfg()
        names = {c['id']: c['name'] for c in cfg['classes']}
        con = connect(self.output)
        try:
            pending = []
            for row in con.execute('SELECT o.*,f.image_path,f.meta FROM objects o JOIN frames f ON f.id=o.frame_id WHERE o.semantic IS NOT NULL AND o.review_action IS NULL ORDER BY o.id'):
                sem = json.loads(row['semantic'])
                if sem['decision'] == 'change':
                    pending.append((row, sem))
            if not pending:
                return {'item': None, 'pending': 0}
            row, sem = pending[0]
            det = json.loads(row['detection'])
            return {'pending': len(pending), 'item': dict(id=row['id'], frame_id=row['frame_id'],
                    image_path=row['image_path'], box_xyxy=det['box_xyxy'],
                    original_class=names[det['class_id']], proposed_class=names[sem['proposed_class_id']],
                    semantic=sem, meta=json.loads(row['meta']))}
        finally:
            con.close()

    def flush(self, blocking=False):
        if not self.output or not (self.output / 'state.sqlite3').is_file():
            return {'ok': True}
        if self.running():
            return {'ok': True, 'message': '运行完成后统一导出'}
        if not self.export_mutex.acquire(blocking=False):
            return {'ok': True, 'flushing': True}
        cfg = self.cfg()
        output = self.output
        self.flushing = True
        def work():
            try:
                con = connect(output)
                try:
                    result = export_run(con, cfg, previews=False)
                    progress_path = output / 'progress.json'
                    progress = json.loads(progress_path.read_text(encoding='utf-8')) if progress_path.exists() else {}
                    if progress.get('status') in ['complete', 'waiting_review']:
                        progress.update(status='waiting_review' if result['pending_review'] else 'complete',
                                        updated_at=time.time(), **counts(con))
                        write_json(progress_path, progress)
                    self.export_error = None
                finally:
                    con.close()
            except Exception as exc:
                self.export_error = str(exc)
                traceback.print_exc()
            finally:
                self.flushing = False
                self.export_mutex.release()
        if blocking:
            work()
        else:
            thread = threading.Thread(target=work, name='review-export', daemon=False)
            thread.start()
            self.threads.append(thread)
        return {'ok': True, 'flushing': self.flushing}

    def decision(self, payload):
        if self.running():
            raise ValueError('请等待自动审核完成')
        cfg = self.cfg()
        con = connect(self.output)
        try:
            pending = save_decisions(con, cfg, [payload])
            done = counts(con)['pending_review'] == 0
        finally:
            con.close()
        if pending >= int(cfg['export']['review_flush_count']) or done:
            self.flush()
        return {'ok': True, 'pending_flush': pending, 'flushing': self.flushing}

    def close(self):
        if self.closed:
            return
        self.closed = True
        for thread in self.threads:
            thread.join()
        self.flush(blocking=True)
        if self.log:
            self.log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=7876)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    if args.open:
        import urllib.request
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{args.port}/api/status', timeout=2) as response:
                existing = json.load(response)
            if existing.get('application') == 'tunnel-autolabel-v1':
                webbrowser.open(f'http://127.0.0.1:{args.port}/')
                return
        except (OSError, ValueError):
            pass
    out = args.run
    saved = APP_ROOT / 'server_state.json'
    if not out and saved.is_file():
        candidate = Path(json.loads(saved.read_text(encoding='utf-8')).get('output', ''))
        if (candidate / 'run.json').is_file():
            out = candidate
    console = Console(out)
    atexit.register(console.close)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def reply(self, data, status=200, mime='application/json; charset=utf-8'):
            raw = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(raw)
        def do_GET(self):
            try:
                url = urlparse(self.path)
                if url.path == '/':
                    return self.reply((APP_ROOT / 'ui.html').read_bytes(), mime='text/html; charset=utf-8')
                if url.path.startswith('/comparison/'):
                    if not console.output:
                        return self.reply({'error': '没有打开任务'}, 404)
                    base = (console.output / 'comparison').resolve()
                    relative = unquote(url.path[len('/comparison/'):]) or 'index.html'
                    target = (base / relative).resolve()
                    if not target.is_relative_to(base) or not target.is_file():
                        return self.reply({'error': '对比文件尚未生成或不存在'}, 404)
                    mime = mimetypes.guess_type(target.name)[0] or 'application/octet-stream'
                    return self.reply(target.read_bytes(), mime=mime)
                if url.path == '/api/config':
                    return self.reply(load_config(APP_ROOT / 'configs/default.yaml'))
                if url.path == '/api/status':
                    return self.reply(console.status())
                if url.path == '/api/review':
                    return self.reply(console.review())
                if url.path == '/api/image':
                    identifier = parse_qs(url.query).get('id', [''])[0]
                    if not console.output:
                        raise ValueError('没有打开任务')
                    con = connect(console.output)
                    try:
                        row = con.execute('SELECT image_path FROM frames WHERE id=?', (identifier,)).fetchone()
                        if not row:
                            raise ValueError('图片不存在')
                        return self.reply(Path(row['image_path']).read_bytes(), mime='image/jpeg')
                    finally:
                        con.close()
                self.reply({'error': 'Not found'}, 404)
            except Exception as exc:
                self.reply({'error': str(exc)}, 400)
        def do_POST(self):
            try:
                origin = self.headers.get('Origin')
                if origin and origin not in [f'http://127.0.0.1:{args.port}', f'http://localhost:{args.port}']:
                    return self.reply({'error': 'Unexpected origin'}, 403)
                size = int(self.headers.get('Content-Length', '0'))
                if size > 2_000_000:
                    raise ValueError('Request too large')
                payload = json.loads(self.rfile.read(size) or b'{}')
                route = urlparse(self.path).path
                if route == '/api/start':
                    result = console.start(payload)
                elif route == '/api/open':
                    result = console.open(payload)
                elif route == '/api/resume':
                    result = console.resume()
                elif route == '/api/stop':
                    if not console.output:
                        raise ValueError('没有当前任务')
                    (console.output / 'STOP').touch()
                    result = {'ok': True}
                elif route == '/api/decision':
                    result = console.decision(payload)
                elif route == '/api/flush':
                    result = console.flush()
                else:
                    return self.reply({'error': 'Not found'}, 404)
                self.reply(result)
            except Exception as exc:
                self.reply({'error': str(exc)}, 400)

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'自动标注工作台 http://127.0.0.1:{args.port}/', flush=True)
    if args.open:
        webbrowser.open(f'http://127.0.0.1:{args.port}/')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        console.close()


if __name__ == '__main__':
    main()
