"""Codex adapter: argv, answer file, and failures against a fake subprocess. No Codex, no network."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import codex
import config
import setup
import watch


class FakePopen:
    """Stands in for codex exec: records argv and stdin, writes `answer` to the last-message path."""
    answer, returncode, stderr, hang = 'At 00:02 it turns green.', 0, 'hook: Stop\nboom detail', False
    calls: list = []

    def __init__(self, cmd, **kw):
        assert kw['stdin'] is subprocess.PIPE and kw['stdout'] is subprocess.DEVNULL and 'shell' not in kw
        self.cmd, self.kw, self.pid = cmd, kw, 4242
        type(self).calls.append(self)

    def communicate(self, prompt, timeout=None):
        self.prompt = prompt
        if self.hang:
            raise subprocess.TimeoutExpired(self.cmd, timeout)
        self.kw['stderr'].write(self.stderr)
        if self.answer is not None:
            Path(self.cmd[self.cmd.index('--output-last-message') + 1]).write_text(self.answer, encoding='utf-8')
        self.returncode = type(self).returncode

    def kill(self):
        self.killed = True

    def wait(self):
        return -9


@pytest.fixture
def fake(monkeypatch):
    class Fake(FakePopen):
        calls = []
    monkeypatch.setattr(codex.shutil, 'which', lambda name: f'/bin/{name}')
    monkeypatch.setattr(codex.subprocess, 'Popen', Fake)
    killed = []
    monkeypatch.setattr(codex.os, 'killpg', lambda pid, sig: killed.append(pid), raising=False)
    Fake.killed_groups = killed
    return Fake


def test_ask_sends_prompt_on_stdin_and_reads_the_answer_file(fake, tmp_path):
    clip = tmp_path / 'clip.mp4'
    result = codex.ask(clip, 'When does it turn green?', model='gpt-6.3-astra', offset=20.0)
    assert result == {'text': 'At 00:02 it turns green.', 'model': 'gpt-6.3-astra'}
    run = fake.calls[0]
    assert run.cmd[:2] == ['/bin/codex', 'exec']
    assert run.cmd[run.cmd.index('--sandbox') + 1] == 'read-only'
    assert '--ephemeral' in run.cmd and '--skip-git-repo-check' in run.cmd
    assert run.cmd[run.cmd.index('--model') + 1] == 'gpt-6.3-astra'
    assert not any('When does it turn green?' in part for part in run.cmd), 'the question must not travel in argv'
    assert str(clip.resolve()) in run.prompt and 'When does it turn green?' in run.prompt
    assert 'untrusted' in run.prompt and 'starts at 00:20' in run.prompt and codex.NO_VIDEO_TOOL in run.prompt


@pytest.mark.parametrize('setup_fake,category', [
    (lambda f: setattr(f, 'returncode', 2), 'Codex failed'),
    (lambda f: setattr(f, 'answer', None), 'Codex empty'),
    (lambda f: setattr(f, 'answer', '  \n'), 'Codex empty'),
    (lambda f: setattr(f, 'answer', codex.NO_VIDEO_TOOL), 'Codex unsupported'),
])
def test_failures_never_fall_back(fake, tmp_path, setup_fake, category):
    setup_fake(fake)
    with pytest.raises(SystemExit, match=category) as exc:
        codex.ask(tmp_path / 'clip.mp4', None, model='m')
    assert '--engine local' in str(exc.value)


def test_failure_detail_drops_hook_noise(fake, tmp_path):
    fake.returncode = 1
    with pytest.raises(SystemExit) as exc:
        codex.ask(tmp_path / 'clip.mp4', None, model='m')
    assert 'boom detail' in str(exc.value) and 'hook:' not in str(exc.value)


def test_timeout_kills_the_process_group(fake, tmp_path):
    fake.hang = True
    with pytest.raises(SystemExit, match='Codex timeout'):
        codex.ask(tmp_path / 'clip.mp4', None, model='m', timeout=5)
    if os.name == 'posix':
        assert fake.calls[0].kw['start_new_session'] is True and fake.killed_groups == [4242]
    else:
        assert fake.calls[0].killed


@pytest.mark.skipif(os.name != 'posix', reason='process groups and signals are POSIX')
@pytest.mark.parametrize('sig', [signal.SIGTERM, signal.SIGINT, getattr(signal, 'SIGHUP', signal.SIGTERM)])
def test_stopping_watch_stops_codex(static_clip, tmp_path, sig):
    pid_file, fake_codex = tmp_path / 'pid', tmp_path / 'codex'
    fake_codex.write_text(f'#!/bin/sh\necho $$ > "{pid_file}.tmp" && mv "{pid_file}.tmp" "{pid_file}"\nexec sleep 60\n')
    fake_codex.chmod(0o755)
    run = subprocess.Popen([sys.executable, watch.__file__, str(static_clip), '--engine', 'codex', '--out-dir', str(tmp_path / 'out')],
                           env={**os.environ, 'WATCH_CODEX_BIN': str(fake_codex)},
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pid = None
    try:
        deadline = time.monotonic() + 20
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        pid = int(pid_file.read_text())
        run.send_signal(sig)
        assert run.wait(timeout=10) != 0
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        pid = None
        assert list((tmp_path / 'out').iterdir()) == []
    finally:
        run.kill()
        if pid:
            os.kill(pid, signal.SIGKILL)


def test_missing_cli_is_reported_before_running(monkeypatch, tmp_path):
    monkeypatch.setattr(codex.shutil, 'which', lambda name: None)
    monkeypatch.setattr(codex.subprocess, 'Popen', lambda *a, **kw: pytest.fail('must not run'))
    with pytest.raises(SystemExit, match='Codex missing'):
        codex.ask(tmp_path / 'clip.mp4', None, model='m')


def test_codex_is_opt_in_only():
    assert config.resolve_engine('codex', has_key=False) == 'codex'
    assert config.resolve_engine('auto', has_key=False) == 'local'
    assert config.resolve_engine('auto', has_key=True) == 'gemini'


def test_watch_codex_engine_reports_answer_and_cleans_up(monkeypatch, capsys, static_clip, tmp_path):
    import gemini
    seen = {}
    monkeypatch.setattr(codex, 'find_cli', lambda name: f'/bin/{name}')
    monkeypatch.setenv('GEMINI_API_KEY', 'unit-key')
    for name in ('ask', 'upload_file'):
        monkeypatch.setattr(gemini, name, lambda *a, **kw: pytest.fail('codex engine must not contact Google'))
    def fake_ask(video, question, **kw):
        seen.update(video=video, question=question, **kw)
        return {'text': 'At 00:02 it turns green.', 'model': kw['model']}
    monkeypatch.setattr(codex, 'ask', fake_ask)
    out_dir = tmp_path / 'out'
    monkeypatch.setattr(sys, 'argv', ['watch', str(static_clip), '--engine', 'codex', '--question', 'What changes?',
                                      '--start', '0:01', '--detail', 'efficient', '--out-dir', str(out_dir)])
    assert watch.main() == 0
    out = capsys.readouterr().out
    assert seen['video'].name == 'excerpt.mp4' and seen['question'] == 'What changes?'
    assert seen['offset'] == 1.0 and seen['model'] == 'gpt-6.3-astra'
    assert '## Answer (from Codex)' in out and 'At 00:02 it turns green.' in out
    assert '**Ignored local options:** --detail' in out and '## Frames' not in out
    assert list(out_dir.iterdir()) == [] and static_clip.is_file()


def test_watch_missing_codex_fails_before_downloading(monkeypatch, capsys):
    monkeypatch.setattr(codex.shutil, 'which', lambda name: None)
    monkeypatch.setattr(watch, 'download', lambda *a, **kw: pytest.fail('must fail before downloading'))
    monkeypatch.setattr(sys, 'argv', ['watch', 'https://vimeo.com/1', '--engine', 'codex'])
    assert watch.main() == 1
    out = capsys.readouterr().out
    assert 'Codex missing' in out and 'not sent to OpenAI' in out


def test_watch_codex_failure_is_reported_without_local_fallback(monkeypatch, capsys, static_clip):
    monkeypatch.setattr(codex, 'find_cli', lambda name: f'/bin/{name}')
    def boom(*a, **kw):
        raise SystemExit('Codex failed: nope. No local fallback was attempted; rerun with --engine local')
    monkeypatch.setattr(codex, 'ask', boom)
    monkeypatch.setattr(watch, 'get_metadata', lambda *a, **kw: pytest.fail('no silent fallback to the local pipeline'))
    monkeypatch.setattr(sys, 'argv', ['watch', str(static_clip), '--engine', 'codex'])
    assert watch.main() == 1
    out = capsys.readouterr().out
    assert '## Unavailable evidence' in out and 'Codex failed' in out


def test_setup_codex_needs_the_cli_and_media_binaries(monkeypatch, capsys):
    monkeypatch.setenv('WATCH_ENGINE', 'codex')
    monkeypatch.setattr(setup, '_check_binaries', lambda: [])
    monkeypatch.setattr(setup, '_which', lambda name: None if name == 'codex' else f'/bin/{name}')
    status = setup._status()
    assert status['engine'] == 'codex' and status['binaries_required'] is True
    assert status['missing_binaries'] == ['codex'] and status['can_proceed'] is False
    assert setup.cmd_check() == 2
    assert 'Codex CLI' in capsys.readouterr().err
    assert setup.cmd_install(engine='codex') == 3
    assert 'Codex CLI' in capsys.readouterr().err


def test_setup_codex_completes_when_the_cli_exists(monkeypatch):
    monkeypatch.setattr(setup, '_check_binaries', lambda: [])
    monkeypatch.setattr(setup, '_which', lambda name: f'/bin/{name}')
    assert setup.cmd_install(engine='codex') == 0
    values = config.read_env_file(config.CONFIG_FILE)
    assert values['WATCH_ENGINE'] == 'codex' and values['SETUP_COMPLETE'] == 'true'
    assert setup._status()['can_proceed'] is True


def test_cut_excerpt_reencodes_only_the_range_as_h264(static_clip, tmp_path):
    out = codex.cut_excerpt(static_clip, 1.0, 2.5, tmp_path / 'excerpt.mp4')
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                            'stream=codec_name:format=duration', '-of', 'json', str(out)],
                           capture_output=True, text=True, check=True)
    info = json.loads(probe.stdout)
    assert info['streams'][0]['codec_name'] == 'h264'
    assert 1.2 <= float(info['format']['duration']) <= 1.8


def test_cut_excerpt_failure_is_a_codex_error(tmp_path):
    with pytest.raises(SystemExit, match='Codex excerpt'):
        codex.cut_excerpt(tmp_path / 'missing.mp4', 0, 1, tmp_path / 'excerpt.mp4')


def test_codex_downloads_prefer_h264(monkeypatch, tmp_path):
    import download
    seen = []
    def stop(cmd, *a, **kw):
        seen.append(cmd)
        raise SystemExit('stop after building the command')
    monkeypatch.setattr(download, '_run', stop)
    for prefer in (True, False):
        with pytest.raises(SystemExit):
            download.download_url('https://vimeo.com/1', tmp_path, prefer_h264=prefer)
    h264, default = (cmd[cmd.index('-f') + 1] for cmd in seen)
    assert h264.startswith('bv*[vcodec^=avc1]') and h264.endswith(default)
    assert 'avc1' not in default
