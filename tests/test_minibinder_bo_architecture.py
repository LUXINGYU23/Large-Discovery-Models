"""Executable module boundaries and explicit online migration rules."""
import ast
from pathlib import Path

import pytest

from tasks.minibinder.bo.channels import kd_nm_to_pkd, pkd_to_kd_nm
from tasks.minibinder.ldm_task.procedure import parse_args


def test_production_has_no_experiment_dependencies():
    root = Path('tasks/minibinder')
    for folder in ('bo', 'core', 'simulation'):
        for path in (root/folder).rglob('*.py'):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                modules = ([node.module or ''] if isinstance(node, ast.ImportFrom) else
                           [a.name for a in node.names] if isinstance(node, ast.Import) else [])
                assert not any('repro' in module.split('.') for module in modules), path
                if '/policies/' in path.as_posix() or '/modeling/' in path.as_posix():
                    assert not any(module.startswith('ldm_tts.hub') or '.runtime' in module
                                   for module in modules), path


@pytest.mark.parametrize('flag,value', [
    ('compute-acquisition','local'), ('compute-acquisition','mes'), ('compute-acquisition','pes'),
    ('compute-stop-rule','next_batch'), ('compute-stop-rule','remaining_rounds'),
    ('bo-acquisition-optimizer','relaxed_lbfgs'), ('bo-search','panel'),
])
def test_retired_options_never_silently_run_another_algorithm(flag,value,capsys):
    with pytest.raises(SystemExit):
        parse_args(['--method','sequence_bo','--backend','mock','--compute-acquisition','mfkg',
                    '--'+flag,value])
    assert 'retired' in capsys.readouterr().err


@pytest.mark.parametrize('flag,value', [('mock-agent','ldm'),('llm-agent','ldm'),('model-config','old.json')])
def test_laplace_online_retired_before_loading_files(flag,value,capsys):
    with pytest.raises(SystemExit):
        parse_args(['--backend','mock','--'+flag,value])
    assert 'retired' in capsys.readouterr().err


def test_pure_and_external_protocol_stay_available():
    assert parse_args(['--backend','mock','--llm-agent','pure']).llm_agent == 'pure'
    assert parse_args(['--backend','wet']).method == 'external'


def test_explicit_absolute_pkd_units():
    assert kd_nm_to_pkd(100) == 7
    assert pkd_to_kd_nm(7) == 100
    with pytest.raises(ValueError):
        kd_nm_to_pkd(0)


@pytest.mark.parametrize('preset', ['mock-ldm', 'llm-ldm'])
def test_hub_rejects_retired_presets_before_creating_a_session(preset):
    from ldm_tts.hub.launcher import create
    with pytest.raises(ValueError, match='retired'):
        create(None, {'id':'old-method', 'preset':preset}, '', '')
