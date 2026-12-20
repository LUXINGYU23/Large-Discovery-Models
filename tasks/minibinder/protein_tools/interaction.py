"""Run-level design tool interaction contract, shared by Pure and Research LDM."""
import json
from pathlib import Path
from ldm_tts.engine.run_store import atomic_json_write

MODES = ('sync', 'async')
DEFAULT_MODE = 'async'  # Preserve historical configurations; new templates pin sync.
RECORD = 'protein-design-interface.json'


def mode(args):
    value = getattr(args, 'protein_design_mode', DEFAULT_MODE)
    if value not in MODES:
        raise ValueError(f'protein design mode must be one of {MODES}')
    return value


def contract(args):
    return dict(version='protein-design-interaction-v1', mode=mode(args))


def pin(args, root):
    root = Path(root)
    value = contract(args)
    path = root / RECORD
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != value:
            raise ValueError('protein design mode changed on resume; start a new session')
    else:
        legacy = any((root / name).exists() for name in (
            'research-progress.json', 'llm-budget.json', 'research-agent/provider-budget.json'))
        if legacy and value['mode'] != DEFAULT_MODE:
            raise ValueError('legacy session used async protein design; start a new sync session')
        root.mkdir(parents=True, exist_ok=True)
        atomic_json_write(path, value)
    return value


def write_extension_config(directory, args):
    atomic_json_write(Path(directory) / 'interface.json', contract(args))


def instructions(args):
    if mode(args) == 'sync':
        return ('Protein design mode is sync. Design calls wait for the whole batch. '
                'Review completed outputs and failures before continuing. After interruption, '
                'recover the same request; unfinished designs block candidate submission. ')
    return ('Protein design mode is async. Design calls return request IDs immediately. '
            'Use tool_status to query completion; pending results are not evidence. '
            'You may continue research while jobs run and submit an independently supported pool. ')
