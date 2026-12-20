import json
from dataclasses import replace

import pytest
from ldm_tts.harness.protocol import HarnessTurn, canonical_sha256
from tasks.minibinder.research.harness import restore_turn_message


def test_restore_json_order_preserves_exact_digest(tmp_path):
    turn = HarnessTurn('researcher', 'r1', 1, 0, 0, canonical_sha256([]), '{"b":2,"a":1}')
    path = tmp_path/'sessions/researcher/turns/r1/input.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(turn.to_dict()))
    restored = restore_turn_message(tmp_path, replace(turn, message='{"a":1,"b":2}'))
    assert restored == turn
    with pytest.raises(ValueError, match='message changed'):
        restore_turn_message(tmp_path, replace(turn, message='{"a":2,"b":2}'))
    with pytest.raises(ValueError, match='identity changed'):
        restore_turn_message(tmp_path, replace(turn, round_index=2))
    data = turn.to_dict()
    data['inputDigest'] = '0'*64
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='digest is invalid'):
        restore_turn_message(tmp_path, turn)


def test_main_resume_preserves_bytes_and_rejects_changed_history(tmp_path):
    from types import SimpleNamespace
    from tasks.minibinder.research.harness import MainSessionClient
    old = HarnessTurn('main_research','decision_epoch_1',1,0,0,canonical_sha256([]),
                      '{"experiment":{"x":1},"phase":"plan"}')
    input_path=tmp_path/'tree/main/sessions/main_research/turns/decision_epoch_1/input.json'
    input_path.parent.mkdir(parents=True);input_path.write_text(json.dumps(old.to_dict()))
    cursor=tmp_path/'main-cursor.json'
    cursor.write_text(json.dumps(dict(cursor=0,prefix_digest=canonical_sha256([]),turns={old.turn_id:dict(
        round_index=1,history_from_seq=0,history_to_seq=0,history_digest=canonical_sha256([]),
        input_digest=canonical_sha256(dict(message=old.message,history=[])))})))
    seen=[]
    class Client:
        config=None
        def run_turn(self,turns,**kw):
            seen.extend(turns);return [SimpleNamespace(submission_status='accepted')]
    adapter=MainSessionClient(Client(),cursor,[])
    adapter.run_turn([replace(old,message='{"phase":"plan","experiment":{"x":1}}')])
    assert seen[0].message==old.message
    with pytest.raises(ValueError,match='main turn changed'):
        adapter.run_turn([replace(old,message='{"phase":"other","experiment":{"x":1}}')])
    with pytest.raises(ValueError,match='main turn changed'):
        MainSessionClient(Client(),cursor,[{'new':'observation'}]).run_turn([old])
