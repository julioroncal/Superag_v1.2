from __future__ import annotations

from app.services.memory_manager import retrieve_memory_pack
from app.services.response_feedback_store import list_feedback
from app.services.workspace_store import (
    append_chat_messages,
    build_retry_payload,
    create_chat,
    create_project,
    get_chat_message,
    update_message_feedback,
)


def test_response_feedback_influences_memory_pack(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    project = create_project('alice', 'Projeto Feedback', 'desc', 'default')
    chat = create_chat('alice', 'Chat 1', 'default', project['id'])

    out = append_chat_messages('alice', chat['id'], [
        {'role': 'user', 'content': 'qual a arquitetura do sistema?'},
        {'role': 'assistant', 'content': 'Resposta A', 'meta': {'trace_id': 'trace-a'}},
        {'role': 'user', 'content': 'quais sao os riscos?'},
        {'role': 'assistant', 'content': 'Resposta B errada', 'meta': {'trace_id': 'trace-b'}},
        {'role': 'user', 'content': 'me dê um rascunho'},
        {'role': 'assistant', 'content': 'Resposta C para suprimir', 'meta': {'trace_id': 'trace-c'}},
    ])
    appended = out['appended_messages']
    msg_a = appended[1]
    msg_b = appended[3]
    msg_c = appended[5]

    update_message_feedback('alice', chat['id'], msg_a['id'], feedback_state='good')
    update_message_feedback('alice', chat['id'], msg_b['id'], feedback_state='bad')
    update_message_feedback('alice', chat['id'], msg_c['id'], feedback_state='deleted')

    pack = retrieve_memory_pack('default', user_login='alice', project_id=project['id'], chat_id=chat['id'], query='arquitetura sistema')
    assert any('Resposta A' in x for x in pack['preferred_answers'])
    assert any('Resposta B errada' in x for x in pack['negative_examples'])
    assert any('Resposta C para suprimir' in x for x in pack['suppressed_answers'])
    assert all('Resposta C para suprimir' not in (m.get('content') or '') for m in pack['working_memory'])

    rows = list_feedback(user_login='alice', project_id=project['id'])
    assert {row['feedback_state'] for row in rows} >= {'good', 'bad', 'deleted'}


def test_retry_payload_uses_parent_user_message(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    project = create_project('alice', 'Projeto Retry', 'desc', 'default')
    chat = create_chat('alice', 'Chat Retry', 'default', project['id'])

    out = append_chat_messages('alice', chat['id'], [
        {'role': 'user', 'content': 'explique os componentes'},
        {'role': 'assistant', 'content': 'resposta inicial', 'meta': {'trace_id': 'trace-1'}},
    ])
    assistant_msg = out['appended_messages'][1]

    payload = build_retry_payload('alice', chat['id'], assistant_msg['id'])
    assert payload is not None
    assert payload['query'] == 'explique os componentes'
    assert payload['assistant_message_id'] == assistant_msg['id']
    assert payload['trace_id'] == 'trace-1'

    stored = get_chat_message('alice', chat['id'], assistant_msg['id'])
    assert stored is not None
    assert stored['parent_user_message_id']
