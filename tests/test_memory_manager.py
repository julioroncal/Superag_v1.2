from __future__ import annotations

import json
from pathlib import Path

from app.services.memory_manager import compact_chat_history, refresh_project_summary, retrieve_memory_pack, write_memory_event
from app.services.workspace_store import append_chat_messages, create_chat, create_project


def test_retrieve_memory_pack_and_write_event(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    project = create_project('alice', 'Projeto Memória', 'desc', 'default')
    chat = create_chat('alice', 'Novo chat', 'default', project['id'])
    append_chat_messages('alice', chat['id'], [
        {'role': 'user', 'content': 'primeira pergunta'},
        {'role': 'assistant', 'content': 'primeira resposta'},
    ], project_summary='resumo inicial')

    payload = write_memory_event(
        namespace='default',
        user_login='alice',
        project_id=project['id'],
        chat_id=chat['id'],
        event_type='decision',
        content='usar pinecone com replace',
        title='decision-note',
    )
    assert payload['type'] == 'decision'

    pack = retrieve_memory_pack('default', user_login='alice', project_id=project['id'], chat_id=chat['id'], query='pinecone replace')
    assert pack['project_id'] == project['id']
    assert pack['chat_id'] == chat['id']
    assert 'L0_summary' in pack and 'L1_overview' in pack and 'L2_detail' in pack
    assert isinstance(pack['working_memory'], list) and pack['working_memory']


def test_compact_chat_history_and_refresh_project_summary(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    project = create_project('alice', 'Projeto X', 'desc', 'default')
    chat = create_chat('alice', 'Novo chat', 'default', project['id'])
    messages = []
    for idx in range(6):
        messages.append({'role': 'user', 'content': f'pergunta {idx}'})
        messages.append({'role': 'assistant', 'content': f'resposta {idx}'})
    append_chat_messages('alice', chat['id'], messages, project_summary='resumo tecnico')

    result = compact_chat_history(user_login='alice', chat_id=chat['id'], preserve_last=4)
    assert result['compacted'] is True

    summary = refresh_project_summary(user_login='alice', project_id=project['id'])
    assert summary['status'] == 'ok'
    assert summary['bullets']
