import sys
import types

import pytest

# Stubs for optional vector-store dependencies that are not needed by these unit tests.
langchain_core = types.ModuleType('langchain_core')
langchain_core_documents = types.ModuleType('langchain_core.documents')
langchain_core_documents.Document = type('Document', (), {})
langchain_openai = types.ModuleType('langchain_openai')
langchain_openai.AzureOpenAIEmbeddings = type('AzureOpenAIEmbeddings', (), {})
langchain_openai.OpenAIEmbeddings = type('OpenAIEmbeddings', (), {})
langchain_pinecone = types.ModuleType('langchain_pinecone')
langchain_pinecone.PineconeVectorStore = type('PineconeVectorStore', (), {})
pinecone_mod = types.ModuleType('pinecone')
pinecone_mod.Pinecone = type('Pinecone', (), {})
pinecone_mod.ServerlessSpec = type('ServerlessSpec', (), {})

sys.modules.setdefault('langchain_core', langchain_core)
sys.modules.setdefault('langchain_core.documents', langchain_core_documents)
sys.modules.setdefault('langchain_openai', langchain_openai)
sys.modules.setdefault('langchain_pinecone', langchain_pinecone)
sys.modules.setdefault('pinecone', pinecone_mod)

from app.api.routes import _coalesce_namespaces, _parse_json_list
from app.services.cag.claims import mine_claims
from app.services.orchestrator.gates import citation_gate, evidence_gate
from app.services.retrieval.fusion import Scored, rrf_fuse
from app.services.orchestrator import approaches
from app.services.orchestrator.engine import RunResult


def test_parse_and_coalesce_namespaces():
    assert _parse_json_list('["ns1", "ns2", "", "ns1"]') == ["ns1", "ns2", "ns1"]
    assert _coalesce_namespaces('default', '["finance", "legal", "finance"]') == ['default', 'finance', 'legal']
    assert _coalesce_namespaces('', '[]') == ['default']


def test_rrf_fuse_rewards_overlap():
    l1 = [
        Scored(chunk_id='a', score=0.9, meta={'source_name': 'A'}),
        Scored(chunk_id='b', score=0.8, meta={'source_name': 'B'}),
    ]
    l2 = [
        Scored(chunk_id='b', score=0.95, meta={'source_name': 'B'}),
        Scored(chunk_id='c', score=0.7, meta={'source_name': 'C'}),
    ]
    fused = rrf_fuse(l1, l2, k=3, r=10)
    assert [x.chunk_id for x in fused][:1] == ['b']
    assert {x.chunk_id for x in fused} == {'a', 'b', 'c'}


def test_mine_claims_extracts_assertive_sentences():
    text = (
        'O sistema é composto por um motor híbrido e um reranker. '
        'Hoje chove. '
        'A solução usa Pinecone para busca vetorial e SQLite FTS para busca lexical. '
        'Teste.'
    )
    claims = mine_claims(text)
    assert any('motor híbrido' in c for c in claims)
    assert any('Pinecone' in c for c in claims)


def test_gates_behave_as_expected():
    assert evidence_gate(2, kb_only=True).ok is True
    assert evidence_gate(1, kb_only=True).ok is False
    assert citation_gate('Resposta [1] com evidência [2].').ok is True
    assert citation_gate('Resposta sem citacao.').ok is False


@pytest.mark.asyncio
async def test_run_compare_selects_best(monkeypatch):
    async def fake_run(namespaces, query, approach, top_k, kb_only):
        payload = {
            'rerank': RunResult('a', [], {'gates_failed': 1, 'sources_used': 1, 'latency_ms': 100}, 't1'),
            'rag_rlm_rerank': RunResult('b', [], {'gates_failed': 0, 'sources_used': 2, 'latency_ms': 200}, 't2'),
            'hybrid_only': RunResult('c', [], {'gates_failed': 0, 'sources_used': 1, 'latency_ms': 50}, 't3'),
        }
        return payload[approach]

    monkeypatch.setattr(approaches, 'run_approach', fake_run)
    out = await approaches.run_compare(['default'], 'Qual é a arquitetura?', ['rerank', 'rag_rlm_rerank', 'hybrid_only'], 5, True)
    assert out['best'] == 'rag_rlm_rerank'
    assert set(out['results']) == {'rerank', 'rag_rlm_rerank', 'hybrid_only'}
