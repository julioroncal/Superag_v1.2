from __future__ import annotations

import hashlib
import re

from .store import GraphEdge, GraphNode

RE_ALLCAPS = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")
RE_SYMBOL = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")


def _id(prefix: str, value: str) -> str:
    return prefix + ":" + hashlib.sha256(value.encode("utf-8", errors="ignore")).hexdigest()[:16]


def extract_graph(doc_id: str, source_name: str, chunk_id: str, text: str) -> tuple[list[GraphNode], list[GraphEdge]]:
    nodes: list[GraphNode] = [
        GraphNode(node_id=doc_id, type="doc", name=source_name, props={}),
        GraphNode(node_id=chunk_id, type="chunk", name=chunk_id, props={"doc_id": doc_id}),
    ]
    edges: list[GraphEdge] = [GraphEdge(src_id=doc_id, rel="DOC_CONTAINS_CHUNK", dst_id=chunk_id, props={})]
    for ent in set(RE_ALLCAPS.findall(text or "")):
        eid = _id("entity", ent)
        nodes.append(GraphNode(node_id=eid, type="entity", name=ent, props={}))
        edges.append(GraphEdge(src_id=chunk_id, rel="CHUNK_MENTIONS_ENTITY", dst_id=eid, props={}))
    for sym in list(dict.fromkeys(RE_SYMBOL.findall(text or "")))[:120]:
        sid = _id("symbol", sym)
        nodes.append(GraphNode(node_id=sid, type="symbol", name=sym, props={}))
        edges.append(GraphEdge(src_id=chunk_id, rel="CHUNK_MENTIONS_SYMBOL", dst_id=sid, props={}))
    return nodes, edges
