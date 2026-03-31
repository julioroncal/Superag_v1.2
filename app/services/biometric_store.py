"""
Biometric Store - Armazenamento de templates faciais

Armazena landmarks faciais no SQLite para validação de identidade.
NÃO armazena imagens - apenas vetores de landmarks normalizados.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import secrets
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

# ===== CONFIGURAÇÕES =====
DB_PATH = os.getenv("BIOMETRIC_DB_PATH", "biometric.db")
CHALLENGE_EXPIRY_SECONDS = 300  # 5 minutos
PREAUTH_EXPIRY_SECONDS = 600   # 10 minutos
SIMILARITY_THRESHOLD = 0.85    # 85% de similaridade para match

POSES = ["center", "left", "right", "up", "down"]


@dataclass
class BiometricChallenge:
    challenge_id: str
    user_login: str
    sequence: list[str]
    mode: str  # "enroll" ou "verify"
    created_at: float
    expires_at: float


@dataclass
class BiometricTemplate:
    user_login: str
    template_hash: str
    landmarks_data: str  # JSON com landmarks normalizados
    created_at: str
    updated_at: str


@dataclass
class PreauthToken:
    token: str
    user_login: str
    created_at: float
    expires_at: float
    biometric_required: bool


# ===== DATABASE =====
def _get_db() -> sqlite3.Connection:
    db_path = Path(DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db():
    conn = _get_db()
    cursor = conn.cursor()
    
    # Tabela de templates faciais
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS biometric_templates (
            user_login TEXT PRIMARY KEY,
            template_hash TEXT NOT NULL,
            landmarks_data TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    
    # Tabela de desafios ativos
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS biometric_challenges (
            challenge_id TEXT PRIMARY KEY,
            user_login TEXT NOT NULL,
            sequence TEXT NOT NULL,
            mode TEXT NOT NULL,
            created_at REAL NOT NULL,
            expires_at REAL NOT NULL
        )
    """)
    
    # Tabela de tokens de pré-autenticação
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS preauth_tokens (
            token TEXT PRIMARY KEY,
            user_login TEXT NOT NULL,
            created_at REAL NOT NULL,
            expires_at REAL NOT NULL,
            biometric_required INTEGER NOT NULL DEFAULT 0
        )
    """)
    
    # Tabela de configurações por usuário
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS biometric_settings (
            user_login TEXT PRIMARY KEY,
            enabled INTEGER NOT NULL DEFAULT 1,
            allow_password_fallback INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        )
    """)
    
    conn.commit()
    conn.close()


# Inicializar banco na importação
_init_db()


# ===== PREAUTH TOKENS =====
def create_preauth_token(user_login: str, biometric_required: bool = False) -> str:
    """Cria um token temporário após validação de senha."""
    token = secrets.token_urlsafe(32)
    now = time.time()
    expires = now + PREAUTH_EXPIRY_SECONDS
    
    conn = _get_db()
    cursor = conn.cursor()
    
    # Limpar tokens expirados do usuário
    cursor.execute(
        "DELETE FROM preauth_tokens WHERE user_login = ? OR expires_at < ?",
        (user_login, now)
    )
    
    cursor.execute(
        """INSERT INTO preauth_tokens (token, user_login, created_at, expires_at, biometric_required)
           VALUES (?, ?, ?, ?, ?)""",
        (token, user_login, now, expires, int(biometric_required))
    )
    
    conn.commit()
    conn.close()
    
    return token


def validate_preauth_token(token: str) -> Optional[PreauthToken]:
    """Valida um token de pré-autenticação."""
    conn = _get_db()
    cursor = conn.cursor()
    
    cursor.execute(
        "SELECT * FROM preauth_tokens WHERE token = ? AND expires_at > ?",
        (token, time.time())
    )
    
    row = cursor.fetchone()
    conn.close()
    
    if not row:
        return None
    
    return PreauthToken(
        token=row["token"],
        user_login=row["user_login"],
        created_at=row["created_at"],
        expires_at=row["expires_at"],
        biometric_required=bool(row["biometric_required"])
    )


def consume_preauth_token(token: str) -> Optional[str]:
    """Consome (deleta) um token e retorna o login do usuário."""
    conn = _get_db()
    cursor = conn.cursor()
    
    cursor.execute(
        "SELECT user_login FROM preauth_tokens WHERE token = ? AND expires_at > ?",
        (token, time.time())
    )
    
    row = cursor.fetchone()
    if not row:
        conn.close()
        return None
    
    user_login = row["user_login"]
    
    cursor.execute("DELETE FROM preauth_tokens WHERE token = ?", (token,))
    conn.commit()
    conn.close()
    
    return user_login


# ===== CHALLENGES =====
def generate_challenge(user_login: str, mode: str = "verify") -> BiometricChallenge:
    """Gera um desafio de sequência de poses."""
    challenge_id = secrets.token_urlsafe(16)
    
    # Gerar sequência aleatória de poses
    # Sempre começa com center para calibração
    sequence = ["center"]
    available = [p for p in POSES if p != "center"]
    random.shuffle(available)
    sequence.extend(available[:4])  # Total: 5 poses
    
    now = time.time()
    expires = now + CHALLENGE_EXPIRY_SECONDS
    
    conn = _get_db()
    cursor = conn.cursor()
    
    # Limpar challenges expirados
    cursor.execute("DELETE FROM biometric_challenges WHERE expires_at < ?", (now,))
    
    cursor.execute(
        """INSERT INTO biometric_challenges (challenge_id, user_login, sequence, mode, created_at, expires_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (challenge_id, user_login, json.dumps(sequence), mode, now, expires)
    )
    
    conn.commit()
    conn.close()
    
    return BiometricChallenge(
        challenge_id=challenge_id,
        user_login=user_login,
        sequence=sequence,
        mode=mode,
        created_at=now,
        expires_at=expires
    )


def get_challenge(challenge_id: str) -> Optional[BiometricChallenge]:
    """Obtém um desafio pelo ID."""
    conn = _get_db()
    cursor = conn.cursor()
    
    cursor.execute(
        "SELECT * FROM biometric_challenges WHERE challenge_id = ? AND expires_at > ?",
        (challenge_id, time.time())
    )
    
    row = cursor.fetchone()
    conn.close()
    
    if not row:
        return None
    
    return BiometricChallenge(
        challenge_id=row["challenge_id"],
        user_login=row["user_login"],
        sequence=json.loads(row["sequence"]),
        mode=row["mode"],
        created_at=row["created_at"],
        expires_at=row["expires_at"]
    )


def delete_challenge(challenge_id: str):
    """Deleta um desafio após uso."""
    conn = _get_db()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM biometric_challenges WHERE challenge_id = ?", (challenge_id,))
    conn.commit()
    conn.close()


# ===== TEMPLATES =====
def _normalize_landmarks(samples: list[dict]) -> dict:
    """
    Normaliza landmarks de múltiplas amostras para criar um template.
    Calcula média dos landmarks e métricas chave.
    """
    if not samples:
        return {}
    
    # Extrair métricas médias
    metrics_keys = ["yaw", "pitch", "roll", "eyeDistance", "faceWidth", "faceHeight"]
    avg_metrics = {}
    
    for key in metrics_keys:
        values = [s.get("metrics", {}).get(key, 0) for s in samples if s.get("metrics")]
        if values:
            avg_metrics[key] = sum(values) / len(values)
    
    # Pegar landmarks da pose center (baseline)
    center_sample = next((s for s in samples if s.get("pose") == "center"), samples[0])
    landmarks = center_sample.get("landmarks", [])
    
    # Normalizar landmarks (usar apenas pontos chave)
    key_indices = [33, 133, 362, 263, 1, 4, 152, 10, 78, 308]  # Olhos, nariz, queixo, boca
    key_landmarks = []
    
    for idx in key_indices:
        if idx < len(landmarks):
            point = landmarks[idx]
            key_landmarks.append({
                "idx": idx,
                "x": round(point.get("x", 0), 4),
                "y": round(point.get("y", 0), 4),
                "z": round(point.get("z", 0), 4)
            })
    
    return {
        "metrics": avg_metrics,
        "key_landmarks": key_landmarks,
        "sample_count": len(samples),
        "created_at": datetime.utcnow().isoformat()
    }


def _compute_template_hash(template_data: dict) -> str:
    """Computa hash do template para verificação de integridade."""
    data_str = json.dumps(template_data, sort_keys=True)
    return hashlib.sha256(data_str.encode()).hexdigest()[:16]


def enroll_biometric(user_login: str, samples: list[dict]) -> bool:
    """
    Cadastra template facial para um usuário.
    
    Args:
        user_login: Login do usuário
        samples: Lista de samples capturadas pelo frontend
        
    Returns:
        True se cadastro bem sucedido
    """
    if not samples or len(samples) < 3:
        raise ValueError("Mínimo de 3 samples necessárias para cadastro")
    
    template_data = _normalize_landmarks(samples)
    template_hash = _compute_template_hash(template_data)
    landmarks_json = json.dumps(template_data)
    
    now = datetime.utcnow().isoformat()
    
    conn = _get_db()
    cursor = conn.cursor()
    
    cursor.execute(
        """INSERT OR REPLACE INTO biometric_templates 
           (user_login, template_hash, landmarks_data, created_at, updated_at)
           VALUES (?, ?, ?, COALESCE((SELECT created_at FROM biometric_templates WHERE user_login = ?), ?), ?)""",
        (user_login, template_hash, landmarks_json, user_login, now, now)
    )
    
    # Garantir que settings existe
    cursor.execute(
        """INSERT OR IGNORE INTO biometric_settings (user_login, enabled, allow_password_fallback, created_at)
           VALUES (?, 1, 1, ?)""",
        (user_login, now)
    )
    
    conn.commit()
    conn.close()
    
    return True


def verify_biometric(user_login: str, samples: list[dict]) -> tuple[bool, float]:
    """
    Verifica amostras contra o template cadastrado.
    
    Args:
        user_login: Login do usuário
        samples: Lista de samples capturadas
        
    Returns:
        Tupla (match: bool, similarity: float)
    """
    if not samples:
        return False, 0.0
    
    # Obter template cadastrado
    conn = _get_db()
    cursor = conn.cursor()
    
    cursor.execute(
        "SELECT landmarks_data FROM biometric_templates WHERE user_login = ?",
        (user_login,)
    )
    
    row = cursor.fetchone()
    conn.close()
    
    if not row:
        return False, 0.0
    
    stored_template = json.loads(row["landmarks_data"])
    current_template = _normalize_landmarks(samples)
    
    # Calcular similaridade
    similarity = _compute_similarity(stored_template, current_template)
    
    return similarity >= SIMILARITY_THRESHOLD, similarity


def _compute_similarity(stored: dict, current: dict) -> float:
    """
    Calcula similaridade entre dois templates faciais.
    Usa distância euclidiana normalizada dos landmarks chave.
    """
    stored_landmarks = stored.get("key_landmarks", [])
    current_landmarks = current.get("key_landmarks", [])
    
    if not stored_landmarks or not current_landmarks:
        return 0.0
    
    # Criar mapa por índice
    stored_map = {l["idx"]: l for l in stored_landmarks}
    current_map = {l["idx"]: l for l in current_landmarks}
    
    total_distance = 0.0
    matched_points = 0
    
    for idx in stored_map:
        if idx in current_map:
            s = stored_map[idx]
            c = current_map[idx]
            
            # Distância euclidiana 3D
            dx = s["x"] - c["x"]
            dy = s["y"] - c["y"]
            dz = s["z"] - c["z"]
            
            distance = (dx**2 + dy**2 + dz**2) ** 0.5
            total_distance += distance
            matched_points += 1
    
    if matched_points == 0:
        return 0.0
    
    avg_distance = total_distance / matched_points
    
    # Converter distância em similaridade (0 a 1)
    # Distância 0 = similaridade 1
    # Distância 0.1 = similaridade ~0.5
    # Distância 0.2+ = similaridade baixa
    similarity = max(0, 1 - (avg_distance * 5))
    
    # Também comparar métricas faciais
    stored_metrics = stored.get("metrics", {})
    current_metrics = current.get("metrics", {})
    
    if stored_metrics and current_metrics:
        metric_sim = 0.0
        metric_count = 0
        
        for key in ["eyeDistance", "faceWidth", "faceHeight"]:
            if key in stored_metrics and key in current_metrics:
                s_val = stored_metrics[key]
                c_val = current_metrics[key]
                if s_val > 0:
                    ratio = min(s_val, c_val) / max(s_val, c_val)
                    metric_sim += ratio
                    metric_count += 1
        
        if metric_count > 0:
            metric_similarity = metric_sim / metric_count
            # Combinar: 70% landmarks, 30% métricas
            similarity = (similarity * 0.7) + (metric_similarity * 0.3)
    
    return min(1.0, max(0.0, similarity))


# ===== SETTINGS =====
def get_biometric_settings(user_login: str) -> dict:
    """Obtém configurações de biometria do usuário."""
    conn = _get_db()
    cursor = conn.cursor()
    
    # Verificar se tem template
    cursor.execute(
        "SELECT 1 FROM biometric_templates WHERE user_login = ?",
        (user_login,)
    )
    has_template = cursor.fetchone() is not None
    
    # Obter settings
    cursor.execute(
        "SELECT * FROM biometric_settings WHERE user_login = ?",
        (user_login,)
    )
    
    row = cursor.fetchone()
    conn.close()
    
    if row:
        return {
            "enabled": bool(row["enabled"]),
            "enrolled": has_template,
            "can_enroll": not has_template,
            "allow_password_fallback": bool(row["allow_password_fallback"])
        }
    
    # Padrão: biometria habilitada, pode cadastrar
    return {
        "enabled": True,
        "enrolled": has_template,
        "can_enroll": not has_template,
        "allow_password_fallback": True
    }


def is_enrolled(user_login: str) -> bool:
    """Verifica se usuário tem biometria cadastrada."""
    conn = _get_db()
    cursor = conn.cursor()
    
    cursor.execute(
        "SELECT 1 FROM biometric_templates WHERE user_login = ?",
        (user_login,)
    )
    
    result = cursor.fetchone() is not None
    conn.close()
    
    return result


def delete_biometric(user_login: str) -> bool:
    """Remove template biométrico do usuário."""
    conn = _get_db()
    cursor = conn.cursor()
    
    cursor.execute(
        "DELETE FROM biometric_templates WHERE user_login = ?",
        (user_login,)
    )
    
    deleted = cursor.rowcount > 0
    conn.commit()
    conn.close()
    
    return deleted
