"""RLM com REPL environment — implementação baseada em arXiv:2512.24601v2."""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import re
import traceback
from typing import Any

log = logging.getLogger(__name__)

MAX_REPL_ITERS = 12
MAX_STDOUT_CHARS = 2000

# Thread pool dedicado para sub-chamadas síncronas do REPL
_REPL_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="rlm_repl")


class REPLEnvironment:
    def __init__(self, context_chunks: list[dict], llm_query_fn) -> None:
        self.variables: dict[str, Any] = {
            "context": context_chunks,
            "context_length": len(context_chunks),
        }
        self.final_answer: str | None = None
        self._llm_query_fn = llm_query_fn
        self._stdout_buffer: list[str] = []

    def _safe_print(self, *args, **kwargs) -> None:
        self._stdout_buffer.append(" ".join(str(a) for a in args))

    def execute(self, code: str) -> str:
        self._stdout_buffer = []
        exec_globals = {
            **self.variables,
            "print": self._safe_print,
            "llm_query": self._llm_query_fn,
            "FINAL": self._set_final,
            "FINAL_VAR": self._set_final_var,
            "len": len, "range": range, "enumerate": enumerate,
            "zip": zip, "sorted": sorted, "str": str, "int": int,
            "float": float, "list": list, "dict": dict, "set": set,
            "max": max, "min": min, "sum": sum, "any": any, "all": all,
            "re": re,
        }
        try:
            exec(code, exec_globals)  # noqa: S102
            for k, v in exec_globals.items():
                if not k.startswith("_") and k not in {"print", "llm_query", "FINAL", "FINAL_VAR"}:
                    self.variables[k] = v
        except Exception:
            self._stdout_buffer.append(f"[ERRO]\n{traceback.format_exc()}")

        return "\n".join(self._stdout_buffer)[:MAX_STDOUT_CHARS]

    def _set_final(self, answer: str) -> None:
        self.final_answer = str(answer)

    def _set_final_var(self, var_name: str) -> None:
        self.final_answer = str(self.variables.get(var_name, ""))


async def run_rlm_repl(
    query: str,
    context_chunks: list[dict],
    system_prompt: str,
    llm,
    kb_only: bool = False,
    timeout_s: int = 120,
) -> tuple[str, int]:
    subcalls = 0
    loop = asyncio.get_event_loop()

    def llm_query_sync(prompt: str) -> str:
        """Sub-chama o LLM a partir do REPL síncrono usando thread separada."""
        nonlocal subcalls
        subcalls += 1
        try:
            # Submete a coroutine para o event loop principal a partir desta thread
            future = asyncio.run_coroutine_threadsafe(
                llm.chat(
                    [{"role": "user", "content": prompt}],
                    max_tokens=800,
                    temperature=0.1,
                    timeout_s=30,
                ),
                loop,
            )
            resp = future.result(timeout=35)
            return (getattr(resp, "text", "") or "").strip()
        except Exception as exc:
            log.warning("llm_query_sync falhou: %s", exc)
            return f"[llm_query erro: {exc}]"

    repl = REPLEnvironment(context_chunks=context_chunks, llm_query_fn=llm_query_sync)

    context_preview = context_chunks[0].get("snippet", "")[:300] if context_chunks else "vazio"

    metadata_msg = (
        f"Você deve responder à pergunta usando os {len(context_chunks)} chunks de evidência na variável `context`.\n\n"
        f"REGRAS OBRIGATÓRIAS:\n"
        f"1. Escreva código Python entre ```repl e ``` para executar\n"
        f"2. Use print() para ver os resultados\n"
        f"3. Use llm_query(prompt) para sub-chamar o LLM com slices do contexto\n"
        f"4. OBRIGATÓRIO: termine com FINAL('sua resposta completa') ou FINAL_VAR('variavel')\n\n"
        f"EXEMPLO MÍNIMO:\n"
        f"```repl\n"
        f"snippets = [c['snippet'] for c in context]\n"
        f"resposta = llm_query('Resuma estes trechos: ' + str(snippets[:3]))\n"
        f"FINAL(resposta)\n"
        f"```\n\n"
        f"KB-only={kb_only}\n"
        f"Pergunta: {query}\n\n"
        f"Prévia do contexto disponível:\n{context_preview}"
    )

    history = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": metadata_msg},
    ]

    for iteration in range(MAX_REPL_ITERS):
        log.debug("RLM REPL iteração %d/%d", iteration + 1, MAX_REPL_ITERS)
        try:
            resp = await asyncio.wait_for(
                llm.chat(history, max_tokens=1500, temperature=0.1, timeout_s=timeout_s),
                timeout=timeout_s,
            )
        except asyncio.TimeoutError:
            log.warning("RLM REPL timeout na iteração %d", iteration)
            break
        except Exception as exc:
            log.error("RLM REPL erro LLM iteração %d: %s", iteration, exc)
            break

        llm_output = (getattr(resp, "text", "") or "").strip()
        subcalls += 1
        log.debug("RLM REPL output iteração %d: %s...", iteration, llm_output[:200])

        # Verifica FINAL() direto no texto (sem código)
        final_match = re.search(r'FINAL\(["\']?([\s\S]*?)["\']?\)', llm_output)
        if final_match and repl.final_answer is None:
            repl.final_answer = final_match.group(1).strip()

        # Executa blocos repl
        code_blocks = re.findall(r"```repl\s*([\s\S]*?)```", llm_output)
        stdout_parts = []
        for code in code_blocks:
            # Executa em thread separada para não bloquear o event loop
            stdout = await loop.run_in_executor(
                _REPL_EXECUTOR,
                repl.execute,
                code.strip(),
            )
            if stdout:
                stdout_parts.append(stdout)
                log.debug("REPL stdout: %s", stdout[:300])

        if repl.final_answer is not None:
            log.info("RLM REPL produziu resposta final na iteração %d", iteration)
            break

        history.append({"role": "assistant", "content": llm_output})

        if stdout_parts:
            history.append({
                "role": "user",
                "content": (
                    f"[REPL output da iteração {iteration+1}]\n"
                    f"{chr(10).join(stdout_parts)[:MAX_STDOUT_CHARS]}\n\n"
                    f"Continue processando ou chame FINAL('resposta') se tiver a resposta completa."
                )
            })
        else:
            # LLM não escreveu código — forçar resposta direta
            if iteration >= 1:
                # Após 2 tentativas sem código, forçar resposta direta com as evidências
                snippets_text = "\n".join(
                    f"[{c['id']}] {c.get('snippet','')}"
                    for c in context_chunks
                )
                history.append({
                    "role": "user",
                    "content": (
                        f"Você não escreveu código repl. Responda diretamente à pergunta usando as evidências abaixo.\n"
                        f"OBRIGATÓRIO: termine com FINAL('sua resposta aqui').\n\n"
                        f"Evidências:\n{snippets_text[:8000]}\n\n"
                        f"Pergunta: {query}"
                    )
                })
            else:
                history.append({
                    "role": "user",
                    "content": (
                        "Nenhum código foi executado. Escreva código repl para processar o contexto "
                        "e termine com FINAL('resposta'). O exemplo mínimo está nas instruções acima."
                    )
                })

    if repl.final_answer is None:
        log.warning("RLM REPL não produziu FINAL() após %d iterações — usando fallback direto", MAX_REPL_ITERS)
        snippets_text = "\n".join(
            f"[{c['id']}] {c.get('snippet', '')}"
            for c in context_chunks
        )

        # Fallback 1 — prompt completo com todas as evidências
        try:
            fallback_resp = await llm.chat(
                [{
                    "role": "user",
                    "content": (
                        f"Responda à pergunta usando as evidências.\n"
                        f"Pergunta: {query}\n\n"
                        f"Evidências:\n{snippets_text[:12000]}"
                    )
                }],
                max_tokens=5000,       # ← era 900, aumentado para comportar reasoning
                temperature=0.2,
                timeout_s=60,
            )
            subcalls += 1
            answer = (getattr(fallback_resp, "text", "") or "").strip()
        except Exception as exc:
            log.error("Fallback 1 falhou: %s", exc)
            answer = ""

        # Fallback 2 — se o primeiro retornou vazio (content=None do provider OSS)
        # usa prompt simplificado sem evidências longas
        if not answer or len(answer) < 50:
            log.warning("Fallback 1 retornou vazio (%d chars) — tentando fallback simplificado", len(answer))
            short_snippets = "\n".join(
                f"[{c['id']}] {c.get('snippet', '')[:300]}"
                for c in context_chunks[:5]   # só os 5 melhores chunks
            )
            try:
                fallback2_resp = await llm.chat(
                    [{
                        "role": "user",
                        "content": (
                            f"Responda em português de forma técnica e direta.\n"
                            f"Pergunta: {query}\n\n"
                            f"Contexto:\n{short_snippets}"
                        )
                    }],
                    max_tokens=3000,
                    temperature=0.3,
                    timeout_s=60,
                )
                subcalls += 1
                answer = (getattr(fallback2_resp, "text", "") or "").strip()
            except Exception as exc2:
                log.error("Fallback 2 falhou: %s", exc2)
                answer = ""

        if not answer or len(answer) < 20:
            log.error("Todos os fallbacks falharam — retornando marcador de erro")
            return "[RLM REPL: sem resposta após múltiplos fallbacks]", subcalls

        return answer, subcalls

    return repl.final_answer, subcalls