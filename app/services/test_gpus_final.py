#!/usr/bin/env python3
"""
TESTE GPUs OSS - VERSÃO CORRIGIDA
==================================

Correções:
1. Usa reasoning_content (não content)
2. max_tokens maior (100)
3. Mensagem mais clara
"""

import asyncio
import os
import time

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except:
    pass

import httpx

print("\n" + "="*60)
print("  TESTE GPUs OSS (CORRIGIDO)")
print("="*60)

OSS_120B = os.getenv("OSS120B_URL", "https://hub-gpus.claro.com.br/gpt120/v1/chat/completions")
OSS_20B = os.getenv("OSS20B_URL", "https://hub-gpus.claro.com.br/gpt20/v1/chat/completions")


async def test_gpu(name: str, url: str, model: str):
    """Testa GPU com parsing correto."""
    print(f"\n🖥️  {name}")
    
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Você é um assistente útil. Responda de forma concisa."},
            {"role": "user", "content": "Qual é a capital do Brasil? Responda em uma palavra."}
        ],
        "max_tokens": 100,  # Mais tokens!
        "temperature": 0,
    }
    
    started = time.perf_counter()
    
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(url, json=payload, headers={"Content-Type": "application/json"})
            ms = (time.perf_counter() - started) * 1000
            
            if resp.status_code == 200:
                data = resp.json()
                
                # Extrair resposta - tentar múltiplos campos
                text = None
                choices = data.get("choices") or []
                
                if choices:
                    message = choices[0].get("message") or {}
                    
                    # Tentar content primeiro
                    text = message.get("content")
                    
                    # Se content é None, tentar reasoning_content
                    if text is None:
                        text = message.get("reasoning_content")
                    
                    # Se ainda None, tentar reasoning
                    if text is None:
                        text = message.get("reasoning")
                
                # Verificar finish_reason
                finish_reason = choices[0].get("finish_reason") if choices else "?"
                
                # Tokens
                usage = data.get("usage") or {}
                prompt_tokens = usage.get("prompt_tokens", 0)
                completion_tokens = usage.get("completion_tokens", 0)
                
                if text:
                    print(f"   ✅ OK ({ms:.0f}ms)")
                    print(f"   Resposta: {text[:100]}")
                    print(f"   Tokens: {prompt_tokens} in, {completion_tokens} out")
                    print(f"   Finish: {finish_reason}")
                    return True, ms, text
                else:
                    print(f"   ⚠️  Resposta vazia ({ms:.0f}ms)")
                    print(f"   Finish: {finish_reason}")
                    return False, ms, None
            else:
                print(f"   ❌ HTTP {resp.status_code} ({ms:.0f}ms)")
                return False, ms, None
                
    except Exception as e:
        ms = (time.perf_counter() - started) * 1000
        print(f"   ❌ Erro ({ms:.0f}ms): {e}")
        return False, ms, None


def test_langfuse():
    """Testa Langfuse 4.0.x."""
    print(f"\n📡 LANGFUSE")
    
    try:
        from langfuse import Langfuse
        
        lf = Langfuse(
            public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
            secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
            host=os.getenv("LANGFUSE_BASE_URL", "https://us.cloud.langfuse.com"),
        )
        
        # Auth check
        if hasattr(lf, 'auth_check'):
            auth = lf.auth_check()
            print(f"   Auth: {'✅ OK' if auth else '❌ Falhou'}")
        
        # Start observation
        if hasattr(lf, 'start_observation'):
            obs = lf.start_observation(name="gpu_test", metadata={"test": True})
            print(f"   ✅ start_observation funciona")
            
            # End observation
            if hasattr(obs, 'end'):
                obs.end()
        
        # Flush
        lf.flush()
        print(f"   ✅ flush OK")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Erro: {e}")
        return False


async def main():
    results = {}
    
    # GPUs
    ok_120b, ms_120b, text_120b = await test_gpu("GPT-OSS-120B", OSS_120B, "openai/gpt-oss-120b")
    ok_20b, ms_20b, text_20b = await test_gpu("GPT-OSS-20B", OSS_20B, "openai/gpt-oss-20b")
    
    # Langfuse
    ok_lf = test_langfuse()
    
    # Resumo
    print("\n" + "="*60)
    print("  RESUMO")
    print("="*60)
    
    print(f"""
  Componente         Status     Latência
  ─────────────────────────────────────────
  GPT-OSS-120B       {'✅' if ok_120b else '❌'}          {ms_120b:.0f}ms
  GPT-OSS-20B        {'✅' if ok_20b else '❌'}          {ms_20b:.0f}ms
  Langfuse           {'✅' if ok_lf else '❌'}
""")
    
    if ok_120b and ok_20b:
        print("🎉 GPUs OSS FUNCIONANDO!")
    
    if ok_lf:
        print("📊 Verifique traces em: https://us.cloud.langfuse.com")
    
    print("="*60)


if __name__ == "__main__":
    asyncio.run(main())
