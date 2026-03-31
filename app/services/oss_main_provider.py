"""
OSS como LLM Provider Principal
===============================
Wrapper para usar GPUs OSS como provider principal com fallback para Azure.
"""

import os
import httpx
import json
from typing import Optional, List, Any
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatResult, ChatGeneration

# Configurações
OSS120B_URL = os.getenv("OSS120B_URL", "https://hub-gpus.claro.com.br/gpt120/v1/chat/completions")
OSS20B_URL = os.getenv("OSS20B_URL", "https://hub-gpus.claro.com.br/gpt20/v1/chat/completions")
OSS120B_MODEL = os.getenv("OSS120B_MODEL", "openai/gpt-oss-120b")
OSS20B_MODEL = os.getenv("OSS20B_MODEL", "openai/gpt-oss-20b")


class OSSMainChatModel(BaseChatModel):
    """OSS como LLM principal compatível com LangChain."""
    
    provider: str = "oss120b_http"
    temperature: float = 0.1
    max_tokens: int = 4096
    timeout: int = 180
    
    @property
    def _llm_type(self) -> str:
        return f"oss-main-{self.provider}"
    
    def _get_config(self):
        """Retorna configuração baseada no provider."""
        if "120b" in self.provider:
            return OSS120B_URL, OSS120B_MODEL
        else:
            return OSS20B_URL, OSS20B_MODEL
    
    def _convert_messages(self, messages: List[BaseMessage]) -> List[dict]:
        """Converte mensagens LangChain para formato OpenAI."""
        result = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                result.append({"role": "system", "content": msg.content})
            elif isinstance(msg, HumanMessage):
                result.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                result.append({"role": "assistant", "content": msg.content})
            else:
                result.append({"role": "user", "content": str(msg.content)})
        return result
    
    def _extract_response(self, data: dict) -> str:
        """Extrai resposta, verificando reasoning_content."""
        choices = data.get("choices", [])
        if not choices:
            return ""
        
        message = choices[0].get("message", {})
        
        # Tentar content primeiro
        content = message.get("content")
        if content:
            return content
        
        # Tentar reasoning_content (OSS retorna aqui)
        reasoning = message.get("reasoning_content")
        if reasoning:
            return reasoning
        
        # Tentar reasoning
        reasoning2 = message.get("reasoning")
        if reasoning2:
            return reasoning2
        
        return ""
    
    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        **kwargs
    ) -> ChatResult:
        """Gera resposta."""
        url, model = self._get_config()
        
        payload = {
            "model": model,
            "messages": self._convert_messages(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        
        if stop:
            payload["stop"] = stop
        
        headers = {"Content-Type": "application/json"}
        
        # Auth bearer se configurado
        bearer = os.getenv("OSS120B_AUTH_BEARER") if "120b" in self.provider else os.getenv("OSS20B_AUTH_BEARER")
        if bearer:
            headers["Authorization"] = f"Bearer {bearer}"
        
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                
                data = resp.json()
                content = self._extract_response(data)
                
                return ChatResult(
                    generations=[ChatGeneration(message=AIMessage(content=content))]
                )
                
        except Exception as e:
            # Fallback para Azure
            print(f"[OSS] Erro, tentando Azure fallback: {e}")
            return self._azure_fallback(messages, stop)
    
    def _azure_fallback(self, messages: List[BaseMessage], stop: Optional[List[str]] = None) -> ChatResult:
        """Fallback para Azure."""
        try:
            from langchain_openai import AzureChatOpenAI
            
            azure_llm = AzureChatOpenAI(
                azure_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o"),
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview"),
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            
            return azure_llm._generate(messages, stop=stop)
            
        except Exception as e:
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=f"Erro: {e}"))]
            )
    
    @property
    def _identifying_params(self) -> dict:
        return {"provider": self.provider, "temperature": self.temperature}


def get_oss_main_llm(provider: str = "oss120b_http", **kwargs) -> OSSMainChatModel:
    """Factory para criar LLM OSS principal."""
    return OSSMainChatModel(provider=provider, **kwargs)
