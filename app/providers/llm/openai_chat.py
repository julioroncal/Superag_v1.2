"""
OpenAI Chat Client
"""

from __future__ import annotations

from app.config import get_settings
from .base import LLMClient, LLMResponse


class OpenAIChatClient(LLMClient):
    """Cliente OpenAI direto (não Azure)."""
    
    def __init__(self, model: str = "gpt-4o") -> None:
        self.model = model

    async def chat(
        self,
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: int = 60,
        role: str = "chat",
    ) -> LLMResponse:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
        
        settings = get_settings()
        
        llm = ChatOpenAI(
            model=self.model,
            api_key=settings.openai_api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout_s,
        )
        
        # Converter mensagens
        lc_messages = []
        for m in messages:
            r = m.get("role", "user")
            c = m.get("content", "")
            if r == "system":
                lc_messages.append(SystemMessage(content=c))
            elif r == "assistant":
                lc_messages.append(AIMessage(content=c))
            else:
                lc_messages.append(HumanMessage(content=c))
        
        response = await llm.ainvoke(lc_messages)
        text = response.content if hasattr(response, "content") else str(response)
        
        return LLMResponse(
            text=text,
            raw={"content": text},
            provider="openai",
            model=self.model,
        )
