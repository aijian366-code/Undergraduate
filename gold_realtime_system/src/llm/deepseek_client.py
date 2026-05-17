"""DeepSeek LLM 客户端 (OpenAI 兼容 API)。"""
from __future__ import annotations

import json
import os
from typing import Iterable, List, Optional

import requests

from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_API_KEY = os.getenv(
    "DEEPSEEK_API_KEY",
    "sk-d88ea1b2330b4a3a8d3e0f3fdefbfa06",
)
DEFAULT_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEFAULT_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")


class DeepSeekClient:
    """OpenAI-compatible 客户端，支持流式输出。"""

    def __init__(self,
                 api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 model: Optional[str] = None):
        self.api_key = api_key or DEFAULT_API_KEY
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or DEFAULT_MODEL

    # ------- 同步 -------
    def chat(self, messages: List[dict],
             temperature: float = 0.4,
             max_tokens: int = 2048,
             timeout: int = 90) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        try:
            r = requests.post(url, json=payload, timeout=timeout, headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            })
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            logger.error("DeepSeek 调用失败: %s", e)
            raise

    # ------- 流式 -------
    def chat_stream(self, messages: List[dict],
                    temperature: float = 0.4,
                    max_tokens: int = 2048,
                    timeout: int = 180) -> Iterable[str]:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        with requests.post(url, json=payload, timeout=timeout, stream=True,
                           headers={
                               "Authorization": f"Bearer {self.api_key}",
                               "Content-Type": "application/json",
                           }) as r:
            r.raise_for_status()
            for raw in r.iter_lines(decode_unicode=False):
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                content = line[5:].strip()
                if content == "[DONE]":
                    break
                try:
                    obj = json.loads(content)
                    delta = obj["choices"][0].get("delta", {}).get("content")
                    if delta:
                        yield delta
                except Exception:
                    continue
