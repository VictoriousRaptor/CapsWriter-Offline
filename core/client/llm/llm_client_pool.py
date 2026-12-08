"""
LLM 客户端池

功能：
1. 缓存 OpenAI 客户端实例
2. 根据 provider 和 api_url 创建和获取客户端
"""
from openai import OpenAI
import httpx
from typing import Dict, Any, Union
from urllib.parse import urlparse
from ollama import Client as OllamaClient
from .llm_constants import APIConfig


def _is_local_url(url: str) -> bool:
    """判断 API URL 是否指向本机回环地址"""
    if not url:
        return False
    host = (urlparse(url).hostname or '').lower()
    return host in ('127.0.0.1', 'localhost', '::1')


class ClientPool:
    """OpenAI 客户端池"""

    def __init__(self):
        self._clients: Dict[str, Any] = {}

    def get_client(self, provider: str, api_url: str = '', api_key: str = '') -> Any:
        """获取 LLM 客户端（带缓存）

        Args:
            provider: API 提供商（如 'ollama', 'openai'）
            api_url: API 地址（可选，优先使用此值）
            api_key: API Key（可选）

        Returns:
            OpenAI 或 ollama.Client 客户端实例
        """
        cache_key = f"{provider}_{api_url}"

        if cache_key not in self._clients:
            # 获取 api_url（优先使用配置的 URL，否则使用默认值）
            final_url = api_url or APIConfig.DEFAULT_API_URLS.get(provider)

            # 获取 api_key
            final_key = api_key or APIConfig.DEFAULT_API_KEYS.get(provider, '')

            # 获取超时配置（根据 provider 选择，未配置则使用默认值）
            timeout = APIConfig.DEFAULT_TIMEOUTS.get(provider, APIConfig.DEFAULT_TIMEOUT)

            # 创建客户端
            if provider == 'ollama':
                self._clients[cache_key] = OllamaClient(
                    host=final_url,
                    timeout=timeout,
                )
            elif _is_local_url(final_url):
                # 本机模型绕过系统代理，并给足首次推理预热时间
                local_timeout = max(timeout, 15.0)
                self._clients[cache_key] = OpenAI(
                    base_url=final_url,
                    api_key=final_key,
                    http_client=httpx.Client(trust_env=False, timeout=local_timeout),
                )
            else:
                self._clients[cache_key] = OpenAI(
                    base_url=final_url,
                    api_key=final_key,
                    timeout=timeout,
                )

        return self._clients[cache_key]

    def clear(self):
        """清空客户端缓存"""
        self._clients.clear()
