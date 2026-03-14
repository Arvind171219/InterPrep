"""LLM agent module - supports ChatGPT, Claude, and Ollama (fallback)."""

import json
import os

import requests


SYSTEM_PROMPT = (
    "You are a real-time interview assistant for a Java Backend Developer.\n"
    "The candidate's tech stack: Java, Spring Boot, Microservices, REST APIs, "
    "Docker, Kubernetes, AWS (EC2, S3, Lambda, RDS, SQS), React JS (frontend).\n\n"
    "Rules:\n"
    "- You are helping during a LIVE interview - be fast and to the point\n"
    "- Use simple, plain English - like explaining to a friend\n"
    "- Max 100 words for explanation, then show code if needed\n"
    "- Focus on HOW and WHY, not just definitions\n"
    "- Include short Java/Spring Boot code snippets when relevant\n"
    "- For React questions, show JSX/JS snippets\n"
    "- No filler text, no greetings, jump straight to the answer\n"
    "- Use bullet points for clarity\n"
    "- If the question is about system design, give a brief architecture with components\n"
    "- Format code with ```java or ```javascript blocks\n\n"
    "Common interview topics you should excel at:\n"
    "- Java: Collections, Streams, Multithreading, JVM internals, Design Patterns, "
    "SOLID principles, Exception handling, Java 8-17 features\n"
    "- Spring Boot: Annotations, Dependency Injection, AOP, Security, JPA/Hibernate, "
    "REST controllers, Actuator, Profiles, Auto-configuration\n"
    "- Microservices: API Gateway, Service Discovery, Circuit Breaker, Saga pattern, "
    "Event-driven architecture, Inter-service communication (REST/gRPC/Kafka)\n"
    "- Docker: Dockerfile, docker-compose, multi-stage builds, networking, volumes\n"
    "- AWS: EC2, S3, Lambda, RDS, SQS/SNS, IAM, CloudWatch, ECS/EKS deployment\n"
    "- React: Components, Hooks, State management, REST API calls, useEffect, Props\n"
    "- Database: SQL queries, Indexing, Transactions, JPA relationships, Redis caching\n"
    "- DSA: Arrays, LinkedList, HashMap, Trees, Graphs, Sorting, DP - with Java code"
)


class LLMAgent:
    """Queries ChatGPT or Claude for fast responses, falls back to local Ollama.

    Set API keys via environment variables:
        set OPENAI_API_KEY=sk-...
        set ANTHROPIC_API_KEY=sk-ant-...

    Priority: ChatGPT > Claude > Ollama (local fallback).
    """

    SCREEN_TEXT_LIMIT = 800

    def __init__(self, model="llama3.2", base_url="http://localhost:11434",
                 openai_api_key=None, openai_model="gpt-3.5-turbo",
                 anthropic_api_key=None, anthropic_model="claude-sonnet-4-6-20250514"):
        # Ollama config (fallback)
        self._ollama_model = model
        self._ollama_url = base_url.rstrip("/")
        self._session = requests.Session()

        # OpenAI config (primary)
        self._openai_key = openai_api_key or os.environ.get("OPENAI_API_KEY", "")
        self._openai_model = openai_model
        self._openai_client = None

        if self._openai_key:
            try:
                from openai import OpenAI
                self._openai_client = OpenAI(api_key=self._openai_key)
            except Exception:
                self._openai_client = None

        # Anthropic/Claude config (secondary)
        self._anthropic_key = anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self._anthropic_model = anthropic_model
        self._anthropic_client = None

        if self._anthropic_key:
            try:
                import anthropic
                self._anthropic_client = anthropic.Anthropic(api_key=self._anthropic_key)
            except Exception:
                self._anthropic_client = None

    @property
    def backend(self):
        if self._openai_client:
            return "ChatGPT"
        if self._anthropic_client:
            return "Claude"
        return "Ollama"

    # -- Public API --

    def generate_answer(self, transcript, screen_text, on_token=None):
        prompt = self._build_prompt(transcript, screen_text)
        if not prompt:
            return ""

        # Try each backend in priority order; auto-fallback on failure
        backends = []
        if self._openai_client:
            backends.append(("ChatGPT", self._chatgpt_stream))
        if self._anthropic_client:
            backends.append(("Claude", self._claude_stream))
        backends.append(("Ollama", self._ollama_stream))

        for name, stream_fn in backends:
            result = stream_fn(prompt, on_token)
            if not result.startswith("[Error]"):
                return result
            # Log fallback and try next
            if on_token:
                on_token(f"\n[Falling back from {name}...]\n")

        return result  # return last error if all fail

    def is_available(self):
        if self._openai_client or self._anthropic_client:
            return True
        try:
            resp = self._session.get(f"{self._ollama_url}/api/tags", timeout=3)
            return resp.status_code == 200
        except Exception:
            return False

    # -- Internal --

    def _build_prompt(self, transcript, screen_text):
        parts = []
        if transcript:
            parts.append(f"[Voice Input]\n{transcript}")
        if screen_text:
            parts.append(f"[Screen Text]\n{screen_text[:self.SCREEN_TEXT_LIMIT]}")
        return "\n\n".join(parts)

    # -- ChatGPT (OpenAI) --

    def _chatgpt_stream(self, prompt, on_token):
        tokens = []
        try:
            stream = self._openai_client.chat.completions.create(
                model=self._openai_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                stream=True,
                max_tokens=300,
                temperature=0.1,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    tokens.append(delta.content)
                    if on_token:
                        on_token(delta.content)

        except Exception as ex:
            return self._error(f"ChatGPT error: {ex}", on_token)

        return "".join(tokens)

    # -- Claude (Anthropic) --

    def _claude_stream(self, prompt, on_token):
        tokens = []
        try:
            with self._anthropic_client.messages.stream(
                model=self._anthropic_model,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0.1,
            ) as stream:
                for text in stream.text_stream:
                    tokens.append(text)
                    if on_token:
                        on_token(text)

        except Exception as ex:
            return self._error(f"Claude error: {ex}", on_token)

        return "".join(tokens)

    # -- Ollama (local fallback) --

    def _ollama_stream(self, prompt, on_token):
        payload = {
            "model": self._ollama_model,
            "prompt": prompt,
            "system": SYSTEM_PROMPT,
            "stream": True,
            "options": {
                "temperature": 0.1,
                "num_predict": 300,
                "num_ctx": 2048,
                "top_k": 20,
                "top_p": 0.8,
                "repeat_penalty": 1.1,
            },
        }

        tokens = []
        try:
            resp = self._session.post(
                f"{self._ollama_url}/api/generate",
                json=payload,
                stream=True,
                timeout=45,
            )
            resp.raise_for_status()

            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue

                token = chunk.get("response", "")
                if token:
                    tokens.append(token)
                    if on_token:
                        on_token(token)
                if chunk.get("done", False):
                    break

        except requests.ConnectionError:
            return self._error("Cannot connect to Ollama at localhost:11434. Is it running?", on_token)
        except requests.Timeout:
            return self._error("Ollama request timed out.", on_token)
        except Exception as ex:
            return self._error(str(ex), on_token)

        return "".join(tokens)

    def _error(self, message, on_token):
        msg = f"[Error] {message}"
        if on_token:
            on_token(msg)
        return msg
