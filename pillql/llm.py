"""LLM 백엔드 추상화: 로컬(Ollama) / Claude / OpenAI 를 같은 인터페이스로 교체 가능하게.

사용:
    llm = get_llm("ollama:gemma4:e4b")        # 로컬
    llm = get_llm("claude:claude-opus-5-5")   # Claude API (PillQL/.env 에 ANTHROPIC_API_KEY 필요)
    llm = get_llm("openai:gpt-6-luna")        # OpenAI API (PillQL/.env 에 OPENAI_API_KEY 필요)
    out = llm.complete_json(system, user, schema)   # -> dict, 실패 시 None (실패는 캐시하지 않음)
    llm.stats.summary()                              # 호출 수 / 토큰 / 시간 / 비용(USD)

여러 스레드에서 동시에 호출해도 통계가 맞도록 lock 사용.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 1M 토큰당 USD (입력, 출력). Anthropic 공시가 기준(2026-11). 로컬 모델은 0.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


@dataclass
class CallStats:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0          # 호출별 지연시간 합 (동시 실행 시 벽시계 시간보다 큼)
    usd: float = 0.0
    errors: int = 0
    log: list = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, inp: int, out: int, sec: float, tag: str = "", usd: float = 0.0):
        with self._lock:
            self.calls += 1
            self.input_tokens += inp
            self.output_tokens += out
            self.seconds += sec
            self.usd += usd
            self.log.append({"tag": tag, "in": inp, "out": out, "sec": round(sec, 3)})

    def error(self):
        with self._lock:
            self.errors += 1

    def snapshot(self) -> tuple:
        with self._lock:
            return (self.calls, self.input_tokens, self.output_tokens, self.seconds, self.usd, self.errors)

    def summary_since(self, snap: tuple) -> dict:
        """snapshot 이후 증가분만 요약 (한 실행에서 질의를 여러 개 돌려도 질의별 통계가 섞이지 않게)."""
        c, i, o, s, u, e = (a - b for a, b in zip(self.snapshot(), snap))
        n = max(c, 1)
        return {"calls": c, "errors": e, "input_tokens": i, "output_tokens": o, "sum_call_sec": round(s, 1),
                "avg_sec_per_call": round(s / n, 2), "avg_in_tokens": round(i / n), "avg_out_tokens": round(o / n),
                "usd": round(u, 4)}

    def summary(self) -> dict:
        n = max(self.calls, 1)
        return {
            "calls": self.calls,
            "errors": self.errors,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "sum_call_sec": round(self.seconds, 1),
            "avg_sec_per_call": round(self.seconds / n, 2),
            "avg_in_tokens": round(self.input_tokens / n),
            "avg_out_tokens": round(self.output_tokens / n),
            "usd": round(self.usd, 4),
        }


class BaseLLM:
    name: str

    def __init__(self):
        self.stats = CallStats()

    def complete_json(self, system: str, user: str, schema: dict, tag: str = "") -> dict | None:
        raise NotImplementedError


class OllamaLLM(BaseLLM):
    """Ollama /api/chat. thinking 끔, JSON 스키마 강제, temperature 0(재현성)."""

    def __init__(self, model: str, host: str = "http://localhost:11434",
                 temperature: float = 0.0, num_ctx: int = 8192):
        super().__init__()
        self.model, self.host = model, host
        self.name = f"ollama:{model}"
        self.options = {"temperature": temperature, "num_ctx": num_ctx}

    def complete_json(self, system, user, schema, tag=""):
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "format": schema,
            "think": False,
            "stream": False,
            "options": self.options,
        }
        req = urllib.request.Request(
            f"{self.host}/api/chat", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                resp = json.loads(r.read())
        except (urllib.error.URLError, TimeoutError) as e:
            self.stats.error()
            print(f"[ollama error] {e}")
            return None
        sec = time.perf_counter() - t0
        self.stats.record(resp.get("prompt_eval_count", 0), resp.get("eval_count", 0), sec, tag)
        return _parse(resp["message"]["content"], self.stats)


class ClaudeLLM(BaseLLM):
    """Anthropic Messages API + structured outputs(output_config.format).

    - Claude Opus 5.5 는 thinking 을 끌 수 없음 → effort 로 사고량 조절 (기본 low: 라벨 추출 정도의 작업)
    - 정책상 거절(refusal) 시 서버가 다른 모델로 자동 재시도하도록 fallbacks="default" 사용
    """

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", max_tokens: int = 8000):
        super().__init__()
        _load_dotenv()
        import anthropic  # 로컬만 쓸 땐 설치 불필요하도록 지연 import
        self._a = anthropic
        self.client = anthropic.Anthropic(max_retries=5)   # 429/5xx/연결 오류는 SDK 가 재시도
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        self.name = f"claude:{model}"

    def complete_json(self, system, user, schema, tag=""):
        a = self._a
        t0 = time.perf_counter()
        try:
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.effort,
                               "format": {"type": "json_schema", "schema": _strict(schema)}},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except a.AuthenticationError as e:
            raise RuntimeError("Claude 인증 실패: PillQL/.env 에 ANTHROPIC_API_KEY=... 를 넣어주세요") from e
        except a.BadRequestError:
            raise                                   # 요청 형식 오류 = 코드 버그 → 바로 드러나게
        except (a.RateLimitError, a.InternalServerError, a.APIConnectionError, a.APIStatusError) as e:
            self.stats.error()                      # 재시도 후에도 실패 → 이번 행은 건너뜀(캐시 안 함)
            print(f"[claude error] {type(e).__name__}: {e}")
            return None
        sec = time.perf_counter() - t0
        inp, out = resp.usage.input_tokens, resp.usage.output_tokens
        p_in, p_out = PRICES.get(resp.model, PRICES.get(self.model, (0.0, 0.0)))
        self.stats.record(inp, out, sec, tag, usd=(inp * p_in + out * p_out) / 1e6)
        if resp.stop_reason in ("refusal", "max_tokens"):
            self.stats.error()
            print(f"[claude] stop_reason={resp.stop_reason} ({tag})")
            return None
        text = next((b.text for b in resp.content if b.type == "text"), None)
        return _parse(text, self.stats)


# 1M 토큰당 USD (입력, 캐시된 입력, 출력). OpenAI 공식 가격표 기준 (developers.openai.com/api/docs/pricing, 2026-11-28)
OPENAI_PRICES = {
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-6.1-terra": (1.0, 0.05, 5.0),
    "gpt-6.2-sol": (2.0, 0.10, 10.0),
    "gpt-6.2-astra": (8.0, 0.40, 40.0),
    "gpt-5-nano": (0.05, 0.005, 0.40),
}


class OpenAILLM(BaseLLM):
    """OpenAI Responses API + structured outputs (text.format = json_schema, strict).

    - 추론(reasoning) 토큰은 출력 요금으로 청구됨 → effort 로 조절 (기본 low)
    - store=False: 요청·응답을 OpenAI 쪽에 저장하지 않음
    """

    def __init__(self, model: str = "gpt-6-luna", effort: str = "low", max_output_tokens: int = 8000):
        super().__init__()
        _load_dotenv()
        import openai  # 로컬만 쓸 땐 설치 불필요하도록 지연 import
        self._o = openai
        self.client = openai.OpenAI(max_retries=5)       # 429/5xx/연결 오류는 SDK 가 재시도
        self.model, self.effort, self.max_output_tokens = model, effort, max_output_tokens
        self.name = f"openai:{model}"

    def complete_json(self, system, user, schema, tag=""):
        o = self._o
        t0 = time.perf_counter()
        try:
            resp = self.client.responses.create(
                model=self.model,
                instructions=system,
                input=user,
                text={"format": {"type": "json_schema", "name": "result", "schema": _strict(schema, all_required=True),
                                 "strict": True}},
                reasoning={"effort": self.effort},
                max_output_tokens=self.max_output_tokens,
                store=False,
            )
        except o.AuthenticationError as e:
            raise RuntimeError("OpenAI 인증 실패: PillQL/.env 에 OPENAI_API_KEY=... 를 넣어주세요") from e
        except o.BadRequestError:
            raise                                   # 요청 형식 오류 = 코드 버그 → 바로 드러나게
        except (o.RateLimitError, o.InternalServerError, o.APIConnectionError, o.APIStatusError) as e:
            self.stats.error()                      # 재시도 후에도 실패 → 이번 행은 건너뜀(캐시 안 함)
            print(f"[openai error] {type(e).__name__}: {e}")
            return None
        sec = time.perf_counter() - t0
        u = resp.usage
        inp, out = (u.input_tokens, u.output_tokens) if u else (0, 0)
        cached = (getattr(u.input_tokens_details, "cached_tokens", 0) or 0) if u and u.input_tokens_details else 0
        p_in, p_cached, p_out = OPENAI_PRICES.get(self.model, (0.0, 0.0, 0.0))
        self.stats.record(inp, out, sec, tag, usd=((inp - cached) * p_in + cached * p_cached + out * p_out) / 1e6)
        if resp.status != "completed":
            self.stats.error()
            print(f"[openai] status={resp.status} {resp.incomplete_details} ({tag})")
            return None
        return _parse(resp.output_text, self.stats)


class CachedOnlyLLM(BaseLLM):
    """호출 기능이 없는 '캐시 전용' LLM. 다른 경로로 미리 만들어 둔 결과(캐시)만 읽게 할 때 사용.

    예) 'cached:claude-opus-5-5-session' = API 대신 Claude Code 세션에서 같은 프롬프트로 만든 임시 추출 결과.
        캐시에 없는 행은 None(= 추출 실패, 판정 '확인불가')이 됨. 토큰·비용은 기록되지 않음.
    """

    def __init__(self, label: str):
        super().__init__()
        self.name = f"cached:{label}"

    def complete_json(self, system, user, schema, tag=""):
        self.stats.error()
        return None


def has_api_key(spec: str) -> bool:
    """'openai:...'/'claude:...' 모델을 쓸 키가 환경변수나 PillQL/.env 에 있는지. 로컬·캐시 모델은 항상 True."""
    var = {"openai": "OPENAI_API_KEY", "claude": "ANTHROPIC_API_KEY"}.get(spec.partition(":")[0])
    if var is None:
        return True
    _load_dotenv()
    return bool(os.environ.get(var))


def _load_dotenv(path: Path = ROOT / ".env"):
    """PillQL/.env 의 KEY=VALUE 를 환경변수로 (이미 설정된 값은 유지)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _strict(schema: dict, all_required: bool = False) -> dict:
    """structured outputs 용: object 에 additionalProperties:false (Claude·OpenAI 공통).
    all_required=True 면 모든 속성을 required 로 (OpenAI strict 모드 요구사항)."""
    s = dict(schema)
    if s.get("type") == "object":
        s.setdefault("additionalProperties", False)
        s["properties"] = {k: _strict(v, all_required) for k, v in s.get("properties", {}).items()}
        if all_required:
            s["required"] = list(s["properties"])
    if s.get("type") == "array" and "items" in s:
        s["items"] = _strict(s["items"], all_required)
    return s


def _parse(text: str | None, stats: CallStats) -> dict | None:
    if not text:
        stats.error()
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        stats.error()
        return None


def get_llm(spec: str, **kw) -> BaseLLM:
    """'ollama:gemma4:e4b' / 'claude:claude-opus-5-5' / 'openai:gpt-6-luna' / 'cached:<이름>'(캐시 전용)."""
    backend, _, model = spec.partition(":")
    if backend == "ollama":
        return OllamaLLM(model, **kw)
    if backend == "claude":
        return ClaudeLLM(model or "claude-opus-5-5", **kw)
    if backend == "openai":
        return OpenAILLM(model or "gpt-6-luna", **kw)
    if backend == "cached":
        return CachedOnlyLLM(model)
    raise ValueError(f"unknown backend: {spec}")
