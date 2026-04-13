# run_contextsortlm.py
from __future__ import annotations

import hashlib
import json
import os
import pprint
import sys
import time
from ast import literal_eval
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from absl import app, flags
import pickle as pkl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# === existing code ===
from utils import utils_eval_custom
from utils import constants
from models.tidybot import prompt_template_tidybot

from models.tidybot.tidybot_custom import parse_summary

# , parse_placements
# , placement_to_scene

from models.contextsortlm_wfull_abstention import prompt_template_contextsortlm
from models.contextsortlm_wfull_abstention import utils_contextsortlm_custom

verbose = False

# ===========================


@dataclass
class LLMCallResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _empty_token_bucket() -> Dict[str, int]:
    return {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


def _record_usage(bucket: Dict[str, int], result: LLMCallResult) -> None:
    bucket["calls"] += 1
    bucket["prompt_tokens"] += result.prompt_tokens
    bucket["completion_tokens"] += result.completion_tokens
    bucket["total_tokens"] += result.total_tokens


def _mean(total: int, count: int) -> float:
    return float(total) / count if count else 0.0


def _build_token_aggregate(
    per_scenario: Dict[str, Dict[str, Dict[str, int]]],
) -> Dict[str, Any]:
    call_types = ("rules", "summary", "placement")
    call_totals: Dict[str, Dict[str, int]] = {
        name: _empty_token_bucket() for name in call_types
    }
    overall_prompt = 0
    overall_completion = 0
    overall_total = 0

    for scenario_stats in per_scenario.values():
        for name in call_types:
            bucket = scenario_stats.get(name)
            if not bucket:
                continue
            for key in ("calls", "prompt_tokens", "completion_tokens", "total_tokens"):
                call_totals[name][key] += int(bucket.get(key, 0))
        total_bucket = scenario_stats.get("total")
        if total_bucket:
            overall_prompt += int(total_bucket.get("prompt_tokens", 0))
            overall_completion += int(total_bucket.get("completion_tokens", 0))
            overall_total += int(total_bucket.get("total_tokens", 0))

    scenario_count = len(per_scenario)
    per_call = {}
    for name in call_types:
        bucket = call_totals[name]
        calls = bucket["calls"]
        per_call[name] = {
            "calls": calls,
            "prompt_tokens": bucket["prompt_tokens"],
            "completion_tokens": bucket["completion_tokens"],
            "total_tokens": bucket["total_tokens"],
            "mean_prompt_tokens": _mean(bucket["prompt_tokens"], calls),
            "mean_completion_tokens": _mean(bucket["completion_tokens"], calls),
            "mean_total_tokens": _mean(bucket["total_tokens"], calls),
        }

    if overall_total == 0:
        overall_total = overall_prompt + overall_completion

    per_scenario_summary = {
        "count": scenario_count,
        "prompt_tokens": overall_prompt,
        "completion_tokens": overall_completion,
        "total_tokens": overall_total,
        "mean_prompt_tokens": _mean(overall_prompt, scenario_count),
        "mean_completion_tokens": _mean(overall_completion, scenario_count),
        "mean_total_tokens": _mean(overall_total, scenario_count),
    }

    return {
        "overall": {
            "prompt_tokens": overall_prompt,
            "completion_tokens": overall_completion,
            "total_tokens": overall_total,
        },
        "per_call": per_call,
        "per_scenario": per_scenario_summary,
    }


def _build_token_usage_payload(
    per_scenario: Dict[str, Dict[str, Dict[str, int]]],
) -> Dict[str, Any]:
    aggregate = _build_token_aggregate(per_scenario) if per_scenario else {}
    ordered_per_scenario = dict(sorted(per_scenario.items()))
    return {
        "version": 1,
        "per_scenario": ordered_per_scenario,
        "aggregate": aggregate,
    }


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {name} must be an integer (got {raw!r})."
        ) from exc


def _env_str(name: str, default: Optional[str]) -> Optional[str]:
    return os.environ.get(name, default)


_ALLOWED_BACKENDS = {"openai", "hf"}
_DEFAULT_BACKEND = _env_str("CONTEXTSORTLM_BACKEND", "openai") or "openai"
if _DEFAULT_BACKEND not in _ALLOWED_BACKENDS:
    print(
        f"[WARN] CONTEXTSORTLM_BACKEND={_DEFAULT_BACKEND!r} not in {_ALLOWED_BACKENDS}; falling back to 'openai'."
    )
    _DEFAULT_BACKEND = "openai"

_ALLOWED_DTYPES = {"auto", "bfloat16", "float16", "float32"}
_DEFAULT_HF_DTYPE = _env_str("CONTEXTSORTLM_HF_DTYPE", "bfloat16") or "bfloat16"
if _DEFAULT_HF_DTYPE not in _ALLOWED_DTYPES:
    print(
        f"[WARN] CONTEXTSORTLM_HF_DTYPE={_DEFAULT_HF_DTYPE!r} not in {_ALLOWED_DTYPES}; falling back to 'bfloat16'."
    )
    _DEFAULT_HF_DTYPE = "bfloat16"

_DEFAULT_HF_MODEL = _env_str("CONTEXTSORTLM_HF_MODEL", None)
_DEFAULT_HF_DEVICE_MAP = _env_str("CONTEXTSORTLM_HF_DEVICE_MAP", "auto") or "auto"
# Match PARSEC-style ContextSortLM settings: 2048-token generation budget.
_DEFAULT_HF_MAX_NEW_TOKENS = _env_int("CONTEXTSORTLM_HF_MAX_NEW_TOKENS", 2048)
_DEFAULT_HF_LOCAL_FILES_ONLY = _env_bool("CONTEXTSORTLM_HF_LOCAL_FILES_ONLY", True)
_DEFAULT_HF_TRUST_REMOTE_CODE = _env_bool("CONTEXTSORTLM_HF_TRUST_REMOTE_CODE", False)
_DEFAULT_HF_CACHE_ENABLED = _env_bool("CONTEXTSORTLM_HF_CACHE", True)
_DEFAULT_HF_CACHE_DIR = (
    _env_str("CONTEXTSORTLM_HF_CACHE_DIR", ".hf_cache") or ".hf_cache"
)

flags.DEFINE_string("dataset", None, "Path to scenarios .pkl (monolithique ou set).")
flags.DEFINE_string("out", None, "Folder to store run results (.pkl per scenario).")
flags.DEFINE_integer("max_scenarios", 0, "Optional cap for debugging (0 = all).")
flags.DEFINE_integer("seed", 42, "Random seed for reproducibility")
flags.DEFINE_enum(
    "backend",
    _DEFAULT_BACKEND,
    ["openai", "hf"],
    "LLM backend to use (OpenAI API or local Transformers).",
)
flags.DEFINE_string(
    "hf_model",
    _DEFAULT_HF_MODEL,
    "Model name or path to load when using the 'hf' backend."
    " Falls back to CONTEXTSORTLM_HF_MODEL env var if unset.",
)
flags.DEFINE_string(
    "hf_device_map",
    _DEFAULT_HF_DEVICE_MAP,
    "Device map passed to AutoModelForCausalLM.from_pretrained when backend=hf.",
)
flags.DEFINE_enum(
    "hf_dtype",
    _DEFAULT_HF_DTYPE,
    ["auto", "bfloat16", "float16", "float32"],
    "Torch dtype to use when loading the HF model.",
)
flags.DEFINE_integer(
    "hf_max_new_tokens",
    _DEFAULT_HF_MAX_NEW_TOKENS,
    "Maximum number of tokens generated per response when backend=hf.",
)
flags.DEFINE_bool(
    "hf_local_files_only",
    _DEFAULT_HF_LOCAL_FILES_ONLY,
    "Force Transformers to load model/tokenizer from local files only (backend=hf).",
)
flags.DEFINE_bool(
    "hf_trust_remote_code",
    _DEFAULT_HF_TRUST_REMOTE_CODE,
    "Pass trust_remote_code=True when loading the HF model/tokenizer (backend=hf).",
)
flags.DEFINE_bool(
    "hf_cache",
    _DEFAULT_HF_CACHE_ENABLED,
    "Enable disk caching for repeated HF backend calls (rules/summary).",
)
flags.DEFINE_string(
    "hf_cache_dir",
    _DEFAULT_HF_CACHE_DIR,
    "Directory where HF backend cache files are stored.",
)
FLAGS = flags.FLAGS


def _is_quota_error(err: Exception) -> bool:
    s = str(err).lower()
    return ("insufficient_quota" in s) or ("exceeded your current quota" in s)


class BaseLLMBackend:
    """Minimal interface for interchangeable LLM backends."""

    name: str = "base"

    def complete(
        self,
        prompt: str,
        *,
        model_hint: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        top_p: float = 1.0,
        cache_scope: Optional[str] = None,
    ) -> LLMCallResult:
        raise NotImplementedError

    def chat(
        self,
        role_prompt_tuple_list: Sequence[Tuple[str, str]],
        *,
        model_hint: Optional[str] = None,
        temperature: float = 1.0,
        max_tokens: int = 2048,
        top_p: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        response_format: Optional[str] = "text",
        cache_scope: Optional[str] = None,
    ) -> LLMCallResult:
        raise NotImplementedError

    def clean_json(self, response_string: str) -> str:
        raise NotImplementedError

    def is_quota_error(self, err: Exception) -> bool:
        return False


class OpenAIBackend(BaseLLMBackend):
    name = "openai"

    def __init__(self, cache_folder: str = ".openai") -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "OpenAI backend selected but the 'openai' package is not installed."
            ) from exc

        try:
            self.client = OpenAI()
        except Exception as exc:
            raise RuntimeError(
                "Failed to initialise OpenAI client. Ensure OPENAI_API_KEY is set."
            ) from exc

        try:
            from utils.openai_cache import Completion

            self._cache = Completion(cache_folder=cache_folder)
        except Exception as exc:  # pragma: no cover - cache optional
            print(f"[WARN] OpenAI cache disabled ({exc}).")
            self._cache = None

    @staticmethod
    def _coerce_message_content(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
                else:
                    parts.append(str(item))
            return "".join(parts)
        return "" if content is None else str(content)

    def _to_result(self, response: Any) -> LLMCallResult:
        choice = response.choices[0] if response and response.choices else None
        text = ""
        if choice:
            text = self._coerce_message_content(getattr(choice.message, "content", ""))
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0)) if usage else 0
        completion_tokens = int(getattr(usage, "completion_tokens", 0)) if usage else 0
        return LLMCallResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def complete(
        self,
        prompt: str,
        *,
        model_hint: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        top_p: float = 1.0,
        cache_scope: Optional[str] = None,
    ) -> LLMCallResult:
        model = model_hint or "gpt-4.1"
        if self._cache is not None:
            response = self._cache.create(prompt, model=model)
            return self._to_result(response)

        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            frequency_penalty=0,
            presence_penalty=0,
        )
        return self._to_result(response)

    def chat(
        self,
        role_prompt_tuple_list: Sequence[Tuple[str, str]],
        *,
        model_hint: Optional[str] = None,
        temperature: float = 1.0,
        max_tokens: int = 2048,
        top_p: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        response_format: Optional[str] = "text",
        cache_scope: Optional[str] = None,
    ) -> LLMCallResult:
        model = model_hint or "gpt-4.1"
        backoff_s = 60 / 300
        while True:
            try:
                rf = {"type": response_format} if response_format else None
                response = self.client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": role,
                            "content": [{"type": "text", "text": prompt}],
                        }
                        for role, prompt in role_prompt_tuple_list
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    frequency_penalty=frequency_penalty,
                    presence_penalty=presence_penalty,
                    response_format=rf,
                )
                return self._to_result(response)
            except Exception as e:  # pragma: no cover - network dependent
                if self.is_quota_error(e):
                    print("❌ OpenAI insufficient quota — aborting run.")
                    sys.exit(2)
                print(f"Error: {e}. Sleeping {backoff_s:.2f}s and retrying...")
                time.sleep(backoff_s)
                backoff_s = min(backoff_s * 2, 10.0)

    def clean_json(self, response_string: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "text": "Return this string in a JSON format and remove duplicate fields.",
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": response_string}],
                    },
                ],
                temperature=0,
                max_tokens=2048,
                response_format={"type": "json_object"},
            )
            return response.choices[0].message.content
        except Exception as e:
            if self.is_quota_error(e):
                print("❌ OpenAI insufficient quota (clean_json) — aborting run.")
                sys.exit(2)
            raise

    def is_quota_error(self, err: Exception) -> bool:
        return _is_quota_error(err)


class HFBackend(BaseLLMBackend):
    name = "hf"

    def __init__(
        self,
        *,
        model_path: str,
        device_map: str = "auto",
        dtype: str = "bfloat16",
        max_new_tokens: int = 2048,
        local_files_only: bool = True,
        trust_remote_code: bool = False,
        cache_enabled: bool = False,
        cache_dir: Optional[str] = None,
    ) -> None:
        if not model_path:
            raise ValueError("HF backend selected but no model path provided.")

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "HF backend requires 'torch' and 'transformers' to be installed."
            ) from exc

        self._torch = torch
        self.max_new_tokens = max_new_tokens

        dtype_map = {
            "auto": None,
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        if dtype not in dtype_map:
            raise ValueError(
                f"Unsupported hf_dtype '{dtype}'. Choose from {sorted(dtype_map.keys())}."
            )
        torch_dtype = dtype_map[dtype]

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                padding_side="left",
                local_files_only=local_files_only,
                trust_remote_code=trust_remote_code,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load tokenizer for model '{model_path}'."
            ) from exc

        try:
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(
                model_path,
                local_files_only=local_files_only,
                trust_remote_code=trust_remote_code,
            )
            if not hasattr(self.processor, "apply_chat_template"):
                self.processor = None
        except Exception:
            self.processor = None

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                local_files_only=local_files_only,
                trust_remote_code=trust_remote_code,
                torch_dtype=torch_dtype,
                device_map=device_map,
            ).eval()
        except Exception as exc:
            raise RuntimeError(f"Failed to load model '{model_path}'.") from exc

        if (
            self.tokenizer.pad_token_id is None
            and self.tokenizer.eos_token_id is not None
        ):
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        try:
            self._primary_device = next(self.model.parameters()).device
        except StopIteration:  # pragma: no cover - unlikely
            self._primary_device = torch.device("cpu")

        self._cache_enabled = bool(cache_enabled)
        self._cache_dir: Optional[Path] = None
        self._cache_version = 1
        self._model_id = model_path
        if self._cache_enabled:
            target_dir = Path(cache_dir or ".hf_cache")
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                self._cache_dir = target_dir
            except Exception as exc:
                print(
                    f"[WARN] HF cache disabled; failed to initialise directory {target_dir}: {exc}"
                )
                self._cache_enabled = False
        config_name = getattr(self.model, "config", None)
        if config_name is not None:
            self._model_id = getattr(config_name, "_name_or_path", self._model_id)

    def _messages_to_struct(
        self, role_prompt_tuple_list: Sequence[Tuple[str, str]]
    ) -> List[Dict[str, Any]]:
        return [
            {
                "role": role,
                "content": [{"type": "text", "text": prompt}],
            }
            for role, prompt in role_prompt_tuple_list
        ]

    def _prepare_inputs(
        self, role_prompt_tuple_list: Sequence[Tuple[str, str]]
    ) -> Dict[str, "torch.Tensor"]:
        torch = self._torch
        messages = self._messages_to_struct(role_prompt_tuple_list)

        # Try processor chat template first (preferred for modern chat models)
        if self.processor is not None:
            encoded = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
                return_dict=True,
            )
        # Fallback to tokenizer chat template if available
        elif hasattr(self.tokenizer, "apply_chat_template"):
            encoded = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            # Some versions return a string or tensor-like; re-tokenize if needed
            if not hasattr(encoded, "items"):
                encoded = self.tokenizer(encoded, return_tensors="pt")
        else:
            prompt_text = self._fallback_prompt(role_prompt_tuple_list)
            encoded = self.tokenizer(prompt_text, return_tensors="pt")

        # Normalise BatchEncoding/ModelInputs to a plain dict
        try:
            items_iter = encoded.items()  # type: ignore[attr-defined]
        except Exception as exc:
            raise RuntimeError(
                "Unexpected encoding format from chat template; cannot obtain key/value tensors."
            ) from exc

        return {k: v.to(self._primary_device) for k, v in items_iter}

    @staticmethod
    def _fallback_prompt(role_prompt_tuple_list: Sequence[Tuple[str, str]]) -> str:
        parts = []
        for role, prompt in role_prompt_tuple_list:
            parts.append(f"<{role}>\n{prompt.strip()}\n")
        parts.append("<assistant>\n")
        return "\n".join(parts)

    def _decode(self, token_ids) -> str:
        if isinstance(token_ids, self._torch.Tensor):
            token_ids = token_ids.tolist()
        if self.processor is not None and hasattr(self.processor, "decode"):
            return self.processor.decode(token_ids, skip_special_tokens=True)
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def _should_cache(self, scope: Optional[str]) -> bool:
        return bool(scope) and self._cache_enabled and self._cache_dir is not None

    def _cache_fingerprint(
        self, scope: str, payload: Dict[str, Any]
    ) -> Optional[Tuple[str, Path]]:
        if not self._should_cache(scope):
            return None
        cache_dir = self._cache_dir
        if cache_dir is None:
            return None
        serialisable_payload = json.dumps(
            {
                "scope": scope,
                "version": self._cache_version,
                "model": self._model_id,
                "payload": payload,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(serialisable_payload.encode("utf-8")).hexdigest()
        return digest, cache_dir / f"{scope}_{digest}.json"

    def _cache_get(
        self, scope: Optional[str], payload: Dict[str, Any]
    ) -> Optional[LLMCallResult]:
        if not scope:
            return None
        fingerprint = self._cache_fingerprint(scope, payload)
        if not fingerprint:
            return None
        digest, path = fingerprint
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if int(data.get("version", -1)) != self._cache_version:
            return None
        text = data.get("text", "")
        if not isinstance(text, str):
            return None
        print(f"[hf-cache] Hit {scope}:{digest[:8]}")
        return LLMCallResult(text=text)

    def _cache_put(
        self, scope: Optional[str], payload: Dict[str, Any], result: LLMCallResult
    ) -> None:
        if not scope:
            return
        fingerprint = self._cache_fingerprint(scope, payload)
        if not fingerprint:
            return
        _, path = fingerprint
        data = {
            "version": self._cache_version,
            "text": result.text,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "created_at": time.time(),
        }
        try:
            tmp_path = path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(data), encoding="utf-8")
            tmp_path.replace(path)
        except Exception:
            # Best-effort cache; silently ignore write errors.
            return

    def complete(
        self,
        prompt: str,
        *,
        model_hint: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        top_p: float = 1.0,
        cache_scope: Optional[str] = None,
    ) -> LLMCallResult:
        # Reuse chat with a single user message.
        return self.chat(
            [("user", prompt)],
            model_hint=model_hint,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            cache_scope=cache_scope,
        )

    def chat(
        self,
        role_prompt_tuple_list: Sequence[Tuple[str, str]],
        *,
        model_hint: Optional[str] = None,
        temperature: float = 1.0,
        max_tokens: int = 2048,
        top_p: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        response_format: Optional[str] = "text",
        cache_scope: Optional[str] = None,
    ) -> LLMCallResult:
        _ = model_hint  # not used for HF backend
        torch = self._torch
        gen_max = (
            min(max_tokens, self.max_new_tokens) if self.max_new_tokens else max_tokens
        )
        do_sample = temperature is not None and temperature > 0
        payload: Dict[str, Any] = {
            "messages": [[role, prompt] for role, prompt in role_prompt_tuple_list],
            "temperature": None if temperature is None else float(temperature),
            "requested_max_tokens": int(max_tokens),
            "effective_max_new_tokens": int(gen_max),
            "top_p": float(top_p),
            "frequency_penalty": float(frequency_penalty),
            "presence_penalty": float(presence_penalty),
            "response_format": response_format or "text",
            "do_sample": bool(do_sample),
            "backend_max_new_tokens": int(self.max_new_tokens),
        }
        cached = self._cache_get(cache_scope, payload)
        if cached is not None:
            return cached

        inputs = self._prepare_inputs(role_prompt_tuple_list)
        generate_kwargs: Dict[str, Any] = {
            "max_new_tokens": gen_max,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": do_sample,
        }
        if do_sample:
            generate_kwargs["temperature"] = float(temperature)
            generate_kwargs["top_p"] = float(top_p)

        with torch.inference_mode():
            output = self.model.generate(**inputs, **generate_kwargs)

        prompt_len = inputs["input_ids"].shape[-1]
        generated = output[:, prompt_len:]
        text = self._decode(generated[0]).strip()
        completion_len = generated.shape[-1] if hasattr(generated, "shape") else 0
        result = LLMCallResult(
            text=text,
            prompt_tokens=int(prompt_len),
            completion_tokens=int(completion_len),
        )
        self._cache_put(cache_scope, payload, result)
        return result

    def clean_json(self, response_string: str) -> str:
        """
        Try to normalise an arbitrary model response into a Python-dict string
        that `ast.literal_eval` can parse. Robust to:
        - Markdown code fences
        - Extra prose around a JSON block
        - Single vs double quotes
        - Non-JSON outputs (fallback creates {"summary": <text>})
        """
        if not response_string:
            raise ValueError("Empty response cannot be normalised.")

        t = str(response_string).strip()

        # Remove markdown-style code fences if present
        import re as _re

        t = _re.sub(r"^```(?:json)?\s*", "", t, flags=_re.IGNORECASE)
        t = _re.sub(r"\s*```$", "", t)

        # If it's already a valid Python literal dict, keep it
        try:
            parsed = literal_eval(t)
            if isinstance(parsed, dict):
                return repr(parsed)
        except Exception:
            pass

        # Extract the largest {...} span if present
        start = t.find("{")
        end = t.rfind("}")
        if start != -1 and end != -1 and end > start:
            brace_block = t[start : end + 1]
            # Try Python literal first
            try:
                parsed = literal_eval(brace_block)
                if isinstance(parsed, dict):
                    return repr(parsed)
            except Exception:
                pass
            # Try JSON with best-effort quote normalisation
            try:
                return repr(json.loads(brace_block))
            except Exception:
                try:
                    return repr(json.loads(brace_block.replace("'", '"')))
                except Exception:
                    pass

        # Heuristic: build a dict with a single 'summary' field from free text
        # Attempt to capture a line starting with 'summary'
        m = _re.search(r"summary\s*[:=]\s*(.+)", t, flags=_re.IGNORECASE | _re.DOTALL)
        if m:
            summary_text = m.group(1).strip().strip("\n ")
        else:
            summary_text = t

        return repr({"summary": summary_text})


def clean_dict_response(response_string: str, backend: BaseLLMBackend) -> str:
    """Normalise a summary response into JSON using the active backend."""

    return backend.clean_json(response_string)


def send_prompt(
    role_prompt_tuple_list: List[Tuple[str, str]],
    backend: BaseLLMBackend,
    *,
    cache_scope: Optional[str] = None,
) -> LLMCallResult:
    """Send a multi-role prompt via the selected backend."""

    return backend.chat(
        role_prompt_tuple_list,
        model_hint="gpt-4.1",
        temperature=1,
        max_tokens=2048,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0,
        response_format="text",
        cache_scope=cache_scope,
    )


# ------------------ Data helpers ------------------


def _make_backend() -> BaseLLMBackend:
    choice = (FLAGS.backend or "openai").lower()
    if choice == "openai":
        return OpenAIBackend()

    if choice == "hf":
        model_path = FLAGS.hf_model or os.environ.get("CONTEXTSORTLM_HF_MODEL")
        if not model_path:
            raise ValueError(
                "backend=hf requires --hf_model or CONTEXTSORTLM_HF_MODEL environment variable."
            )
        return HFBackend(
            model_path=model_path,
            device_map=FLAGS.hf_device_map,
            dtype=FLAGS.hf_dtype,
            max_new_tokens=FLAGS.hf_max_new_tokens,
            local_files_only=FLAGS.hf_local_files_only,
            trust_remote_code=FLAGS.hf_trust_remote_code,
            cache_enabled=FLAGS.hf_cache,
            cache_dir=FLAGS.hf_cache_dir,
        )

    raise ValueError(f"Unsupported backend '{FLAGS.backend}'.")


def _merge_env(arr_like: Dict[str, Any], env_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recompose un arrangement complet attendu par les utils:
    { env_config, object_list, placements }
    """
    return {
        "env_config": env_config,
        "object_list": arr_like["object_list"],
        "placements": arr_like["placements"],
    }


def _surface_names_from_env(env_config: Dict[str, Any]) -> List[str]:
    """
    Extrait une liste de surfaces 'lisibles' depuis env_config.
    Si indispo, on pourra fallback sur les clés de placements plus bas.
    """
    names = []
    furn = env_config.get("furniture", [])
    for i, f in enumerate(furn):
        fname = f.get("name", f"Furn{i}")
        fvar = f.get("variation", "default")
        idx = f"{fname}_{fvar}_0"  # l’index exact importe peu pour le libellé
        for s in f.get("surfaces", []):
            stype = s.get("type", "surface")
            names.append(f"{idx}_{stype}")
    return names


def _surface_names_fallback_from_placements(
    placements: Dict[str, List[str]],
) -> List[str]:
    return [k for k in placements.keys() if not k.startswith("UNPLACED_default_")]


# ------------------ Main ------------------


def main(argv):
    del argv  # unused

    backend = _make_backend()

    if not FLAGS.dataset:
        raise ValueError("--dataset is required.")
    if not FLAGS.out:
        raise ValueError("--out is required.")

    dataset_path = Path(FLAGS.dataset)
    out_dir = Path(FLAGS.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed = FLAGS.seed

    # 1) Charger les scénarios
    with dataset_path.open("rb") as f:
        scenarios: Dict[str, Dict[str, Any]] = pkl.load(f)

    scenario_ids = list(scenarios.keys())

    if FLAGS.max_scenarios and FLAGS.max_scenarios > 0:
        scenario_ids = scenario_ids[: FLAGS.max_scenarios]  # To remove

    print(f"Loaded {len(scenario_ids)} scenarios from {dataset_path}")

    token_usage_path = out_dir / "token_usage.json"
    existing_token_data: Dict[str, Any] = {}
    if token_usage_path.exists():
        try:
            existing_token_data = json.loads(
                token_usage_path.read_text(encoding="utf-8")
            )
        except Exception:
            existing_token_data = {}
    per_scenario_usage: Dict[str, Dict[str, Dict[str, int]]] = dict(
        existing_token_data.get("per_scenario", {})
    )

    # 2) Boucle scenario par scenario
    for idx, sid in enumerate(scenario_ids, 1):
        if idx % 25 == 0:
            print(f"… {idx}/{len(scenario_ids)}")

        scenario = scenarios[sid]
        profile = scenario.get("meta", {}).get("profile_type", "unknown")
        per_profile_out = out_dir / profile
        per_profile_out.mkdir(parents=True, exist_ok=True)

        out_pkl = per_profile_out / f"{sid}.pkl"
        if out_pkl.exists():
            # idempotent
            continue

        env_config = scenario["env_config"]

        observed_arrs = scenario["observed_arrangement_list"]
        partial = scenario["partial"]
        goal = scenario["goal"]

        scenario_usage = {
            "rules": _empty_token_bucket(),
            "summary": _empty_token_bucket(),
            "placement": _empty_token_bucket(),
        }
        scenario_total_bucket = _empty_token_bucket()

        # ---------- 2.1 Tidybot rules for observed arrangements ----------
        # If object properties have to be passed it will be here
        rule_prompts = [
            utils_contextsortlm_custom.scene_to_rule_prompt_slim(
                arr, env_config=env_config, seed=seed
            ).replace(
                constants.TEMPLATE_PH, prompt_template_tidybot.TIDYBOT_SUMMARY_TEMPLATE
            )
            for arr in observed_arrs
        ]

        if verbose:
            print("The prompt for the first observed arr:")
            pprint.pprint(rule_prompts[0])
            print("\n\n\n")

        rules_raw: List[str] = []
        for prompt in rule_prompts:
            try:
                result = backend.complete(
                    prompt,
                    model_hint="gpt-4.1",
                    temperature=0,
                    max_tokens=2048,
                    top_p=1,
                    cache_scope="rules",
                )
                rules_raw.append(result.text)
                _record_usage(scenario_usage["rules"], result)
                _record_usage(scenario_total_bucket, result)
            except Exception as e:
                if backend.is_quota_error(e):
                    print(
                        "❌ LLM quota exhausted while generating rules — aborting run."
                    )
                    sys.exit(2)
                raise

        if verbose:
            print("The raw response for the first observed arr:")
            pprint.pprint(rules_raw[0])
            print("\n\n\n")

        rules = [parse_summary(r) for r in rules_raw]

        if verbose:
            print("The parsed response for the first observed arr:")
            pprint.pprint(rules[0])
            print("\n\n\n")

        # ---------- 2.2 Réceptacles ----------
        # Ici on dérive les noms depuis env_config (fallback: keys placements).
        receptacle_names = utils_contextsortlm_custom._surface_names_from_env(
            env_config
        )

        if verbose:
            print("The list of receptacles:")
            pprint.pprint(receptacle_names)
            print("\n\n\n")
        # if not receptacle_names:
        #     receptacle_names = _surface_names_fallback_from_placements(
        #         partial_full["placements"]
        #     )

        # Construire la charge utile pour le résumé
        # NB: règles sont déjà stringifiées par parse_summary (souvent sans quotes)
        rule_summarization_prompt = (
            "{'rules':["
            + ",".join(rules)
            + "], 'receptacles':["
            + ",".join([f"'{name}'" for name in receptacle_names])
            + "]}"
        )

        if verbose:
            print(
                "The tidybot rules with surface ready to be combined with the summarization prompt:"
            )
            pprint.pprint(rule_summarization_prompt)
            print("\n\n\n")

        # ---------- 2.3 Appel LLM: Résumé de règles ----------
        role_prompt_tuple_list = [
            (
                "system",
                prompt_template_contextsortlm.CONTEXTSORTLM_SUMMARY_PROMPT[0],
            ),  # consignes générales
            (
                "user",
                prompt_template_contextsortlm.CONTEXTSORTLM_SUMMARY_PROMPT[1],
            ),  # exemple d’entrée (JSON avec rules/receptacles)
            (
                "assistant",
                prompt_template_contextsortlm.CONTEXTSORTLM_SUMMARY_PROMPT[
                    2
                ],  # exemple de sortie attendue (JSON avec summary)
            ),
            (
                "user",
                rule_summarization_prompt,
            ),  # vraie entrée (rule_summarization_prompt)
        ]
        summary_result = send_prompt(
            role_prompt_tuple_list,
            backend,
            cache_scope="summary",
        )
        _record_usage(scenario_usage["summary"], summary_result)
        _record_usage(scenario_total_bucket, summary_result)
        summary_response = summary_result.text

        if verbose:
            print("Summary from contextsortlm (Mo):")
            pprint.pprint(summary_response)
            print("\n\n\n")

        # Parser le JSON (robuste aux réponses encapsulées type [{"type":"text","text": "{...}"}])
        def _parse_summary_any(raw: str) -> Dict[str, Any]:
            candidate: Optional[str] = None
            obj: Optional[Any] = None
            # 1) tentative directe
            try:
                obj = literal_eval(raw)
            except Exception:
                obj = None

            # 2) si liste d'éléments avec champ 'text', réessayer sur le premier texte ressemblant à un dict
            if not isinstance(obj, dict):
                seq = obj if isinstance(obj, (list, tuple)) else None
                if seq:
                    for el in seq:
                        if isinstance(el, dict):
                            txt = el.get("text") or el.get("content") or el.get("data")
                            if isinstance(txt, str) and ("{" in txt and "}" in txt):
                                candidate = txt
                                break
                if candidate is not None:
                    try:
                        obj2 = literal_eval(candidate)
                        if isinstance(obj2, dict):
                            obj = obj2
                    except Exception:
                        pass

                if not isinstance(obj, dict) and candidate:
                    try:
                        cleaned_candidate = clean_dict_response(candidate, backend)
                        obj2 = literal_eval(cleaned_candidate)
                        if isinstance(obj2, dict):
                            obj = obj2
                    except Exception:
                        obj = None

            # 3) fallback: normalisation via backend puis re-parse
            if not isinstance(obj, dict):
                cleaned = clean_dict_response(raw, backend)
                try:
                    obj = literal_eval(cleaned)
                except Exception:
                    obj = None

            if not isinstance(obj, dict):
                fallback_text = candidate if isinstance(candidate, str) else str(raw)
                obj = {"summary": fallback_text}

            if not isinstance(obj, dict):
                raise ValueError(
                    f"[{sid}] Unparseable summary response. Got: {raw[:300]}…"
                )
            return obj

        # Parser le JSON
        summary_dict = _parse_summary_any(summary_response)

        if "summary" not in summary_dict:
            # Dernière chance: si un champ interne contient le texte sérialisé
            for key, val in list(summary_dict.items()):
                if isinstance(val, str) and "{" in val and "}" in val:
                    try:
                        inner = literal_eval(val)
                        if isinstance(inner, dict) and "summary" in inner:
                            summary_dict = inner
                            break
                    except Exception:
                        pass

        if "summary" not in summary_dict:
            raise ValueError(
                f"[{sid}] Summary not found. Got: {summary_response[:300]}…"
            )

        summary = str(summary_dict["summary"]).strip()

        # ---------- 2.4 Placement prompt ----------
        # Le placement prompt se base sur l’arrangement PARTIAL
        placement_prompt, unplaced_object_list = (
            utils_contextsortlm_custom.scene_to_placement_prompt_slim(
                partial,
                summary=summary,
                seed=FLAGS.seed,
            )
        )

        if verbose:
            print("Placement prompt:")
            pprint.pprint(placement_prompt)
            print("\n\n\n")

            print("List d'objets unplaced:")
            pprint.pprint(unplaced_object_list)
            print("\n\n\n")

            print("Expected Partial:")
            print(sid)
            pprint.pprint(partial["placements"])
            print("\n\n\n")

            print("Expected Target:")
            print(sid)
            pprint.pprint(goal["placements"])
            print("\n\n\n")

        role_prompt_tuple_list_2 = [
            ("user", prompt_template_contextsortlm.CONTEXTSORTLM_PLACEMENT_PROMPT[0]),
            (
                "assistant",
                prompt_template_contextsortlm.CONTEXTSORTLM_PLACEMENT_PROMPT[1],
            ),
            ("user", placement_prompt),
        ]
        placement_result = send_prompt(role_prompt_tuple_list_2, backend)
        _record_usage(scenario_usage["placement"], placement_result)
        _record_usage(scenario_total_bucket, placement_result)
        placement_response = placement_result.text

        if verbose:
            print("Placement prompt:")
            pprint.pprint(placement_prompt)
            print("\n\n\n")

            print("List d'objets unplaced:")
            pprint.pprint(unplaced_object_list)
            print("\n\n\n")

            print("Placement Response:")
            print(sid)
            pprint.pprint(placement_response)
            print("\n\n\n")

        # ---------- 2.5 Parse + Eval ----------
        # PARSEC Way - was using a function from tidybot core
        # placements_parsed = parse_placements(placement_response, unplaced_object_list)

        unplaced_key = next(
            (
                k
                for k in (partial.get("placements", {}) or {}).keys()
                if isinstance(k, str) and k.startswith("UNPLACED_default_")
            ),
            "UNPLACED_default_0_unplaced",
        )
        placements_parsed = utils_contextsortlm_custom.parse_placements(
            placement_response, unplaced_object_list, unplaced_key=unplaced_key
        )

        if verbose:
            print("Placement Response Parsed:")
            print(sid)
            pprint.pprint(placements_parsed)
            print("\n\n\n")

        # PARSEC Way - used to go back to a scene with class Surface etc
        # predicted_scene = placement_to_scene(partial_full, placements_parsed)

        predicted_scene = utils_contextsortlm_custom.merge_partial_with_predictions(
            partial_scene=partial,  # le dict {"env_config","object_list","placements"} partiel
            placements_pred=placements_parsed,
            unplaced_key=unplaced_key,
        )

        if verbose:
            print("Final Scene predicted:")
            print(sid)
            pprint.pprint(predicted_scene)
            print("\n\n\n")

            print("Goal Scene:")
            print(sid)
            pprint.pprint(goal)
            print("\n\n\n")

        # PARSEC Waay
        # edit_distance, igo, ipc = utils_eval.compute_eval_metrics(
        #     predicted_scene, goal_full
        # )
        edit_distance, igo = utils_eval_custom.compute_edit_igo_dict(
            predicted_scene, goal
        )
        pa = utils_eval_custom.compute_pa_single(predicted_scene, goal, partial)
        pa_str = "NA" if pa is None else f"{pa:.3f}"

        print(sid)
        print(f"Results | edit_distance: {edit_distance}, igo: {igo}, pa: {pa_str}")

        print("\n\n\n")

        # ---------- 2.6 Sauvegarde ----------
        scenario_tokens = {
            "rules": dict(scenario_usage["rules"]),
            "summary": dict(scenario_usage["summary"]),
            "placement": dict(scenario_usage["placement"]),
            "total": dict(scenario_total_bucket),
        }
        rdict = {
            "scenario_id": sid,
            "meta": scenario.get("meta", {}),
            "env_config": env_config,  # pour inspection si besoin
            "observed_arrangement_list": scenario["observed_arrangement_list"],
            "partial": scenario["partial"],
            "goal": scenario["goal"],
            "rules": rules,  # règles (déjà parsées)
            "summary_prompt": rule_summarization_prompt,
            "summary_response": summary_response,
            "summary": summary,
            "placement_prompt": placement_prompt,
            "placements_made": placements_parsed,
            "predicted": predicted_scene,
            "edit_distance": edit_distance,
            "igo": igo,
            "pa": pa,
            "token_usage": scenario_tokens,
        }

        per_scenario_usage[sid] = scenario_tokens

        with out_pkl.open("wb") as f:
            pkl.dump(rdict, f, protocol=pkl.HIGHEST_PROTOCOL)

    token_usage_payload = _build_token_usage_payload(per_scenario_usage)
    token_usage_path.write_text(
        json.dumps(token_usage_payload, indent=2), encoding="utf-8"
    )

    print("Done processing all scenarios.")


if __name__ == "__main__":
    app.run(main)
