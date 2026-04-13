import random
import json
from collections import defaultdict
import requests
import re
from typing import List, Dict, Any, Optional, Tuple
import time
import os

from rules.obj_rules import OBJECT_SAMPLING_MODES
from rules.obj_rules import MAX_OBJ_MULTIPLICITY


def _prompt_version_obj(obj, rng, instance_idx=1):
    """
    Project a catalog entry to the minimal schema used for the prompt,
    en ajoutant un suffixe d'instance si nécessaire.
    """
    colors = obj.get("color")
    if isinstance(colors, list) and colors:
        color = rng.choice(colors)
    elif isinstance(colors, str) and colors:
        color = colors
    else:
        color = None

    return {
        "name": f"{obj['name']}_{instance_idx}",
        "fragile": bool(obj.get("fragile", False)),
        "color": color,
        "canonical_name": obj["name"],  # utile pour analyses
    }


def generate_object_pool(
    room: str,
    object_catalog: List[Dict[str, Any]],
    object_pool_size: int,
    mode: str = "room_only",
    seed: int = None,
) -> List[dict]:
    """
    Generate a pool of objects for a given room, based on sampling rules.

    Args:
        room: The room type (e.g. 'Kitchen').
        object_catalog: The list of all available objects.
        object_pool_size: Number of objects to return.
        mode: Sampling mode ("room_only", "mixed", "random").
        max_multiplicity: Max allowed instances of same object.
        seed: Random seed for reproducibility.

    Returns:
        A list of selected objects.
    """

    rng = random.Random(seed)

    if mode not in OBJECT_SAMPLING_MODES:
        raise ValueError(
            f"Invalid sampling mode: {mode}. Allowed: {OBJECT_SAMPLING_MODES}"
        )

    relevant_objs = [obj for obj in object_catalog if room in obj.get("room_hints", [])]
    all_objs = object_catalog[:]
    object_pool = []
    used_counts = defaultdict(int)

    # Define sampling pool
    if mode == "room_only":
        pool = relevant_objs
    elif mode == "random":
        pool = all_objs

    # Treat mixed alone
    elif mode == "mixed":
        # --- relevant half ---
        unique_names_relevant = sorted({obj["name"] for obj in relevant_objs})
        rng.shuffle(unique_names_relevant)
        while len(object_pool) < object_pool_size // 2 and unique_names_relevant:
            obj_name = rng.choice(unique_names_relevant)
            matching_objs = [obj for obj in relevant_objs if obj["name"] == obj_name]
            if used_counts[obj_name] < MAX_OBJ_MULTIPLICITY:
                object_pool.append(rng.choice(matching_objs))
                used_counts[obj_name] += 1
            unique_names_relevant.remove(obj_name)

        # --- random half ---
        unique_names_all = sorted({obj["name"] for obj in all_objs})
        rng.shuffle(unique_names_all)
        while len(object_pool) < object_pool_size and unique_names_all:
            obj_name = rng.choice(unique_names_all)
            matching_objs = [obj for obj in all_objs if obj["name"] == obj_name]
            if used_counts[obj_name] < MAX_OBJ_MULTIPLICITY:
                object_pool.append(rng.choice(matching_objs))
                used_counts[obj_name] += 1
            unique_names_all.remove(obj_name)

        if len(object_pool) < object_pool_size:
            print(
                f"[WARNING] Only {len(object_pool)}/{object_pool_size} objects selected for {room} (limited catalog or multiplicity limit)."
            )

        instance_counts = defaultdict(int)
        final_pool = []
        for o in object_pool:
            instance_counts[o["name"]] += 1
            final_pool.append(_prompt_version_obj(o, rng, instance_counts[o["name"]]))
        return final_pool

    # Default case for "room_only" and "random"
    unique_names = sorted({obj["name"] for obj in pool})
    rng.shuffle(unique_names)
    while len(object_pool) < object_pool_size and unique_names:
        obj_name = rng.choice(unique_names)
        matching_objs = [obj for obj in pool if obj["name"] == obj_name]
        if used_counts[obj_name] < MAX_OBJ_MULTIPLICITY:
            object_pool.append(rng.choice(matching_objs))
            used_counts[obj_name] += 1
        unique_names.remove(obj_name)

    if len(object_pool) < object_pool_size:
        print(
            f"[WARNING] Only {len(object_pool)}/{object_pool_size} objects selected for {room} (limited catalog or multiplicity limit)."
        )

    instance_counts = defaultdict(int)
    final_pool = []
    for o in object_pool:
        instance_counts[o["name"]] += 1
        final_pool.append(_prompt_version_obj(o, rng, instance_counts[o["name"]]))
    return final_pool


def generate_placements(
    env_config,
    object_list,
    profile_type,
    furniture_data,
    profiles_data,
    prev_arrangements=None,
    model="mistral:latest",
    *,
    max_history=3,
    max_retries: int = 3,
    temperature: float = 0.2,
):
    """
    Generates object placements for a given environment and user profile, using an LLM.
    Returns a dictionary: {surface_name: [object1, object2, ...], ...}


    Génère des placements avec un LLM (Ollama par défaut, OpenAI si model 'gpt-*' ou 'openai:*').
    Retourne un dict {surface: [obj,...]} garantissant l'intégrité (exactly-once, surfaces valides, UNPLACED présent).

    """

    # Retrieve the profile description
    profiles = load_profile_descriptions(profiles_data)
    profile_text = profiles[profile_type]

    env_desc, surface_list = describe_environment(env_config, furniture_data)
    # print("------------\n" + env_desc + "\n\n\n")

    # Construire le prompt
    prompt = build_prompt(
        profile_text=profile_text,
        object_list=object_list,
        environment_desc=env_desc,
        bin_list=surface_list,
        prev_arrangements=prev_arrangements,
        max_history=max_history,
    )
    # print(prompt)

    # Sélection backend
    backend = "ollama"
    openai_model = None
    hf_model_path: Optional[str] = None
    mlow = (model or "").lower()
    if mlow.startswith("gpt-") or mlow.startswith("openai:"):
        backend = "openai"
        openai_model = model.split(":", 1)[1] if ":" in model else model
    elif mlow.startswith("hf:"):
        backend = "hf"
        hf_model_path = model.split(":", 1)[1] or None
    elif model and (
        model.startswith("/")
        or model.startswith("./")
        or model.startswith("../")
    ):
        backend = "hf"
        hf_model_path = model

    # Cache OpenAI optionnel
    cache = None
    try:
        from utils.openai_cache import Completion

        cache = Completion(cache_folder=".openai")
    except Exception:
        cache = None

    last_err = None
    backoff = 0.25

    for attempt in range(1, max_retries + 1):
        # 1) Appel LLM
        if backend == "openai":
            raw = _call_openai(
                prompt,
                model=openai_model or "gpt-4o",
                temperature=temperature,
                cache=cache,
            )
        elif backend == "hf":
            raw = _call_hf_local(
                prompt,
                model_path=hf_model_path or model,
                temperature=temperature,
            )
        else:
            raw = _call_ollama(prompt, model=model, temperature=temperature)

        if not raw:
            last_err = "empty response"
            print(f"[WARN] attempt {attempt}/{max_retries}: {last_err}")
            time.sleep(backoff)
            backoff = min(backoff * 2, 2.0)
            continue

        # 2) Nettoyage + parse JSON
        cleaned = _clean_json_block(raw)
        try:
            pred = json.loads(cleaned)
        except Exception as e:
            last_err = f"json error: {e}"
            print(f"[WARN] attempt {attempt}/{max_retries}: {last_err}")
            time.sleep(backoff)
            backoff = min(backoff * 2, 2.0)
            continue

        # 3) Validation intégrité
        ok, report = validate_placements_integrity(env_config, object_list, pred)
        if ok:
            return pred

        last_err = f"invalid placements: {report}"
        print(f"[WARN] attempt {attempt}/{max_retries} failed: {last_err}")
        time.sleep(backoff)
        backoff = min(backoff * 2, 2.0)

    print(f"[ERROR] generation failed after retries: {last_err}")
    return None


# === Prompt Construction ===
def build_prompt(
    profile_text,
    object_list,
    environment_desc,
    bin_list,
    prev_arrangements,
    max_history,
):
    # Keep only the last three previous arrangements that actually have placements
    cleaned_prev = []
    try:
        if prev_arrangements:
            # Walk from most recent to oldest, keep up to 3 with non-null placements
            for item in reversed(prev_arrangements):
                # Ensure we keep both the arrangement_id and placements fields
                if isinstance(item, dict) and item.get("placements") is not None:
                    cleaned_prev.append(
                        {
                            "arrangement_id": item.get("arrangement_id"),
                            "placements": item.get("placements"),
                        }
                    )
                if len(cleaned_prev) == max_history:
                    break
            cleaned_prev.reverse()  # restore chronological order
    except Exception:
        # If anything goes wrong, just ignore history
        cleaned_prev = []

    prompt = f"""You are an expert in cognitive ergonomics.

Your task is to assign all given objects to available surfaces in a room based on the user's organizational logic and preferences.

Each surface has a unique name indicating its furniture, variation, instance, and surface type (e.g., "Cabinet_simple_0_top_shelf").

There is also a special bin called `"UNPLACED_default_0_unplaced"` that can be used **only if the object clearly doesn't fit any reasonable placement according to the user logic**.

### General Instructions:
- Use **each object exactly once** (respecting duplicates).
- Do **not invent** any new bins or objects.
- Use only the bins listed below (case-sensitive).
- Include **all** bins in the output, even if empty.
- Return a **single valid JSON object** as output. Do **not** include explanations, markdown, or any extra text or comment.
- The evaluation system will REJECT your answer if any object is missing, duplicated, or renamed.


Return a dictionary where:
- Each **key** is a bin name
- Each **value** is the list of object IDs assigned to that bin
- No extra information is given to respect json format

---

### Room Description:
{environment_desc}

---

### User Profile:
{profile_text}

---

### Available Bins:
{json.dumps(bin_list, separators=(",", ":"))}

---

### Objects to Place:
{json.dumps(object_list, separators=(",", ":"))}
"""

    if cleaned_prev:
        prompt += f"""

---

The following are previous arrangements made by this same user **in the same room**.  
These examples should not override the user profile, which defines the core organizational logic.  
Instead, use them to infer **more specific user habits** or preferences **within the profile's framework** —  
for example, a tendency to place fragile items on higher shelves, group tools by frequency of use, or avoid using certain surfaces.  

Do **not** repeat these placements exactly. Your goal is to maintain **logical consistency with both**:
1. The general organizational strategy from the user profile  
2. The more subtle patterns reflected in the user's own past placements

{json.dumps(cleaned_prev, separators=(",", ":"))}
"""

    prompt += """

---

### Predicted Scene (JSON only):
"""
    return prompt


# # === Load Profiles ===
# def load_profiles():
#     with open("../data/profiles/final_profiles.json") as f:
#         profiles = json.load(f)
#     return {k: v["description"] for k, v in profiles.items()}


def load_profile_descriptions(profiles) -> dict:
    return {k: v["description"] for k, v in profiles.items()}


# === Generate Environment Description ===
def describe_environment(env_config, furniture_data):

    # with open("../data/furnitures/furnitures.json") as f:
    #     furniture_data = json.load(f)["furniture"]

    desc_lines = [f"Room: {env_config['room']}", "Furniture and surfaces:"]
    bins = []
    counts = defaultdict(int)

    for furn in env_config["furniture"]:
        name = furn["name"]
        var = furn["variation"]
        descri = furn["description"]
        idx = counts[(name, var)]
        counts[(name, var)] += 1

        # Unique ID for this furniture instance
        furn_id = f"{name}_{var}_{idx}" if counts[(name, var)] > 0 else f"{name}_{var}"

        desc_lines.append(f"- {name} ({var}):")
        desc_lines.append(f"  - Description: {descri}")

        surfaces = furniture_data[name]["variations"][var]["surfaces"]
        for surface in surfaces:
            surface_name = surface["type"]
            requires = surface["requires_interaction"]
            desc_lines.append(
                f"    - {surface_name} ({'requires interaction' if requires else 'no interaction'})"
            )
            bins.append(f"{furn_id}_{surface_name}")

    desc = "\n".join(desc_lines)
    return desc, bins


# # === LLM Call ===
# def call_ollama_prediction(prompt, model):
#     try:
#         response = requests.post(
#             "http://localhost:11434/api/generate",
#             json={"model": model, "prompt": prompt, "stream": False},
#         )

#         raw_response = response.json().get("response", "")

#         # print(f"raw llm response: {raw_response}")

#         # Remove markdown-style code block if present
#         if raw_response.strip().startswith("```"):
#             # Remove any ```json or ``` block markers
#             filtered = re.sub(r"^```(?:json)?\s*", "", raw_response.strip())
#             filtered = re.sub(r"\s*```$", "", filtered.strip())
#         else:
#             filtered = raw_response.strip()

#         # Try to parse the cleaned string
#         return json.loads(filtered)

#     except json.JSONDecodeError as json_err:
#         print(f"[ERROR] JSON decoding failed: {json_err}")
#         print(f"[DEBUG] Cleaned LLM output:\n{filtered}")
#         return None
#     except Exception as e:
#         print(f"[ERROR] Failed to generate: {e}")
#         return None


# def _surface_keys_from_env(env_config: dict) -> set:
#     keys = set()
#     for idx, furn in enumerate(env_config.get("furniture", [])):
#         fname = furn.get("name", f"Furn{idx}")
#         fvar = furn.get("variation", "default")
#         base = f"{fname}_{fvar}_0"
#         for s in furn.get("surfaces", []):
#             stype = s.get("type", "surface")
#             keys.add(f"{base}_{stype}")
#     # UNPLACED is allowed even if not in env_config
#     return keys


def _surface_keys_from_env(env_config: dict) -> set[str]:
    keys: set[str] = set()
    counters: dict[tuple[str, str], int] = {}  # (name, variation) -> next idx

    for furn in env_config.get("furniture", []):
        fname = furn.get("name", "Furn")
        fvar = furn.get("variation", "default")

        k = (fname, fvar)
        idx = counters.get(k, 0)
        counters[k] = idx + 1

        for s in furn.get("surfaces", []):
            stype = s.get("type", "surface")
            keys.add(f"{fname}_{fvar}_{idx}_{stype}")

    return keys


def validate_placements_integrity(
    env_config: dict,
    object_list: list,
    placements: dict,
) -> Tuple[bool, dict]:
    """
    Invariants:
      - Chaque objet de object_list apparaît EXACTEMENT une fois (surface OU UNPLACED).
      - AUCUN extra (dans placements mais pas dans object_list).
      - AUCUN doublon (même objet sur plusieurs surfaces).
      - Toutes les surfaces appartiennent à l'env OU sont UNPLACED_default_...
    """
    # objects
    objs = [o["name"] if isinstance(o, dict) else o for o in object_list]
    objs_set = set(objs)

    # placements sanity
    if not isinstance(placements, dict):
        return False, {"error": "placements is not a dict"}

    legal_surfaces = _surface_keys_from_env(env_config)
    unplaced_keys = [k for k in placements.keys() if k.startswith("UNPLACED_default_")]
    has_unplaced = len(unplaced_keys) > 0

    seen = {}
    bad_surfaces = []
    for surf, lst in placements.items():
        if not (surf in legal_surfaces or surf.startswith("UNPLACED_default_")):
            bad_surfaces.append(surf)
        for o in lst:
            seen[o] = seen.get(o, 0) + 1

    in_placements = set(seen.keys())
    missing = sorted(objs_set - in_placements)
    extras = sorted(in_placements - objs_set)
    dups = {o: c for o, c in seen.items() if c > 1}

    ok = (
        len(missing) == 0
        and len(extras) == 0
        and len(dups) == 0
        and len(bad_surfaces) == 0
        and has_unplaced
    )
    report = {
        "missing": missing,
        "extras": extras,
        "dups": dups,
        "bad_surfaces": bad_surfaces,
        "has_unplaced": has_unplaced,
    }
    return ok, report


def _clean_json_block(raw_text: str) -> Optional[str]:
    """
    Extrait un bloc JSON d'une réponse LLM (retire fences ```json ... ``` etc).
    """
    if not raw_text:
        return None
    t = raw_text.strip()

    # remove code fences
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```$", "", t)

    # take the largest {...} span
    start = t.find("{")
    end = t.rfind("}")
    if start != -1 and end != -1 and end > start:
        return t[start : end + 1]
    return t


def _call_ollama(
    prompt: str, model: str, temperature: float = 0.2, timeout: int = 120
) -> Optional[str]:
    """
    Appel simple à Ollama (non-stream).
    """
    try:
        resp = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature},
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "")
    except Exception as e:
        print(f"[ERROR] Ollama call failed: {e}")
        return None


def _call_openai(
    prompt: str, model: str = "gpt-4o", temperature: float = 0.2, cache=None
) -> Optional[str]:
    """
    Appel OpenAI Chat. Utilise le cache si dispo (utils.openai_cache.Completion).
    """
    # Try cache if provided
    if cache is not None:
        try:
            out = cache.create(prompt, model=model).choices[0].message.content
            return out
        except Exception as e:
            print(f"[WARN] openai_cache failed, falling back to direct client: {e}")

    try:
        from openai import OpenAI

        client = OpenAI()
        resp = client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            timeout=20,
        )
        return resp.choices[0].message.content
    except Exception as e:
        print(f"[ERROR] OpenAI call failed: {e}")
        return None


_HF_GENERATORS: dict[str, Tuple[Any, Any]] = {}


def _resolve_torch_dtype(name: str):
    try:
        import torch
    except ImportError:
        return None

    if not name:
        return None

    key = name.strip().lower()
    if key in {"auto", "none"}:
        return None
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    return mapping.get(key, None)


def _load_hf_generator(model_path: str):
    """
    Lazy-load HF model/tokenizer and cache them for reuse.
    """
    if not model_path:
        return None

    cached = _HF_GENERATORS.get(model_path)
    if cached:
        return cached

    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    except ImportError as e:
        print(f"[ERROR] transformers not available: {e}")
        return None

    dtype = _resolve_torch_dtype(os.getenv("ARRANGEMENT_HF_DTYPE", "bfloat16"))
    device_map = os.getenv("ARRANGEMENT_HF_DEVICE_MAP", "auto") or "auto"
    trust_remote_code = (
        os.getenv("ARRANGEMENT_HF_TRUST_REMOTE_CODE", "false").lower() in {"1", "true", "yes"}
    )

    load_kwargs = {"device_map": device_map}
    if dtype is not None:
        load_kwargs["torch_dtype"] = dtype
    else:
        # avoid passing invalid dtype
        pass
    if trust_remote_code:
        load_kwargs["trust_remote_code"] = True

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=trust_remote_code,
        )
    except Exception as e:
        print(f"[ERROR] Failed to load tokenizer at {model_path}: {e}")
        return None

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            **load_kwargs,
        )
    except Exception as e:
        print(f"[ERROR] Failed to load model at {model_path}: {e}")
        return None

    try:
        generator = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
        )
    except Exception as e:
        print(f"[ERROR] Failed to build generation pipeline: {e}")
        return None

    _HF_GENERATORS[model_path] = (generator, tokenizer)
    return _HF_GENERATORS[model_path]


def _format_prompt_for_hf(tokenizer, prompt: str) -> str:
    if not prompt:
        return prompt
    tmpl = getattr(tokenizer, "chat_template", None)
    if tmpl:
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return prompt
    return prompt


def _call_hf_local(
    prompt: str,
    model_path: str,
    temperature: float = 0.2,
) -> Optional[str]:
    """
    Run generation on a local HuggingFace model (Compute Canada).
    """
    try:
        generator_tuple = _load_hf_generator(model_path)
        if not generator_tuple:
            return None
        generator, tokenizer = generator_tuple

        formatted_prompt = _format_prompt_for_hf(tokenizer, prompt)

        max_new_tokens_env = os.getenv("ARRANGEMENT_HF_MAX_NEW_TOKENS")
        try:
            max_new_tokens = int(max_new_tokens_env) if max_new_tokens_env else 1024
        except ValueError:
            max_new_tokens = 1024

        do_sample = temperature > 0
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
            "return_full_text": False,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(temperature, 1e-5)

        outputs = generator(
            formatted_prompt,
            **gen_kwargs,
        )
        if not outputs:
            return None
        return outputs[0]["generated_text"]
    except Exception as e:
        print(f"[ERROR] HF generation failed: {e}")
        return None


# TEST
def test_surface_keys_with_double_chest():
    env = {
        "furniture": [
            {
                "name": "Chest",
                "variation": "complex",
                "surfaces": [
                    {"type": "top_compartment"},
                    {"type": "left_drawer"},
                    {"type": "right_drawer"},
                ],
            },
            {
                "name": "Chest",
                "variation": "complex",
                "surfaces": [
                    {"type": "top_compartment"},
                    {"type": "left_drawer"},
                    {"type": "right_drawer"},
                ],
            },
            {
                "name": "Nightstand",
                "variation": "complex",
                "surfaces": [{"type": "top_surface"}, {"type": "top_drawer"}],
            },
        ]
    }
    keys = _surface_keys_from_env(env)
    assert "Chest_complex_0_top_compartment" in keys
    assert "Chest_complex_1_top_compartment" in keys
    assert "Chest_complex_0_left_drawer" in keys
    assert "Chest_complex_1_right_drawer" in keys
    assert "Nightstand_complex_0_top_surface" in keys
    print("OK: _surface_keys_from_env gère bien les doubles Chest.")
