"""Train per-environment pairwise scorer with global context (v4) and emit predictions.

This is the LLMProfiler counterpart of PARSEC's
`run_paintMLP_pairwisescoring_globalcontext_v4.py`, adapted to the LLMProfiler
scenario dict format (partial/goal as placement dicts).

Globalcontext v4 (Option A: dot-product + gated global injection):
- keeps the strong dot-product inductive bias of pairwise scoring (data-efficient)
- builds a global scene vector g from per-surface context vectors, including
  empty surfaces via a learned empty_ctx token
- injects g into each surface candidate with a surface-dependent gate:
    gate_s = sigmoid(<k_s, g>)
    logit(o,s) = <e_o, e_s + c_s + gate_s * g> + b_s

I/O is identical to other surface_* models in this repo so the pipeline can
reuse the same preprocessing/evaluation/visualization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle as pkl
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.contextsortlm import utils_contextsortlm_custom


VERBOSE = False
BATCH_SIZE = 16
LOG_CONFIDENCE = False


def log_debug(msg: str) -> None:
    if VERBOSE:
        print(msg)


def load_scenarios(path: Path) -> Dict[str, Dict[str, Any]]:
    with path.open("rb") as f:
        return pkl.load(f)


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def find_unplaced_key(placements: Dict[str, List[str]]) -> Optional[str]:
    for key in placements.keys():
        if key.startswith("UNPLACED_default_"):
            return key
    return None


def collect_surfaces_from_goal(goal: Dict[str, Any]) -> List[str]:
    placements = goal.get("placements", {})
    return sorted(k for k in placements.keys() if not k.startswith("UNPLACED_default_"))


def canonicalize_name(name: str, object_index: Dict[str, int]) -> Optional[str]:
    if name in object_index:
        return name
    if "_" in name:
        prefix, suffix = name.rsplit("_", 1)
        if suffix.isdigit() and prefix in object_index:
            return prefix
    return None


def actionable_objects(partial: Dict[str, Any]) -> List[str]:
    placements = partial.get("placements", {})
    unplaced_key = find_unplaced_key(placements)
    if unplaced_key is None:
        return []
    return list(placements.get(unplaced_key, []) or [])


def infer_group_surfaces(
    surfaces_from_file: Dict[str, List[str]],
    group_key: str,
    targets: Dict[str, Dict[str, Any]],
) -> List[str]:
    if group_key in surfaces_from_file and surfaces_from_file[group_key]:
        return surfaces_from_file[group_key]
    union = set()
    for target in targets.values():
        for surf in collect_surfaces_from_goal(target["goal"]):
            union.add(surf)
    ordered = sorted(union)
    surfaces_from_file[group_key] = ordered
    return ordered


class PairwiseGlobalV4Scorer(nn.Module):
    """Pairwise dot-product scorer + global context (v4, Option A)."""

    def __init__(self, n_objects: int, n_surfaces: int, embed_dim: int = 32) -> None:
        super().__init__()
        self.n_surfaces = n_surfaces
        self.embed_dim = embed_dim

        self.object_embed = nn.Embedding(n_objects, embed_dim)
        self.surface_embed = nn.Embedding(n_surfaces, embed_dim)

        # Surface-dependent global gating.
        self.surface_key = nn.Embedding(n_surfaces, embed_dim)

        # Learned token representing empty surface context in the global mean.
        self.empty_ctx = nn.Parameter(torch.zeros(embed_dim))

        self.surface_bias = nn.Parameter(torch.zeros(n_surfaces))

    def _ctx_vecs(
        self, context_obj_indices_by_surface: List[List[int]], device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (ctx_vecs, nonempty_mask).

        ctx_vecs: (S, d) local context per surface (mean object embeddings)
        nonempty_mask: (S,) float tensor, 1.0 if surface has any objects, else 0.0
        """

        surf_vecs = self.surface_embed.weight  # (S, d)
        ctx_vecs = torch.zeros_like(surf_vecs)
        nonempty = torch.zeros(self.n_surfaces, dtype=torch.float32, device=device)

        for sidx, ctx_list in enumerate(context_obj_indices_by_surface):
            if not ctx_list:
                continue
            nonempty[sidx] = 1.0
            ctx_ids = torch.tensor(ctx_list, dtype=torch.long, device=device)
            ctx_vecs[sidx] = self.object_embed(ctx_ids).mean(dim=0)

        return ctx_vecs, nonempty

    def _global_vec(
        self, ctx_vecs: torch.Tensor, nonempty: torch.Tensor
    ) -> torch.Tensor:
        """Compute global scene vector g (d,) from per-surface ctx vectors."""

        empty = self.empty_ctx.to(device=ctx_vecs.device, dtype=ctx_vecs.dtype)
        ctx_or_empty = ctx_vecs + (1.0 - nonempty).unsqueeze(-1) * empty.unsqueeze(0)
        return ctx_or_empty.mean(dim=0)

    def surface_context(
        self, context_obj_indices_by_surface: List[List[int]]
    ) -> torch.Tensor:
        """Return per-surface combined vectors (S, d) for the current partial context."""

        device = self.surface_embed.weight.device
        surf_vecs = self.surface_embed.weight  # (S, d)

        # surface context
        ctx_vecs, nonempty = self._ctx_vecs(
            context_obj_indices_by_surface, device=device
        )

        # global context
        g = self._global_vec(ctx_vecs, nonempty)  # (d,)
        keys = self.surface_key.weight  # (S, d)
        gates = torch.sigmoid((keys * g.unsqueeze(0)).sum(dim=-1))  # (S,)
        global_add = gates.unsqueeze(-1) * g.unsqueeze(0)  # (S, d)

        return surf_vecs + ctx_vecs + global_add


def _placements_surface_object_ids(scene: Dict[str, Any]) -> Dict[str, List[str]]:
    placements = scene.get("placements", {})
    if not isinstance(placements, dict):
        return {}
    out: Dict[str, List[str]] = {}
    for sname, objs in placements.items():
        if not isinstance(sname, str):
            continue
        if not isinstance(objs, list):
            continue
        out[sname] = [str(o) for o in objs]
    return out


def _stable_seed_from_cache_key(cache_key: Tuple[Any, ...], base_seed: int) -> int:
    payload = repr((base_seed, cache_key)).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % (2**31 - 1)


def build_pairwise_training_instances(
    train_goals: List[Dict[str, Any]],
    surfaces: List[str],
    object_index: Dict[str, int],
    rng: random.Random,
    unplaced_key: Optional[str],
    max_corruptions_per_demo: int = 8,
    max_removed: int = 6,
) -> List[Tuple[int, List[List[int]], int]]:
    """Simulate partial scenes from observed arrangements and create training tuples."""

    # Add the unplaced surface
    placed_surfaces = list(surfaces)
    unplaced_surf_idx: Optional[int] = None
    if unplaced_key:
        unplaced_surf_idx = len(placed_surfaces)
        placed_surfaces = placed_surfaces + [unplaced_key]

    surf_index = {surf: idx for idx, surf in enumerate(placed_surfaces)}
    instances: List[Tuple[int, List[List[int]], int]] = []

    for goal in train_goals:
        by_surface = _placements_surface_object_ids(goal)
        placed_pairs: List[Tuple[str, str]] = []
        for sname, obj_ids in by_surface.items():
            if sname.startswith("UNPLACED_default_"):
                if unplaced_key and sname == unplaced_key:
                    for oid in obj_ids:
                        placed_pairs.append((oid, sname))
                continue
            if sname not in surf_index:
                continue
            for oid in obj_ids:
                placed_pairs.append((oid, sname))

        if not placed_pairs:
            continue

        n_corruptions = min(max_corruptions_per_demo, len(placed_pairs))
        for _ in range(n_corruptions):
            removed_k = rng.randint(1, min(max_removed, len(placed_pairs)))
            removed = rng.sample(placed_pairs, k=removed_k)
            removed_ids = {oid for oid, _ in removed}

            ctx_by_surface: List[List[int]] = [[] for _ in placed_surfaces]
            for oid, sname in placed_pairs:
                if oid in removed_ids:
                    continue
                # Do not leak the to-be-placed surface ("unplaced") as context.
                if (
                    unplaced_key
                    and sname == unplaced_key
                    and unplaced_surf_idx is not None
                ):
                    continue
                canon = canonicalize_name(oid, object_index)
                if canon is None:
                    continue
                ctx_by_surface[surf_index[sname]].append(object_index[canon])

            for oid, sname in removed:
                canon = canonicalize_name(oid, object_index)
                if canon is None:
                    continue
                instances.append(
                    (object_index[canon], ctx_by_surface, surf_index[sname])
                )

    return instances


def train_model(
    instances: List[Tuple[int, List[List[int]], int]],
    n_objects: int,
    n_surfaces: int,
    rng: random.Random,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int = BATCH_SIZE,
) -> Optional[PairwiseGlobalV4Scorer]:
    if not instances:
        log_debug("[train] Empty training set; skip.")
        return None

    device = torch.device("cpu")
    model = PairwiseGlobalV4Scorer(n_objects=n_objects, n_surfaces=n_surfaces).to(
        device
    )
    torch.manual_seed(rng.randrange(1 << 30))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        rng.shuffle(instances)

        ctx_groups: DefaultDict[Tuple[Tuple[int, ...], ...], List[Tuple[int, int]]] = (
            defaultdict(list)
        )

        for obj_idx, ctx_by_surface, tgt in instances:
            # Convert from list to tuples: [[soap], [toothpaste], []] to ((soap,), (toothpaste,), ())
            ctx_key = tuple(tuple(lst) for lst in ctx_by_surface)
            # When context is the same e.g ((soap,), (toothpaste,), ()) then add obj_idx, tgt e.g. (348, 0)
            ctx_groups[ctx_key].append((obj_idx, tgt))

        group_keys = list(ctx_groups.keys())
        rng.shuffle(group_keys)

        for ctx_key in group_keys:
            samples = ctx_groups[ctx_key]
            rng.shuffle(samples)
            for start in range(0, len(samples), batch_size):
                batch = samples[start : start + batch_size]
                obj_batch = torch.tensor(
                    [o for o, _ in batch], dtype=torch.long, device=device
                )
                tgt_batch = torch.tensor(
                    [t for _, t in batch], dtype=torch.long, device=device
                )

                # Per-surface representation
                surf_ctx = model.surface_context([list(x) for x in ctx_key])  # (S, d)
                obj_vecs = model.object_embed(obj_batch)  # (B, d)
                # Scoring
                logits = obj_vecs @ surf_ctx.T + model.surface_bias  # (B, S)

                optimizer.zero_grad()
                loss = criterion(logits, tgt_batch)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * float(len(batch))

        if VERBOSE and instances and (epoch == 0 or (epoch + 1) % 5 == 0):
            avg_loss = total_loss / float(len(instances))
            log_debug(f"[train] epoch={epoch+1}/{epochs} loss={avg_loss:.4f}")

    return model


def predict_for_actionables(
    model: PairwiseGlobalV4Scorer,
    actionables: List[str],
    partial: Dict[str, Any],
    surfaces: List[str],
    object_index: Dict[str, int],
    unplaced_key: Optional[str],
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], Dict[str, Any]]:
    placements: Dict[str, List[str]] = defaultdict(list)
    topk_predictions: Dict[str, List[str]] = {}
    conf: Dict[str, Any] = {}
    conf_margins: List[float] = []
    conf_maxprobs: List[float] = []
    conf_entropies: List[float] = []
    conf_ambiguous: List[float] = []
    conf_by_object: Dict[str, Dict[str, Any]] = {}
    if not surfaces or not actionables:
        return placements, topk_predictions, conf

    model.eval()
    device = next(model.parameters()).device

    n_surf = len(surfaces)
    if n_surf == 0:
        return placements, topk_predictions, conf

    # The last surface index is reserved for "unplaced".
    unplaced_label = n_surf - 1 if unplaced_key else None

    surf_index = {surf: idx for idx, surf in enumerate(surfaces)}
    ctx_by_surface: List[List[int]] = [[] for _ in surfaces]

    placements_partial = partial.get("placements", {})
    if isinstance(placements_partial, dict):
        for sname, objs in placements_partial.items():
            if not isinstance(sname, str) or not isinstance(objs, list):
                continue
            # Do not include unplaced/actionables as context.
            if sname.startswith("UNPLACED_default_"):
                continue
            if sname not in surf_index:
                continue
            for oid in objs:
                canon = canonicalize_name(str(oid), object_index)
                if canon is None:
                    continue
                ctx_by_surface[surf_index[sname]].append(object_index[canon])

    with torch.no_grad():
        surf_ctx = model.surface_context(ctx_by_surface).to(device=device)  # (S, d)
        for obj in actionables:
            canon = canonicalize_name(obj, object_index)
            if canon is None:
                continue
            obj_idx = object_index[canon]
            obj_vec = model.object_embed(
                torch.tensor(obj_idx, dtype=torch.long, device=device)
            )
            logits = obj_vec @ surf_ctx.T + model.surface_bias
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

            top_indices = np.argsort(probs)[::-1][:3]
            labels: List[str] = []
            for idx in top_indices:
                if idx < len(surfaces):
                    labels.append(surfaces[idx])
            topk_predictions[obj] = labels

            if LOG_CONFIDENCE:
                order = np.argsort(probs)[::-1]
                p1 = float(probs[order[0]])
                p2 = float(probs[order[1]]) if len(order) > 1 else 0.0
                conf_maxprobs.append(p1)
                conf_margins.append(p1 - p2)
                conf_entropies.append(float(-(probs * np.log(probs + 1e-12)).sum()))
                conf_ambiguous.append(1.0 if (p1 - p2) < 0.05 else 0.0)
                # Per-object confidence (for object-level routing).
                conf_by_object[obj] = {
                    "top1_surface": surfaces[int(order[0])],
                    "top2_surface": surfaces[int(order[1])] if len(order) > 1 else None,
                    "top1_prob": float(p1),
                    "top2_prob": float(p2),
                    "margin": float(p1 - p2),
                    "entropy": float(conf_entropies[-1]),
                    "unplaced_prob": (
                        float(probs[unplaced_label])
                        if unplaced_label is not None
                        else None
                    ),
                }

            best_idx = int(probs.argmax())
            if unplaced_label is not None and best_idx == unplaced_label:
                continue
            placements[surfaces[best_idx]].append(obj)

    if LOG_CONFIDENCE and conf_margins:
        conf["conf_n_actionables"] = float(len(conf_margins))
        conf["conf_mean_margin"] = float(sum(conf_margins) / len(conf_margins))
        conf["conf_min_margin"] = float(min(conf_margins))
        conf["conf_mean_maxprob"] = float(sum(conf_maxprobs) / len(conf_maxprobs))
        conf["conf_min_maxprob"] = float(min(conf_maxprobs))
        conf["conf_mean_entropy"] = float(sum(conf_entropies) / len(conf_entropies))
        conf["conf_ambiguous_rate_margin_lt_0p05"] = float(
            sum(conf_ambiguous) / len(conf_ambiguous)
        )

    if LOG_CONFIDENCE and conf_by_object:
        conf["by_object"] = conf_by_object

    return placements, topk_predictions, conf


def main() -> None:
    t_wall_start = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Path to scenarios.pkl")
    ap.add_argument("--out", required=True, help="Directory to write predictions")
    ap.add_argument(
        "--max_scenarios", type=int, default=0, help="Optional limit for debugging"
    )
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--weight_decay", type=float, default=1e-3)
    ap.add_argument("--max_corruptions_per_demo", type=int, default=8)
    ap.add_argument("--max_removed", type=int, default=6)
    ap.add_argument(
        "--vocab",
        type=str,
        default=None,
        help="Optional override for object_vocab.json",
    )
    ap.add_argument(
        "--surfaces",
        type=str,
        default=None,
        help="Optional override for env_surfaces.json",
    )
    ap.add_argument(
        "--log_confidence",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Store per-scene confidence stats in the output PKLs (does not affect predictions).",
    )
    ap.add_argument("--verbose", action="store_true", help="Print detailed logs")
    args = ap.parse_args()

    global VERBOSE
    VERBOSE = bool(args.verbose)
    global LOG_CONFIDENCE
    LOG_CONFIDENCE = bool(args.log_confidence)

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dataset_path = Path(args.dataset)
    scenarios = load_scenarios(dataset_path)

    preproc_dir = dataset_path.parent
    vocab_path = Path(args.vocab) if args.vocab else preproc_dir / "object_vocab.json"
    surfaces_path = (
        Path(args.surfaces) if args.surfaces else preproc_dir / "env_surfaces.json"
    )

    vocab_payload = load_json(vocab_path)
    object_vocab = (
        vocab_payload.get("objects", []) if isinstance(vocab_payload, dict) else []
    )
    object_index = {name: idx for idx, name in enumerate(object_vocab)}

    surfaces_payload = load_json(surfaces_path)
    surfaces_map = surfaces_payload if isinstance(surfaces_payload, dict) else {}

    scenario_ids = sorted(scenarios.keys())
    if args.max_scenarios > 0:
        scenario_ids = scenario_ids[: args.max_scenarios]
    selected = set(scenario_ids)

    # Group scenarios by (user_id, env_id) and target_scene_id.
    groups: Dict[str, Dict[str, Any]] = {}
    for sid, scenario in scenarios.items():
        meta = scenario.get("meta", {})
        user_id = meta.get("user_id")
        env_id = meta.get("env_id")
        if user_id is None or env_id is None:
            continue
        group_key = f"{user_id}__{env_id}"
        target_scene_id = meta.get("target_scene_id") or scenario.get("goal", {}).get(
            "scene_id"
        )
        if target_scene_id is None:
            continue
        group = groups.setdefault(
            group_key, {"targets": {}, "scenario_ids": defaultdict(list)}
        )
        targets = group["targets"]
        if target_scene_id not in targets:
            targets[target_scene_id] = {"goal": scenario["goal"]}
        group["scenario_ids"][target_scene_id].append(sid)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0

    # Runtime accounting (does not affect predictions).
    t_build_instances_s = 0.0
    t_train_s = 0.0
    t_infer_s = 0.0
    t_merge_s = 0.0
    t_write_s = 0.0
    n_train_calls = 0
    n_infer_calls = 0
    n_actionables_total = 0
    n_instances_total = 0

    for group_key, payload in groups.items():
        targets = payload["targets"]
        scenario_ids_by_target = payload["scenario_ids"]
        surfaces = infer_group_surfaces(surfaces_map, group_key, targets)
        if not surfaces:
            continue

        for target_id, goal_payload in targets.items():
            scenario_ids_for_target = scenario_ids_by_target.get(target_id, [])
            if not scenario_ids_for_target:
                continue
            if not any(sid in selected for sid in scenario_ids_for_target):
                continue

            train_goals = [
                targets[tid]["goal"] for tid in targets.keys() if tid != target_id
            ]
            if not train_goals:
                continue

            # Infer the unplaced key for this environment from training goals if possible.
            unplaced_key: Optional[str] = None
            for g in train_goals:
                pk = find_unplaced_key(
                    g.get("placements", {}) if isinstance(g, dict) else {}
                )
                if pk is not None:
                    unplaced_key = pk
                    break

            candidate_surfaces = list(surfaces)
            if unplaced_key is not None:
                candidate_surfaces.append(unplaced_key)

            cache_key = (group_key, target_id, tuple(candidate_surfaces))
            cache_rng = random.Random(_stable_seed_from_cache_key(cache_key, args.seed))

            t0 = time.perf_counter()
            instances = build_pairwise_training_instances(
                train_goals=train_goals,
                surfaces=surfaces,
                object_index=object_index,
                rng=cache_rng,
                unplaced_key=unplaced_key,
                max_corruptions_per_demo=args.max_corruptions_per_demo,
                max_removed=args.max_removed,
            )
            t_build_instances_s += time.perf_counter() - t0
            n_instances_total += len(instances)

            t0 = time.perf_counter()
            model = train_model(
                instances,
                n_objects=len(object_index),
                n_surfaces=len(candidate_surfaces),
                rng=cache_rng,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                batch_size=args.batch_size,
            )
            t_train_s += time.perf_counter() - t0
            n_train_calls += 1
            if model is None:
                skipped += len(scenario_ids_for_target)
                log_debug(
                    f"[group {group_key}] skip target {target_id} (insufficient samples)"
                )
                continue

            for sid in scenario_ids_for_target:
                if sid not in selected:
                    continue
                scenario = scenarios[sid]
                partial = scenario["partial"]
                actionables = actionable_objects(partial)
                n_actionables_total += len(actionables)

                t0 = time.perf_counter()
                placements_pred, topk_predictions, conf = predict_for_actionables(
                    model=model,
                    actionables=actionables,
                    partial=partial,
                    surfaces=candidate_surfaces,
                    object_index=object_index,
                    unplaced_key=unplaced_key,
                )
                t_infer_s += time.perf_counter() - t0
                n_infer_calls += 1

                t0 = time.perf_counter()
                predicted_scene = (
                    utils_contextsortlm_custom.merge_partial_with_predictions(
                        partial,
                        placements_pred,
                    )
                )
                t_merge_s += time.perf_counter() - t0

                out_path = out_dir / f"{group_key}" / f"{sid}.pkl"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                record = {
                    "scenario_id": sid,
                    "model": "surface_pairwisescoring_globalcontext_v4",
                    "meta": scenario.get("meta", {}),
                    "env_config": scenario.get("env_config"),
                    "observed_arrangement_list": scenario.get(
                        "observed_arrangement_list", []
                    ),
                    "partial": partial,
                    "goal": scenario["goal"],
                    "predicted": predicted_scene,
                    "placements_made": placements_pred,
                    "topk_predictions": topk_predictions,
                }
                if LOG_CONFIDENCE and conf:
                    record["confidence"] = conf
                t0 = time.perf_counter()
                with out_path.open("wb") as f:
                    pkl.dump(record, f, protocol=pkl.HIGHEST_PROTOCOL)
                t_write_s += time.perf_counter() - t0
                written += 1

    print(f"✅ Wrote {written} scenarios to {out_dir}")
    if skipped:
        print(f"⚠️ Scenarios skipped due to insufficient training data: {skipped}")

    t_wall_s = time.perf_counter() - t_wall_start
    runtime = {
        "model": "surface_pairwisescoring_globalcontext_v4",
        "dataset": str(dataset_path),
        "out_dir": str(out_dir),
        "n_scenarios_total": int(len(selected)),
        "n_scenarios_written": int(written),
        "n_scenarios_skipped_insufficient_train": int(skipped),
        "n_train_calls": int(n_train_calls),
        "n_infer_calls": int(n_infer_calls),
        "n_actionables_total": int(n_actionables_total),
        "n_training_instances_total": int(n_instances_total),
        "time_wall_s": float(t_wall_s),
        "time_build_instances_s": float(t_build_instances_s),
        "time_train_s": float(t_train_s),
        "time_infer_s": float(t_infer_s),
        "time_merge_s": float(t_merge_s),
        "time_write_s": float(t_write_s),
        "wall_s_per_written_scenario": float(t_wall_s / written) if written else None,
        "infer_s_per_written_scenario": float(t_infer_s / written) if written else None,
        "train_s_per_train_call": float(t_train_s / n_train_calls) if n_train_calls else None,
        "infer_s_per_infer_call": float(t_infer_s / n_infer_calls) if n_infer_calls else None,
    }
    runtime_path = out_dir / "runtime_summary.json"
    with runtime_path.open("w", encoding="utf-8") as f:
        json.dump(runtime, f, indent=2, sort_keys=True)
    print(f"⏱️  Wrote runtime summary to {runtime_path}")


if __name__ == "__main__":
    main()
