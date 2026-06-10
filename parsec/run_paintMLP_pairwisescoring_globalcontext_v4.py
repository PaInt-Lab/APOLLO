from pathlib import Path
from absl import app, flags
import pickle as pkl
import hashlib
import random
import time
import json
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from utils import utils_data
from utils import utils_eval

flags.DEFINE_string(
    "fold",
    None,
    "Path to folder containing evaluation scenes.",
)
flags.DEFINE_string(
    "dataset",
    None,
    "Path to folder containing evaluation data.",
)
flags.DEFINE_string(
    "destination_folder", None, "Path to destination folder for predictions"
)

flags.DEFINE_bool(
    "log_confidence",
    False,
    "If true, log per-scene confidence stats (from Model A logits) in the response PKL.",
)
flags.DEFINE_integer(
    "seed",
    42,
    "Random seed for local PEM training/inference reproducibility.",
)
FLAGS = flags.FLAGS


VERBOSE = False
BATCH_SIZE = 16


def log_debug(msg: str) -> None:
    if VERBOSE:
        print(msg)


def canonicalize_name(name: str, object_index: Dict[str, int]) -> Optional[str]:
    if name in object_index:
        return name
    if "_" in name:
        prefix, suffix = name.rsplit("_", 1)
        if suffix.isdigit() and prefix in object_index:
            return prefix
    return None


class PairwiseGlobalV4Scorer(nn.Module):
    """Pairwise dot-product scorer + global context (v4, Option A).

    Goal
    ----
    Add a *global* scene vector g that can actually change the *relative*
    preference between surfaces, while keeping the strong dot-product inductive
    bias of pairwise scoring (data-efficient adaptation).

    Design
    ------
    Base pairwise (fast):
        logit(o,s) = <e_o, e_s + c_s> + b_s

    v4 adds a surface-dependent gate based on the global scene summary g:
        gate_s = sigmoid(<k_s, g>)
        logit(o,s) = <e_o, e_s + c_s + gate_s * g> + b_s

    Where:
    - e_o: object embedding
    - e_s: surface embedding
    - c_s: mean embedding of objects currently on surface s (local context)
    - g  : mean over per-surface context vectors, with a learned empty surface
           vector contributing when a surface has no objects
    - k_s: learned per-surface key vector

    This stays lightweight (no hidden layers) but lets global context influence
    surface ranking (unlike adding a constant offset to all surfaces).
    """

    def __init__(self, n_objects: int, n_surfaces: int, embed_dim: int = 32) -> None:
        super().__init__()
        self.n_surfaces = n_surfaces
        self.embed_dim = embed_dim

        self.object_embed = nn.Embedding(n_objects, embed_dim)
        self.surface_embed = nn.Embedding(n_surfaces, embed_dim)

        # Surface-dependent global gating.
        self.surface_key = nn.Embedding(n_surfaces, embed_dim)

        # A learned vector to represent "empty" surface context in the global mean.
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
        """Compute global scene vector g (d,) from per-surface ctx vectors.

        We include empty surfaces by substituting a learned empty_ctx vector.
        """

        empty = self.empty_ctx.to(device=ctx_vecs.device, dtype=ctx_vecs.dtype)
        # (S, d) where empty surfaces contribute a learned vector.
        ctx_or_empty = ctx_vecs + (1.0 - nonempty).unsqueeze(-1) * empty.unsqueeze(0)
        g = ctx_or_empty.mean(dim=0)
        return g

    def _surface_context(
        self, context_obj_indices_by_surface: List[List[int]]
    ) -> torch.Tensor:
        """Return per-surface combined vector (S, d) for the current partial context."""

        device = self.surface_embed.weight.device
        surf_vecs = self.surface_embed.weight  # (S, d)
        ctx_vecs, nonempty = self._ctx_vecs(
            context_obj_indices_by_surface, device=device
        )

        g = self._global_vec(ctx_vecs, nonempty)  # (d,)
        keys = self.surface_key.weight  # (S, d)
        gates = torch.sigmoid((keys * g.unsqueeze(0)).sum(dim=-1))  # (S,)

        global_add = gates.unsqueeze(-1) * g.unsqueeze(0)  # (S, d)
        surf_ctx = surf_vecs + ctx_vecs + global_add  # (S, d)
        return surf_ctx

    def score_surfaces(
        self,
        object_idx: int,
        context_obj_indices_by_surface: List[List[int]],
    ) -> torch.Tensor:
        device = self.surface_embed.weight.device
        obj_vec = self.object_embed(
            torch.tensor(object_idx, dtype=torch.long, device=device)
        )
        surf_ctx = self._surface_context(context_obj_indices_by_surface)  # (S, d)
        logits = (surf_ctx * obj_vec.unsqueeze(0)).sum(dim=-1) + self.surface_bias
        return logits


def _scene_surface_object_ids(scene: List[Any]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for surf in scene:
        sname = getattr(surf, "name", None)
        if sname is None:
            continue
        out[sname] = [o.object_id for o in (surf.objects_on_surface or [])]
    return out


def _stable_seed_from_cache_key(cache_key: Tuple[Any, ...], base_seed: int = 42) -> int:
    payload = repr((base_seed, cache_key)).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % (2**31 - 1)


def build_pairwise_training_instances(
    train_goals: List[List[Any]],
    surfaces: List[str],
    object_index: Dict[str, int],
    rng: random.Random,
    max_corruptions_per_demo: int = 8,
    max_removed: int = 6,
) -> List[Tuple[int, List[List[int]], int]]:
    """Simulate partial scenes from observed arrangements and create training tuples."""
    surf_index = {surf: idx for idx, surf in enumerate(surfaces)}
    instances: List[Tuple[int, List[List[int]], int]] = []

    for goal in train_goals:
        by_surface = _scene_surface_object_ids(goal)
        placed_pairs: List[Tuple[str, str]] = []
        for sname, obj_ids in by_surface.items():
            if sname == "unplaced_surface":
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

            ctx_by_surface: List[List[int]] = [[] for _ in surfaces]
            for oid, sname in placed_pairs:
                if oid in removed_ids:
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

        # Group by identical context to vectorize scoring.
        # Note: ctx_by_surface is a list of lists (jagged). We freeze it into a
        # tuple-of-tuples to use as a dict key.
        ctx_groups: Dict[Tuple[Tuple[int, ...], ...], List[Tuple[int, int]]] = (
            defaultdict(list)
        )
        for obj_idx, ctx_by_surface, tgt in instances:
            ctx_key = tuple(tuple(lst) for lst in ctx_by_surface)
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

                surf_ctx = model._surface_context(
                    [list(lst) for lst in ctx_key]
                )  # (S, d)
                obj_vecs = model.object_embed(obj_batch)  # (B, d)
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
    partial_scene: List[Any],
    surfaces: List[str],
    object_index: Dict[str, int],
    log_confidence: bool = False,
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], Dict[str, float]]:
    placements: Dict[str, List[str]] = defaultdict(list)
    topk_predictions: Dict[str, List[str]] = {}
    conf: Dict[str, Any] = {}
    conf_by_object: Dict[str, Dict[str, Any]] = {}

    conf_margins: List[float] = []
    conf_maxprobs: List[float] = []
    conf_entropies: List[float] = []
    conf_ambiguous: List[float] = []

    if not surfaces or not actionables:
        return placements, topk_predictions, conf

    model.eval()
    device = next(model.parameters()).device

    n_surf = len(surfaces)
    if n_surf == 0:
        return placements, topk_predictions, conf

    surf_index = {surf: idx for idx, surf in enumerate(surfaces)}
    ctx_by_surface: List[List[int]] = [[] for _ in surfaces]
    for surf in partial_scene[:-1]:
        sname = getattr(surf, "name", None)
        if sname is None or sname not in surf_index:
            continue
        for obj in getattr(surf, "objects_on_surface", []) or []:
            oid = getattr(obj, "object_id", None)
            if oid is None:
                continue
            canon = canonicalize_name(oid, object_index)
            if canon is None:
                continue
            ctx_by_surface[surf_index[sname]].append(object_index[canon])

    # Precompute per-surface context once for the scene.
    with torch.no_grad():
        surf_ctx = model._surface_context(ctx_by_surface).to(device=device)  # (S, d)

        for obj in actionables:
            canon = canonicalize_name(obj, object_index)
            if canon is None:
                continue
            obj_idx = object_index[canon]
            obj_vec = model.object_embed(
                torch.tensor(obj_idx, dtype=torch.long, device=device)
            )
            logits = obj_vec @ surf_ctx.T + model.surface_bias  # (S,)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            if log_confidence:
                order = np.argsort(probs)[::-1]
                p1 = float(probs[order[0]])
                p2 = float(probs[order[1]]) if len(order) > 1 else 0.0
                ent = float(-(probs * np.log(probs + 1e-12)).sum())
                conf_maxprobs.append(p1)
                conf_margins.append(p1 - p2)
                conf_entropies.append(ent)
                conf_ambiguous.append(1.0 if (p1 - p2) < 0.05 else 0.0)
                # Per-object confidence (for object-level routing).
                conf_by_object[obj] = {
                    "top1_surface": surfaces[int(order[0])],
                    "top2_surface": surfaces[int(order[1])] if len(order) > 1 else None,
                    "top1_prob": float(p1),
                    "top2_prob": float(p2),
                    "margin": float(p1 - p2),
                    "entropy": float(ent),
                    "unplaced_prob": None,
                }

            top_indices = np.argsort(probs)[::-1][:3]
            topk_predictions[obj] = [surfaces[i] for i in top_indices]

            best_idx = int(probs.argmax())
            placements[surfaces[best_idx]].append(obj)

    if log_confidence and conf_margins:
        conf["conf_n_actionables"] = float(len(conf_margins))
        conf["conf_mean_margin"] = float(sum(conf_margins) / len(conf_margins))
        conf["conf_min_margin"] = float(min(conf_margins))
        conf["conf_mean_maxprob"] = float(sum(conf_maxprobs) / len(conf_maxprobs))
        conf["conf_min_maxprob"] = float(min(conf_maxprobs))
        conf["conf_mean_entropy"] = float(sum(conf_entropies) / len(conf_entropies))
        conf["conf_ambiguous_rate_margin_lt_0p05"] = float(
            sum(conf_ambiguous) / len(conf_ambiguous)
        )

    if log_confidence and conf_by_object:
        conf["by_object"] = conf_by_object

    return placements, topk_predictions, conf


def main(argv):
    if len(argv) > 1:
        raise app.UsageError("Too many command-line arguments.")

    t0 = time.perf_counter()

    destination_folder_pth = Path(FLAGS.destination_folder)
    destination_folder_pth.mkdir(parents=True, exist_ok=True)

    # Runtime accounting (does not affect predictions).
    runtime: Dict[str, Any] = {
        "model": "run_paintMLP_pairwisescoring_globalcontext_v4",
        "n_scenes_total": 0,
        "n_scenes_written": 0,
        "n_scenes_skipped_existing": 0,
        "n_train_calls": 0,
        "n_training_instances_total": 0,
        "time_build_instances_s": 0.0,
        "time_train_s": 0.0,
        "time_predict_s": 0.0,
        "time_eval_s": 0.0,
        "time_write_s": 0.0,
    }

    rng = random.Random(FLAGS.seed)
    np.random.seed(FLAGS.seed)
    torch.manual_seed(FLAGS.seed)
    object_label_dict, surface_constants = utils_data.return_object_surface_constants()

    object_vocab = list(object_label_dict.keys())
    object_index = {name: idx for idx, name in enumerate(object_vocab)}

    with open(Path(FLAGS.fold), "rb") as fpkl:
        fold_df_master = pkl.load(fpkl)

    data_folder_master = Path(FLAGS.dataset)

    model_cache: Dict[Tuple[Any, ...], Optional[PairwiseGlobalV4Scorer]] = {}
    cache_hits = 0
    cache_misses = 0

    for fkey, fold_df_dict in fold_df_master.items():
        if fkey == "metadata":
            continue
        print(f"Processing fold: {fkey}")

        fold_df_test = fold_df_dict["test"]
        fold_df_test["goal_label"] = fold_df_test.scene_id.apply(
            lambda s: s.split("_", maxsplit=2)[1]
        )
        fold_df_test = utils_data.return_fold_max_observations(
            fold_df_test,
            fold_df_test.user_id.unique().tolist(),
        )

        scene_id_list = fold_df_test.scene_id.to_list()
        print(f"Number of scenes: {len(scene_id_list)}")

        runtime["n_scenes_total"] += int(len(scene_id_list))

        with open(Path(data_folder_master) / fkey / "test.pickle", "rb") as fpkl:
            test_data = pkl.load(fpkl)

        scenes_by_key: Dict[Tuple[Any, ...], List[str]] = {}
        for scene_id in scene_id_list:
            scene_dict = test_data[scene_id]
            partial_scene = scene_dict["partial"]
            surfaces = [surf.name for surf in partial_scene[:-1]]
            cache_key = (
                scene_dict.get("user_id"),
                scene_dict.get("goal_label"),
                int(scene_dict.get("num_demonstrations")),
                tuple(scene_dict.get("demonstration_labels") or []),
                tuple(scene_dict.get("demo_permutation_indices") or []),
                tuple(surfaces),
            )
            scenes_by_key.setdefault(cache_key, []).append(scene_id)

        count = 0
        for cache_key, grouped_scene_ids in scenes_by_key.items():
            model = model_cache.get(cache_key)
            trained_now = cache_key not in model_cache
            if trained_now:
                cache_misses += 1
                first_scene_dict = test_data[grouped_scene_ids[0]]
                observed_arrangements = first_scene_dict["observed_arrangement_list"]
                partial_scene0 = first_scene_dict["partial"]
                surfaces0 = [surf.name for surf in partial_scene0[:-1]]

                cache_rng = random.Random(_stable_seed_from_cache_key(cache_key, FLAGS.seed))
                t_build0 = time.perf_counter()
                instances = build_pairwise_training_instances(
                    observed_arrangements, surfaces0, object_index, cache_rng
                )
                runtime["time_build_instances_s"] += float(time.perf_counter() - t_build0)
                runtime["n_training_instances_total"] += int(len(instances))

                t_train0 = time.perf_counter()
                model = train_model(
                    instances,
                    n_objects=len(object_index),
                    n_surfaces=len(surfaces0),
                    rng=cache_rng,
                    epochs=60,
                    lr=1e-2,
                    weight_decay=1e-3,
                    batch_size=BATCH_SIZE,
                )
                runtime["time_train_s"] += float(time.perf_counter() - t_train0)
                runtime["n_train_calls"] += 1
                model_cache[cache_key] = model

            for idx_in_group, scene_id in enumerate(grouped_scene_ids):
                if count % 50 == 0:
                    print(f"Processing scene {count}, scene id {scene_id}.")
                count += 1
                if (not trained_now) or idx_in_group > 0:
                    cache_hits += 1

                if (destination_folder_pth / f"{scene_id}.pkl").exists():
                    runtime["n_scenes_skipped_existing"] += 1
                    print(f"Scene {scene_id} already processed, skipping...")
                    continue

                scene_dict = test_data[scene_id]

                partial_scene = scene_dict["partial"]
                surfaces = [surf.name for surf in partial_scene[:-1]]

                actionables = [
                    o.object_id for o in partial_scene[-1].objects_on_surface
                ]
                if model is None:
                    placements_pred: Dict[str, List[str]] = defaultdict(list)
                    topk_predictions: Dict[str, List[str]] = {}
                    conf: Dict[str, float] = {}
                else:
                    t_pred0 = time.perf_counter()
                    placements_pred, topk_predictions, conf = predict_for_actionables(
                        model,
                        actionables,
                        partial_scene,
                        surfaces,
                        object_index,
                        log_confidence=FLAGS.log_confidence,
                    )
                    runtime["time_predict_s"] += float(time.perf_counter() - t_pred0)

                t_eval0 = time.perf_counter()
                object_id_surface_tuples: List[Tuple[str, str]] = []
                for surf, objs in placements_pred.items():
                    for oid in objs:
                        object_id_surface_tuples.append((oid, surf))

                predicted_scene = utils_eval.place_objects_in_scene(
                    partial_scene,
                    object_id_surface_tuples,
                )

                edit_distance, ipc, igo = utils_eval.compute_eval_metrics(
                    predicted_scene, scene_dict["goal"]
                )
                runtime["time_eval_s"] += float(time.perf_counter() - t_eval0)

                rdict = {
                    "scene_id": scene_id,
                    "partial": scene_dict["partial"],
                    "predicted": predicted_scene,
                    "placements": object_id_surface_tuples,
                    "edit_distance": edit_distance,
                    "igo": igo,
                    "ipc": ipc,
                    "topk_predictions": topk_predictions,
                }
                if FLAGS.log_confidence and conf:
                    # Mirror LLMProfiler: store all confidence (incl. per-object) under a nested key.
                    rdict["confidence"] = conf
                    # Backwards compatibility: keep the scalar conf_* fields at top-level.
                    rdict.update(
                        {k: v for k, v in conf.items() if str(k).startswith("conf_")}
                    )
                t_write0 = time.perf_counter()
                with open(destination_folder_pth / f"{scene_id}.pkl", "wb") as fpkl:
                    pkl.dump(rdict, fpkl)
                runtime["time_write_s"] += float(time.perf_counter() - t_write0)
                runtime["n_scenes_written"] += 1

        print(f"Cache hits: {cache_hits}, cache misses: {cache_misses}")

    t1 = time.perf_counter()
    runtime["cache_hits"] = int(cache_hits)
    runtime["cache_misses"] = int(cache_misses)
    runtime["time_wall_s"] = float(t1 - t0)
    runtime["wall_s_per_written_scene"] = (
        float(runtime["time_wall_s"] / runtime["n_scenes_written"])
        if runtime["n_scenes_written"] else None
    )
    runtime_path = destination_folder_pth / "runtime_summary.json"
    with open(runtime_path, "w", encoding="utf-8") as f:
        json.dump(runtime, f, indent=2, sort_keys=True)
    print(f"⏱️  Wrote runtime summary to {runtime_path}")
    print(f"Total script time: {t1 - t0:.2f}s")


if __name__ == "__main__":
    app.run(main)
