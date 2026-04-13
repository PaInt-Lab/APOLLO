# utils_contextsortlm_custom.py
from typing import Dict, Any, List, Tuple, Optional
from copy import deepcopy
import random
from utils import constants
import re
from ast import literal_eval

# On réutilise ton constructeur de prompt qui attend (objects, receptacles, placements)
from models.tidybot.utils_tidybot_custom import construct_summarization_prompt


def _is_unplaced_key(k: str) -> bool:
    return k.startswith("UNPLACED_default_")


def scene_to_rule_prompt_slim(
    arr_like: Dict[str, Any],
    env_config: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
) -> str:
    """
    Construit le prompt de résumé (Tidybot) à partir d'une scène 'slim':
      - inclut aussi la surface UNPLACED (abstention) si présente dans la démo
      - shuffle l'ordre intra-surface pour éviter les biais
      - génère: objects, receptacles, placements puis appelle construct_summarization_prompt

    Args:
        arr_like: dict avec 'object_list' (liste de {name: ...}) et 'placements' (dict surface -> list d'objets).
        env_config: (optionnel) si tu veux dériver la liste complète des réceptacles depuis l'env;
                    ici on se contente des surfaces présentes dans les placements non-UNPLACED.
        seed: (optionnel) pour rendre le shuffle déterministe.

    Returns:
        str: prompt pour la génération de résumé.
    """
    placements: Dict[str, List[str]] = arr_like.get("placements", {})
    if not isinstance(placements, dict):
        raise ValueError(
            "arr_like['placements'] doit être un dict surface -> [obj_names]."
        )

    rng = random.Random(seed)

    placed_object_list: List[str] = []
    receptacle_list: List[str] = []
    placement_list: List[Tuple[str, str]] = []
    name_counters: Dict[str, int] = {}

    # on parcourt chaque surface, y compris UNPLACED (abstention) si présente
    for surf, objs in placements.items():
        # shuffle local pour éviter le biais d'ordre
        tmp = list(objs)
        rng.shuffle(tmp)

        # pour chaque objet placé sur cette surface
        for o in tmp:
            placement_list.append((o, surf))
            placed_object_list.append(o)

        receptacle_list.append(surf)

    # NB: on inclut UNPLACED dans placed_object_list / placements pour permettre
    #     au modèle de synthétiser des règles d'abstention à partir des démos.

    # Optionnel: dédoublonner les réceptacles tout en gardant l'ordre d'apparition
    # (si tu veux garder un ordre stable)
    seen_recep = set()
    dedup_receptacles = []
    for r in receptacle_list:
        if r not in seen_recep:
            seen_recep.add(r)
            dedup_receptacles.append(r)

    # construire le prompt tidybot
    return construct_summarization_prompt(
        objects=placed_object_list,
        receptacles=dedup_receptacles,
        placements=placement_list,
    )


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


def construct_placement_prompt_partial(
    placed_objects, unplaced_objects, receptacles, placements, summary=None
):
    """Constructs a placement prompt for Tidybot (adapted from source).

    This function is modified from the original Tidybot implementation to
    include pre-arranged object placements in the prompt.
    """
    placement_prompt = """# Summary: {summary}
objects = {objects_str}
receptacles = {receptacles_str}
{placements_str}
pick_and_place("{first_object}","""
    objects = placed_objects + unplaced_objects
    objects_str = "[" + ", ".join(map(lambda x: f'"{x}"', objects)) + "]"
    receptacles_str = "[" + ", ".join(map(lambda x: f'"{x}"', receptacles)) + "]"
    placements_str = "\n".join(
        map(lambda x: f'pick_and_place("{x[0]}", "{x[1]}")', placements)
    )
    prompt = placement_prompt.format(
        template=constants.TEMPLATE_PH,
        summary=constants.SUMMARY_PH,
        objects_str=objects_str,
        receptacles_str=receptacles_str,
        placements_str=placements_str,
        first_object=unplaced_objects[0],
    )
    if summary:
        prompt = prompt.replace(constants.SUMMARY_PH, summary)
    return prompt


def scene_to_placement_prompt_slim(
    partial_arr_like: Dict[str, Any],
    summary: Optional[str] = None,
    seed: Optional[int] = None,
) -> Tuple[str, List[str]]:
    """
    Construit le prompt de placement Tidybot à partir d'une scène SLIM partielle.

    partial_arr_like: {
        "object_list": [ {"name": ...}, ... ],
        "placements": { surface: [obj,...], "UNPLACED_default_...": [obj,...] }
    }

    Retourne: (placement_prompt: str, unplaced_object_list: List[str])
    """
    placements: Dict[str, List[str]] = partial_arr_like.get("placements", {})
    if not isinstance(placements, dict):
        raise ValueError(
            "partial_arr_like['placements'] doit être un dict surface -> [obj_names]."
        )

    rng = random.Random(seed)

    # surfaces ≠ UNPLACED
    non_unplaced_surfaces: List[str] = [
        k for k in placements.keys() if not k.startswith("UNPLACED_default_")
    ]

    # objets déjà posés (on shuffle intra-surface pour casser le biais)
    placed_objects: List[str] = []
    placed_pairs: List[Tuple[str, str]] = []  # (obj, surface) pour pré-remplir
    for surf in non_unplaced_surfaces:
        objs = list(placements.get(surf, []))
        rng.shuffle(objs)
        placed_objects.extend(objs)
        for o in objs:
            placed_pairs.append((o, surf))

    # dédoublonner l'ordre des surfaces
    seen = set()
    receptacles: List[str] = []
    for s in non_unplaced_surfaces:
        if s not in seen:
            seen.add(s)
            receptacles.append(s)

    # objets non-placés
    unplaced_key = next(
        (k for k in placements.keys() if k.startswith("UNPLACED_default_")), None
    )
    unplaced_objects: List[str] = (
        list(placements.get(unplaced_key, [])) if unplaced_key else []
    )

    if not unplaced_objects:
        # Tidybot a besoin d'un premier objet à compléter dans pick_and_place("first_object",
        # Dans nos variantes, il y a toujours >=1 unplaced (empty / k-placed / missing1).
        # Si jamais un cas limite apparaît, on préfère fail tôt.
        raise ValueError(
            "No UNPLACED objects in the partial scene — placement prompt unreadable for Tidybot."
        )

    # Explicitly include UNPLACED in the action space (receptacles list).
    if unplaced_key and unplaced_key not in receptacles:
        receptacles.append(unplaced_key)

    # prompt Tidybot (préserve EXACTEMENT le format attendu)
    prompt = construct_placement_prompt_partial(
        placed_objects=placed_objects,
        unplaced_objects=unplaced_objects,
        receptacles=receptacles,
        placements=placed_pairs,
        summary=summary,
    )
    return prompt, unplaced_objects


def parse_placements(
    placement_completion, objects, unplaced_key="UNPLACED_default_0_unplaced"
):
    """Gère: 1ère ligne = surface seule pour le 1er unplaced, puis pick_and_place(...)."""
    placements = {}
    used = set()
    raw = placement_completion
    if not isinstance(raw, str):
        raw = str(raw)

    text_payload: Optional[str] = None
    try:
        parsed = literal_eval(raw)
    except Exception:
        parsed = None

    if isinstance(parsed, str):
        text_payload = parsed
    elif isinstance(parsed, dict):
        candidate = parsed.get("text") or parsed.get("content") or parsed.get("data")
        if isinstance(candidate, str):
            text_payload = candidate
    elif isinstance(parsed, (list, tuple)):
        for item in parsed:
            if isinstance(item, dict):
                candidate = item.get("text") or item.get("content") or item.get("data")
                if isinstance(candidate, str):
                    text_payload = candidate
                    break
        if text_payload is None:
            text_payload = "\n".join(str(item) for item in parsed)

    if text_payload is None:
        text_payload = raw

    # Decode common escape sequences
    text_payload = (
        text_payload.replace("\\n", "\n")
        .replace("\\t", "\t")
        .replace('\\"', '"')
    )

    # Remove code fences if present
    text_payload = re.sub(r"^```(?:[a-zA-Z]+)?\s*", "", text_payload).strip()
    text_payload = re.sub(r"\s*```$", "", text_payload).strip()

    lines = [ln.strip() for ln in text_payload.splitlines() if ln.strip()]

    # 1) Première ligne: ("SURFACE") -> objects[0]
    if lines:
        m = re.match(r'^\(?\s*["\']([^"\']+)["\']\s*\)?$', lines[0])
        if m and objects:
            surf = m.group(1).strip()
            obj = next((o for o in objects if o not in used), None)
            if obj:
                placements.setdefault(surf, []).append(obj)
                used.add(obj)
            lines = lines[1:]  # on consomme cette ligne

    # 2) Lignes complètes: pick_and_place("OBJ","SURF")
    rx_full = re.compile(
        r'pick_and_place\(\s*["\']([^"\']+)["\']\s*,\s*["\']([^"\']+)["\']\s*\)',
        re.IGNORECASE,
    )
    for line in lines:
        m = rx_full.search(line)
        if not m:
            continue
        obj, surf = m.group(1).strip(), m.group(2).strip()
        if obj in used:
            continue
        placements.setdefault(surf, []).append(obj)
        used.add(obj)

    placements.setdefault(unplaced_key, [])
    return placements


def merge_partial_with_predictions(
    partial_scene: Dict,  # {"env_config","object_list","placements"}
    placements_pred: Dict[
        str, List[str]
    ],  # dict surface -> [obj,...] (ce que renvoie parse_placements)
    unplaced_key: str = "UNPLACED_default_0_unplaced",
) -> Dict:
    """
    Combine le partial avec les placements prédits des objets 'unplaced' pour produire une scène prédite complète.
    Hypothèse: placements_pred ne liste QUE les objets à (re)placer (idéal), ou liste toutes les surfaces avec listes vides.
    Retourne un nouvel objet-scène au même format dict que partial_scene.
    """
    predicted = deepcopy(partial_scene)
    base = predicted["placements"]

    # 1) Collecter les objets initialement en UNPLACED dans le partial.
    unplaced_objs = set(base.get(unplaced_key, []))

    # 2) Construire une table objet -> nouvelle surface (si le modèle en propose une).
    obj_to_new_surface = {}
    for surf, objs in placements_pred.items():
        for o in objs:
            if o in unplaced_objs:
                obj_to_new_surface[o] = surf

    # 3) Retirer ces objets de toutes les surfaces du partial (y compris UNPLACED).
    for surf, lst in base.items():
        base[surf] = [o for o in lst if o not in unplaced_objs]

    # 4) Réinjecter les objets UNPLACED:
    #    - si le modèle propose une surface (y compris UNPLACED), on les y place;
    #    - sinon, ils restent en UNPLACED.
    base.setdefault(unplaced_key, [])
    for o in unplaced_objs:
        surf = obj_to_new_surface.get(o, unplaced_key)
        base.setdefault(surf, [])
        if o not in base[surf]:
            base[surf].append(o)

    return predicted
