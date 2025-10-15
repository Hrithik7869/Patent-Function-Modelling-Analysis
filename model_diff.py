#model_diff.py
"""
Deep difference analyzer for TRIZ function models (trimmed to user's spec).

Produces a concise human-readable report that contains *only*:
 - Components added/removed in the proposed model (as compared to a prior-art model)
 - Functional interactions added/removed in the proposed model (as compared to the prior-art)
 - Functional interactions modified (same source+target but label or type changed)

Saves the report to: <out_dir>/<prefix>.txt
Where the caller should pass the desired final filename prefix (without extension).
"""

import os
import re
from typing import Dict, Tuple, List
from collections import defaultdict

def _norm_label(lbl: str) -> str:
    if lbl is None:
        return ""
    s = re.sub(r"\s+", " ", str(lbl)).strip().lower()
    s = re.sub(r'[^\w\s]', '', s)  # remove punctuation
    return s

def _interaction_key(it: Dict) -> Tuple[str,str,str,str]:
    s = str(it.get("source","")).strip()
    t = str(it.get("target","")).strip()
    lbl = _norm_label(it.get("label", ""))
    typ = str(it.get("type", "useful")).strip()
    return (s, t, lbl, typ)

def _pair_key(it: Dict) -> Tuple[str,str]:
    s = str(it.get("source","")).strip()
    t = str(it.get("target","")).strip()
    return (s, t)

def analyze_models(prior_model: Dict, proposed_model: Dict, out_dir: str, prefix: str) -> str:
    """
    Produce concise diffs between prior_model and proposed_model and save them.

    - prior_model: the baseline (e.g., prior-art model)
    - proposed_model: the model to compare (e.g., the patent's model)
    - out_dir: directory to save the diff file
    - prefix: desired filename (without extension). Final file: <out_dir>/<prefix>.txt

    Returns the path to the saved file.
    """
    os.makedirs(out_dir, exist_ok=True)
    fname = os.path.join(out_dir, f"{prefix}.txt")

    prior_comps = set([str(c).strip() for c in (prior_model.get("components", []) or [])])
    prop_comps = set([str(c).strip() for c in (proposed_model.get("components", []) or [])])

    removed_components = sorted(list(prior_comps - prop_comps))  # present in prior, absent in proposed
    added_components   = sorted(list(prop_comps - prior_comps))  # present in proposed, absent in prior

    prior_inters = prior_model.get("interactions", []) or []
    prop_inters  = proposed_model.get("interactions", []) or []

    # Build sets for direct comparison
    prior_set = set([_interaction_key(it) for it in prior_inters])
    prop_set  = set([_interaction_key(it) for it in prop_inters])

    # Interactions added/removed (exact label+type)
    removed_interactions = sorted(list(prior_set - prop_set))
    added_interactions   = sorted(list(prop_set - prior_set))

    # Now detect "modified" interactions: same (source,target) pair exists in both,
    # but label/type differ (i.e., semantic change)
    def map_pair_to_records(interactions):
        d = defaultdict(list)
        for it in interactions:
            key = _pair_key(it)
            d[key].append(it)
        return d

    prior_pair_map = map_pair_to_records(prior_inters)
    prop_pair_map  = map_pair_to_records(prop_inters)

    modified_pairs = []
    for pair, prior_list in prior_pair_map.items():
        prop_list = prop_pair_map.get(pair, [])
        if not prop_list:
            continue
        # collect normalized (label,type) pairs
        prior_labels = set([(_norm_label(x.get("label","")), str(x.get("type","useful"))) for x in prior_list])
        prop_labels  = set([(_norm_label(x.get("label","")), str(x.get("type","useful"))) for x in prop_list])
        if prior_labels != prop_labels:
            modified_pairs.append({
                "pair": pair,
                "prior": sorted(list(prior_labels)),
                "proposed": sorted(list(prop_labels))
            })

    # Write concise report: only components added/removed and interactions added/removed/modified
    with open(fname, "w", encoding="utf-8") as f:
        f.write(f"Functional-model differences (proposed vs prior) — file id: {prefix}\n")
        f.write("="*80 + "\n\n")

        f.write("COMPONENTS\n")
        f.write("----------\n")
        f.write(f"Components REMOVED in proposed (present in prior, absent in proposed): {len(removed_components)}\n")
        if removed_components:
            for c in removed_components:
                f.write(f" - {c}\n")
        else:
            f.write("  None\n")
        f.write("\n")
        f.write(f"Components ADDED in proposed (present in proposed, absent in prior): {len(added_components)}\n")
        if added_components:
            for c in added_components:
                f.write(f" + {c}\n")
        else:
            f.write("  None\n")

        f.write("\n\nINTERACTIONS\n")
        f.write("------------\n")
        f.write(f"Interactions REMOVED in proposed (present in prior, gone in proposed): {len(removed_interactions)}\n")
        if removed_interactions:
            for s,t,l,ty in removed_interactions:
                f.write(f" - {s} -> {t} | label='{l}' | type='{ty}'\n")
        else:
            f.write("  None\n")

        f.write("\n")
        f.write(f"Interactions ADDED in proposed (new in proposed): {len(added_interactions)}\n")
        if added_interactions:
            for s,t,l,ty in added_interactions:
                f.write(f" + {s} -> {t} | label='{l}' | type='{ty}'\n")
        else:
            f.write("  None\n")

        f.write("\n")
        f.write(f"Interactions MODIFIED (same source+target but label/type changed): {len(modified_pairs)}\n")
        if modified_pairs:
            for mp in modified_pairs:
                s,t = mp["pair"]
                f.write(f" * Pair: {s} -> {t}\n")
                f.write(f"    Prior labels/types: {mp['prior']}\n")
                f.write(f"    Proposed labels/types: {mp['proposed']}\n")
        else:
            f.write("  None\n")

        f.write("\n\nEnd of concise difference report.\n")

    return fname
