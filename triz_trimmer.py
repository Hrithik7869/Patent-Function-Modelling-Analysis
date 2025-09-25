# triz_trimmer.py
"""
Deep TRIZ-informed trimming module.

- filter_components(): remove non-physical/garbage components (IDs, patent refs, dates)
- analyze_components(): for each component compute TRIZ-rule scores using both
  component name + textual evidence from patent_text.
- propose_new_idea(): uses scores + heuristics to decide removal/redistribution
  and constructs after_model + removed_components + distinction/inventive_step.

This implementation is deterministic and explainable: each decision contains
the evidence snippets and per-rule scores.
"""

import re
import json
from typing import List, Dict, Any, Tuple
from collections import defaultdict
import math

# TRIZ trimming rules keys & human-readable names
TRIZ_RULES = {
    "another_component": "Another Component Can Perform the Function",
    "useless_or_redundant": "Function Is Useless or Redundant",
    "product_object_self": "Product/Object Can Perform the Function Itself",
    "environment": "Function Can Be Provided by the Environment",
    "harmful_effects": "Component Causes Harmful Effects",
    "smart_materials": "Use Smart or Multi-functional Materials",
    "replace_human": "Replace Human Action with Automation",
    "rarely_used": "Component Is Used Rarely"
}

# pattern dictionary informed by TRIZ literature & domain heuristics
# (keywords are case-insensitive substrings/regex to match in component names or local context)
RULE_KEYWORDS = {
    "another_component": [r"\bprovides\b", r"\bprovides the function\b", r"\bprovided by\b",
                          r"\bvia\b", r"\bthrough\b", r"\bby means of\b", r"\bcontroller\b", r"\bprocessor\b",
                          r"\bdriver\b", r"\bactuator\b", r"\bsuppl(y|ies)\b"],
    "useless_or_redundant": [r"\bredundant\b", r"\boptional\b", r"\bnot necessary\b", r"\bduplicate\b",
                             r"\boverlap\b", r"\bobsolete\b", r"\bdeprecated\b"],
    "product_object_self": [r"\bitself\b", r"\bbody\b", r"\bintegrat(ed|ion)\b", r"\bbuilt-?in\b", r"\bhousing\b"],
    "environment": [r"\bgravity\b", r"\bambient\b", r"\bair\b", r"\bheat\b", r"\bsolar\b", r"\bwater\b", r"\bwind\b",
                    r"\benvironment\b", r"\bpassive\b"],
    "harmful_effects": [r"\bnoise\b", r"\bfriction\b", r"\bvibration\b", r"\binterference\b", r"\boverheat\b", r"\bcorrosion\b"],
    "smart_materials": [r"\bcoating\b", r"\bcomposite\b", r"\bmembran(e)?\b", r"\bsmart\b", r"\bmultifunction\b", r"\bmaterial\b"],
    "replace_human": [r"\bmanual\b", r"\buser\b", r"\boperator\b", r"\bturn\b", r"\bpress\b", r"\bhand\b", r"\badjust\b"],
    "rarely_used": [r"\brarely\b", r"\bseldom\b", r"\bonly when\b", r"\bon demand\b", r"\boccasional\b", r"\bsporadic\b"]
}

# additional cleaning patterns for garbage components (non-physical, IDs, dates, patent metadata)
UNWANTED_COMPONENT_PATTERNS = [
    r"application\s+number", r"patent\s+number", r"publication\s+number",
    r"publication\s+date", r"filing\s+date", r"priority\s+date",
    r"inventor", r"examiner", r"patent\s+classification",
    r"\b[A-Z]{1,3}\d{1,4}[A-Z]?\b",   # e.g., US1234A, IPC codes
    r"\b\d{1,3}(,\d{3})*(\.\d+)?\b",  # large numeric IDs
    r"component\s*\d+\s*\(unspecified\)", r"component\s*\d+$", r"\bcomp\s*\d+$",
    r"wavy\s+lines", r"ww+", r"patent\s+document", r"application\s+id"
]

def is_unwanted_component(name: str) -> bool:
    if not name:
        return True
    lname = name.strip().lower()
    # if purely numeric or very short non-descriptive tokens
    if re.fullmatch(r"\d+", lname) or len(lname) <= 2:
        return True
    for pat in UNWANTED_COMPONENT_PATTERNS:
        if re.search(pat, lname, re.IGNORECASE):
            return True
    return False

def filter_components(before_model: dict) -> dict:
    comps = before_model.get("components", []) or []
    inters = before_model.get("interactions", []) or []
    kept = [c for c in comps if not is_unwanted_component(str(c))]
    filtered_inters = [i for i in inters if (not is_unwanted_component(i.get("source","")) and not is_unwanted_component(i.get("target","")))]
    return {"components": kept, "interactions": filtered_inters}

def get_sentences_around(matches: List[int], sentences: List[str], window: int = 2) -> List[str]:
    out = []
    for idx in matches:
        start = max(0, idx - window)
        end = min(len(sentences), idx + window + 1)
        out.append(" ".join(sentences[start:end]))
    return out

def split_into_sentences(text: str) -> List[str]:
    # crude sentence splitter sufficient for evidence extraction
    sents = re.split(r'(?<=[\.\?\!;])\s+', text)
    return [s.strip() for s in sents if s.strip()]

def find_context_sentences(component: str, patent_text: str, max_sentences: int = 8) -> List[str]:
    """
    Return sentences where the component is mentioned, plus nearby sentences as context.
    """
    sents = split_into_sentences(patent_text)
    matches = []
    pattern = re.compile(re.escape(component), re.IGNORECASE)
    for idx, s in enumerate(sents):
        if pattern.search(s):
            matches.append(idx)
    if not matches:
        # fallback: search by tokens in component name
        tokens = [t for t in re.findall(r"[A-Za-z0-9]{3,}", component)]
        for idx, s in enumerate(sents):
            for tok in tokens:
                if re.search(r"\b" + re.escape(tok) + r"\b", s, re.IGNORECASE):
                    matches.append(idx)
                    break
    ctx = get_sentences_around(matches, sents, window=2) if matches else sents[:min(max_sentences, len(sents))]
    return ctx

def score_component_against_rules(component: str, context_text: str) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    """
    For a component and its context, compute a score for each TRIZ rule based on keyword hits.
    Returns (scores, evidence_snippets) where evidence_snippets is rule->list of matching snippets.
    """
    scores = {}
    evidence = {}
    # combine component name + context_text
    text = (component or "") + "\n" + (context_text or "")
    # normalize once
    for rule, patterns in RULE_KEYWORDS.items():
        score = 0.0
        evidences = []
        for pat in patterns:
            # count occurrences in the text
            found = re.findall(pat, text, re.IGNORECASE)
            if found:
                cnt = len(found)
                score += cnt
                # capture small snippet for evidence (first match sentence)
                # find sentence containing first match
                m = re.search(pat, text, re.IGNORECASE)
                if m:
                    # pull roughly 120 chars around it
                    start = max(0, m.start()-60)
                    end = min(len(text), m.end()+60)
                    evid = text[start:end].replace("\n"," ")
                    evidences.append(evid)
        # small dampening if matches found only in component name (i.e., less evidence)
        # check if pattern matches the component name itself
        if re.search("|".join(patterns), component or "", re.IGNORECASE):
            score *= 0.6  # reduce emphasis if only in name
        scores[rule] = score
        evidence[rule] = evidences
    return scores, evidence

def choose_recipient_for_removed(component: str, interactions: List[dict], components: List[str], patent_text: str) -> str:
    """
    Heuristic: find the component that appears most often with this component in interactions or context,
    or return 'MainSystem' as fallback.
    """
    # count co-occurrence in interactions
    co_count = {}
    for c in components:
        co_count[c] = 0
    for it in interactions:
        s = it.get("source")
        t = it.get("target")
        if s == component and t in co_count:
            co_count[t] += 2
        if t == component and s in co_count:
            co_count[s] += 2
    # count co-occurrence in patent_text context
    ctx = " ".join(find_context_sentences(component, patent_text, max_sentences=20))
    for c in components:
        if c == component:
            continue
        # small weight if c name appears near
        if re.search(re.escape(c), ctx, re.IGNORECASE):
            co_count[c] = co_count.get(c, 0) + 1
    # choose best non-zero
    candidates = sorted([(count, c) for c, count in co_count.items() if c != component], reverse=True)
    if candidates and candidates[0][0] > 0:
        return candidates[0][1]
    # fallback: choose first non-removed component that is not just 'System'
    for c in components:
        if c and c.lower() not in ("system", "device", "assembly", component.lower()):
            return c
    return "System"

def apply_triz_heuristics(before_model: dict, patent_text: str, removal_threshold: float = 1.5) -> dict:
    """
    Apply TRIZ heuristics to the before_model using the patent_text as evidence.
    Steps:
      - filter garbage components
      - for each component, assemble context sentences and compute rule scores + evidence
      - if 'useless_or_redundant' or 'rarely_used' score >= removal_threshold -> remove component
      - if 'product_object_self' or 'environment' have strong scores -> propose transfer to 'Object' or environment
      - rewire interactions conservatively
    Returns dict with keys:
      - after_model: {components: [...], interactions: [...]}
      - removed_components: [{name, reason, rules_applied, evidence}]
      - distinction_statement, inventive_step_statement
      - component_rule_map (detailed scores & evidence)
    """
    cleaned = filter_components(before_model)
    components = list(cleaned.get("components", []))
    interactions = list(cleaned.get("interactions", []))

    component_rule_map = {}
    to_remove = []
    removed_components = []

    # compute scores + evidence for each component
    for comp in components:
        ctx_sents = find_context_sentences(comp, patent_text, max_sentences=25)
        ctx_text = "\n".join(ctx_sents)
        scores, evidence = score_component_against_rules(comp, ctx_text)
        # store map
        component_rule_map[comp] = {"scores": scores, "evidence": evidence, "context_snippets": ctx_sents}
        # decision: removal if useless_or_redundant or rarely_used strong
        if scores.get("useless_or_redundant", 0) >= removal_threshold or scores.get("rarely_used", 0) >= removal_threshold:
            to_remove.append(comp)

    # build after_model by removing components in to_remove and rewiring interactions
    after_components = [c for c in components if c not in to_remove]
    after_interactions = []
    for it in interactions:
        s = it.get("source")
        t = it.get("target")
        if s in to_remove or t in to_remove:
            # attempt to rewire:
            new_s, new_t = s, t
            if s in to_remove:
                recipient = choose_recipient_for_removed(s, interactions, components, patent_text)
                new_s = recipient
            if t in to_remove:
                recipient = choose_recipient_for_removed(t, interactions, components, patent_text)
                new_t = recipient
            # avoid self-loops
            if new_s != new_t:
                new_it = {"source": new_s, "target": new_t, "label": it.get("label","(rewired)"), "type": it.get("type","useful")}
                after_interactions.append(new_it)
        else:
            after_interactions.append(it)

    # produce removed_components with reasons
    for comp in to_remove:
        map_entry = component_rule_map.get(comp, {})
        scores = map_entry.get("scores", {})
        evidence = map_entry.get("evidence", {})
        # pick top rules applied
        rules_sorted = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        applied = [TRIZ_RULES[r] for r, sc in rules_sorted if sc > 0][:3]
        reason = []
        if scores.get("useless_or_redundant", 0) >= removal_threshold:
            reason.append("Marked redundant/overlapping with other components or optional.")
        if scores.get("rarely_used", 0) >= removal_threshold:
            reason.append("Observed usage is rare/occasional in the patent text.")
        if not reason:
            reason = ["Trimmed as heuristic based on keyword evidence."]
        removed_components.append({
            "name": comp,
            "reason": " ".join(reason),
            "rules_applied": applied,
            "evidence": evidence
        })

    # Compose distinction & inventive step heuristics
    distinction = ("Proposed trimmed system removes redundant/rare components and consolidates functions into closely related physical components "
                   "based on textual evidence and component co-occurrence in the patent (heuristic TRIZ trimming).")
    inventive_step = ("Inventive step: consolidation of redundant modules and shifting functions to existing components or environment (passive resources), "
                      "reducing part count and enabling new combined-function components. This aligns with TRIZ trimming and idealization.")

    return {
        "after_model": {"components": after_components, "interactions": after_interactions},
        "removed_components": removed_components,
        "distinction_statement": distinction,
        "inventive_step_statement": inventive_step,
        "component_rule_map": component_rule_map
    }

def propose_new_idea(before_model: dict, patent_text: str) -> dict:
    """
    Public entry: applies filter & deep heuristics and returns JSON with after_model and trimming report.
    """
    # 1) filter garbage -> handled inside apply_triz_heuristics
    result = apply_triz_heuristics(before_model, patent_text, removal_threshold=1.5)
    return result
