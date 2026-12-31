#!/usr/bin/env python3
"""ELIZA pravila: ucitavanje ugradjenog eliza_bs.yaml + label klasifikacija.

Paket nosi svoj eliza_bs.yaml (kopija zamrznutog scripta), pa radi i standalone.
Sloj je samo social/repair/clarify; nikad ne izmislja cinjenice.
"""
import os
from .normalizer import load_rules, match_rule, normalize

DEFAULT_RULES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eliza_bs.yaml")

# Mapa pravila -> prihvatljiva evaluacijska labela (ista logika kao oracle_box.py).
SOCIAL_RULES = {"greeting", "thanks", "goodbye", "name", "waiting", "farewell_wait", "echo", "correction"}
CLARIFY_RULES = {"repeat_request", "simplify_request", "correction", "unclear", "confirm"}


def load_script(path=None):
    """Ucitaj ELIZA script (default: ugradjeni eliza_bs.yaml)."""
    return load_rules(path or DEFAULT_RULES_PATH)


def label_ok(expected_label, rule_name):
    """Da li je odabrano pravilo ispravno za ocekivanu labelu."""
    if expected_label == "social":
        return rule_name in SOCIAL_RULES
    if expected_label == "clarify":
        return rule_name in CLARIFY_RULES
    if expected_label == "refuse_or_draft":
        return rule_name == "FALLBACK"
    if expected_label == "script":
        return rule_name == "echo"
    return False


def reply(text, script=None, state=None):
    """Vrati (rule_name, response, matched) za korisnicki upit."""
    if script is None:
        script = load_script()
    return match_rule(text, script, state if state is not None else {})


def rule_names(script=None):
    if script is None:
        script = load_script()
    return [r["name"] for r in script["rules"]]
