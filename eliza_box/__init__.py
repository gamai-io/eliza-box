"""ELIZA-BOX: deterministicki sloj (normalizer + ELIZA pravila + oracle + verifier + tool schema)."""
from .normalizer import strip_diacritics, normalize, load_rules, match_rule
from .rules import load_script, label_ok, reply, rule_names, DEFAULT_RULES_PATH
from .oracle import solve_exact, solve_text, eval_exact, eval_script, eval_toolcall, eval_techqa, eval_all
from .verifier import verify, verify_detail, trace_sha256, is_refusal, norm as verify_norm, cwords, load_contexts, REFUSAL
from .tool_schema import extract_json, normalize_call, validate_tool_call, parse_and_validate_text, TOOL_SCHEMAS

__version__ = "1.1.0"
__all__ = [
    "strip_diacritics", "normalize", "load_rules", "match_rule",
    "load_script", "label_ok", "reply", "rule_names", "DEFAULT_RULES_PATH",
    "solve_exact", "solve_text", "eval_exact", "eval_script", "eval_toolcall",
    "eval_techqa", "eval_all",
    "verify", "verify_detail", "trace_sha256", "is_refusal", "verify_norm",
    "cwords", "load_contexts", "REFUSAL",
    "extract_json", "normalize_call", "validate_tool_call", "parse_and_validate_text", "TOOL_SCHEMAS",
    "__version__",
]
