#!/usr/bin/env python3
"""Deterministicka validacija JSON tool-call-a.

- izvlaci JSON iz teksta (plain JSON, markdown code fence, okruzen tekst)
- provjerava: tacan tool, obavezni argumenti, tipovi argumenata
- podrzava formate:
    {"name": "...", "arguments": {...}}
    {"name": "...", "arguments": "{...json string...}"}
    {"tool": "...", "args": {...}}
    {"function": {"name": "...", "arguments": "{...}"}}
"""
import json
import re

# Registry: obavezni argumenti i njihovi tipovi (iz gama alata u bs_toolcall).
TOOL_SCHEMAS = {
    "action_tier": {"text": "str"},
    "ask": {"text": "str"},
    "cascade_pick": {"task": "str"},
    "checkpoint": {},
    "deep_research": {"question": "str"},
    "director": {"goal": "str"},
    "doc": {"kind": "str"},
    "find": {"query": "str"},
    "free_api": {"api": "str"},
    "graph_query": {"q": "str"},
    "harness": {"text": "str"},
    "hc": {"machine": "str", "cmd": "str"},
    "inbox_send": {"source": "str", "text": "str"},
    "mail": {"to": "str", "subject": "str"},
    "media": {"action": "str"},
    "ponuda": {"kupac": "str", "stavke": "str"},
    "rag": {"query": "str"},
    "repomap": {},
    "rerank": {"query": "str"},
    "rollback": {},
    "run": {"cmd": "str"},
    "sandbox": {"cmd": "str"},
    "skill_add": {"name": "str", "goal": "str"},
    "skill_find": {"goal": "str"},
    "sql": {"query": "str"},
    "web_ax": {"action": "str"},
}


def _type_ok(value, expected):
    if expected == "str":
        return isinstance(value, str)
    if expected == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "bool":
        return isinstance(value, bool)
    if expected == "list":
        return isinstance(value, list)
    if expected == "dict":
        return isinstance(value, dict)
    if expected == "any":
        return True
    return False


def extract_json(text):
    """Izvuci prvi validan JSON objekat iz teksta. Vraca dict ili None."""
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return None
    s = text.strip()
    if not s:
        return None
    # 1) cijeli tekst je JSON
    try:
        v = json.loads(s)
        if isinstance(v, dict):
            return v
    except Exception:
        pass
    # 2) markdown code fence
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if m:
        try:
            v = json.loads(m.group(1).strip())
            if isinstance(v, dict):
                return v
        except Exception:
            pass
    # 3) balansirani { ... } skeniranje (respect stringova)
    start = None
    depth = 0
    in_str = False
    esc = False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    chunk = s[start:i + 1]
                    try:
                        v = json.loads(chunk)
                        if isinstance(v, dict):
                            return v
                    except Exception:
                        start = None
    return None


def normalize_call(obj):
    """Normalizuj tool-call objekat u {"name": str, "arguments": dict} (ili gresku)."""
    if not isinstance(obj, dict):
        return None, "not_a_dict"
    # unwrap {"tool_call": {...}} ili {"function": {...}}
    if "function" in obj and isinstance(obj["function"], dict) and "name" in obj["function"]:
        obj = obj["function"]
    elif "tool_call" in obj and isinstance(obj["tool_call"], dict):
        obj = obj["tool_call"]
    name = obj.get("name", obj.get("tool"))
    if name is None:
        return None, "missing_tool_name"
    if not isinstance(name, str):
        return None, "tool_name_not_str"
    args = obj.get("arguments", obj.get("args", obj.get("parameters")))
    if args is None:
        args = {}
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except Exception:
            return None, "arguments_not_valid_json"
    if not isinstance(args, dict):
        return None, "arguments_not_object"
    return {"name": name, "arguments": args}, None


def validate_tool_call(call, schemas=None, expected_tool=None, strict_extra=False):
    """Validiraj tool-call. Vraca (ok, errors, normalized_call).

    call: dict ili JSON string (ili tekst koji sadrzi JSON).
    expected_tool: ako je zadan, ime mora biti tacno to.
    """
    schemas = schemas if schemas is not None else TOOL_SCHEMAS
    if not isinstance(call, dict):
        obj = extract_json(call)
        if obj is None:
            return False, ["no_json_found"], None
    else:
        obj = call
    norm, err = normalize_call(obj)
    if err:
        return False, [err], None
    name = norm["name"]
    args = norm["arguments"]
    errors = []
    if expected_tool is not None and name != expected_tool:
        errors.append(f"wrong_tool:{name}!={expected_tool}")
    if name not in schemas:
        errors.append(f"unknown_tool:{name}")
        return False, errors, norm
    req = schemas[name]
    for key, typ in req.items():
        if key not in args:
            errors.append(f"missing_arg:{key}")
        elif not _type_ok(args[key], typ):
            errors.append(f"wrong_type:{key}:expected_{typ}:got_{type(args[key]).__name__}")
    if strict_extra:
        for key in args:
            if key not in req:
                errors.append(f"extra_arg:{key}")
    return (len(errors) == 0), errors, norm


def parse_and_validate_text(text, schemas=None, expected_tool=None):
    """Izvuci JSON iz teksta i validiraj tool-call."""
    obj = extract_json(text)
    if obj is None:
        return False, ["no_json_found"], None
    return validate_tool_call(obj, schemas=schemas, expected_tool=expected_tool)
