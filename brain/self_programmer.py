"""Self-Programming Module (SPM) for Cortex.

Gives Cortex the ability described in the README:

1. Recognition  - an AST-based index of every function under ``Function/``
   (the "function-indexing system"), plus a store of intents learned from
   previously generated functions.
2. Interpretation - unmatched user requests are sent to the LLM, which
   decides whether the request needs a new program/function or is just
   conversation.
3. Generation   - the LLM emits Python source, which is syntax-checked,
   written to ``Function/Generated/``, indexed, and made callable.
4. Execution    - generated functions are invoked with the raw user
   request, following the same ``fn(user)`` convention as the built-in
   automation modules.

Generated functions persist across restarts via
``DataBase/generated_functions.json``.
"""

import ast
import importlib
import inspect
import json
import re
from pathlib import Path

import paths
from voice.speak import speak

GENERATED_DIR = paths.ROOT / "tools" / "generated"
GENERATED_DIR.mkdir(exist_ok=True)

GENERATED_INTENTS_PATH = paths.DATA_DIR / "generated_functions.json"
FUNCTION_INDEX_PATH = paths.DATA_DIR / "function_index.json"

_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


# ---------------------------------------------------------------------------
# Function index (the "advanced function-indexing system")
# ---------------------------------------------------------------------------

def scan_function_index():
    """AST-scan ``tools/`` for top-level functions and persist the index."""
    index = {}
    for py_file in sorted(paths.ROOT.glob("tools/**/*.py")):
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        module = ".".join(py_file.relative_to(paths.ROOT).with_suffix("").parts)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                index[f"{module}.{node.name}"] = {
                    "module": module,
                    "function": node.name,
                    "doc": ast.get_docstring(node) or "",
                    "args": [a.arg for a in node.args.args],
                }
    FUNCTION_INDEX_PATH.write_text(json.dumps(index, indent=2), encoding="utf-8")
    try:
        _INDEX_CACHE["mtime"] = FUNCTION_INDEX_PATH.stat().st_mtime
        _INDEX_CACHE["data"] = index
    except OSError:
        pass
    return index


_INDEX_CACHE = {"mtime": None, "data": None}
_GEN_CACHE = {"mtime": None, "data": None}


def load_function_index():
    """Cached by file mtime — read on every unmatched user message."""
    try:
        mtime = FUNCTION_INDEX_PATH.stat().st_mtime
    except OSError:
        mtime = None
    if (_INDEX_CACHE["data"] is not None
            and _INDEX_CACHE["mtime"] == mtime):
        return _INDEX_CACHE["data"]
    data = None
    if FUNCTION_INDEX_PATH.exists():
        try:
            data = json.loads(
                FUNCTION_INDEX_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    if data is None:
        data = scan_function_index()
    _INDEX_CACHE["mtime"] = mtime
    _INDEX_CACHE["data"] = data
    return data


def _index_summary(max_entries=40):
    """Compact listing of known functions for the LLM prompt."""
    index = load_function_index()
    lines = []
    for qualified, entry in list(index.items())[:max_entries]:
        doc = entry["doc"].split("\n")[0][:80] if entry["doc"] else ""
        lines.append(f"- {qualified}({', '.join(entry['args'])}): {doc}")
    return "\n".join(lines) or "(none)"


# ---------------------------------------------------------------------------
# Generated-function intent store
# ---------------------------------------------------------------------------

def load_generated_intents():
    """Load intents learned from previously generated functions.

    Cached by file mtime — matched against every unmatched message.
    """
    try:
        mtime = GENERATED_INTENTS_PATH.stat().st_mtime
    except OSError:
        mtime = None
    if (_GEN_CACHE["data"] is not None
            and _GEN_CACHE["mtime"] == mtime):
        return _GEN_CACHE["data"]
    data = {}
    if GENERATED_INTENTS_PATH.exists():
        try:
            data = json.loads(
                GENERATED_INTENTS_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    _GEN_CACHE["mtime"] = mtime
    _GEN_CACHE["data"] = data
    return data


def _save_generated_intents(data):
    GENERATED_INTENTS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _GEN_CACHE["data"] = None  # force reload even on coarse mtimes


def register_generated_function(tag, module, function, patterns, description):
    data = load_generated_intents()
    data[tag] = {
        "module": module,
        "function": function,
        "patterns": [p.lower() for p in patterns],
        "description": description,
    }
    _save_generated_intents(data)


def _match_generated_intent(user_input):
    for tag, entry in load_generated_intents().items():
        for pattern in entry.get("patterns", []):
            if not pattern:
                continue
            # Word-boundary match — "test" won't fire inside "testing",
            # and patterns match as whole phrases, not raw substrings.
            if re.search(rf"(?<!\w){re.escape(pattern)}(?!\w)",
                         user_input):
                return tag, entry
    return None, None


# ---------------------------------------------------------------------------
# LLM access
# ---------------------------------------------------------------------------

def _llm_invoke(prompt):
    """Send a prompt to the configured LLM backend (see Nervous_sys.llm)."""
    from brain import llm
    return llm.invoke(prompt)


def _extract_json(raw):
    """Pull the first JSON object out of an LLM response."""
    text = raw.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# Code generation
# ---------------------------------------------------------------------------

def _build_prompt(user_input):
    from brain import conversation
    from brain.user_profile import profile_context

    context = profile_context() + "\n\n" + conversation.load_previous_conversations()[-800:]
    index = _index_summary()
    return f"""You are the Self-Programming Module of Cortex, a personal
assistant that automates a Windows PC (files, media, web, email, camera).

Functions that already exist:
{index}

Recent conversation context:
{context or '(none)'}

User request: {user_input}

Decide what to do and reply with ONLY a JSON object (no markdown,
no commentary):

If the request needs a program/automation function that does NOT already
exist above, reply:
{{"action": "function", "function_name": "snake_case_name",
  "description": "one line describing what it does",
  "triggers": ["exact user phrase", "another phrase"],
  "code": "<complete python module source>"}}

Rules for "code":
- Define exactly ONE top-level function named function_name.
- The function MUST take one parameter named `user` containing the raw
  user request string.
- `import` statements are allowed at the top.
- Use print() or `from voice.speak import speak` for output.
- Do NOT call input() unless the task truly needs follow-up data.
- Keep it short and robust; handle errors gracefully.
- "triggers" are short lowercase phrases a user might say to invoke it.

If the request is conversation, chit-chat, or a question, reply:
{{"action": "chat", "response": "<answer in under 30 words>"}}

JSON:"""


def _extract_function_def(code):
    """Return the name of the first top-level function in ``code``, or None."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node.name
    return None


def _handle_function_action(action, user_input):
    """Validate, write, register and run a generated function.

    Returns a reply string, or None if the generated code was unusable.
    """
    code = action.get("code", "")
    if not isinstance(code, str) or not code.strip():
        print("[SPM] Generated response had no code.")
        return None

    func_name = _extract_function_def(code)
    if not func_name or not _IDENT_RE.match(func_name):
        print("[SPM] Generated code has no valid function definition.")
        return None

    # Module name: prefer the LLM's declared function_name when it's a
    # valid identifier; fall back to the actual def name. The def name
    # is what gets called — the module name is just the file/import name.
    requested = str(action.get("function_name") or "")
    module_name = (requested if _IDENT_RE.match(requested)
                   else func_name)
    file_path = GENERATED_DIR / f"{module_name}.py"
    if file_path.exists():
        print(f"[SPM] Module '{module_name}' already exists; not overwriting.")
        return None
    header = (
        '"""Auto-generated by Cortex Self-Programming Module.\n\n'
        f"Request: {user_input}\n"
        f'Description: {action.get("description", "")}"""\n\n'
    )
    try:
        file_path.write_text(header + code, encoding="utf-8")
        compile(code, str(file_path), "exec")  # belt-and-suspenders syntax check
    except (SyntaxError, OSError) as e:
        print(f"[SPM] Generated code failed validation: {e}")
        return None

    # Register its trigger phrases so future similar requests match directly
    module_dotted = f"tools.generated.{module_name}"
    triggers = action.get("triggers") or [user_input]
    if isinstance(triggers, str):
        triggers = [triggers]
    register_generated_function(
        tag=func_name,
        module=module_dotted,
        function=func_name,
        patterns=triggers,
        description=str(action.get("description", "")),
    )

    # Refresh indexes so the new function is known immediately
    scan_function_index()

    print(f"[SPM] Generated new function '{func_name}' -> {file_path}")
    description = str(action.get("description", func_name))
    speak(f"I learned a new function: {description}")
    return _execute_function(module_dotted, func_name, user_input) or description


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def _execute_function(module_dotted, func_name, user_input):
    """Import and run a generated function; return its result (or None)."""
    importlib.invalidate_caches()
    module = importlib.import_module(module_dotted)
    fn = getattr(module, func_name)

    params = inspect.signature(fn).parameters
    if "user" in params:
        result = fn(user=user_input)
    elif params:
        result = fn(user_input)
    else:
        result = fn()

    if result:
        speak(str(result))
    return result


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def try_handle(user_input):
    """Attempt to handle ``user_input`` via SPM.

    Returns a reply string if the request was handled (a generated
    function matched or was created, or a chat response was produced).
    Returns None if the LLM is unavailable or produced nothing usable,
    so the caller can fall back to the normal conversation path.
    """
    user_input = user_input.strip().lower()
    if not user_input:
        return None

    # 1. Does a previously generated function match?
    tag, entry = _match_generated_intent(user_input)
    if entry:
        print(f"[SPM] Matched generated function '{tag}'")
        try:
            result = _execute_function(entry["module"], entry["function"], user_input)
            return str(result) if result else str(entry.get("description") or f"Ran '{tag}'.")
        except Exception as e:
            print(f"[SPM] Generated function '{tag}' failed: {e}")
            return f"The '{tag}' function failed: {e}"

    # 2. Ask the LLM whether this needs a new function or is just chat
    try:
        raw = _llm_invoke(_build_prompt(user_input))
    except Exception as e:
        print(f"[SPM] LLM unavailable: {e}")
        return None

    action = _extract_json(raw)
    if not action:
        print("[SPM] Could not parse LLM response.")
        return None

    kind = action.get("action")
    if kind == "chat":
        response = str(action.get("response", "")).strip()
        if response:
            print(f"Cortex: {speak(response)}")
            from brain import conversation
            conversation.save_conversation(user_input, response)
            return response
        return None

    if kind == "function":
        return _handle_function_action(action, user_input)

    return None
