"""Plugin system.

A plugin is a Python module exposing:
    PLUGIN = {"name": str, "label": str, "description": str, "roles": [..] | None, "external": bool, "hitl": bool}
    def make_tools(env: ToolEnv) -> list[BaseTool]

Sources, in load order:
  1. built-in plugins in this package (timetable, knowledge, scenario, changes, external)
  2. custom plugin files dropped into <project>/plugins/*.py   (admins add/remove files, then press Reload)
  3. declarative HTTP plugins created from the Developer settings page (no code): one GET tool on an
     allow-listed host, JSON response truncated. Stored in the app DB, so they can be added/removed live.

Which tools reach the model = installed  ∩  allowed by the admin  ∩  enabled by the user  ∩  permitted for the
user's role.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import create_model

ROOT = Path(__file__).resolve().parents[2]
CUSTOM_DIR = ROOT / "plugins"
BUILTIN = ["timetable_tools", "knowledge_tools", "scenario_tools", "change_tools", "external_tools"]
DEFAULT_HTTP_ALLOWLIST = ["www.gov.uk", "api.open-meteo.com"]


@dataclass
class ToolEnv:
    ctx: object            # AppContext
    user: dict             # {"username", "role", "profile", ...}
    thread_id: str
    llm_call: object       # prompt, purpose -> text (usage-tracked)


@dataclass
class Plugin:
    name: str
    label: str
    description: str
    make_tools: object
    roles: list | None = None
    external: bool = False
    hitl: bool = False
    origin: str = "built-in"
    tool_names: list = field(default_factory=list)


_CACHE: dict[str, tuple[float, object]] = {}


def http_get_json(url: str, allowlist: list[str], ttl: int = 1800, timeout: int = 10):
    """GET a JSON document from an allow-listed https host, with a small in-process cache."""
    host = urllib.parse.urlparse(url).hostname or ""
    if urllib.parse.urlparse(url).scheme != "https" or host not in allowlist:
        raise PermissionError(f"host {host!r} is not on the allow-list")
    hit = _CACHE.get(url)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    req = urllib.request.Request(url, headers={"User-Agent": "rgu-timetable-assistant/1.0"})
    with _NO_REDIRECTS.open(req, timeout=timeout) as r:  # a redirect could leave the allow-listed host
        data = json.loads(r.read(2_000_000).decode())
    if len(_CACHE) > 256:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[url] = (time.time(), data)
    return data


class _RefuseRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise PermissionError(f"redirect to {newurl} refused (only allow-listed hosts may be called)")


_NO_REDIRECTS = urllib.request.build_opener(_RefuseRedirect)


def _load_module_plugin(mod, origin: str) -> Plugin:
    meta = mod.PLUGIN
    # Fail closed: a custom plugin that does not declare its roles is admin-only until it says otherwise.
    roles = meta["roles"] if "roles" in meta else (None if origin == "built-in" else ["admin"])
    return Plugin(meta["name"], meta.get("label", meta["name"]), meta.get("description", ""), mod.make_tools,
                  roles, meta.get("external", False), meta.get("hitl", False), origin,
                  meta.get("tools", []))


def _http_plugin(spec: dict) -> Plugin:
    """Declarative plugin: {"name","description","url","params":{"p": "description"},"roles":[...]}"""
    def make_tools(env: ToolEnv):
        params = spec.get("params", {}) or {}
        Args = create_model(f"{spec['name']}_args", **{p: (str, ...) for p in params})
        allow = env.ctx.db.get_setting("http_allowlist", DEFAULT_HTTP_ALLOWLIST)

        def run(**kw):
            url = spec["url"].format(**{k: urllib.parse.quote(str(v), safe="") for k, v in kw.items()})
            try:
                return json.dumps(http_get_json(url, allow))[:4000]
            except Exception as e:  # returned to the model as the tool result
                return f"Request failed: {e}"
        desc = spec["description"] + (" Parameters: " + "; ".join(f"{k}: {v}" for k, v in params.items())
                                      if params else "")
        return [StructuredTool.from_function(run, name=spec["name"], description=desc, args_schema=Args)]
    return Plugin(f"http:{spec['name']}", spec.get("label", spec["name"]), spec["description"], make_tools,
                  spec.get("roles") or ["admin"], True, False, "declarative HTTP", [spec["name"]])


_DISCOVERED: dict = {}


def discover(db=None) -> dict[str, Plugin]:
    """Cached: custom plugin files are only re-executed when a file in plugins/ or the HTTP specs change."""
    files = tuple((f.name, f.stat().st_mtime) for f in sorted(CUSTOM_DIR.glob("*.py"))) if CUSTOM_DIR.exists() else ()
    key = (files, json.dumps(db.get_setting("http_plugins", []) if db is not None else None, sort_keys=True))
    if key not in _DISCOVERED:
        _DISCOVERED.clear()
        _DISCOVERED[key] = _discover(db)
    return _DISCOVERED[key]


def _discover(db=None) -> dict[str, Plugin]:
    plugins: dict[str, Plugin] = {}
    for name in BUILTIN:
        mod = importlib.import_module(f"{__name__}.{name}")
        p = _load_module_plugin(mod, "built-in")
        plugins[p.name] = p
    if CUSTOM_DIR.exists():
        for f in sorted(CUSTOM_DIR.glob("*.py")):
            if f.name.startswith("_"):
                continue
            spec = importlib.util.spec_from_file_location(f"custom_plugin_{f.stem}", f)
            mod = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(mod)
                p = _load_module_plugin(mod, f"plugins/{f.name}")
                plugins[p.name] = p
            except Exception as e:  # a broken custom plugin must not take the app down
                plugins[f"broken:{f.stem}"] = Plugin(f"broken:{f.stem}", f.stem, f"Failed to load: {e}",
                                                     lambda env: [], origin=f"plugins/{f.name}")
    if db is not None:
        for spec in db.get_setting("http_plugins", []) or []:
            p = _http_plugin(spec)
            plugins[p.name] = p
    return plugins


def tools_for(plugins: dict[str, Plugin], env: ToolEnv, allowed: list | None, enabled: list | None):
    """Instantiate the tools this user may use. Returns (tools, hitl_tool_names)."""
    role = env.user.get("role", "student")
    tools: list[BaseTool] = []
    hitl: set[str] = set()
    for p in plugins.values():
        if p.roles and role not in p.roles and role != "admin":
            continue
        for t in p.make_tools(env):
            # allowed=None means "all built-in tools"; custom and HTTP tools must be allowed explicitly
            if (allowed is None and p.origin != "built-in") or (allowed is not None and t.name not in allowed):
                continue
            if enabled is not None and t.name not in enabled:
                continue
            tools.append(t)
            if p.hitl:
                hitl.add(t.name)
    return tools, hitl


def catalogue(plugins: dict[str, Plugin], env: ToolEnv) -> list[dict]:
    """All tools with their plugin metadata (for the settings UIs), ignoring enable/allow filters."""
    rows = []
    for p in plugins.values():
        try:
            ts = p.make_tools(env)
        except Exception as e:
            ts = []
            rows.append({"plugin": p.name, "tool": "-", "description": f"error: {e}", "origin": p.origin})
        for t in ts:
            rows.append({"plugin": p.name, "label": p.label, "tool": t.name, "description": t.description.split("\n")[0],
                         "roles": ", ".join(p.roles) if p.roles else "everyone", "external": p.external,
                         "needs_approval": p.hitl, "origin": p.origin})
    return rows
