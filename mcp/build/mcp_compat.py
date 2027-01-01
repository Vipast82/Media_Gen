"""
What MCP clients see and send: make media-gen easy for local chat models (Foundry Router, AnythingLLM, Open WebUI,
Cline / Kilo) without changing any tool's name, parameters or result text.

Listing (tools/list), done once at startup:
  * each tool's long help is split: the parameter lines ("prompt: ...") move into that parameter's "description"
    in the JSON schema, where every client and model looks for them; the tool description keeps the summary
  * the notes repeated on nearly every tool (remote server, media inputs) become one short footer line
  * schemas are flattened: no "title" on every field, Optional[x] is plain x instead of anyOf [x, null]
    (small models and some clients handle anyOf badly) and null defaults are dropped
  * MCP annotations (read-only / destructive) so clients can auto-approve the safe tools
  The console keeps the full original help and schema (FULL_DOCS / FULL_SCHEMAS) for its forms.

Calls (tools/call):
  * arguments are loosened before validation: "", "null", "none", "auto", "default" for an optional field mean
    "leave it out"; "true"/"false" strings become booleans, "32" or 32.0 become 32, a JSON string becomes the
    list/object it spells, enum values match without regard to case, and {"args": {...}} wrappers are unwrapped
  * a client prefix on the tool name (Media_Gen-generate_image, media_gen__generate_image) is ignored
  * validation errors come back as one short line per field ("seed: must be a whole number") instead of
    pydantic's report, and an unknown tool name suggests the closest real one
HTTP:
  * /mcp/ works like /mcp (no 307 a client may not follow), and a POST without the Accept header the spec asks
    for still gets an answer.
"""
from __future__ import annotations

import copy
import difflib
import os
import sys
import json
import re
from typing import Any

# 5.74.0: all 84 tools are about 56,000 tokens in the model's memory before the user has typed a word. Groups a chat does not
# need can be switched off in Settings. The tools stay callable by name, and the console always shows them all. The tools for jobs,
# files and the server's state are in no group: they are always listed.
CHAT_TOOLS_FILMS = os.environ.get("CHAT_TOOLS_FILMS", "1")
CHAT_TOOLS_PICTURES = os.environ.get("CHAT_TOOLS_PICTURES", "1")
CHAT_TOOLS_VIDEO = os.environ.get("CHAT_TOOLS_VIDEO", "1")
CHAT_TOOLS_VOICE = os.environ.get("CHAT_TOOLS_VOICE", "1")
CHAT_TOOLS_MUSIC = os.environ.get("CHAT_TOOLS_MUSIC", "1")
CHAT_TOOLS_SONGS = os.environ.get("CHAT_TOOLS_SONGS", "1")
CHAT_TOOLS_GAME = os.environ.get("CHAT_TOOLS_GAME", "1")
CHAT_TOOLS_MODELS3D = os.environ.get("CHAT_TOOLS_MODELS3D", "1")
CHAT_TOOLS_PRINT = os.environ.get("CHAT_TOOLS_PRINT", "1")
CHAT_TOOLS_READ = os.environ.get("CHAT_TOOLS_READ", "1")
CHAT_GROUPS = {
    "FILMS": ("create_explainer_video create_tutorial_video create_presenter_video create_short_film "
              "create_parody_music_video create_music_video create_clone_music_video create_comic").split(),
    "PICTURES": ("generate_image edit_image relight_image paint_image make_graphic remove_background segment_image "
                 "split_image_layers upscale_image image_to_svg check_text").split(),
    "VIDEO": ("generate_video generate_singing_video generate_dance_video edit_video retake_video "
              "remove_object_from_video remove_video_background add_captions reformat_video stitch_videos "
              "add_audio_to_video interpolate_video upscale_video dub_video").split(),
    "VOICE": ("generate_speech generate_dialogue create_podcast convert_voice register_voice list_voices").split(),
    "MUSIC": ("generate_music generate_song_personal repaint_music generate_bgm generate_sfx generate_foley").split(),
    "SONGS": ("separate_stems isolate_voice find_beats analyze_song generate_parody_song make_duet_song").split(),
    "GAME": ("generate_texture generate_icon_set generate_sprite_sheet create_character_sheet").split(),
    "MODELS3D": ("generate_3d_model create_3d_assembly repaint_3d_model check_3d_model preview_3d_model "
                 "convert_3d_model rig_3d_model build_vehicle animate_3d_model").split(),
    "PRINT": ("create_3d_print edit_3d_print check_3d_print get_3d_print_guide set_3d_print_filaments "
              "suggest_3d_print_colors").split(),
    "READ": ("transcribe_media media_info review_playthrough list_recordings").split(),
}


def unlisted() -> set:
    """Tools of the groups that are switched off for chat."""
    return {t for k, names in CHAT_GROUPS.items() if str(globals()["CHAT_TOOLS_" + k]).strip().lower() in ("0", "off", "false", "no") for t in names}


FULL_DOCS: dict[str, str] = {}
FULL_SCHEMAS: dict[str, dict] = {}

# "name: help", "a, b: help", "a / b: help", "lyrics (parody): help", at a line start or after a sentence end
_SEG_RE = re.compile(r"(?:^|(?<=[.;] ))([a-z_]+(?:\s*[,/]\s*[a-z_]+)*)(?:\s*\([^)]*\))?:\s+")
# parameters whose help isn't written as "name: ..." in the tool text
EXTRA_HELP = {
    "name": "optional file name.",
    "seed": "optional.",
    "library": '"game" = assets for the Animal Uprising game, "personal" = anything else.',
    "style_strength": "0.3-1.5 (default 1.0): how strongly style_reference is copied.",
    "image": "one image reference.",
    "reverb": "light room reverb on the new vocal (default true).",
    "voice_has_music": "true if the voice clip has music under the voice (it is separated first).",
    "language": "language of the sung words.",
}
# per tool, for parameters the text above doesn't cover well
TOOL_HELP = {
    # 5.52 quality system
    ("generate_image", "quality_level"): "best (the console default): 4 takes, the vision judge keeps the best; standard or fast: one take.",
    ("edit_image", "quality_level"): "best (the console default): 3 takes, the vision judge keeps the truest to the instruction; standard or fast: one.",
    ("generate_video", "quality_level"): "best (the console default): image to video runs LTX-2.5 DFR (3 passes, 48 fps, one take, 12-15 min per 5 s) when installed, else 2 takes judged; standard or fast: one take.",
    ("create_character_sheet", "quality_level"): "best (the console default): 2 takes per view, the judge keeps the one truest to the character; standard or fast: one.",
    ("register_voice", "name"): 'the voice\'s name; later tools use it as voice="<name>".',
    ("generate_video", "audio"): "a song or speech the person in image sings/speaks (performance / lip-sync; needs image).",
    ("generate_video", "audio_start_seconds"): "where in the audio the clip starts (default 0).",
    ("stitch_videos", "transition_seconds"): "crossfade length in seconds (default 0.5).",
    ("stitch_videos", "audio_volume"): "0-2, soundtrack volume (default 1).",
    ("stitch_videos", "audio_start_seconds"): "skip this far into the soundtrack (default 0).",
    ("generate_parody_song", "steps"): "8-64 (default 32): more steps are slower and a little cleaner.",
    ("generate_parody_song", "cfg"): "1-6 (default 3): how closely the voice clip is followed.",
    # 5.51 options review: parameters that reached clients with no help at all
    ("media_check_job", "wait_seconds"): "0-45 (default 0): wait up to this long for the job to finish before "
                                         "answering (one call instead of several when a job is nearly done).",
    ("generate_3d_model", "qa_votes"): "(default false) the finished-model check asks twice with other groupings of "
                                       "views and keeps only problems seen both times (slower, fewer false alarms).",
    ("generate_3d_model", "anchor_image"): "a three-quarter picture to build the shape from, used as given (not "
                                           "redrawn); the other views still guide the build.",
    ("check_3d_model", "expected_legs"): "the real leg count, checked against the legs that reach the ground.",
    ("check_3d_model", "expected_parts"): 'what the model must have, e.g. {"tails": 1, "horns": 2, "wings": 0}.',
    ("check_3d_model", "other_ground_contacts"): "parts that touch the ground but aren't legs (a tail tip, wing tips, a "
                                                 "cape hem); never counted as legs.",
    ("check_3d_model", "qa_votes"): "(default false) ask the vision check twice and keep only problems seen both times.",
}
_BLANK = {"", "null", "none", "nil", "undefined", "auto", "automatic", "default", "n/a", "na"}
_TRUE = {"true", "yes", "on", "1", "y"}
_FALSE = {"false", "no", "off", "0", "n"}
_WRAPPERS = ("args", "arguments", "params", "parameters", "input", "kwargs", "tool_input")
READ_ONLY = {"media_check_job", "media_list_jobs", "list_voices", "check_text", "search_library", "list_assets",
             "media_status", "list_recordings"}
KEEP_BLANK = {("create_comic", "title")}     # "" means "none" here, not "left out"
ENUM_ALIASES = {("stitch_videos", "transition"): {"fade": "crossfade", "dissolve": "crossfade", "none": "cut"}}
NO_JOB = READ_ONLY | {"media_cancel_job", "register_voice"}
DESTRUCTIVE = {"media_cancel_job"}


# ------------------------------------------------------------------ listing
def split_doc(desc: str, params: dict, drop_starts: tuple[str, ...]) -> tuple[str, dict[str, str]]:
    """(summary text, {param: help}) from a description written as intro paragraphs + "param: help" lines
    (continuation lines indented). Lines starting with one of drop_starts are left out."""
    intro: list[str] = []
    helps: dict[str, str] = {}
    cur: list[str] | None = None
    open_sentence = False             # the last help text didn't end a sentence: the next line continues it

    def add(keys, text):
        for k in keys:
            helps[k] = (helps.get(k, "") + " " + text).strip()

    for raw in (desc or "").split("\n"):
        s = raw.strip()
        if drop_starts and s.startswith(drop_starts):
            cur = None
            continue
        if not s:
            cur = None
            intro.append("")
            continue
        indented = raw.startswith(" ")
        starts = []
        for m in _SEG_RE.finditer(s):
            keys = [k.strip() for k in re.split(r"[,/]", m.group(1))]
            if all(k in params for k in keys) and not (indented and m.start() == 0 and cur is None):
                starts.append((m.start(), m.end(), keys))
        head = s[: starts[0][0]].strip() if starts else s
        if head:
            # a parameter's help runs on over indented lines, an unfinished sentence, or a line that starts in lower
            # case (5.45.2: such unindented lines used to cut the help off and land in the tool's description)
            if cur and (indented or open_sentence or head[:1].islower() or head[:1] in "\"'(["):
                add(cur, head)
            else:
                cur = None
                intro.append(raw.rstrip() if not starts else head)
        for i, (_a, b, keys) in enumerate(starts):
            end = starts[i + 1][0] if i + 1 < len(starts) else len(s)
            add(keys, s[b:end].strip())
            cur = keys
        open_sentence = bool(cur) and not s.endswith((".", ")", '"', "!", "?"))
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(intro)).strip()
    return text, helps


def flat_schema(s: Any, props: bool = False) -> Any:
    """props=True: s is a "properties" map, whose keys are parameter names (a parameter may be called "title")."""
    if isinstance(s, dict):
        s = {k: flat_schema(v, k == "properties" and not props) for k, v in s.items() if props or k != "title"}
        if "anyOf" in s:
            alts = [a for a in s["anyOf"] if a.get("type") != "null"]
            if len(alts) == 1:
                rest = {k: v for k, v in s.items() if k != "anyOf"}
                s = {**alts[0], **rest}
        if "default" in s and s["default"] is None:
            del s["default"]
        return s
    if isinstance(s, list):
        return [flat_schema(v) for v in s]
    return s


def _base(prop: dict) -> dict:
    """The non-null alternative of an Optional field (original schema)."""
    if "anyOf" in prop:
        alts = [a for a in prop["anyOf"] if a.get("type") != "null"]
        if len(alts) == 1:
            return {**alts[0], **{k: v for k, v in prop.items() if k != "anyOf"}}
    return prop


_ACRONYMS = {"bgm": "BGM", "sfx": "SFX", "3d": "3D", "svg": "SVG", "mcp": "MCP"}


def _title(name: str) -> str:
    """'generate_bgm' -> 'Generate BGM', 'check_3d_model' -> 'Check 3D model' (the name clients show)"""
    words = [_ACRONYMS.get(w, w) for w in name.split("_")]
    words[0] = words[0][:1].upper() + words[0][1:]
    return " ".join(words)


def tidy(S) -> None:
    from mcp.types import ToolAnnotations
    mcp = S.mcp
    # every queued job's own answer says "job_id ... call media_check_job later", and the server instructions explain
    # media references in full, so each tool only carries a short reminder (saves ~1k tokens in the listing)
    job_footer = "Queues a job (media_check_job for the result)."
    media_footer = "Media inputs: a job_id ('id#1' = 2nd file), upload:... or a URL."
    drop = (S.REMOTE_NOTE[:24], S.MEDIA_NOTE[:24])
    for tool in mcp._tool_manager.list_tools():
        desc = tool.description or ""
        FULL_DOCS[tool.name] = desc
        FULL_SCHEMAS[tool.name] = copy.deepcopy(tool.parameters)
        schema = flat_schema(tool.parameters)
        props = schema.get("properties", {})
        text, helps = split_doc(desc, props, drop)
        for k, h in helps.items():
            props[k]["description"] = h
        required = set(schema.get("required", []))
        for k, p in props.items():
            if (tool.name, k) in TOOL_HELP:
                p["description"] = TOOL_HELP[(tool.name, k)]
            elif not p.get("description") and k in EXTRA_HELP and k not in required:
                p["description"] = EXTRA_HELP[k]
        footer = []
        if tool.name not in NO_JOB:
            footer.append(job_footer)
        if S.MEDIA_NOTE[:24] in desc:
            footer.append(media_footer)
        tool.description = text + ("\n\n" + " ".join(footer) if footer else "")
        tool.parameters = schema
        # the console's forms: original (Optional = anyOf) schema, with the per-field help added
        for k, p in FULL_SCHEMAS[tool.name].get("properties", {}).items():
            if props.get(k, {}).get("description"):
                p["description"] = props[k]["description"]
        tool.annotations = ToolAnnotations(
            title=_title(tool.name),
            readOnlyHint=tool.name in READ_ONLY,
            destructiveHint=tool.name in DESTRUCTIVE,
            idempotentHint=tool.name in READ_ONLY or tool.name in DESTRUCTIVE,
            openWorldHint=False,
        )


# ------------------------------------------------------------------ calls
def loosen(name: str, args: Any) -> Any:
    schema = FULL_SCHEMAS.get(name)
    if not isinstance(args, dict) or not schema:
        return args
    props = schema.get("properties", {})
    required = set(schema.get("required", []))
    if len(args) == 1:
        (k, v), = args.items()
        if k not in props and k in _WRAPPERS:
            if isinstance(v, str):
                try:
                    v = json.loads(v)
                except ValueError:
                    pass
            if isinstance(v, dict):
                args = v
    out: dict = {}
    from mcp.server.fastmcp.exceptions import ToolError
    unknown = [k for k in args if k not in props and k != "project"]
    for k in unknown:                          # a misspelt name used to be dropped and the job ran on its default
        close = [c for c in difflib.get_close_matches(k, list(props), n=1, cutoff=0.6) if c not in args]
        alias = next((c for c in props if c.startswith(k + "_") and c not in args), None)     # duration -> duration_seconds
        hint = close[0] if close else alias
        if hint:
            raise ToolError(f"{name}: there is no argument '{k}'. Did you mean '{hint}'? Nothing was queued.")
    if unknown:
        # 5.63.0: a name with no near match was kept, ignored by the tool, and the job ran on its defaults while
        # the reply said "queued" (generate_video(steps=40, upscale=true)). Refused by name, like the near misses.
        raise ToolError(f"{name}: there is no argument " + ", ".join(f"'{k}'" for k in unknown[:6])
                        + f". Its arguments are: {', '.join(props)}."
                        + ("" if name in NO_JOB else " Nothing was queued."))
    for k, v in args.items():
        p = _base(props.get(k) or {})
        if k not in props:
            out[k] = v                         # pydantic ignores it; kept so nothing surprising happens
            continue
        t = p.get("type")
        enum = p.get("enum")
        if v is None and k not in required:
            continue
        if isinstance(v, str):
            st = v.strip()
            low = st.lower()
            if enum:
                low = ENUM_ALIASES.get((name, k), {}).get(low, low)     # edit_video's "fade" means crossfade here
                hit = next((e for e in enum if str(e).lower() == low), None)
                if hit is not None:
                    out[k] = hit
                    continue
            meaningful = t == "string" and isinstance((props.get(k) or {}).get("default", p.get("default")), str)
            if (name, k) in KEEP_BLANK and low in ("", "none"):
                out[k] = ""
                continue
            if low in _BLANK and k not in required and not meaningful:   # a word like "none" can be a real value
                continue
            if t == "boolean" and low in _TRUE | _FALSE:
                v = low in _TRUE
            elif t in ("array", "object") and st[:1] in "[{":
                try:
                    v = json.loads(st)
                except ValueError:
                    pass
            elif t == "array" and st and (p.get("items") or {}).get("type", "string") == "string":
                v = [x.strip() for x in st.split(",") if x.strip()] if "," in st else [st]
            elif t == "integer":
                try:
                    f = float(st)
                    if f.is_integer():
                        v = int(f)
                except ValueError:
                    pass
            elif t == "number":
                try:
                    v = float(st)
                except ValueError:
                    pass
        elif isinstance(v, float) and t == "integer" and v.is_integer():
            v = int(v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and t == "string" and not enum:
            v = str(v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and enum:
            num = str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
            v = next((e for e in enum if str(e) == num), v)     # detail: 1536 -> "1536"
        elif isinstance(v, dict) and t == "array":
            v = [v]                                   # one timeline entry sent without the list around it
        elif isinstance(v, (list, dict)) and t == "string":
            # lyrics / a script sent as a list of lines, or a dialogue script as JSON objects
            v = "\n".join(v) if isinstance(v, list) and all(isinstance(x, str) for x in v) else json.dumps(v, ensure_ascii=False)
        out[k] = v
    return out


def _short_validation(exc) -> str:
    parts = []
    for e in exc.errors():
        field = ".".join(str(x) for x in e.get("loc", ()) if x != "__root__") or "arguments"
        typ = e.get("type", "")
        got = e.get("input")
        if typ == "missing":
            msg = "is required"
        elif typ.startswith("int"):
            msg = "must be a whole number"
        elif typ.startswith("float"):
            msg = "must be a number"
        elif typ.startswith("bool"):
            msg = "must be true or false"
        elif typ == "literal_error":
            msg = "must be one of " + (e.get("ctx", {}).get("expected") or "the listed values")
        elif typ.startswith(("list", "dict", "model")):
            msg = "has the wrong shape: " + e.get("msg", "")
        else:
            msg = e.get("msg", "is not valid")
        if got is not None and typ != "missing" and not isinstance(got, (dict, list)):
            msg += f" (got {json.dumps(got)[:60]})"
        parts.append(f"{field} {msg}")
    return "; ".join(parts)


def install_call_layer(S) -> None:
    from mcp.server.fastmcp.exceptions import ToolError
    from pydantic import ValidationError
    tm = S.mcp._tool_manager
    orig = tm.call_tool

    def hidden_tools() -> tuple:
        """Console-only tools (private.py): unknown to MCP callers."""
        priv = sys.modules.get("private")
        return () if priv is None or S.private_open() else priv.PRIVATE_TOOLS

    def resolve(name: str) -> str:
        hide = hidden_tools()
        if tm.get_tool(name) and name not in hide:
            return name
        names = [t.name for t in tm.list_tools() if t.name not in hide]
        for n in sorted(names, key=len, reverse=True):     # a client's prefix: Media_Gen-x, media_gen__x, Media_Gen_x
            if name.endswith(n) and (len(name) == len(n) or name[-len(n) - 1] in "-_.:/"):
                return n
        close = difflib.get_close_matches(name, names, n=1)
        raise ToolError(f"Unknown tool '{name}'." + (f" Did you mean '{close[0]}'?" if close else "")
                        + " media_list_jobs and media_check_job handle jobs.")

    async def call_tool(name, arguments, context=None, convert_result=False):
        real = resolve(name)
        args = loosen(real, arguments or {})
        token = None
        own = ((tm.get_tool(real).parameters or {}).get("properties") or {}) if tm.get_tool(real) else {}
        if isinstance(args, dict) and "project" in args and "project" not in own:    # search_library has its own
            proj = args.pop("project")
            fin = sys.modules.get("finish")
            if proj not in (None, "", "none") and (fin is None or real not in fin.PROJECT_TOOLS):
                # 5.63.0: it was dropped without a word and the job was not filed in the project
                raise ToolError(f"{real}: this tool's results can't be filed in a project"
                                + (f" (project works with: {', '.join(fin.PROJECT_TOOLS)})" if fin is not None else "")
                                + ". Call it again without project."
                                + ("" if real in NO_JOB else " Nothing was queued."))
            if proj not in (None, "", "none") and fin is not None and real in fin.PROJECT_TOOLS:
                pr = fin.project(str(proj).strip().lower())
                if not pr:
                    names = [p["name"] for p in fin.projects()]
                    raise ToolError(f"{real}: no project called {proj}." + (f" Projects: {', '.join(names)}." if names else ""))
                props = ((tm.get_tool(real).parameters or {}).get("properties") or {})
                if "library" in props:
                    if args.get("library") in (None, ""):
                        args["library"] = pr["library"]
                    elif args["library"] != pr["library"]:
                        raise ToolError(f"{real}: project {pr['name']} is in library {pr['library']}, not {args['library']}")
                brand = fin.get_brand(pr.get("brand"))
                if brand:
                    args.update(fin.brand_defaults(real, props, args, brand))
                token = S.PROJECT_CTX.set(pr["name"])
        if isinstance(args, dict) and args.get("library") not in (None, ""):
            try:                                    # libraries can be added at any time, so they are checked here
                args["library"] = S._check_library(args["library"])
            except ValueError as exc:
                raise ToolError(f"{real}: {exc}") from None
        try:
            return await orig(real, args, context=context, convert_result=convert_result)
        except ToolError as exc:
            cause = exc.__cause__
            if isinstance(cause, ValidationError):
                raise ToolError(f"{real}: {_short_validation(cause)}. Fix these arguments and call it again.") from None
            raise
        finally:
            if token is not None:
                S.PROJECT_CTX.reset(token)

    tm.call_tool = call_tool


# ------------------------------------------------------------------ HTTP
class McpPathFix:
    """ASGI wrapper: /mcp/ is /mcp, and a POST to /mcp without 'Accept: application/json, text/event-stream'
    (some simple clients send none) gets that header instead of a 406."""

    def __init__(self, app, path: str = "/mcp"):
        self.app = app
        self.path = path

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http" and scope.get("path") in (self.path, self.path + "/"):
            scope = dict(scope, path=self.path, raw_path=self.path.encode())
            if scope.get("method") == "POST":
                headers = [(k, v) for k, v in scope.get("headers", []) if k.lower() != b"accept"]
                accept = next((v for k, v in scope.get("headers", []) if k.lower() == b"accept"), b"")
                if b"application/json" not in accept or b"text/event-stream" not in accept:
                    headers.append((b"accept", b"application/json, text/event-stream"))
                    scope["headers"] = headers
        await self.app(scope, receive, send)


def set_libraries(S) -> None:
    """Put the current libraries into every tool's library field (called at start and after a library change)."""
    everything = S.libraries()
    # private libraries are only offered over MCP while the user has switched chat access on
    libs = [l for l in everything if l["type"] != "private" or S.private_chat()]
    names = [l["name"] for l in libs]
    limits = bool(getattr(S, "COMMERCIAL_LIMITS", True))
    commercial = [l["name"] for l in libs if l["type"] == "commercial"] if limits else []
    short = "Where to save." + (f" Commercial, licensed models only: {', '.join(commercial)}." if commercial else "")
    long = "Library to save into. " + "; ".join(
        f'"{l["name"]}": {l.get("description") or l["name"]} ({("commercial, licensed models only" if limits else "game, all models") if l["type"] == "commercial" else "private, all models" if l["type"] == "private" else "household, all models" if l["type"] == "household" else "personal, all models"})'
        for l in everything) + "."
    for tool in S.mcp._tool_manager.list_tools():
        p = (tool.parameters or {}).get("properties", {}).get("library")
        if p is not None:
            p["enum"] = names
            p["description"] = short + (f' Default "{p["default"]}".' if p.get("default") else "")
        fp = FULL_SCHEMAS.get(tool.name, {}).get("properties", {}).get("library")
        if fp is not None:
            fp["description"] = long
            fp["x-libraries"] = [l["name"] for l in everything]


def set_projects(S) -> None:
    """Offer the current projects as an optional "project" field on the tools that make deliverables. With no
    projects the field isn't listed at all (it costs nothing in the tool listing)."""
    fin = sys.modules.get("finish")
    if fin is None:
        return
    projs = fin.projects()
    names = [p["name"] for p in projs]
    desc = "Optional; applies its brand kit."
    long = "Optional project (groups jobs and files; its brand kit sets colours, fonts, logo, intro and outro). " + "; ".join(
        f'"{p["name"]}": {p.get("title") or p["name"]} (library {p["library"]})' for p in projs)
    for tool in S.mcp._tool_manager.list_tools():
        if tool.name not in fin.PROJECT_TOOLS:
            continue
        for schema, text in (((tool.parameters or {}), desc), (FULL_SCHEMAS.get(tool.name) or {}, long)):
            props = schema.setdefault("properties", {}) if schema is not None else {}
            if names:
                props["project"] = {"type": "string", "enum": names, "description": text}
            else:
                props.pop("project", None)


def register(S) -> None:
    tidy(S)
    set_libraries(S)
    set_projects(S)
    install_call_layer(S)
    priv = sys.modules.get("private")
    if priv is not None and priv.S is not None:
        priv.refresh_listing()        # preset choices, and the short listing chat clients get for the private tools
