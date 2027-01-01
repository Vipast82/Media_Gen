# Media_Gen: working notes for Claude Code

Self-hosted media generator: one MCP server and web console (`media-mcp`) that queue jobs for ComfyUI and five helper
services (LeVo, singer, rig, puppet, slicer) on a single 16 GB NVIDIA card. README.md says what it makes; this file says how
to work on it. `docs/HANDOFF.md` holds the current state and the open items. Host details that must not be in git
(addresses, paths, hardware) are in `CLAUDE.local.md`, which is not tracked: read it at the start of a session.

## Layout

| Path | What it is |
|---|---|
| `mcp/build/` | The server image. `server.py` (job store, queue lanes, most tools), `webui.py` (console API), `ui/index.html` (the whole console, one file), one module per feature area. |
| `mcp/workflows/` | ComfyUI graphs kept as JSON. Most graphs are built in Python (`build_*` functions). |
| `mcp/tests/` | `check_*.py`: plain scripts, no pytest, no GPU. Each prints a last line ending in "passed". GitHub runs them on pull requests (`.github/workflows/tests.yml`). |
| `comfyui/` | ComfyUI image, entrypoint, and `addons/ComfyUI-MediaGen` (our own nodes and patches). |
| `singer/`, `levo/`, `rig/`, `puppet/`, `slicer/` | Helper services, each its own image. |
| `deploy.sh` | Rebuilds and restarts parts on the server: `mcp comfyui levo singer rig puppet slicer addons all`. |
| `install.sh`, `install.ps1` (`install.bat`), `compose.yaml`, `.env.example` | New installs on Linux and Windows; the two scripts do the same, change both. `docs/INSTALL.md` is their guide. |
| `docs/tool-reference.md` | The tool reference for people and LLM clients. Update it when a tool's arguments change. |

A new server module needs three things: `register(server)` called from `server.py` (see `gapfill.py`, the newest
one), its file name on the `COPY` line of `mcp/build/Dockerfile` (a test fails otherwise), and a test file.

## How features are wired

- A tool validates its arguments and calls `S.submit(tool=, workflow=, kind=, library=, name=, params=, ...)`.
- `workflow` picks either a graph builder in `S.BUILDERS` (one ComfyUI prompt) or a runner in `S.LOCAL_RUNNERS`
  (a pipeline of steps and child jobs). CPU-only runners go in `S.LIGHT_WORKFLOWS` so they do not wait for the GPU.
- A runner marks its job started, does its steps, writes files under `S._dest(library, kind)`, calls `S._sidecar`
  and ends with `S._update(jid, status="done", files=..., notes=...)`. `S._sidecar(path)` writes `<path stem>.json`:
  never give it a result that is itself a `.json` file unless the details belong in that file.
- Python packages of the server image: `mcp/build/requirements.in` and the exact versions in `requirements.lock`; `docs/HANDOFF.md` says how to renew them.
- A new tool belongs in a group of `mcp_compat.CHAT_GROUPS` (a test fails otherwise).
- Model files: `requirements.py` (`SOURCES`, `SETS`, `needs()`); a module adds its own in `register`.
- A setting is an environment variable read in a module-level line (`X = os.environ.get("X", ...)`) or per call, and has an entry
  in `livesettings.py`: `LIVE` (on the Settings page; the line is run again when it changes) or `FIXED` (needs a restart, with
  the reason). `check_5670_settings.py` fails for one that has neither. Use it as `S.X` or `module.X`: never copy it at import,
  in a default argument or with `from server import X`. If something else has to follow, use `livesettings.on_change`.
- Only `S.llm_chat` talks to the language model.
- Node inputs are never guessed. Read them from the running ComfyUI (`/object_info/<Node>`) or the node's source.
- Notes and warnings on a job are for the person using the console: plain sentences, say what was measured.

## Tests

`bash tools/run_tests.sh` (`JOBS=4` for four at a time) runs every check with a fresh state folder and prints the failures. Two files fail on a
machine without PyTorch or the picture fixtures (`check_5626.py`, `check_qa3d_strict.py`); everything else must pass.
One file: `python3 mcp/tests/check_<name>.py`. When a bug is found on the server, add the case to a test first.

Tests cannot prove a generation path. A path counts as working only after it has run on the server and the result
has been looked at (frames, levels, transcripts), not only its status. Say plainly what has and has not run.

## Releases

1. Fix or build; add tests; bump `SERVER_VERSION` in `mcp/build/server.py`.
2. Add a CHANGELOG entry at the top: the deploy command, what ran on the server and what it showed, what changed,
   and what has not been run. Plain words, numbers where there are any.
3. `bash tools/run_tests.sh`, then `bash tools/package.sh <version>` (scans for private strings, builds
   `dist/media-gen-v<version>.tar.gz` from the tracked files, scans the unpacked package again).
4. Commit and push to `main` (and keep `fix/deleted-files-and-file-types` level with it). Always push after an update.
5. The owner deploys (`tar xzf ... && bash deploy.sh <parts>`). Check the running version at `/api/overview` before
   testing: "updated" has once meant the old version was still running.

Batch fixes: when tests are running on the server, let them finish, then ship everything found as one version.

## Rules that do not bend

- Everything runs locally. No cloud or API nodes, no Docker socket in containers.
- Nothing involving minors; no sexual content of real people; no voice or likeness of public figures. Tests use
  invented characters. The age and likeness checks block when the vision model cannot answer: never work around them.
- Undress or nudify pipelines for photos of real people are declined, including research on them.
- Never write a token, key or password into the repo, a package, a log or a reply. `PROMPT_LLM_KEY` never has a value
  in git.
- Private strings (hosts, addresses, server paths) stay out of tracked files; `tools/package.sh` enforces the list in
  the untracked `scan-patterns.txt`.
- Model licences that exclude the United States are out. Non-commercial licences are fine for personal libraries.
- Never touch jobs in private libraries. When asked to stop using the backend, cancel only your own test jobs.

## Style

Python 3.10+, no new dependencies in an image without a reason written next to the install line (`--no-deps` where
the image's PyTorch must stay as it is). Comments say why, with the version that learned it ("5.65.1: ..."). The
console is one HTML file with its own CSS tokens; check changes in a browser and with axe-core.
