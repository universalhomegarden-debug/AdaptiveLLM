# AdaptiveLLM 2.0 — Implementation Report

## Summary

AdaptiveLLM was refactored into a reusable engine (`adaptive_core.py`) with two
frontends: a Tkinter desktop application (`desktop.py`) and the preserved CLI
(`chat.py`). The app was packaged as a portable Windows onedir executable with
the model bundled. All existing data was preserved and migrated; the original
project database was never modified.

## Architecture

```
adaptive_core.py   1,366 lines  shared engine (single source of truth)
desktop.py           501 lines  Tkinter shell, navigation, worker threads
chat.py              305 lines  CLI frontend over the core
ui/chat_view.py      246 lines  transcript, markdown-lite, composer, stop/copy
ui/sidebar.py        106 lines  navigation + conversation list
ui/views.py          691 lines  Memory / Search / Model / Training / Settings / About
ui/theme.py          142 lines  palette, ttk styles, fonts
tests/               288 lines  pytest suite (24 tests)
train_lora.py        652 lines  existing LoRA trainer (earlier fixes retained)
```

Responsibilities are separated: the model generates language, Python controls
search/memory/guards/persistence, SQLite stores state, the UI only displays and
dispatches work.

**Background processing:** model loading, generation, search and training run
in worker threads; results and exceptions return through a `queue.Queue` polled
with `after(80)`. The Tk main loop never blocks. A model lock prevents
concurrent use; cancellation uses a Transformers `StoppingCriteria` driven by a
threading event (verified: generation stopped after 2.0 s with partial output).

## Files

**Created:** `adaptive_core.py`, `desktop.py`, `ui/__init__.py`, `ui/theme.py`,
`ui/sidebar.py`, `ui/chat_view.py`, `ui/views.py`, `assets/make_icon.py`,
`assets/icon.ico`, `assets/logo.png`, `tests/conftest.py`,
`tests/test_memory.py`, `tests/test_conversations.py`,
`tests/test_database_migration.py`, `tests/test_search.py`,
`tests/test_capabilities.py`, `build.bat`, `AdaptiveLLM.spec`, `Desktop.bat`,
`IMPLEMENTATION_REPORT.md`.

**Modified:** `chat.py` (rewritten as a thin CLI over the core, same flags and
commands), `README.md`, `requirements.txt`, `.gitignore`, `adaptive_memory.sqlite3`
(app copy migrated to the new schema).

## Data protection and migration

- Backups before any change:
  `backups/20261203-161335/` — `chat.py`, `train_lora.py`, `README.md`,
  `requirements.txt`, `adaptive_memory.sqlite3` (SQLite backup API), `schema.txt`
  (schema + row counts).
- Persistent data moved to `%LOCALAPPDATA%\AdaptiveLLM\data\`.
  First run copies the project database with SQLite's backup API, verifies
  `PRAGMA integrity_check`, and never overwrites an existing destination.
  The original `Chat.Py\adaptive_memory.sqlite3` stays untouched.
- Migration (additive, transactional): `conversations` and `search_log` tables,
  `messages.conversation_id`, indexes. The 152 existing messages were assigned
  to a new **Imported CLI history** conversation; memories and training
  examples carried over unchanged.
- Verified after migration: 152 messages, 3 memories, 0 training examples,
  integrity `ok`, zero orphan messages.
- Incident during UI testing: the app database's imported history was cleared by
  a confirmed UI action while exercising the client. It was restored from the
  untouched original project database; the cleared copy is preserved at
  `backups/appdb-before-restore-20261203-164946.sqlite3`.

## Dependencies installed

`pyinstaller 6.22.3`, `pytest 9.2.0` (`psutil 7.2.2` was already present).
Torch, Transformers, PEFT, Accelerate, ddgs, numpy, safetensors and
huggingface_hub were left at their working versions.

## Features completed

| Area | Status |
|---|---|
| Shared engine (model, memory, conversations, search, guards, training data) | ✅ |
| Desktop shell: dark theme, sidebar, resizable window, min size, geometry persistence | ✅ |
| Chat: roles, timestamps, wrapping, auto-scroll, Enter/Shift+Enter, Send, Stop, copy, markdown-lite | ✅ |
| Background workers + queue + error surfacing; model lock; cooperative cancellation | ✅ |
| Multiple persistent conversations: new, select, rename, delete (confirmed), title from first message | ✅ |
| Memory page: list, filter, add, edit, delete (confirmed); categories | ✅ |
| Deterministic recall: name, location, preferences; "not saved yet" instead of invention | ✅ |
| Location memory with single-current-location rule | ✅ |
| Search page: Wikipedia + DDGS, real URLs, open in browser, send to chat, provenance log | ✅ |
| Animated neon orb beside the composer (9 PNG frames, solid black tile, continuous loop) | ✅ |
| Offline spell check in the composer with suggestions and personal dictionary | ✅ |
| Right-click menus: composer editing + conversation Open/Rename/Delete/New | ✅ |
| Conversation delete from the list (confirmation, safe current-conversation handling) | ✅ |
| Model Scope & Instructions page (8 sections, persisted, prompt preview) | ✅ |
| Scope tool permissions enforced in Python (search/memory/training) | ✅ |
| Answer-first search replies with a separate, Python-rendered Sources section | ✅ |
| Raw results hidden by default (desktop link, CLI `/raw`) | ✅ |
| Live intents auto-search; weather via wttr.in with saved location | ✅ |
| Search honesty guard: no search claim without a recorded search | ✅ |
| Persona guard + support-request redirect | ✅ |
| Reset: "bot reset", "reset", `/reset`, `/clear`, `/clearhistory`; memories preserved | ✅ |
| Model page: status, params, device, adapter, load/unload/reload, generation settings | ✅ |
| Training page: example CRUD, export, background LoRA run with adapter backup (source install) | ✅ |
| Settings: appearance (12/24-hour clock, font size), model/search/memory/startup, validated | ✅ |
| Timestamps stored in UTC, displayed in the system local timezone | ✅ |
| About/diagnostics: DB integrity, counts, CPU/RAM (psutil), internet, adapter, version | ✅ |
| CLI preserved: `-i -n -t -m`, all commands, same database | ✅ |
| Packaging: onedir exe, icon, `build.bat`, model copying, self-test mode | ✅ (startup + model load verified; chat round-trip verified in the source app) |

## Not completed / limitations

- **Training from the packaged executable** is not supported: the trainer needs
  the source venv (the bundled GUI has no console and a second PyTorch
  toolchain would double the 1.1 GB bundle). The Training page in the exe
  explains this; training works from the source app.
- **Light theme** is not implemented; the spec marked it optional. The theme
  key exists in settings and the UI is styled through `ui/theme.py`.
- **Markdown** is a practical subset (headings, bold, italics, inline code,
  fenced code, bullets, links); no tables or images.
- **Windows installer** not built (optional stage); the portable onedir folder
  is the deliverable.
- Model quality: SmolLM2-360M remains a small model — short factual answers and
  simple writing are fine; complex reasoning is weak. This is a model limit,
  not an application defect.
- First-run import of the legacy database happens only when the destination is
  missing; deleting the app database does not delete the original project
  database, but re-import requires a manual copy.
- The packaged executable was verified through its self-test, window creation
  and model load; a full chat round-trip inside the .exe was not completed
  because the test window was closed by the user. The identical UI code path
  was exercised from source.

## Tests actually run

**Unit/integration (pytest): 58 passed**

```
tests/test_memory.py                 6 tests  capture, location replacement, dedupe, update/delete
tests/test_conversations.py          4 tests  lifecycle, history order, titles, find-or-create
tests/test_database_migration.py     3 tests  legacy copy+migration, idempotency, no overwrite
tests/test_search.py                 5 tests  provenance, failure reporting, disabled provider, guard, parsing
tests/test_capabilities.py           4 tests  capability answers, persona guard, reset detection, support redirect
tests/test_live_search.py            7 tests  bare search handling, live intent, composed answers, weather routing
tests/test_time_format.py            4 tests  12h/24h conversion, date format, invalid values
tests/test_search_format.py          6 tests  source selection/formatting, URL stripping, answer validation, failure labelling
tests/test_scope.py                  9 tests  defaults, prompt generation, persistence, tool gating, prompt injection
tests/test_spellcheck.py             6 tests  token offsets, skippable words, unknown detection, suggestions, personal dictionary, toggle
tests/test_animation.py              3 tests  frames present, delays file, live Tk loop advances/wraps
```

**CLI (live):** interactive session saved a name/location, answered "what is my
name" deterministically, `/model` reported `ready`, `362M on cpu`; one-shot and
`/export` paths exercised earlier in the same code path.

**Desktop (live, source):** model load 14 s; chat sent "hello" and displayed the
reply; all seven pages constructed and rendered without errors; Stop
interrupted generation after 2.0 s with 54 characters of partial output.

**Spell check, right-click and delete (live):** the composer flagged "recieve",
"teh" and "chek" with red underlines while leaving "AdaptiveLLM" and "NASA"
alone; the context menu offered "receive" and "relieve" as ranked corrections
plus "Add to dictionary", and replacing a word removed its underline. The
conversation list menu shows Open/Rename/Delete/New chat, and deleting a
non-current conversation removed it while keeping the open one selected.

**Model Scope & Instructions (live):** the page renders all eight sections in a
scrollable form; saving writes `settings.scope` to `settings.json`, and
`build_prompt_messages` embeds the generated scope text in the system prompt
(verified by test). Disabling "General web search" makes the CLI answer
"Web search is disabled in Model Scope & Instructions" instead of calling the
provider — the permission is enforced, not decorative.

**Live search and weather (live):** the four completion-criteria questions were
run through the search pipeline. "How long was WW2?", "Who invented the
telephone?" and "What is artificial intelligence?" each returned a prose answer
first (Wikipedia intro paragraph from the retrieved article) followed by a
Sources list of real URLs; no snippets or URLs appeared in the answer body.
The robotics news query hit a provider rate limit; the failure path returned an
explicit "not verified online" answer instead of inventing sources. Weather
remains a deterministic wttr.in answer (52 °F now, high 53 °F / low 35 °F,
18:00 45 °F, 25 % rain) using the saved location.

**Packaged application:** `AdaptiveLLM.exe --selftest` returned exit code 0,
wrote `selftest.json`, and reported database integrity `ok` with the database in
`%LOCALAPPDATA%\AdaptiveLLM\data\`. The packaged GUI was launched from
`dist\AdaptiveLLM`; it created its window and loaded the bundled model in
10.8 s (log: `model smollm2-360m-instruct loaded in 10.8s`). The window was
then closed by the user during the test session, so the packaged app's message
round-trip was not exercised — send/receive was verified in the source desktop
app instead. The first two bundled builds failed at model load because the
`kernels` package data was missing; the spec now bundles `kernels`,
`tokenizers`, `huggingface_hub` and `safetensors` with `collect_all()`.

## Executable

`dist\AdaptiveLLM\AdaptiveLLM.exe` (onedir). Bundle ≈ 1.1 GB including the
692 MB model at `dist\AdaptiveLLM\model`. Rebuild with `build.bat`.

## Known limitations

See "Not completed / limitations". Nothing in this report is claimed as tested
unless it was actually run; the packaged GUI smoke test and self-test were both
executed against the final build.
