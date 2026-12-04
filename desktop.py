"""AdaptiveLLM desktop application (Tkinter). Entry point: python desktop.py"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk

import adaptive_core as core
from ui.chat_view import ChatView
from ui.sidebar import Sidebar
from ui.theme import PALETTE, apply_theme, text_widget_options
from ui.scope_view import ScopeView
from ui.views import (AboutView, MemoryView, ModelView, SearchView,
                      SettingsView, TrainingView)

APP_TITLE = "AdaptiveLLM"
PAGES = ("chat", "memory", "search", "model", "training", "settings", "about")


class App(tk.Tk):
    def __init__(self, settings, page=None, skip_load=False):
        super().__init__()
        self.settings = settings
        self.f = apply_theme(self, settings["appearance"]["font_size"])
        self.title(APP_TITLE)
        try:
            icon = core.resource_path("assets/icon.ico")
            if icon.exists():
                self.iconbitmap(default=str(icon))
        except Exception:
            pass
        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        default = f"{min(1180, screen_w - 40)}x{min(760, screen_h - 80)}"
        geometry = settings["app"]["geometry"] or default
        try:
            self.geometry(geometry)
            self.update_idletasks()
            if self.winfo_width() > screen_w or self.winfo_height() > screen_h:
                self.geometry(default)
        except tk.TclError:
            self.geometry(default)
        self.minsize(940, 600)
        self.bind("<F11>", self._toggle_fullscreen)
        self.bind("<Escape>", self._exit_fullscreen)

        self.queue = queue.Queue()
        self.current_conversation_id = None
        self.generating = False
        self.model_loaded_announced = False
        self._pending_send = None
        self.training_process = None

        self._build()
        self.refresh_conversations(select_last=True)
        self._poll()

        if page:
            self.after(300, lambda: self.show_page(page))

        if settings["model"]["load_on_start"] and not skip_load:
            self.after(300, lambda: self.on_load_model(silent=True))

    # ------------------------------------------------------------ layout
    def _build(self):
        container = ttk.Frame(self)
        container.pack(fill="both", expand=True)
        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(1, weight=1)

        self.sidebar = Sidebar(container, self, self.f)
        self.sidebar.grid(row=0, column=0, sticky="ns")

        self.content = ttk.Frame(container)
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.grid_rowconfigure(0, weight=1)
        self.content.grid_columnconfigure(0, weight=1)

        self.chat = ChatView(self.content, self, self.f)
        self.memory = MemoryView(self.content, self, self.f)
        self.search = SearchView(self.content, self, self.f)
        self.model = ModelView(self.content, self, self.f)
        self.training = TrainingView(self.content, self, self.f)
        self.settings_view = SettingsView(self.content, self, self.f)
        self.scope = ScopeView(self.content, self, self.f)
        self.about = AboutView(self.content, self, self.f)

        self.views = {
            "chat": self.chat,
            "memory": self.memory,
            "search": self.search,
            "model": self.model,
            "training": self.training,
            "settings": self.settings_view,
            "scope": self.scope,
            "about": self.about,
        }
        for view in self.views.values():
            view.grid(row=0, column=0, sticky="nsew")

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.show_page("chat")

    # ------------------------------------------------------------ navigation
    def show_page(self, name):
        if name not in self.views:
            name = "chat"
        if name == "memory":
            self.memory.refresh()
        elif name == "training":
            self.training.refresh()
        elif name == "model":
            self.model.refresh(core.MODEL.info())
        elif name == "settings":
            self.settings_view.load_values()
        elif name == "scope":
            self.scope.load_values()
        elif name == "about":
            self.about.refresh()
        elif name == "search":
            self.search.refresh_log()
        self.views[name].lift()
        self.sidebar.set_active_nav(name if name != "chat" else "chat")
        self.current_page = name
        if name == "chat":
            self.chat.focus_input()
            self.chat.refresh_spellcheck()

    def set_status(self, text):
        self.chat.set_status(text)

    # ------------------------------------------------------------ background work
    def run_background(self, fn, on_done=None, on_error=None):
        def worker():
            try:
                result = fn()
                self.queue.put(("done", on_done, result))
            except Exception as exc:  # surfaced in the UI, never swallowed
                core.log().exception("background task failed")
                self.queue.put(("error", on_error, exc))

        threading.Thread(target=worker, daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind, callback, payload = self.queue.get_nowait()
                if kind == "log":
                    self.training.write_log(str(payload))
                elif kind == "done":
                    if callback:
                        callback(payload)
                elif kind == "error":
                    if callback:
                        callback(payload)
                    else:
                        messagebox.showerror(APP_TITLE, f"Error: {payload}", parent=self)
                        self.chat.set_status(f"Error: {payload}")
                elif kind == "train_done":
                    self._training_finished(payload)
        except queue.Empty:
            pass
        self.after(80, self._poll)

    # ------------------------------------------------------------ conversations
    def refresh_conversations(self, select_last=False):
        with core.db() as conn:
            rows = core.list_conversations(conn)
            if not rows:
                conversation_id = core.create_conversation(conn, "New conversation")
                rows = core.list_conversations(conn)
            else:
                conversation_id = rows[0]["id"]

            if self.current_conversation_id is None:
                if select_last and self.settings["app"].get("last_conversation_id"):
                    saved = self.settings["app"]["last_conversation_id"]
                    if any(r["id"] == saved for r in rows):
                        conversation_id = saved
                self.current_conversation_id = conversation_id

            if not any(r["id"] == self.current_conversation_id for r in rows):
                self.current_conversation_id = rows[0]["id"]

            messages = core.get_messages(conn, self.current_conversation_id)
            title = conn.execute(
                "SELECT title FROM conversations WHERE id = ?",
                (self.current_conversation_id,),
            ).fetchone()["title"]

        self.sidebar.set_conversations(rows, self.current_conversation_id)
        self.sidebar.set_active_nav("chat")
        self.chat.set_title(title)
        self.chat.load_messages(messages)
        self.settings["app"]["last_conversation_id"] = self.current_conversation_id
        self.chat.set_model_chip(f"model: {core.MODEL.status}")
        self.chat.set_status("Ready")

    def on_new_chat(self):
        with core.db() as conn:
            conversation_id = core.create_conversation(conn, "New conversation")
        self.current_conversation_id = conversation_id
        self.refresh_conversations()
        self.show_page("chat")
        self.chat.focus_input()

    def on_select_conversation(self, conversation_id):
        self.current_conversation_id = conversation_id
        self.refresh_conversations()
        self.show_page("chat")

    def rename_conversation(self, conversation_id=None):
        if conversation_id is None:
            conversation_id = self.current_conversation_id
        if conversation_id is None:
            return
        with core.db() as conn:
            row = conn.execute("SELECT title FROM conversations WHERE id = ?",
                               (conversation_id,)).fetchone()
            if not row:
                return
            new_title = simpledialog.askstring("Rename conversation", "Title:",
                                               initialvalue=row["title"], parent=self)
            if new_title:
                core.rename_conversation(conn, conversation_id, new_title)
        self.refresh_conversations()

    def on_rename_conversation(self):
        self.rename_conversation(self.current_conversation_id)

    def delete_conversation(self, conversation_id=None):
        if conversation_id is None:
            conversation_id = self.current_conversation_id
        if conversation_id is None:
            return
        if not messagebox.askyesno(
            "Delete conversation",
            "Delete this conversation and its messages?\n"
            "Saved memories and training examples are not affected.",
            parent=self,
        ):
            return
        with core.db() as conn:
            core.delete_conversation(conn, conversation_id)
        if conversation_id == self.current_conversation_id:
            self.current_conversation_id = None
        self.refresh_conversations()

    def on_delete_conversation(self):
        self.delete_conversation(self.current_conversation_id)

    def on_clear_chat(self):
        if self.current_conversation_id is None:
            return
        if not messagebox.askyesno("Clear chat",
                                   "Clear this conversation's messages?",
                                   parent=self):
            return
        with core.db() as conn:
            core.clear_conversation(conn, self.current_conversation_id)
        self.refresh_conversations()

    # ------------------------------------------------------------ chat
    def _record_user_message(self, conn, conversation_id, text):
        core.add_message(conn, conversation_id, "user", text)
        row = conn.execute("SELECT title FROM conversations WHERE id = ?",
                           (conversation_id,)).fetchone()
        if row and row["title"] in ("New conversation", ""):
            core.rename_conversation(conn, conversation_id, core.make_title(text))

    def prefill_chat(self, text):
        self.show_page("chat")
        self.chat.prefill(text)

    def on_send(self, text, web):
        if self.generating:
            return
        if self.current_conversation_id is None:
            self.on_new_chat()

        conversation_id = self.current_conversation_id

        if core.search_needs_query(text):
            with core.db() as conn:
                self._record_user_message(conn, conversation_id, text)
                core.add_message(conn, conversation_id, "assistant",
                                 "What would you like me to search for?")
            self.refresh_conversations()
            return

        with core.db() as conn:
            live_query = core.live_search_query(conn, text)
            weather_text = core.weather_answer(conn, text)

        search_query = live_query or (text if web else None)

        if not weather_text and not core.MODEL.is_ready:
            self._pending_send = (text, web)
            self.chat.set_status("Loading model before answering...")
            self.on_load_model(silent=True)
            return

        with core.db() as conn:
            self._record_user_message(conn, conversation_id, text)
        self.refresh_conversations()

        if weather_text:
            with core.db() as conn:
                core.add_message(conn, conversation_id, "assistant", weather_text)
            self.refresh_conversations()
            return

        self.generating = True
        self.chat.set_generating(True)
        self.chat.set_status("Searching..." if search_query else "Generating response...")

        def work():
            if search_query:
                payload = core.perform_search(
                    "web", search_query, conn=None, conversation_id=conversation_id
                )
                answer = core.answer_from_search(
                    search_query, payload,
                    max_new_tokens=self.settings["model"]["max_new_tokens"],
                )
                return answer, payload, True

            with core.db() as conn:
                messages = core.build_prompt_messages(
                    conn, conversation_id, text, core.MODEL.tokenizer,
                    max_new_tokens=self.settings["model"]["max_new_tokens"],
                )
            answer = core.MODEL.generate(messages)
            return answer, None, False

        def done(result):
            answer, search_payload, is_search_answer = result
            meta = None
            if is_search_answer:
                if search_payload and search_payload.get("log_id"):
                    meta = {"search_id": search_payload["log_id"]}
            else:
                answer = core.apply_response_guards(answer, search_performed=False)
            with core.db() as conn:
                core.add_message(conn, conversation_id, "assistant", answer, meta=meta)
            self.refresh_conversations()
            self.generating = False
            self.chat.set_generating(False)

        def failed(exc):
            self.generating = False
            self.chat.set_generating(False)
            self.chat.set_status(f"Generation failed: {exc}")
            messagebox.showerror(APP_TITLE, f"Generation failed: {exc}", parent=self)

        self.run_background(work, done, failed)

    def on_stop(self):
        if core.MODEL.is_ready:
            core.MODEL.stop()
            self.chat.set_status("Stopping...")

    def on_load_model(self, silent=False, name=None):
        self.chat.set_status("Loading model...")
        self.sidebar.set_status("model: loading")
        name = name or self.settings["model"]["name"]

        def work():
            return core.MODEL.load(name, progress=lambda msg: None)

        def done(info):
            self.model.refresh(info)
            self.chat.set_model_chip(f"model: {info['status']}")
            self.sidebar.set_status(f"model: {info['status']}")
            self.chat.set_status(
                f"Model ready \u00b7 {info['params_millions']:.0f}M params"
                if info["params_millions"] else "Model ready"
            )
            if self._pending_send:
                text, web = self._pending_send
                self._pending_send = None
                self.after(100, lambda: self.on_send(text, web))
            if not silent:
                self.show_page("model")

        def failed(exc):
            self.chat.set_model_chip("model: error")
            self.sidebar.set_status("model: error")
            self.chat.set_status(f"Model load failed: {exc}")
            core.log().error("model load failed: %s", exc)
            messagebox.showerror(APP_TITLE, f"Model failed to load:\n{exc}", parent=self)

        self.run_background(work, done, failed)

    def on_unload_model(self):
        core.MODEL.unload()
        self.chat.set_model_chip("model: unloaded")
        self.sidebar.set_status("model: unloaded")
        self.model.refresh(core.MODEL.info())
        self.chat.set_status("Model unloaded")

    def on_reload_model(self):
        core.MODEL.unload()
        self.on_load_model()

    # ------------------------------------------------------------ training
    def start_training(self):
        if self.training_process is not None:
            messagebox.showinfo(APP_TITLE, "Training is already running.", parent=self)
            return

        if not core.load_settings()["scope"]["tools"]["training"]:
            messagebox.showinfo(
                APP_TITLE,
                "Training is disabled in Model Scope & Instructions.",
                parent=self,
            )
            return

        if getattr(sys, "frozen", False):
            messagebox.showinfo(
                APP_TITLE,
                "LoRA training needs the source installation (Chat.Py).\n"
                "The packaged app can store and export examples, but runs the\n"
                "trainer from .venv so the whole PyTorch toolchain is available.\n\n"
                "Open Training in the source app to start a run.",
                parent=self,
            )
            return

        with core.db() as conn:
            exported = core.export_training_data(conn)

        backup = core.backup_adapter()
        self.training.clear_log()
        self.training.write_log(f"Exported {exported} examples to {core.TRAINING_PATH}")
        if backup:
            self.training.write_log(f"Previous adapter backed up to {backup}")
        else:
            self.training.write_log("No existing adapter to back up.")
        self.training.write_log("Loading base model for training (this takes time)...")

        was_loaded = core.MODEL.is_ready
        if was_loaded:
            core.MODEL.unload()
            self.chat.set_model_chip("model: unloaded")
            self.sidebar.set_status("model: unloaded")

        def work():
            python = sys.executable
            process = subprocess.Popen(
                [python, str(Path(__file__).resolve().parent / "train_lora.py"),
                 "--data", str(core.TRAINING_PATH),
                 "--output", str(core.ADAPTER_DIR)],
                cwd=str(Path(__file__).resolve().parent),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                bufsize=1,
            )
            self.training_process = process
            for line in process.stdout:
                self.queue.put(("log", None, line.rstrip()))
            code = process.wait()
            self.training_process = None
            return code

        def done(code):
            self.training.write_log(f"Training finished with exit code {code}.")
            self.training.refresh()
            self.queue.put(("train_done", None, code))
            if was_loaded:
                self.on_load_model(silent=True)

        def failed(exc):
            self.training_process = None
            self.training.write_log(f"Training failed: {exc}")
            messagebox.showerror(APP_TITLE, f"Training failed: {exc}", parent=self)

        self.run_background(work, done, failed)

    def _training_finished(self, code):
        if code == 0:
            self.chat.set_status("Training complete; adapter saved")
        else:
            self.chat.set_status("Training failed; see the Training log")

    def on_view_raw_search(self, search_id):
        with core.db() as conn:
            row = conn.execute(
                "SELECT * FROM search_log WHERE id = ?", (search_id,)
            ).fetchone()
        if not row:
            return
        try:
            results = json.loads(row["results_json"])
        except ValueError:
            results = []

        top = tk.Toplevel(self)
        top.title("Retrieved search results")
        top.configure(bg=PALETTE["bg"])
        top.transient(self)
        top.geometry("820x560")

        header = (
            f"{row['provider']}  |  {row['query']}  |  "
            f"{core.format_local_time(row['created_at'], True)}  |  "
            f"{row['result_count']} result(s)"
        )
        ttk.Label(top, text=header, style="Muted.TLabel",
                  wraplength=780).pack(anchor="w", padx=14, pady=(12, 6))

        body = ttk.Frame(top)
        body.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        widget = tk.Text(body, state="normal", **text_widget_options(self.f))
        for index, item in enumerate(results, 1):
            widget.insert("end", f"[{index}] {item.get('title', '')}\n", ("bold",))
            widget.insert("end", f"    {item.get('url', '')}\n")
            if item.get("snippet"):
                widget.insert("end", f"    {item['snippet']}\n")
            widget.insert("end", "\n")
        widget.configure(state="disabled")
        widget.pack(fill="both", expand=True)

    # ------------------------------------------------------------ window
    def enter_fullscreen(self):
        """Maximise to fill the screen (called by Desktop.bat --fullscreen)."""
        try:
            self.state("zoomed")
        except tk.TclError:
            try:
                self.attributes("-fullscreen", True)
            except tk.TclError:
                pass

    def _toggle_fullscreen(self, _event=None):
        try:
            current = bool(self.attributes("-fullscreen"))
        except tk.TclError:
            current = False
        try:
            self.attributes("-fullscreen", not current)
        except tk.TclError:
            pass

    def _exit_fullscreen(self, _event=None):
        try:
            if self.attributes("-fullscreen"):
                self.attributes("-fullscreen", False)
                return "break"
        except tk.TclError:
            pass

    # ------------------------------------------------------------ misc
    def on_close(self):
        try:
            if self.state() == "normal":
                self.settings["app"]["geometry"] = self.geometry()
            core.save_settings(self.settings)
        except Exception:
            pass
        if core.MODEL.is_ready:
            core.MODEL.stop()
        self.destroy()


def selftest() -> dict:
    core.init_database()
    stats = core.database_stats()
    info = core.MODEL.info()
    payload = {
        "app": APP_TITLE,
        "version": core.VERSION,
        "db": stats["path"],
        "integrity": stats["integrity"],
        "memories": stats["memories"],
        "messages": stats["messages"],
        "conversations": stats["conversations"],
        "training_examples": stats["training_examples"],
        "settings": str(core.SETTINGS_PATH),
        "model": info["model"],
        "model_status": info["status"],
        "adapter": core.adapter_info(),
    }
    return payload


def main():
    parser = argparse.ArgumentParser(description="AdaptiveLLM desktop application")
    parser.add_argument("--selftest", action="store_true",
                        help="check database/settings and exit (no window)")
    parser.add_argument("--page", default=None,
                        help="open on a specific page (chat, memory, search, ...)")
    parser.add_argument("--no-model", action="store_true",
                        help="do not auto-load the model on startup")
    parser.add_argument("--fullscreen", action="store_true",
                        help="start maximised, filling the screen")
    args = parser.parse_args()

    core.init_database()
    if args.selftest:
        payload = selftest()
        try:
            core.LOG_DIR.mkdir(parents=True, exist_ok=True)
            (core.LOG_DIR / "selftest.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
        except Exception:
            pass
        print(json.dumps(payload, indent=2))
        return 0

    settings = core.load_settings()
    app = App(settings, page=args.page, skip_load=args.no_model)
    if args.fullscreen:
        app.enter_fullscreen()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
