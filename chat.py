"""
AdaptiveLLM - command-line interface.

Frontend over adaptive_core: the same database, memories, search tools,
guards and model engine used by the desktop application (desktop.py).

    python chat.py -i -n 300 -t 0.6
    python chat.py "What is a transformer?"
"""
import argparse
import textwrap

import adaptive_core as core


def print_bot(message):
    print("\nbot> ", end="")
    lines = []
    for line in str(message).strip().splitlines():
        if len(line) <= 86 or line.strip().startswith(("http://", "https://")):
            lines.append(line)
        else:
            lines.append(textwrap.fill(line, width=86, subsequent_indent="     "))
    print("\n".join(lines), end="\n\n")


def show_help():
    print(
        """
ADAPTIVELLM CLI COMMANDS

CONVERSATIONS:
  /history              Show this conversation
  /reset | /clear        Clear this conversation (memories kept)
  /quit                  Exit

MEMORY:
  /remember <fact>       Save a fact
  /memories              List saved memories
  /forget <text>         Delete matching facts

SEARCH:
  /wiki <query>          Search Wikipedia
  /search <query>        Search the general web

TRAINING:
  /teach Q => A          Save a training example
  /export                Export examples to JSONL

SYSTEM:
  /raw                   Last search results (raw)
  /model                 Show model status
  /help                  This list

NATURAL LANGUAGE ALSO WORKS:
  My name is Josh
  I live in Reading, Pennsylvania
  Search Wikipedia for Albert Einstein
  bot reset
"""
    )


def handle_command(conn, conversation_id, text):
    parts = text.strip().split(maxsplit=1)
    command = parts[0].lower()
    argument = parts[1].strip() if len(parts) > 1 else ""

    if command in ("/quit", "/exit"):
        return "quit"

    if command == "/help":
        show_help()
        return "handled"

    if command == "/remember":
        if not argument:
            print("Usage: /remember <fact>")
            return "handled"
        captured = core.capture_memory(conn, argument)
        if captured:
            print(f"Saved: {captured}")
        else:
            core.add_memory(conn, argument, "explicit")
            print(f"Saved: {argument}")
        return "handled"

    if command == "/memories":
        rows = core.list_memories(conn)
        if not rows:
            print("No saved memories.")
        for row in rows:
            print(f"[{row['category']}] {row['fact']}")
        return "handled"

    if command == "/forget":
        if not argument:
            print("Usage: /forget <text>")
            return "handled"
        print(f"Deleted {core.delete_memories_containing(conn, argument)} memory item(s).")
        return "handled"

    if command == "/teach":
        if "=>" not in argument:
            print("Usage: /teach <question> => <answer>")
            return "handled"
        question, answer = argument.split("=>", 1)
        try:
            core.add_training_example(conn, question, answer)
            print("Training example saved. Model weights have not changed yet.")
        except ValueError as exc:
            print(exc)
        return "handled"

    if command == "/export":
        count = core.export_training_data(conn)
        print(f"Exported {count} examples to:\n{core.TRAINING_PATH}")
        return "handled"

    if command == "/history":
        for row in core.get_messages(conn, conversation_id)[-20:]:
            print(f"\n[{row['role']}] {row['content']}")
        return "handled"

    if command in ("/clearhistory", "/reset", "/clear"):
        core.clear_conversation(conn, conversation_id)
        print("Conversation history cleared. Saved memories were preserved.")
        return "handled"

    if command == "/raw":
        from adaptive_core import last_search
        row = last_search(conn, conversation_id)
        if not row:
            print("No search has been run in this conversation.")
            return "handled"
        print(f"Provider : {row['provider']}")
        print(f"Query    : {row['query']}")
        print(f"When     : {core.format_local_time(row['created_at'], True)}")
        print(f"Status   : {'ok' if row['ok'] else 'failed'}")
        import json as _json
        for index, item in enumerate(_json.loads(row["results_json"]), 1):
            print(f"\n[{index}] {item.get('title', '')}")
            print(f"    {item.get('url', '')}")
            if item.get("snippet"):
                print("    " + item["snippet"][:300])
        return "handled"

    if command == "/model":
        info = core.MODEL.info()
        print(f"Model:  {info['model']}")
        print(f"Status: {info['status']}")
        if info["params_millions"]:
            print(f"Params: {info['params_millions']:.0f}M on {info['device']}")
        if info["adapter_loaded"]:
            print("LoRA adapter: loaded")
        return "handled"

    print("Unknown command. Type /help.")
    return "handled"


def run_search(conn, conversation_id, tokenizer, args, kind, query):
    try:
        payload = core.perform_search(
            kind, query, conn=conn, conversation_id=conversation_id
        )
    except Exception as exc:
        return f"The search could not be started: {type(exc).__name__}: {exc}"

    if not payload["ok"]:
        return f"{payload['provider']} search failed.\nDetails: {payload['error']}"

    if not payload["results"]:
        return f"{payload['provider']} search completed, but no results were returned."

    print(f"Search successful: {len(payload['results'])} result(s).")
    return core.answer_from_search(
        query, payload, max_new_tokens=args.max_new_tokens, markdown=False
    )


def reply(conn, conversation_id, tokenizer, args, user_text):
    search_request = core.parse_search_request(user_text)
    if search_request:
        kind, query = search_request
        return run_search(conn, conversation_id, tokenizer, args, kind, query)

    if core.search_needs_query(user_text):
        return "What would you like me to search for?"

    weather = core.weather_answer(conn, user_text)
    if weather:
        return weather

    live_query = core.live_search_query(conn, user_text)
    if live_query:
        return run_search(conn, conversation_id, tokenizer, args, "web", live_query)

    if core.is_reset_request(user_text):
        core.clear_conversation(conn, conversation_id)
        return "Conversation history cleared. Saved memories were kept."

    redirect = core.support_redirect(user_text)
    if redirect:
        return redirect

    captured = core.capture_memory(conn, user_text)
    if captured:
        return f"I've saved that: {captured}."

    direct = core.deterministic_answer(conn, user_text)
    if direct is not None:
        return direct

    capability = core.answer_about_capabilities(user_text)
    if capability is not None:
        return capability

    messages = core.build_prompt_messages(
        conn, conversation_id, user_text, tokenizer,
        max_new_tokens=args.max_new_tokens,
    )
    answer = core.MODEL.generate(
        messages,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )
    return core.apply_response_guards(answer, search_performed=False)


def interactive_chat(conn, conversation_id, tokenizer, args):
    print("\nAdaptiveLLM ready.")
    print("Persistent SQLite memory: ENABLED")
    print("Database:", core.DB_PATH)
    print("Type /help for commands.\n")

    while True:
        try:
            user_text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting AdaptiveLLM.")
            break

        if not user_text:
            continue

        if user_text.startswith("/"):
            if handle_command(conn, conversation_id, user_text) == "quit":
                break
            conn.commit()
            continue

        try:
            answer = reply(conn, conversation_id, tokenizer, args, user_text)
        except Exception as exc:
            print_bot(f"Generation error: {type(exc).__name__}: {exc}")
            continue

        core.add_message(conn, conversation_id, "user", user_text)
        core.add_message(conn, conversation_id, "assistant", answer)
        conn.commit()
        print_bot(answer)


def main():
    parser = argparse.ArgumentParser(
        description="AdaptiveLLM command-line interface (shared core with desktop.py)"
    )
    parser.add_argument("-m", "--model", default=None)
    parser.add_argument("-i", "--interactive", action="store_true")
    parser.add_argument("-n", "--max-new-tokens", type=int, default=300)
    parser.add_argument("-t", "--temperature", type=float, default=0.6)
    parser.add_argument("prompt", nargs="?", default=None)
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("-n must be at least 1")
    if args.temperature < 0:
        parser.error("-t cannot be negative")

    core.init_database()
    settings = core.load_settings()
    model_name = args.model or settings["model"]["name"]

    try:
        with core.db() as conn:
            conversation_id = core.find_or_create_conversation(conn, "CLI")
            conn.commit()

            if not (args.interactive or args.prompt):
                print("Nothing to do. Use -i or pass a prompt. See --help.")
                return 0

            try:
                core.MODEL.load(model_name)
            except Exception as exc:
                print(f"Model could not be loaded: {type(exc).__name__}: {exc}")
                return 1

            tokenizer = core.MODEL.tokenizer

            if args.interactive:
                interactive_chat(conn, conversation_id, tokenizer, args)
                return 0

            answer = reply(conn, conversation_id, tokenizer, args, args.prompt)
            core.add_message(conn, conversation_id, "user", args.prompt)
            core.add_message(conn, conversation_id, "assistant", answer)
            conn.commit()
            print_bot(answer)
            return 0
    except Exception as exc:
        print(f"Fatal error: {type(exc).__name__}: {exc}")
        return 1
    finally:
        core.MODEL.unload()


if __name__ == "__main__":
    raise SystemExit(main())
