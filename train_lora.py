
"""
AdaptiveLLM - LoRA Fine-Tuning Engine

Reads approved examples from training_data.jsonl and trains
a LoRA adapter for SmolLM2-360M.

Run:
    .\.venv\Scripts\python.exe train_lora.py

Options:
    --epochs 1
    --max-length 512
    --learning-rate 0.0001
"""

import argparse
import inspect
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

try:

    from peft import (
        LoraConfig,
        TaskType,
        get_peft_model
    )

except ImportError as exc:

    raise SystemExit(
        "PEFT is missing. Install it with:\n"
        r".\.venv\Scripts\python.exe -m pip install peft accelerate"
    ) from exc


BASE_DIR = Path(__file__).resolve().parent

DEFAULT_MODEL = "smollm2-360m-instruct"

DATA_FILE = BASE_DIR / "training_data.jsonl"
OUTPUT_DIR = BASE_DIR / "lora_adapter"


class TrainingDataset(Dataset):

    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class DataCollator:

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):

        max_length = max(
            len(item["input_ids"])
            for item in features
        )

        input_ids = []
        attention_masks = []
        labels = []

        for item in features:

            padding = (
                max_length - len(item["input_ids"])
            )

            input_ids.append(
                item["input_ids"]
                + [self.pad_token_id] * padding
            )

            attention_masks.append(
                item["attention_mask"]
                + [0] * padding
            )

            labels.append(
                item["labels"]
                + [-100] * padding
            )

        return {

            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long
            ),

            "attention_mask": torch.tensor(
                attention_masks,
                dtype=torch.long
            ),

            "labels": torch.tensor(
                labels,
                dtype=torch.long
            )

        }


def load_examples(path=None):

    path = Path(path) if path else DATA_FILE

    if not path.exists():

        raise FileNotFoundError(
            f"{path.name} not found. "
            "Use /teach in chat.py and then /export."
        )

    examples = []

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:

                record = json.loads(line)

            except json.JSONDecodeError:

                print(
                    f"Skipping invalid JSON on line {line_number}."
                )

                continue

            messages = record.get("messages", [])

            # legacy exports wrote {"question": ..., "answer": ...}
            if (
                not messages
                and record.get("question")
                and record.get("answer")
            ):

                messages = [
                    {
                        "role": "user",
                        "content": str(record["question"])
                    },
                    {
                        "role": "assistant",
                        "content": str(record["answer"])
                    }
                ]

            if not isinstance(messages, list):
                continue

            assistant_index = next(
                (
                    i for i in range(len(messages) - 1, -1, -1)
                    if isinstance(messages[i], dict)
                    and messages[i].get("role") == "assistant"
                ),
                None
            )

            if assistant_index is None:
                continue

            user_index = next(
                (
                    i for i in range(assistant_index - 1, -1, -1)
                    if isinstance(messages[i], dict)
                    and messages[i].get("role") == "user"
                ),
                None
            )

            if user_index is None:
                continue

            clean_messages = []

            for message in messages[:assistant_index + 1]:

                if not isinstance(message, dict):
                    continue

                role = message.get("role")
                content = message.get("content")

                if (
                    role in {"system", "user", "assistant"}
                    and isinstance(content, str)
                ):

                    clean_messages.append({
                        "role": role,
                        "content": content
                    })

            if (
                clean_messages
                and clean_messages[-1]["role"] == "assistant"
                and clean_messages[-1]["content"].strip()
            ):

                examples.append(clean_messages)

    if not examples:

        raise ValueError(
            "No usable training examples found. "
            "Add examples using /teach and /export."
        )

    return examples


def tokenize_examples(
    tokenizer,
    examples,
    max_length
):

    encoded = []
    skipped = 0

    for messages in examples:

        try:

            # transformers >=5 returns a dict for tokenize=True, so render
            # the text first and tokenize it explicitly
            full_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )

            prompt_text = tokenizer.apply_chat_template(
                messages[:-1],
                tokenize=False,
                add_generation_prompt=True
            )

            full_ids = tokenizer(
                full_text,
                add_special_tokens=False
            )["input_ids"]

            prompt_ids = tokenizer(
                prompt_text,
                add_special_tokens=False
            )["input_ids"]

        except Exception as error:

            print(
                "Tokenization error:",
                error
            )

            skipped += 1
            continue

        if len(full_ids) > max_length:

            skipped += 1
            continue

        prompt_length = len(prompt_ids)

        if prompt_length >= len(full_ids):

            skipped += 1
            continue

        labels = list(full_ids)

        # Ignore prompt tokens during loss calculation.
        for index in range(prompt_length):

            labels[index] = -100

        if not any(
            value != -100 for value in labels
        ):

            skipped += 1
            continue

        encoded.append({

            "input_ids": full_ids,

            "attention_mask": [1] * len(full_ids),

            "labels": labels

        })

    if skipped:

        print(
            f"Skipped {skipped} unusable or overlong examples."
        )

    if not encoded:

        raise ValueError(
            "No usable examples fit the selected maximum length."
        )

    return encoded


def find_lora_targets(model):

    available = {

        name.rsplit(".", 1)[-1]

        for name, module in model.named_modules()

    }

    candidates = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ]

    targets = [
        name
        for name in candidates
        if name in available
    ]

    if not targets:

        raise RuntimeError(
            "Could not identify compatible LoRA target modules."
        )

    return targets


def make_training_arguments(
    output_dir,
    epochs,
    learning_rate
):

    supported = inspect.signature(
        TrainingArguments.__init__
    ).parameters

    options = {

        "output_dir": str(output_dir / "checkpoints"),

        "num_train_epochs": epochs,

        "per_device_train_batch_size": 1,

        "gradient_accumulation_steps": 1,

        "learning_rate": learning_rate,

        "logging_steps": 1,

        "save_strategy": "no",

        "report_to": "none",

        "remove_unused_columns": False,

        "dataloader_num_workers": 0,

        "dataloader_pin_memory": False,

        "optim": "adamw_torch"

    }

    if "use_cpu" in supported:

        options["use_cpu"] = not torch.cuda.is_available()

    elif "no_cuda" in supported:

        options["no_cuda"] = not torch.cuda.is_available()

    return TrainingArguments(**options)


def main():

    parser = argparse.ArgumentParser(
        description="AdaptiveLLM LoRA training"
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_FILE
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR
    )

    parser.add_argument(
        "--epochs",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=512
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.0001
    )

    args = parser.parse_args()

    if args.epochs <= 0:
        parser.error("--epochs must be greater than zero")

    if args.max_length < 64:
        parser.error("--max-length must be at least 64")

    if args.learning_rate <= 0:
        parser.error("--learning-rate must be greater than zero")

    print("\n======================================")
    print("       ADAPTIVE LLM LORA TRAINER")
    print("======================================\n")

    print("[1/6] Loading training examples...")

    examples = load_examples(args.data)

    print(f"Found {len(examples)} examples.")

    if len(examples) < 10:

        print(
            "WARNING: Small dataset. The adapter may overfit."
        )

    print("\n[2/6] Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model
    )

    if tokenizer.pad_token_id is None:

        tokenizer.pad_token = tokenizer.eos_token

    print("\n[3/6] Loading base model...")

    # Updated Transformers argument: dtype, not torch_dtype.
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float32
    )

    model.config.use_cache = False

    print("\n[4/6] Configuring LoRA...")

    targets = find_lora_targets(model)

    print(
        "Target modules:",
        ", ".join(targets)
    )

    config = LoraConfig(

        task_type=TaskType.CAUSAL_LM,

        inference_mode=False,

        r=4,

        lora_alpha=8,

        lora_dropout=0.05,

        target_modules=targets,

        bias="none"

    )

    model = get_peft_model(
        model,
        config
    )

    model.print_trainable_parameters()

    print("\n[5/6] Preparing dataset...")

    encoded = tokenize_examples(
        tokenizer,
        examples,
        args.max_length
    )

    dataset = TrainingDataset(encoded)

    collator = DataCollator(
        tokenizer.pad_token_id
    )

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    training_args = make_training_arguments(
        args.output,
        args.epochs,
        args.learning_rate
    )

    print("\n======================================")
    print("          BEGINNING TRAINING")
    print("======================================")

    print("Examples:", len(dataset))
    print("Epochs:", args.epochs)
    print("Learning rate:", args.learning_rate)
    print("Maximum tokens:", args.max_length)

    print(
        "\nCPU training can take considerable time."
    )

    trainer = Trainer(

        model=model,

        args=training_args,

        train_dataset=dataset,

        data_collator=collator

    )

    trainer.train()

    print("\n[6/6] Saving learned adapter...")

    model.save_pretrained(
        str(args.output)
    )

    tokenizer.save_pretrained(
        str(args.output)
    )

    metadata = {

        "base_model": args.model,

        "training_examples": len(dataset),

        "epochs": args.epochs,

        "learning_rate": args.learning_rate,

        "max_length": args.max_length,

        "lora_rank": 4,

        "target_modules": targets

    }

    with (
        args.output / "training_info.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\n======================================")
    print("           TRAINING COMPLETE")
    print("======================================")

    print("Adapter saved to:", args.output)
    print("Original base model was not overwritten.")
    print("Restart chat.py to load the adapter.")


if __name__ == "__main__":
    main()
