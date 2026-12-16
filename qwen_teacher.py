"""Use a local Qwen3 model to draft candidate answers from public Q&A prompts."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_ID = os.environ.get("ASTERIA_QWEN_MODEL", "Qwen/Qwen3-1.7B")
PROMPT_FILES = (
    DATA / "dolly-15k-filtered.txt",
    DATA / "oasst1-filtered.txt",
    DATA / "dolly-15k-long-filtered.txt",
    DATA / "oasst1-long-filtered.txt",
)
OUTPUT = DATA / "qwen3-teacher-candidates.txt"
QUESTION_RE = re.compile(r"Question:\s*(.*?)\nAnswer:\s*(.*?)(?=\n\nQuestion:\s*|\Z)", re.DOTALL)


def load_questions() -> list[str]:
    questions: list[str] = []
    seen: set[str] = set()
    for path in PROMPT_FILES:
        if not path.exists():
            continue
        corpus = path.read_text(encoding="utf-8")
        for match in QUESTION_RE.finditer(corpus):
            question = " ".join(match.group(1).split()).strip()
            key = question.casefold()
            if 8 <= len(question) <= 700 and key not in seen:
                seen.add(key)
                questions.append(question)
    if not questions:
        raise SystemExit("No prompts found. Run Asteria training once to download the Dolly/OASST datasets.")
    return questions


def choose_device(torch, requested: str):
    if requested == "cuda" and torch.cuda.is_available():
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 6 * 1024**3:
            raise SystemExit("Qwen3-1.7B needs about 6 GB of free VRAM for this setup. Free GPU memory or use --device cpu.")
        return "cuda", torch.float16
    if requested == "auto" and torch.cuda.is_available():
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes >= 6 * 1024**3:
            return "cuda", torch.float16
    if requested in ("cpu", "auto") or not torch.cuda.is_available():
        import psutil
        available = psutil.virtual_memory().available
        if available < 8 * 1024**3:
            raise SystemExit("Qwen3-1.7B needs about 8 GB of free RAM on CPU. Close a game or large apps, then try again.")
        return "cpu", torch.float32
    raise SystemExit("Qwen cannot use the selected device on this PC right now.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=50, help="number of dataset questions to answer (default: 50)")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu",
                        help="CPU by default; Qwen checks available memory before it loads")
    parser.add_argument("--force-memory", action="store_true",
                        help="skip the free-memory checks and attempt to load the model anyway")
    args = parser.parse_args()
    if args.count < 1:
        raise SystemExit("--count must be at least 1")

    DATA.mkdir(exist_ok=True)
    cache = Path("D:/AsteriaQwenCache")
    if not cache.parent.exists():
        cache = Path(os.environ.get("LOCALAPPDATA", str(DATA))) / "AsteriaQwenCache"
    os.environ.setdefault("HF_HOME", str(cache))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise SystemExit("Install Qwen support in Asteria's .venv with: pip install transformers accelerate") from error

    questions = load_questions()
    random.Random(args.seed).shuffle(questions)
    questions = questions[: min(args.count, len(questions))]
    if args.force_memory and args.device == "cuda" and torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    else:
        device, dtype = choose_device(torch, args.device)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    print(f"Loading {MODEL_ID} on {device.upper()} (first run downloads about 4.1 GB)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype)
    model = model.to(device).eval()

    temporary = OUTPUT.with_suffix(".txt.tmp")
    written = 0
    seen_answers: set[str] = set()
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as output:
            for index, question in enumerate(questions, 1):
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": question}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                inputs = tokenizer(prompt, return_tensors="pt").to(device)
                with torch.inference_mode():
                    result = model.generate(
                        **inputs,
                        max_new_tokens=160,
                        do_sample=False,
                        repetition_penalty=1.08,
                        pad_token_id=tokenizer.eos_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                answer = tokenizer.decode(result[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                answer = " ".join(answer.split()).strip()
                key = answer.casefold()
                if 30 <= len(answer) <= 1800 and key not in seen_answers and "<|" not in answer:
                    seen_answers.add(key)
                    output.write(f"Question: {question}\nAnswer: {answer}\n\n")
                    output.flush()
                    written += 1
                if index == 1 or index % 10 == 0 or index == len(questions):
                    print(f"Qwen answers {index}/{len(questions)} · kept {written} · {device.upper()}", flush=True)
        if written < 10:
            raise RuntimeError(f"Qwen produced only {written} usable answers; keeping the previous teacher dataset unchanged.")
        temporary.replace(OUTPUT)
    finally:
        temporary.unlink(missing_ok=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    print(f"Saved {written} {MODEL_ID} examples to {OUTPUT}", flush=True)
    print("These are candidates only and are not used in training automatically.", flush=True)
    print("Copy only answers you have checked into data/qwen3-teacher-approved.txt, then restart Asteria training.", flush=True)


if __name__ == "__main__":
    main()
