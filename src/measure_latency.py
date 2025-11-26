import json
import time
import argparse
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--device", default="cpu")  # Force CPU for fair latency measurement
    args = ap.parse_args()

    print(f"Loading model from {args.model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir if args.model_name is None else args.model_name
    )
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    model.to(args.device)
    model.eval()

    print(f"Loading texts from {args.input}...")
    texts = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj["text"])

    if not texts:
        print("No texts found in input file.")
        return

    print(f"Warming up with 10 iterations...")
    # Longer warmup for more stable measurements
    for _ in range(10):
        t = texts[0]
        enc = tokenizer(
            t,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            _ = model(
                input_ids=enc["input_ids"].to(args.device),
                attention_mask=enc["attention_mask"].to(args.device)
            )

    print(f"Measuring latency over {args.runs} runs...")
    times_ms = []

    for i in range(args.runs):
        t = texts[i % len(texts)]
        enc = tokenizer(
            t,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        
        start = time.perf_counter()
        with torch.no_grad():
            _ = model(
                input_ids=enc["input_ids"].to(args.device),
                attention_mask=enc["attention_mask"].to(args.device)
            )
        end = time.perf_counter()
        
        times_ms.append((end - start) * 1000.0)

    # Calculate statistics
    times_ms = np.array(times_ms)
    p50 = np.percentile(times_ms, 50)
    p95 = np.percentile(times_ms, 95)
    p99 = np.percentile(times_ms, 99)
    mean = np.mean(times_ms)
    std = np.std(times_ms)

    print("\n" + "="*60)
    print(f"Latency Statistics (batch_size=1, device={args.device}):")
    print("="*60)
    print(f"  Mean: {mean:.2f} ms")
    print(f"  Std:  {std:.2f} ms")
    print(f"  p50:  {p50:.2f} ms")
    print(f"  p95:  {p95:.2f} ms")
    print(f"  p99:  {p99:.2f} ms")
    print("="*60)
    
    if p95 <= 20.0:
        print("✓ PASSED: p95 latency ≤ 20 ms")
    else:
        print(f"✗ WARNING: p95 latency ({p95:.2f} ms) > 20 ms target")


if __name__ == "__main__":
    main()