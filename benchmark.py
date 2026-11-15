import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from mavis_core import MavisPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--beams", type=int, default=5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MavisPipeline().to(device).eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.generate(args.image, args.question, args.beams)
    durations = []
    caption_lengths = []
    answer_lengths = []
    last_result = None
    for _ in range(max(1, args.runs)):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        last_result = model.generate(args.image, args.question, args.beams)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        durations.append(time.perf_counter() - started)
        caption_lengths.append(len(last_result["caption"].split()))
        answer_lengths.append(len(last_result["answer"].split()))

    params = model.model_statistics()
    report = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "runs": len(durations),
        "parameters": params,
        "latency_seconds": {
            "mean": statistics.mean(durations),
            "median": statistics.median(durations),
            "std_population": statistics.pstdev(durations),
            "min": min(durations),
            "max": max(durations),
        },
        "throughput_images_per_second": len(durations) / sum(durations),
        "caption_words": {"mean": statistics.mean(caption_lengths), "std_population": statistics.pstdev(caption_lengths)},
        "answer_words": {"mean": statistics.mean(answer_lengths), "std_population": statistics.pstdev(answer_lengths)},
        "peak_cuda_memory_gb": torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None,
        "last_caption": last_result["caption"],
        "last_answer": last_result["answer"],
    }
    output = Path("mavis_statistics.json")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
