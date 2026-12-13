#!/usr/bin/env python3
"""Record a demo of the pipeline answering, as an mp4.

The frames are the real output of real runs: this script asks the questions
through the same guarded graph `app.py` serves, captures the answer, the sources
and the stage timings, and renders that text into a terminal-style video. Nothing
in the frames is written by hand.

    python scripts/make_demo_video.py [--out artifacts/demo/rag-demo.mp4]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.models import get_guard_llm, get_llm  # noqa: E402
from rag.pipeline import build_guarded_graph  # noqa: E402
from rag.runtime import load_assets  # noqa: E402

QUESTIONS = [
    "What is the relative density of STYRON 486M?",
    "What should be done if molten STYRON 486M contacts the skin?",
    "Above what temperature should STYRON 6300 be avoided?",
]

W, H = 1280, 720
BG, FG, DIM, ACCENT = (13, 15, 20), (232, 234, 237), (150, 156, 163), (96, 165, 250)
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 17)
SMALL = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 14)
BOLD = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 17)


def wrap(text: str, width: int = 96) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        lines.extend(textwrap.wrap(paragraph, width) or [""])
    return lines


def build_screen(graph) -> list[tuple[str, tuple[int, int, int], bool]]:
    """Return (line, colour, bold) triples for the whole session."""
    out: list[tuple[str, tuple[int, int, int], bool]] = [
        ("$ python app.py   # SDS assistant over 10 safety data sheets", DIM, False),
        ("", FG, False),
    ]
    for question in QUESTIONS:
        out.append((f"Q: {question}", ACCENT, True))
        result = graph.invoke({"question": question})
        for line in wrap(result.get("answer", "").strip()):
            out.append((line, FG, False))
        out.append(("", FG, False))
        for source in result.get("sources", []):
            out.append(
                (f"  source: {source['product']} | Section {source['section']}: {source['section_title']}", DIM, False)
            )
        timings = result.get("timings") or {}
        summary = " · ".join(f"{k.replace('_ms', '')} {v:.0f} ms" for k, v in timings.items())
        out.append((f"  {summary}", DIM, False))
        out.append(("", FG, False))
    return out


def render(lines: list[tuple[str, tuple[int, int, int], bool]], visible: int) -> Image.Image:
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, W, 34], fill=(24, 27, 33))
    for i, colour in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        draw.ellipse([14 + i * 20, 12, 26 + i * 20, 24], fill=colour)
    draw.text((92, 9), "sds-assistant — python app.py", font=SMALL, fill=DIM)
    y = 54
    for line, colour, bold in lines[max(0, visible - 34) : visible]:
        draw.text((26, y), line, font=BOLD if bold else FONT, fill=colour)
        y += 21
    if visible < len(lines):
        draw.rectangle([26, y + 2, 36, y + 18], fill=ACCENT)
    return image


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "demo" / "rag-demo.mp4"))
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    assets = load_assets()
    graph = build_guarded_graph(get_llm(), assets.store, guard_llm=get_guard_llm(), k=3, chunks=assets.chunks)
    lines = build_screen(graph)
    print(f"{len(lines)} lines of real output")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p", str(out_path),
        ],
        stdin=subprocess.PIPE,
    )
    assert process.stdin is not None
    per_line = 5  # frames each new line is held
    for visible in range(1, len(lines) + 1):
        frame = render(lines, visible)
        for _ in range(per_line):
            process.stdin.write(frame.tobytes())
    for _ in range(args.fps * 3):  # hold the finished screen
        process.stdin.write(render(lines, len(lines)).tobytes())
    process.stdin.close()
    process.wait()
    print(f"wrote {out_path} ({out_path.stat().st_size/1024:.0f} KB)")
    (out_path.with_suffix(".txt")).write_text("\n".join(line for line, _, _ in lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
