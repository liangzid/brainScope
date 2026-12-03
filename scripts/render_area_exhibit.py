"""Lead exhibit: one real sentence crossing the Figure 6 atlas.

Reads the Qwen3.6-35B-A3B final-v3 routing for Project Gutenberg 119
and the final-v3 parcellation. Experts are ordered the same way as
scripts/draw_brain_regions_final_v3.py: within each layer, by cognitive
system, then community. The animation walks the sentence token by
token and lights the eight experts that token kept.

Writes:
    docs/exhibit/train-sentence.json
    docs/demo/areas.gif
    docs/demo/areas.mp4
    docs/exhibit/areas-poster.png
"""
from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
GRAPH = Path("/home/zi/data_brainScope/atlas/final_v3/brain_graph_final_v3.json")
ROUTING = Path(
    "/home/zi/data_brainScope/routing/Qwen3.6-35B-A3B_benchmark_full/"
    "gutenberg_119_f6142da2cdae.routing.parquet"
)
FFMPEG = "/tmp/pytools/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"
SENTENCE_START = " We took the train next morning"

SYSTEMS = [
    ("temporal", "Temporal", "#7B62C4"),
    ("physical_embodiment", "Embodiment", "#9C7A4A"),
    ("motivation_agency", "Motivation", "#B23A6B"),
    ("social", "Social", "#D94C45"),
    ("tom", "Theory of mind", "#2E70D1"),
    ("emotion", "Emotion", "#E8A83C"),
    ("moral", "Moral", "#4AA355"),
    ("perspective", "Perspective", "#22A2A0"),
    ("narrative_form", "Narrative form", "#5548B0"),
    ("style", "Style", "#8FA9E8"),
    ("creativity", "Creativity", "#E377C2"),
    ("threat_suspense", "Threat", "#C2571F"),
    ("safety_content", "Safety", "#6B4E71"),
    ("reasoning", "Reasoning", "#617386"),
    ("knowledge_worldmodel", "Knowledge", "#46586B"),
    ("unassigned", "Unassigned", "#9AA1A9"),
]
SYS_INDEX = {name: i for i, (name, _, _) in enumerate(SYSTEMS)}
W, H = 1100, 800
INK = (23, 33, 43)
MUTED = (100, 112, 125)
PAPER = (255, 255, 255)
BLUE = (31, 78, 121)


def hex_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


def mix(color: tuple[int, int, int], other: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(color[i] * (1 - t) + other[i] * t) for i in range(3))


PALE = [mix(hex_rgb(color), (255, 255, 255), 0.72) for _, _, color in SYSTEMS]
SOLID = [hex_rgb(color) for _, _, color in SYSTEMS]


def detok(token: str) -> str:
    # The stored text breaks the sentence across a source line. Show it as one line.
    return token.replace("Ġ", " ").replace("Ċ", " ").replace("ĉ", " ")


def load_layout(graph: dict) -> tuple[list[int], list[dict[int, int]]]:
    layout: list[int] = []
    pos_of: list[dict[int, int]] = []
    for nodes in graph["nodes"]:
        ordered = sorted(
            nodes,
            key=lambda node: (
                SYS_INDEX.get(node.get("pcat") or "unassigned", 99),
                node.get("pcomm", 10**9),
                node.get("e", 10**9),
            ),
        )
        if len(ordered) != 256:
            raise SystemExit(f"expected 256 experts, got {len(ordered)}")
        slot = {}
        for position, node in enumerate(ordered):
            slot[int(node["e"])] = position
            layout.append(SYS_INDEX[node.get("pcat") or "unassigned"])
        pos_of.append(slot)
    return layout, pos_of


def load_sentence(pos_of: list[dict[int, int]]) -> list[dict]:
    table = pq.read_table(ROUTING, columns=["token_index", "token_text", "layer", "top_expert_ids"])
    by_token: dict[int, dict] = {}
    for text, index, layer, experts in zip(
        table.column("token_text").to_pylist(),
        table.column("token_index").to_pylist(),
        table.column("layer").to_pylist(),
        table.column("top_expert_ids").to_pylist(),
    ):
        item = by_token.setdefault(index, {"text": text, "layers": {}})
        item["text"] = text
        item["layers"][int(layer)] = [int(expert) for expert in experts]
    order = sorted(by_token)
    spans: list[list[int]] = []
    buf: list[int] = []
    for index in order:
        buf.append(index)
        if by_token[index]["text"].endswith((".", "!", "?")):
            spans.append(buf)
            buf = []
    chosen = None
    for span in spans:
        sentence = "".join(detok(by_token[i]["text"]) for i in span)
        if sentence.startswith(SENTENCE_START):
            chosen = span
            break
    if chosen is None:
        raise SystemExit("sentence not found in the routing file")
    tokens = []
    cursor = 0
    sentence = ""
    for index in chosen:
        raw = by_token[index]["text"]
        piece = detok(raw)
        sentence += piece
        start = cursor
        cursor += len(piece)
        hits = []
        for layer in range(40):
            experts = by_token[index]["layers"].get(layer)
            if not experts or len(experts) != 8:
                raise SystemExit(f"token {index} layer {layer} is missing top-8")
            hits.append([pos_of[layer][expert] for expert in experts])
        tokens.append({"text": piece, "start": start, "end": cursor, "hits": hits})
    expected = " We took the train next morning and returned to Baden-Baden through fearful fogs of dust."
    if sentence != expected:
        raise SystemExit(f"unexpected sentence: {sentence!r}")
    return tokens


def draw_frame(layout: list[int], tokens: list[dict], token_i: int, revealed: int, fonts) -> Image.Image:
    font, font_b, font_s = fonts
    image = Image.new("RGB", (W, H), PAPER)
    draw = ImageDraw.Draw(image)
    token = tokens[token_i]
    sentence = "".join(item["text"] for item in tokens).strip()
    draw.text((28, 18), "One sentence, crossing the atlas", font=font_b, fill=INK)
    draw.text((28, 48), "Qwen3.6-35B-A3B  ·  40 layers  ·  256 experts  ·  top 8  ·  Figure 6 order", font=font_s, fill=MUTED)

    # Sentence with the current token marked.
    y_sent = 78
    x = 28
    for item in tokens:
        piece = item["text"]
        if x == 28 and piece.startswith(" "):
            piece = piece[1:]
        width = draw.textlength(piece, font=font)
        if item is token:
            draw.rounded_rectangle((x - 3, y_sent - 2, x + width + 3, y_sent + 22), radius=3, fill=(255, 236, 214))
        draw.text((x, y_sent), piece, font=font, fill=INK)
        x += width
    draw.text((28, 108), "Mark Twain, A Tramp Abroad. The mark is the token being routed.", font=font_s, fill=MUTED)
    # Color key for the parcels, the same systems as Figure 6.
    x = 28
    y_key = 132
    for sys, (_, label, _) in enumerate(SYSTEMS):
        width = int(draw.textlength(label, font=font_s)) + 18
        if x + width > W - 24:
            x = 28
            y_key += 20
        draw.rectangle((x, y_key + 3, x + 10, y_key + 13), fill=SOLID[sys])
        draw.text((x + 14, y_key), label, font=font_s, fill=INK)
        x += width

    ox, oy = 36, 178
    cell_w, row_h = 4, 13
    # Pale territories, always visible.
    for layer in range(40):
        y = oy + layer * row_h
        row = layout[layer * 256 : (layer + 1) * 256]
        x = ox
        run_sys = row[0]
        run_start = 0
        for slot in range(257):
            sys = row[slot] if slot < 256 else -1
            if sys != run_sys:
                color = PALE[run_sys]
                draw.rectangle((ox + run_start * cell_w, y, ox + slot * cell_w - 1, y + row_h - 2), fill=color)
                run_sys = sys
                run_start = slot
        if layer % 5 == 0 or layer == 39:
            draw.text((4, y - 1), f"{layer:02d}", font=font_s, fill=MUTED)

    # Playhead and the experts revealed so far.
    if revealed > 0:
        play = min(revealed, 40) - 1
        y = oy + play * row_h
        draw.rectangle((ox, y, ox + 256 * cell_w, y + row_h - 2), outline=BLUE, width=1)
        draw.text((4, y - 1), f"{play:02d}", font=font_s, fill=BLUE)
        counts: Counter[int] = Counter()
        for layer in range(revealed):
            for slot in token["hits"][layer]:
                sys = layout[layer * 256 + slot]
                counts[sys] += 1
                cx = ox + slot * cell_w + 1
                cy = oy + layer * row_h + 5
                color = SOLID[sys]
                draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=color, outline=(255, 255, 255))
    else:
        counts = Counter()

    draw.text((28, 712), "Areas this token has lit", font=font_s, fill=MUTED)
    ranked = [item for item in counts.most_common() if item[0] != SYS_INDEX["unassigned"]][:5]
    x = 28
    for sys, count in ranked:
        label = f"{SYSTEMS[sys][1]} {count}"
        width = int(draw.textlength(label, font=font_s)) + 16
        draw.rounded_rectangle((x, 734, x + width, 760), radius=4, fill=SOLID[sys])
        ink = INK if sum(SOLID[sys]) > 480 else (255, 255, 255)
        draw.text((x + 8, 738), label, font=font_s, fill=ink)
        x += width + 8
    return image


def main() -> None:
    graph = json.loads(GRAPH.read_text())
    layout, pos_of = load_layout(graph)
    tokens = load_sentence(pos_of)
    exhibit = {
        "sentence": "".join(item["text"] for item in tokens).strip(),
        "citation": "Mark Twain, A Tramp Abroad (Project Gutenberg 119), unit gutenberg_119_f6142da2cdae",
        "model": "Qwen3.6-35B-A3B",
        "n_layers": 40,
        "n_experts": 256,
        "top_k": 8,
        "systems": [{"name": name, "label": label, "color": color} for name, label, color in SYSTEMS],
        "layout": layout,
        "tokens": [{"text": item["text"], "start": item["start"], "end": item["end"], "hits": item["hits"]} for item in tokens],
    }
    out_json = ROOT / "docs" / "exhibit" / "train-sentence.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(exhibit, separators=(",", ":")))
    print("json", out_json.stat().st_size, "tokens", len(tokens))

    fonts = (
        ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16),
        ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20),
        ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13),
    )
    frames = []
    for token_i in range(len(tokens)):
        for revealed in (10, 20, 30, 40):
            frames.append(draw_frame(layout, tokens, token_i, revealed, fonts))
        frames.extend([frames[-1]] * 2)
    poster = draw_frame(layout, tokens, 3, 40, fonts)  # "train"
    poster_path = ROOT / "docs" / "exhibit" / "areas-poster.png"
    poster.save(poster_path)
    mid = draw_frame(layout, tokens, 14, 20, fonts)  # around "fearful"/"fogs"
    mid.save("/tmp/areas-mid.png")
    frames[0].save("/tmp/areas-start.png")
    print("poster", poster_path, "frames", len(frames))

    mp4 = ROOT / "docs" / "demo" / "areas.mp4"
    gif = ROOT / "docs" / "demo" / "areas.gif"
    cmd = [
        FFMPEG, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
        "-r", "6", "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode()
    if proc.wait() != 0:
        raise SystemExit(err[-1500:])
    subprocess.check_call(
        [FFMPEG, "-y", "-i", str(mp4), "-vf", "fps=6,scale=960:-1:flags=lanczos,palettegen=stats_mode=diff:max_colors=48", "/tmp/areas-pal.png"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.check_call(
        [FFMPEG, "-y", "-i", str(mp4), "-i", "/tmp/areas-pal.png", "-lavfi", "fps=6,scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=none", str(gif)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print("gif", gif.stat().st_size, "mp4", mp4.stat().st_size)


if __name__ == "__main__":
    main()
