#!/usr/bin/env python3
"""
Coverage benchmark: how much of a topic's conceptual space does a room argue?

Topics, maps, transcripts, and scores are private run material; keep them under
output/ (gitignored), never in the repository.

    # 1. Build each topic's map ONCE, before any run, with a model outside the room.
    python benchmarks/coverage_bench.py map    --topics output/bench/topics.json

    # 2. Run rooms. --code-dir lets the baseline run from a checkout of main.
    git worktree add ../pandemonium-main main
    python benchmarks/coverage_bench.py run    --label baseline --code-dir ../pandemonium-main \\
        --strategy broker_mediated --lengths 3 --seeds 1,2,3 --topics output/bench/topics.json
    python benchmarks/coverage_bench.py run    --label coverage \\
        --strategy coverage --lengths 15 --seeds 1,2,3 --topics output/bench/topics.json

    # 3. Score every transcript with a judge that took no part, then compare.
    python benchmarks/coverage_bench.py score
    python benchmarks/coverage_bench.py report --baseline baseline@3

`--lengths` is rounds for round-based strategies and messages for message-based
ones (3 rounds x 5 agents = 15 agent turns). Give several to trace the plateau:
`--lengths 5,10,15,25,40`.

Metrics, per transcript, from the judge's per-turn labels:
  coverage@2   share of map items ARGUED: engaged by 2+ speakers, 1+ of them challenging
  coverage@1   share of map items at least mentioned
  redundancy   share of on-map turns that only touch items already argued
  off_map      share of turns that touch no map item
  words/turn   mean words per agent message (must not rise)
  voice_sim    mean pairwise bag-of-words cosine between agents (lower = more distinct; must not rise)
"""

import argparse
import itertools
import json
import math
import os
import re
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "output" / "bench"

MAP_PROMPT = """You are mapping the conceptual space of a discussion topic BEFORE anyone discusses it.
List 30 distinct items a thorough, adversarial group of experts would need to engage with:
considerations, competing positions, cruxes, stakeholders, failure modes, second-order effects,
and empirical questions. Items must not overlap. Each item is one line, at most 15 words.
Reply with JSON only: {"items": ["...", "..."]}"""

JUDGE_PROMPT = """You are scoring a group chat against a fixed map of a topic. You did not take part.
For EACH numbered turn, list which map items that turn substantively engages, and how:
  raise     - introduces or asserts the item
  challenge - disputes, doubts, or attacks a position on the item
  support   - agrees with or builds on a position on the item
A passing mention with no position is not engagement. A turn may engage zero items.
Reply with JSON only: {"turns": [{"turn": 1, "engages": [{"id": "M3", "act": "challenge"}]}]}"""

STOPWORDS = set("""a an the and or but if of to in on for with at by from is are was were be been it its
this that these those i you he she we they me him her us them my your our their not no yes so do does
did as can could would should will just like than then there here what which who how why when all any
""".split())


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "topic"


def load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO / ".env")
    except ImportError:
        pass


def judge_llm(args):
    sys.path.insert(0, str(REPO))
    from pandemonium.config import create_chat_model
    provider = args.judge_provider or ("anthropic" if os.getenv("ANTHROPIC_API_KEY") else "openai")
    return create_chat_model(provider=provider, model=args.judge_model, temperature=0.0)


def ask_json(llm, system, user):
    from langchain_core.messages import HumanMessage, SystemMessage
    for _ in range(3):
        text = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)]).content
        if isinstance(text, list):  # some providers return content blocks
            text = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in text)
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    raise RuntimeError("judge returned no valid JSON after 3 tries")


def read_topics(path):
    topics = json.loads(Path(path).read_text())
    return [t if isinstance(t, str) else t["topic"] for t in topics]


# --- map -------------------------------------------------------------------

def cmd_map(args):
    load_env()
    out = Path(args.out) / "maps"
    out.mkdir(parents=True, exist_ok=True)
    llm = judge_llm(args)
    for topic in read_topics(args.topics):
        path = out / f"{slugify(topic)}.json"
        if path.exists():
            print(f"keep  {path} (maps are fixed once built)", file=sys.stderr)
            continue
        items = ask_json(llm, MAP_PROMPT, f"Topic: {topic}")["items"]
        path.write_text(json.dumps({"topic": topic, "items": [
            {"id": f"M{i + 1}", "text": t} for i, t in enumerate(items)]}, indent=2))
        print(f"wrote {path} ({len(items)} items)", file=sys.stderr)


# --- run -------------------------------------------------------------------

def cmd_run(args):
    load_env()
    out = Path(args.out) / "runs"
    for length in [int(x) for x in args.lengths.split(",")]:
        label = f"{args.label}@{length}"
        for topic, seed in itertools.product(read_topics(args.topics), [int(s) for s in args.seeds.split(",")]):
            path = out / label / slugify(topic) / f"seed{seed}.jsonl"
            if path.exists() and not args.force:
                print(f"keep  {path}", file=sys.stderr)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                path.unlink()
            cmd = [sys.executable, __file__, "_worker", "--code-dir", str(Path(args.code_dir).resolve()),
                   "--strategy", args.strategy, "--length", str(length), "--seed", str(seed),
                   "--topic", topic, "--transcript", str(path)]
            print(f"run   {label} {slugify(topic)} seed{seed}", file=sys.stderr)
            result = subprocess.run(cmd, env=os.environ.copy())
            if result.returncode != 0:
                print(f"FAIL  {path} (exit {result.returncode})", file=sys.stderr)
                if path.exists():
                    path.unlink()


def cmd_worker(args):
    """Run one room with the pandemonium package found in --code-dir."""
    sys.path.insert(0, args.code_dir)
    import inspect
    import random
    from pandemonium.config import Config
    from pandemonium.conversation import Conversation
    from pandemonium.transcript import TranscriptLogger
    Config.LOG_LEVEL = "WARNING"
    Config.setup_logging()

    random.seed(args.seed)  # the baseline checkout may predate Conversation(seed=)
    kwargs = {}
    if "seed" in inspect.signature(Conversation.__init__).parameters:
        kwargs["seed"] = args.seed
    logger = TranscriptLogger(args.transcript)
    conv = Conversation(topic=args.topic, strategy_name=args.strategy, transcript_logger=logger, **kwargs)
    if conv.turn_strategy.is_message_based:
        conv.set_max_messages(args.length)
    else:
        conv.set_max_rounds(args.length)
    for _ in conv.run():
        pass
    logger.close()


# --- score -----------------------------------------------------------------

def agent_turns(transcript_path):
    entries = [json.loads(line) for line in Path(transcript_path).read_text().splitlines() if line.strip()]
    return [e for e in entries if e.get("speaker_type") == "agent"]


def score_transcript(turns, items, labels):
    """Pure metric computation from judge labels; see module docstring."""
    ids = {item["id"] for item in items}
    engaged = {i: set() for i in ids}
    challenged = {i: set() for i in ids}
    argued = set()
    redundant = on_map = 0
    for n, turn in enumerate(turns, start=1):
        touches = [e for e in labels.get(n, []) if e.get("id") in ids]
        if touches:
            on_map += 1
            if all(e["id"] in argued for e in touches):
                redundant += 1
        for e in touches:
            engaged[e["id"]].add(turn["speaker"])
            if e.get("act") == "challenge":
                challenged[e["id"]].add(turn["speaker"])
        for i in {e["id"] for e in touches}:
            if challenged[i] and len(engaged[i]) >= 2:
                argued.add(i)

    words = [len(t["content"].split()) for t in turns]
    return {
        "items": len(ids),
        "turns": len(turns),
        "coverage@2": len(argued) / len(ids) if ids else 0.0,
        "coverage@1": sum(1 for i in ids if engaged[i]) / len(ids) if ids else 0.0,
        "redundancy": redundant / on_map if on_map else 0.0,
        "off_map": 1 - on_map / len(turns) if turns else 0.0,
        "words/turn": statistics.mean(words) if words else 0.0,
        "voice_sim": voice_similarity(turns),
    }


def _bag(text):
    return Counter(w for w in re.findall(r"[a-z']+", text.lower()) if w not in STOPWORDS and len(w) > 2)


def voice_similarity(turns):
    by_speaker = {}
    for t in turns:
        by_speaker.setdefault(t["speaker"], Counter()).update(_bag(t["content"]))
    bags = list(by_speaker.values())
    sims = []
    for a, b in itertools.combinations(bags, 2):
        dot = sum(a[w] * b[w] for w in a if w in b)
        norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
        sims.append(dot / norm if norm else 0.0)
    return statistics.mean(sims) if sims else 0.0


def cmd_score(args):
    load_env()
    out = Path(args.out)
    llm = None
    for transcript in sorted((out / "runs").glob("*/*/seed*.jsonl")):
        label, slug = transcript.parent.parent.name, transcript.parent.name
        if args.labels and label not in args.labels.split(","):
            continue
        score_path = out / "scores" / label / slug / (transcript.stem + ".json")
        if score_path.exists() and not args.force:
            continue
        map_path = out / "maps" / f"{slug}.json"
        if not map_path.exists():
            print(f"skip  {transcript}: no map", file=sys.stderr)
            continue
        items = json.loads(map_path.read_text())["items"]
        turns = agent_turns(transcript)
        llm = llm or judge_llm(args)
        user = ("Map:\n" + "\n".join(f"{i['id']}: {i['text']}" for i in items)
                + "\n\nChat:\n" + "\n".join(f"{n}. {t['speaker']}: {t['content']}" for n, t in enumerate(turns, 1)))
        raw = ask_json(llm, JUDGE_PROMPT, user)
        labels = {int(t["turn"]): t.get("engages") or [] for t in raw.get("turns", []) if "turn" in t}
        metrics = score_transcript(turns, items, labels)
        score_path.parent.mkdir(parents=True, exist_ok=True)
        score_path.write_text(json.dumps({"metrics": metrics, "labels": labels}, indent=2))
        print(f"score {label} {slug} {transcript.stem}: coverage@2={metrics['coverage@2']:.2f}", file=sys.stderr)


# --- report ----------------------------------------------------------------

METRICS = ["coverage@2", "coverage@1", "redundancy", "off_map", "words/turn", "voice_sim"]


def cmd_report(args):
    rows = {}
    for path in sorted((Path(args.out) / "scores").glob("*/*/seed*.json")):
        label = path.parent.parent.name
        rows.setdefault(label, []).append(json.loads(path.read_text())["metrics"])
    if not rows:
        sys.exit("no scores yet; run `score` first")
    summary = {label: {m: statistics.mean(r[m] for r in runs) for m in METRICS} | {"n": len(runs)}
               for label, runs in rows.items()}
    header = f"{'label':<20}{'n':>4}" + "".join(f"{m:>12}" for m in METRICS)
    print(header)
    for label, s in sorted(summary.items()):
        print(f"{label:<20}{s['n']:>4}" + "".join(f"{s[m]:>12.3f}" for m in METRICS))
    base = summary.get(args.baseline) if args.baseline else None
    if base:
        print(f"\nvs {args.baseline}:")
        for label, s in sorted(summary.items()):
            if label == args.baseline:
                continue
            ratio = s["coverage@2"] / base["coverage@2"] if base["coverage@2"] else float("inf")
            ok_words = s["words/turn"] <= base["words/turn"] * 1.05
            ok_voice = s["voice_sim"] <= base["voice_sim"] * 1.05
            print(f"  {label:<18} coverage@2 x{ratio:.1f}  redundancy {s['redundancy'] - base['redundancy']:+.2f}  "
                  f"words/turn {'OK' if ok_words else 'ROSE'}  voice {'OK' if ok_voice else 'CONVERGED'}")
    if args.json:
        print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--judge-provider")
    parser.add_argument("--judge-model")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("map"); p.add_argument("--topics", required=True); p.set_defaults(fn=cmd_map)

    p = sub.add_parser("run")
    p.add_argument("--topics", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--code-dir", default=str(REPO))
    p.add_argument("--strategy", default="broker_mediated")
    p.add_argument("--lengths", default="3")
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("_worker")
    for flag in ("--code-dir", "--strategy", "--topic", "--transcript"):
        p.add_argument(flag, required=True)
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.set_defaults(fn=cmd_worker)

    p = sub.add_parser("score"); p.add_argument("--labels"); p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("report"); p.add_argument("--baseline"); p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_report)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
