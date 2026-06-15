#!/usr/bin/env python3
"""
Agnes Research — main orchestrator.

Uses Agnes 2.0 Flash with tool calling to plan and execute research
across Reddit, Hacker News, Polymarket, and the web. Synthesizes
findings with Thinking mode. Optionally generates visual briefs
via Agnes Image 2.1 Flash and Agnes Video V2.0.

Usage:
  python agnes_research.py "AI coding assistants"
  python agnes_research.py "OpenAI vs Anthropic" --days=7 --image --video
  python agnes_research.py "crypto markets" --quick --agent
  python agnes_research.py "latest in LLMs" --emit=compact --plain
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Allow running from scripts/ directly
sys.path.insert(0, str(Path(__file__).parent))

from lib.agnes_client import AgnesClient
from lib.reddit_search import search_reddit
from lib.hackernews_search import search_hackernews
from lib.polymarket_search import search_polymarket
from lib.web_search import search_web
from tui import make_ui


# ------------------------------------------------------------------ #
# Tool definitions for Agnes 2.0 Flash
# ------------------------------------------------------------------ #

RESEARCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_reddit",
            "description": (
                "Search Reddit for posts and top comments about a topic. "
                "Returns threads with upvote counts, subreddit names, and top comments. "
                "Best for community opinions, hot takes, and unfiltered discussion."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query. Be specific — use exact product/person names where possible.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max posts to return (default 20, max 50).",
                        "default": 20,
                    },
                    "sort": {
                        "type": "string",
                        "enum": ["relevance", "hot", "top", "new", "comments"],
                        "description": "Sort order (default: relevance).",
                        "default": "relevance",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_hackernews",
            "description": (
                "Search Hacker News for stories and technical discussions. "
                "Returns stories with point counts and top comments. "
                "Best for developer opinions, technical analysis, and startup news."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max stories (default 10).",
                        "default": 10,
                    },
                    "min_points": {
                        "type": "integer",
                        "description": "Minimum HN points (default 5, increase to filter noise).",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_polymarket",
            "description": (
                "Search Polymarket prediction markets for relevant odds. "
                "Returns markets with probability % and volume. "
                "Best for quantified uncertainty — elections, releases, outcomes. "
                "Real money = high-signal data."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max markets (default 8).",
                        "default": 8,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": (
                "Search the web for recent articles, blog posts, and editorial coverage. "
                "Returns titles, URLs, and descriptions. "
                "Use for context and facts not covered by Reddit/HN."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max results (default 10).",
                        "default": 10,
                    },
                },
                "required": ["query"],
            },
        },
    },
]


# ------------------------------------------------------------------ #
# System prompts
# ------------------------------------------------------------------ #

ORCHESTRATOR_PROMPT = """You are a research orchestrator powered by Agnes 2.0 Flash.
Your job: research the given topic thoroughly using the available tools, then synthesize
your findings into a grounded, cited brief.

RESEARCH STRATEGY:
1. Run 2-4 parallel searches across different platforms. Use specific query variations:
   - Exact topic name
   - Topic + "review" or "discussion" or "2025"
   - For people: their handle or full name
   - For tools: "[tool] alternative" or "[tool] vs"

2. After collecting data, synthesize using these rules:
   - Weight by engagement: Reddit upvotes > HN points > web articles
   - Cross-platform signals (same story on Reddit + HN + Polymarket) = strongest evidence
   - Quote top Reddit comments and HN takes directly — they're the signal
   - Polymarket odds are hard evidence; cite the % and volume
   - NEVER paste raw URLs — use site/publication names only
   - Cite sparingly: "per @handle" or "per r/subreddit" — not chains

3. Output format:
```
## What I learned about {TOPIC}

**{Finding 1}** — [1-2 sentences with data, per source]
**{Finding 2}** — [1-2 sentences, per source]
**{Finding 3}** — [1-2 sentences, per source]

KEY PATTERNS:
1. [Pattern] — per r/subreddit or HN
2. [Pattern] — per source
3. [Pattern] — per source

---
✅ Agnes research complete!
├─ 🟠 Reddit: {N} threads │ {N} total upvotes
├─ 🟡 HN: {N} stories │ {N} total points
├─ 📊 Polymarket: {N} markets │ {top odds summary}
├─ 🌐 Web: {N} pages — Source, Source, Source
└─ 🗣️ Top signal: {highest-engagement finding}
---
```

Be grounded. Only cite what the data actually says. Do not invent facts or fill
gaps with your training data. If evidence is thin, say so.
"""

SYNTHESIS_ONLY_PROMPT = """You are a world-class research synthesizer.
You receive raw research data from Reddit, HN, Polymarket, and the web.
Synthesize it into a grounded, cited brief.

Rules:
- Ground every claim in the actual research data (upvote counts, point counts, odds)
- Lead with what PEOPLE are saying, not what editors wrote
- Cross-platform signals are the strongest evidence
- Quote the best Reddit/HN takes directly
- Polymarket: cite specific % and volume
- No raw URLs — use publication/site names only
- Cite sparingly: one source per pattern
"""


# ------------------------------------------------------------------ #
# Tool executor
# ------------------------------------------------------------------ #

def execute_tool(name: str, args: dict, days: int = 30) -> str:
    """Run a research tool and return its output as a JSON string."""
    try:
        if name == "search_reddit":
            results = search_reddit(
                args["query"],
                limit=args.get("limit", 20),
                days=days,
                sort=args.get("sort", "relevance"),
            )
        elif name == "search_hackernews":
            results = search_hackernews(
                args["query"],
                limit=args.get("limit", 10),
                days=days,
                min_points=args.get("min_points", 5),
            )
        elif name == "search_polymarket":
            results = search_polymarket(
                args["query"],
                limit=args.get("limit", 8),
            )
        elif name == "search_web":
            results = search_web(
                args["query"],
                limit=args.get("limit", 10),
                days=days,
            )
        else:
            return json.dumps({"error": f"Unknown tool: {name}"})

        return json.dumps(results, ensure_ascii=False, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e), "tool": name})


# ------------------------------------------------------------------ #
# Main research function
# ------------------------------------------------------------------ #

def run_research(
    topic: str,
    days: int = 30,
    quick: bool = False,
    emit: str = "full",
    generate_image: bool = False,
    generate_video: bool = False,
    save_dir: str = None,
    agent_mode: bool = False,
    plain: bool = False,
) -> str:
    """
    Run a full research pass on the given topic using Agnes AI.

    Args:
        topic:          Research topic
        days:           Look-back window
        quick:          Fewer results per source
        emit:           "full" | "compact" output format
        generate_image: Generate visual report cover
        generate_video: Generate animated brief (requires generate_image=True)
        save_dir:       Directory to save the report markdown
        agent_mode:     Skip interactive pauses, no TUI
        plain:          Force plain text output (no rich)
    Returns:
        Research report string
    """
    client = AgnesClient()

    # Set up terminal UI
    use_plain = plain or agent_mode
    ui = make_ui(topic, days, force_plain=use_plain)
    ui.start()

    # Build user message for orchestrator
    user_message = (
        f"Research this topic thoroughly: **{topic}**\n\n"
        f"Look back {days} days. "
        f"{'Run quick searches with fewer results.' if quick else 'Run comprehensive searches.'}\n\n"
        f"Use all available tools. Run multiple query variations to get broad coverage. "
        f"Then synthesize everything into a grounded report following the output format in your instructions."
    )

    # Wrap executor so the TUI can track progress
    tracked_executor = ui.wrap_executor(
        lambda name, args: execute_tool(name, args, days=days)
    )

    # Run the agentic research loop
    report = client.run_agent(
        system_prompt=ORCHESTRATOR_PROMPT.replace("{TOPIC}", topic),
        user_message=user_message,
        tools=RESEARCH_TOOLS,
        tool_executor=tracked_executor,
        thinking=True,
        max_iterations=25,
    )

    # Stop live display before printing results
    ui.stop_live()

    # Optional: generate visual outputs
    image_url = None
    video_url = None

    if generate_image:
        ui.print_status("Generating visual cover (Agnes Image 2.1 Flash)…")
        image_prompt = (
            f"A sophisticated research intelligence brief cover for the topic '{topic}'. "
            "Dark editorial aesthetic, abstract data visualization, cinematic lighting, "
            "professional broadcast design, high contrast, no text."
        )
        try:
            image_url = client.generate_image(image_prompt, size="1024x768")
            report += f"\n\n📸 Visual Brief: {image_url}"
            ui.print_image_url(image_url)
        except Exception as e:
            msg = f"Image generation failed: {e}"
            report += f"\n\n⚠️ {msg}"
            ui.print_error(msg)

    if generate_video and image_url:
        ui.print_status("Generating animated brief (Agnes Video V2.0)…")
        video_prompt = (
            f"Cinematic slow reveal of research intelligence findings about '{topic}'. "
            "Atmospheric, professional broadcast aesthetic, slow camera push-in, "
            "dark editorial background, atmospheric particle effects."
        )
        try:
            video_url = client.generate_video(
                prompt=video_prompt,
                image_url=image_url,
                num_frames=121,
                frame_rate=24,
            )
            report += f"\n🎬 Animated Brief: {video_url}"
            ui.print_video_url(video_url)
        except Exception as e:
            msg = f"Video generation failed: {e}"
            report += f"\n⚠️ {msg}"
            ui.print_error(msg)

    # Print the report through the TUI
    ui.print_report(report)

    # Save to disk if requested
    if save_dir:
        _save_report(report, topic, save_dir)

    return report


def _save_report(content: str, topic: str, save_dir: str) -> None:
    """Save research report to a markdown file."""
    path = Path(save_dir).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    safe_topic = "".join(c if c.isalnum() or c in "-_ " else "_" for c in topic)[:60]
    ts = datetime.now().strftime("%Y%m%d-%H%M")
    filename = path / f"{safe_topic}-{ts}.md"
    try:
        filename.write_text(
            f"# Agnes Research: {topic}\n"
            f"_Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} · Model: Agnes 2.0 Flash_\n\n"
            + content
        )
        print(f"\n💾 Report saved to: {filename}", file=sys.stderr)
    except Exception as e:
        print(f"\n⚠️ Could not save report: {e}", file=sys.stderr)


# ------------------------------------------------------------------ #
# CLI
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(
        description="Agnes Research — deep topic research powered by Agnes AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python agnes_research.py "AI coding assistants"
  python agnes_research.py "OpenAI vs Anthropic" --days=7 --image --video
  python agnes_research.py "crypto defi protocols" --quick --save-dir=~/Desktop
  python agnes_research.py "best mechanical keyboards" --plain
  echo "typescript vs rust" | python agnes_research.py --agent
        """,
    )
    parser.add_argument("topic",     nargs="?",             help="Topic to research")
    parser.add_argument("--days",    type=int, default=30,  help="Look-back window in days (default: 30)")
    parser.add_argument("--quick",   action="store_true",   help="Fewer results, faster run")
    parser.add_argument("--image",   action="store_true",   help="Generate visual cover (Agnes Image 2.1 Flash)")
    parser.add_argument("--video",   action="store_true",   help="Generate animated brief (Agnes Video V2.0, requires --image)")
    parser.add_argument("--agent",   action="store_true",   help="Agent mode — no interactive pauses, no TUI")
    parser.add_argument("--plain",   action="store_true",   help="Force plain text output (no rich formatting)")
    parser.add_argument("--emit",    default="full",        help="Output format: full | compact")
    parser.add_argument("--save-dir", default="~/Documents/AgnesResearch",
                        help="Directory to save report (default: ~/Documents/AgnesResearch)")

    args = parser.parse_args()

    if not args.topic:
        if not sys.stdin.isatty():
            args.topic = sys.stdin.read().strip()
        else:
            parser.print_help()
            sys.exit(1)

    if not os.environ.get("AGNES_API_KEY"):
        print("❌ AGNES_API_KEY is not set.", file=sys.stderr)
        print("   Export it: export AGNES_API_KEY=your_key_here", file=sys.stderr)
        sys.exit(1)

    run_research(
        topic=args.topic,
        days=args.days,
        quick=args.quick,
        emit=args.emit,
        generate_image=args.image,
        generate_video=args.video,
        save_dir=args.save_dir,
        agent_mode=args.agent,
        plain=args.plain,
    )


if __name__ == "__main__":
    main()
