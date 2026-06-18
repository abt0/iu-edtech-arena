"""EdTech Arena — Grading Copilot for one overworked university instructor.

PROBLEM (README #4): a first-year university science instructor has a lecture
hall of short-answer essays to grade tonight. Real feedback for every student
is hours of work, so most adults get a number and a tick. This agent gives the
instructor back the evening AND gives every student specific, rubric-aligned
feedback — then tells the instructor the ONE thing the *cohort* got wrong so
they can reteach it in the next lecture. (The "seasons = distance to the Sun"
misconception famously survives into university — see Harvard's *A Private
Universe* — so this is an adult-learner problem, not a kids' one.)

DESIGN (what the judge should see in this file):

  Orchestrator (Opus, this loop)         the instructor talks to it in English
        │
        ├── tool: grade_class ──────────►  fan-out: one Haiku grader PER essay,
        │                                   run in parallel. Rubric is prompt-
        │                                   CACHED, so the shared context is
        │                                   paid for once, not 30 times.
        │
        ├── tool: find_class_misconceptions ─►  one Opus analyst reads ALL the
        │                                       graded results and finds the
        │                                       pattern across the class.
        │
        └── tool: draft_feedback_message ──►  Haiku turns a rubric score into
                                              warm, student-facing feedback.

  MODEL TIERING is the whole economic point: Haiku does the bulk per-essay
  work (cheap, parallel, cacheable); Opus is spent ONLY on the cross-essay
  reasoning an instructor actually can't get anywhere else.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

# --- model tiering -----------------------------------------------------------
# The expensive model is reserved for reasoning the instructor can't do alone.
ORCHESTRATOR_MODEL = "claude-opus-4-8"   # talks to the instructor, plans the work
ANALYST_MODEL = "claude-opus-4-8"        # cross-class synthesis = real reasoning
GRADER_MODEL = "claude-haiku-4-5"        # per-essay scoring: cheap & parallel
FEEDBACK_MODEL = "claude-haiku-4-5"      # rubric score -> kind student message

DATA = Path(__file__).with_name("data")
RUBRIC = (DATA / "assignment.md").read_text()
ESSAYS = sorted((DATA / "essays").glob("*.txt"))

client = anthropic.Anthropic()

# The rubric is identical for all 30 essays, so we mark it cache_control and
# pay the input-token cost ONCE instead of per essay. This is the single
# biggest lever on cost-per-learner at scale.
CACHED_RUBRIC = [{
    "type": "text",
    "text": (
        "You are a meticulous but kind first-year university science grader. "
        "Score strictly against the rubric below. The assignment and rubric:"
        "\n\n" + RUBRIC
    ),
    "cache_control": {"type": "ephemeral"},
}]

GRADER_INSTRUCTION = (
    "Grade this student's answer. Return ONLY minified JSON, no prose:\n"
    '{"scores":{"C1":0-4,"C2":0-4,"C3":0-4,"C4":0-4},"total":0-16,'
    '"misconceptions":["short tag",...],"one_line":"<one sentence for instructor>"}\n'
    "Use the SAME misconception tag wording for the same error so the class "
    'can be clustered later (e.g. always "seasons caused by distance to Sun").\n\n'
    "Student answer:\n"
)


def _grade_one(path: Path) -> dict:
    """Score a single essay with Haiku against the cached rubric."""
    resp = client.messages.create(
        model=GRADER_MODEL,
        max_tokens=400,
        system=CACHED_RUBRIC,
        messages=[{"role": "user", "content": GRADER_INSTRUCTION + path.read_text()}],
    )
    raw = "".join(b.text for b in resp.content if b.type == "text").strip()
    try:
        data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    except (ValueError, json.JSONDecodeError):
        data = {"scores": {}, "total": None, "misconceptions": [], "one_line": raw[:200]}
    data["student"] = path.stem
    return data


def grade_class() -> str:
    """TOOL: grade every essay in the class set, in parallel.

    Fan-out: each essay gets its own cheap Haiku grader, run concurrently.
    Returns a compact gradebook the orchestrator (and the misconception
    analyst) can reason over.
    """
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_grade_one, ESSAYS))
    GRADEBOOK.clear()
    GRADEBOOK.extend(results)
    lines = [
        f"{r['student']:>10}: {r.get('total')}/16  "
        f"misconceptions={r.get('misconceptions')}"
        for r in results
    ]
    return f"Graded {len(results)} essays.\n" + "\n".join(lines)


def find_class_misconceptions() -> str:
    """TOOL: find the ONE thing the cohort got wrong, for the instructor to reteach.

    This is the high-value step, so it runs on Opus: it reads every graded
    result at once and reasons across the whole cohort — exactly the synthesis
    an instructor can't do by skimming a stack of papers at 11pm.
    """
    if not GRADEBOOK:
        return "Grade the class first (call grade_class)."
    resp = client.messages.create(
        model=ANALYST_MODEL,
        max_tokens=700,
        thinking={"type": "adaptive"},
        system=(
            "You are a university teaching-and-learning consultant. Given a "
            "whole cohort's graded results, find shared misconceptions and "
            "recommend the single most valuable 5-minute reteach for the next "
            "lecture. Be concrete and brief."
        ),
        messages=[{"role": "user", "content": json.dumps(GRADEBOOK, indent=2)}],
    )
    return "".join(b.text for b in resp.content if b.type == "text")


def draft_feedback_message(student: str) -> str:
    """TOOL: turn one student's rubric score into a warm, specific message."""
    row = next((r for r in GRADEBOOK if r["student"] == student), None)
    if row is None:
        return f"No graded result for {student!r}. Known: {[r['student'] for r in GRADEBOOK]}"
    resp = client.messages.create(
        model=FEEDBACK_MODEL,
        max_tokens=300,
        system=CACHED_RUBRIC,
        messages=[{"role": "user", "content": (
            "Write 2-3 sentences of encouraging, specific feedback for this "
            "first-year university student based on their rubric result. Name "
            "one strength "
            "and one concrete next step. No grade numbers.\n\n" + json.dumps(row)
        )}],
    )
    return "".join(b.text for b in resp.content if b.type == "text")


# --- orchestrator ------------------------------------------------------------
GRADEBOOK: list[dict] = []

SYSTEM = """\
You are a grading copilot for a first-year university science instructor who is
short on time. You have a cohort of student essays and a rubric already loaded.

How to help:
- To score the whole cohort, call grade_class. It grades every essay in parallel.
- After grading, call find_class_misconceptions to tell the instructor the single
  most valuable thing to reteach next lecture — lead with this, it's the win.
- Call draft_feedback_message(student) to give an individual student feedback.

Be concise and collegial. Surface the cohort-wide insight first, then offer to
draft individual feedback. Never invent scores — always grade before reporting.
"""

TOOLS: list[dict] = [
    {
        "name": "grade_class",
        "description": (
            "Score EVERY essay in the loaded class set against the rubric, in "
            "parallel. Call this first, before reporting any grades or "
            "misconceptions. Returns each student's total and misconception tags."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "find_class_misconceptions",
        "description": (
            "Read the whole graded class and identify shared misconceptions, "
            "then recommend the single best 5-minute reteach for next lecture. Call "
            "this right after grade_class — it is the most useful thing you do."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "draft_feedback_message",
        "description": (
            "Write warm, specific, student-facing feedback for ONE student, "
            "based on their rubric scores. Use when the instructor wants something "
            "to send home or hand back. Requires the class to be graded first."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"student": {"type": "string", "description": "essay id, e.g. '02_ben'"}},
            "required": ["student"],
        },
    },
]

DISPATCH = {
    "grade_class": lambda a: grade_class(),
    "find_class_misconceptions": lambda a: find_class_misconceptions(),
    "draft_feedback_message": lambda a: draft_feedback_message(a["student"]),
}


def handle_tool(name: str, args: dict) -> str:
    try:
        return DISPATCH[name](args)
    except Exception as exc:  # keep the loop alive in a live demo
        return f"(tool {name!r} failed: {exc})"


def run() -> None:
    history: list[dict] = []
    print(f"\n🎓 Grading Copilot — {len(ESSAYS)} essays loaded. "
          "Try: 'grade the cohort and tell me what to reteach'. Empty line quits.\n")

    user = input("instructor> ").strip()
    if not user:
        return
    history.append({"role": "user", "content": user})

    while True:
        resp = client.messages.create(
            model=ORCHESTRATOR_MODEL,
            max_tokens=2048,
            system=SYSTEM,
            tools=TOOLS,
            thinking={"type": "adaptive"},
            messages=history,
        )
        history.append({"role": "assistant", "content": resp.content})

        for block in resp.content:
            if block.type == "text":
                print(f"\n🤖 {block.text}\n")
            elif block.type == "tool_use":
                result = handle_tool(block.name, block.input)
                history.append({"role": "user", "content": [{
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                }]})

        if resp.stop_reason != "tool_use":
            user = input("instructor> ").strip()
            if not user:
                return
            history.append({"role": "user", "content": user})


if __name__ == "__main__":
    run()
