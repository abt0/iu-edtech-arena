# Team: team-timur

## Problem
A first-year university science instructor with a 150-student cohort can't
write real feedback on every short answer — most adults get a tick and a
number, and the *cohort-wide* misconception ("summer = Earth is closer to the
Sun", which Harvard's *A Private Universe* showed survives into university)
goes unseen. The winner is the median student who is currently invisible.

## Approach
A grading copilot the instructor talks to in plain English. An **Opus**
orchestrator fans out one cheap **Haiku** grader per essay (parallel,
rubric-aligned, structured JSON), then spends a single **Opus** analyst pass
reading the whole cohort at once to surface the shared misconception and the
best 5-minute reteach for next lecture. Tools: `grade_class`,
`find_class_misconceptions`, `draft_feedback_message`.

## Why it scales
The rubric is **prompt-cached** — shared context is paid once, not per essay.
Haiku does the bulk work; Opus is reserved only for cross-class reasoning.
Grading is ~$0.001/essay; the Batch API halves it again. Smarter models make
the analyst — the irreplaceable part — disproportionately better.
