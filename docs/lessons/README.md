# Lesson files

One file per area, indexed by [LESSONS.md](../../LESSONS.md). An entry records a mistake that was
actually made: what the user saw, the specific code or assumption behind it, what it cost, and the
check that stops it recurring. Write it in the same PR as the fix.

## Template

````md
## YYYY-MM-DD — what went wrong, in the past tense

**Symptom.** What the user saw, paraphrased as a reproducible symptom.

**Cause.** The specific file, symbol or assumption that was wrong.

**Cost.** What it took to find, or what shipped wrong because of it.

**Rule.** What to do instead, phrased so it can be checked.

**Check.** The command, test or inspection that proves the rule was followed.
````

## Rules

- Only write a lesson after the failure is confirmed. A suspicion is not a lesson.
- Name the file and symbol that was wrong, so the next reader can look at it.
- State the check. "Be careful" is not a check.
- If a fix covers one caller, one route or one room type, say which ones it does **not** cover.
  Most of the entries here are that mistake.
- Follow the [repository privacy rule](../../AGENTS.md). Recreate reports and fixtures with synthetic
  data. Record expected and observed behaviour, relevant code, and the checks.
- Report the test command and observed result. Share only the output needed to explain a failure
  after checking it for private information.
