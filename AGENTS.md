# Agent S repository instructions

- Start with [LESSONS.md](LESSONS.md). Read the topics that cover the behaviour and its callers.
- Before committing, pushing, or posting a PR, check the diff and everything you plan to share,
  including the PR title, body, comments, fixtures, logs, screenshots, and links. Keep credentials,
  private conversations, personal or customer data, internal URLs, and machine-specific paths and
  identifiers out of the repository and PR. Use synthetic examples, repository-relative paths, and
  the minimum detail needed to reproduce the issue. If sensitive material was already shared, notify
  the maintainer privately without repeating it.
- For desktop UI changes, use the [UI regression guide](docs/lessons/ui-ux.md) to identify the
  expected behaviour, affected routes, and checks. Keep established behaviour unless the task
  explicitly changes it. Record deliberate changes alongside their checks.
- For a UI regression fix, exercise the production entry point with a deterministic fixture when
  possible. Verify that the check catches the old behaviour and passes with the fix. If the check
  requires a native window, account, or computer you cannot access, record the exact unverified
  scenario and the steps to reproduce it.
- For a UI pull request, include the affected user flow, test commands and results, and any remaining
  verification gaps. Use [the process lessons](docs/lessons/process.md) for review and merge.
