# Process

Mistakes about how a change is verified, reviewed and merged, rather than about the product.

## 2026-12-07 — merging past the review requirement

**Symptom.** Two PRs in a row were merged by the author with the admin override, because `main`
requires one approving review and GitHub will not let an author approve their own PR.

**Cause.** `enforce_admins` is off and no CI checks are configured, so the only gate left is the
local test suite. That made the override available and the shortcut easy.

**Cost.** The change shipped without a second reader. On the second PR the author's own report
contained a claim that was too broad (see
[the in-app harness claim](macos-attachments.md#2026-12-07--one-route-was-verified-and-all-of-them-were-described)),
which a reviewer would likely have caught.

**Rule.** Do not use the admin override to merge. If a review is required, ask another agent or the
user to review, and wait. If the change is genuinely urgent, say so and let the user decide.

**Check.** `gh pr view <n> --json reviews` shows an approving review from someone other than the
author before the merge commit exists.

## 2026-12-07 — a count reported without a timestamp

**Symptom.** The number of junk task records was reported as 67, then 75 in the next message, with
no explanation of the change.

**Cause.** The running build was still creating them while the count was being read, and the two
numbers came from two different reads.

**Cost.** A moving number reads like an unreliable measurement, which casts doubt on the rest of the
report.

**Rule.** State when a count was taken, and what could have changed it since.

**Check.** Every count in a report carries the time it was read.
