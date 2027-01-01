# Apple Intelligence task assignment benchmark

The 48 synthetic group chat messages are split evenly into development and holdout sets. Each set has four cases for each of six categories covering access, group ownership, availability, history, defaults, and evidence. The fixtures list acceptable responders and explicitly unreachable responders where the requested resource makes that clear. The labels reflect a routing policy that gives required access priority, respects specific group ownership, keeps suitable responders on follow-ups, and uses readiness to break ties. An eligible generic default can queue if busy.

The runner sends Agent S's production JSON payload to a fresh on-device Foundation Models session for each trial. It uses the app's UUID parser and rule-based fallback. A reply at or beyond the app's four-second deadline is scored as a fallback. The benchmark lets that model call finish to record its raw answer and elapsed time. The app cancels the request at the deadline. Candidate IDs are regenerated per trial, candidate order rotates across passes, and prompt order alternates within a pass. The app's ready-before-busy ordering still applies.

The fixtures exercise automatic assignment after eligibility filtering. Explicit mentions, quoted-reply routing, bare continuation commands, and attachment eligibility filtering happen before Apple Intelligence is called and are outside this benchmark. The attachment fixture measures assignment among candidates that already passed the attachment filter. The cases use only synthetic text and run on the Mac with no model API key.

## Run

Use a Mac with Apple Intelligence enabled and a Swift SDK that includes Foundation Models.

```sh
cd app/macos/benchmarks/task-assignment
./run.sh dev 1 prompts/ordered.txt prompts/compact.txt > /tmp/task-assignment-dev.jsonl
python3 score.py /tmp/task-assignment-dev.jsonl --misses
```

The first prompt is always the current production prompt. Each additional file supplies alternative session instructions. A file can also append text after the production JSON by placing it below a line containing `--- payload suffix ---`. Use `holdout` in place of `dev` after choosing a revision, and increase the pass count to check repeatability. The main score is the number of correct final assignments including fallback. The report also shows raw model accuracy, explicitly unreachable assignments, fallback-only accuracy, and response latency.

## Results on this Mac

Tested on Apple Silicon with macOS 27.2.1 and the production routing code from `05cf0b6`. Each development round used a fresh set of candidate UUIDs, so compare each revision to its paired production run. Each row covers 24 matched trials.

| Development prompt | Correct assignments | Paired production | Unreachable assignments | Paired production unreachable |
| --- | ---: | ---: | ---: | ---: |
| Ordered checklist | 16 | 16 | 3 | 3 |
| Compact instructions | 13 | 16 | 4 | 3 |
| Eligibility first | 9 | 17 | 7 | 2 |
| Worked examples | 16 | 16 | 5 | 4 |
| Reminder after the JSON payload | 15 | 16 | 2 | 4 |

The ordered checklist advanced to the holdout on development accuracy and unreachable assignments. The holdout scores apply the four-second deadline. The model's first reply can take longer to generate than later replies, so the runner alternates which variant goes first.

```sh
./run.sh holdout 2 prompts/ordered.txt > /tmp/task-assignment-holdout.jsonl
python3 score.py /tmp/task-assignment-holdout.jsonl --misses
```

| Holdout method | Correct assignments | Unreachable assignments | Invalid replies | p95 response time |
| --- | ---: | ---: | ---: | ---: |
| Production prompt with fallback | 32/48 | 7 | 6 | 2.35 s |
| Ordered checklist with fallback | 30/48 | 7 | 13 | 2.26 s |
| Rule-based fallback alone | 30/48 | | | |

The checklist corrected six assignments and regressed eight on matched trials. Its 13 invalid responses included 11 UUIDs wrapped in JSON. The production prompt returned five JSON-wrapped UUIDs among its six invalid responses. Neither prompt timed out on the holdout. The two passes reused the same 24 synthetic cases with different candidate IDs and ordering, so these results measure repeatability on those cases.
