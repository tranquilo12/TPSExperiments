---
title: "How to check the Metal articles"
---

The website and the PDFs use the same four manuscripts across both series. The tests read the archive without a model or a GPU.

## Verify the current edition

Run these commands from the repository root (or `docs/paper` with matching paths). Python needs Poppler for the PDF checks.

```sh
site="$HOME/Projects/personal-website/shriramsunder-site"
python3 docs/paper/publish.py verify
python3 docs/paper/qwen4/publish.py verify
python3 docs/paper/sync_site.py verify --site "$site"
PYTHONPATH=docs/paper python3 -m unittest docs/paper/test_publication.py
PYTHONPATH=docs/paper python3 -m unittest docs/paper/test_site_sync.py
PYTHONPATH=docs/paper/qwen4 python3 -m unittest docs/paper/qwen4/test_qwen4_publication.py
(cd "$site" && npm run test:writing && pnpm check)
```

Each series verifier checks its source files, article text, figure values, exact PDF figure titles/captions, and lockfile against `publication.lock.json` or `qwen4/publication.lock.json`.
`sync_site.py verify --site "$site"` verifies all 27 website files across both series (including the 4 PDFs, 15 SVGs, companion evidence pages, index, and glossary).

The website checks file hashes and the four index entries during `pnpm check` and `pnpm build`.
It uses a copy of the release information in `scripts/writing-evidence.json`. It needs no access to the research checkout.

Each Methods or Transfer section links to its series evidence index. The site generator places Series I at `public/papers/metal-evidence.html` and Series II at `public/papers/qwen4-evidence.html`.
It gives aggregate inputs and hashes. The research checkout retains the raw runs.
The web links use the local site. The PDF links use the public site address and require deployment.

## Where claims come from

| Part | Source | What the checker can confirm |
| --- | --- | --- |
| I | Experiment 10, `arms` | Trial means, prompt time, branch counts, draft limits and separate configurations |
| I | Experiments 02, 03, 05 and 06 | Replay ranks, speed decisions, distribution checks and task grades |
| II | Experiment 11, daily summaries and November 30 replay | Same-day rates, active rows, threshold settings, first differences and reference choices |
| II | Experiment 11, archived HTML report, section 3 | The five published rows only. Individual timings remain unavailable. |
| III | Experiments 12–14 | Pooled rates, perplexity against a common reference, task grades, the four-user forecast and training scores |
| III | Experiment 15F, timed passes and replays | Block gains, revised fallback rule, full vocabulary control, token differences and the original decision |

The Experiment 11 chat test uses 11 target checks and nine separate expert replays per active row count.
The checker verifies the two warm-ups for each test and calculates each median from its own samples.

For Experiment 15F, coverage and candidate agreement use different units.
Coverage counts generated tokens. Candidate agreement counts draft positions where all 16 choices match the full vocabulary.
The checker compares the saved test plan with the original registration.
It recalculates the seven coverage comparisons from the counts before and after the input rule.
The revised rule also requires the same fallback decision on each prompt.
The code subset must pass separately for both coverage measures and candidate agreement.

The original plan gave priority to the 32,768-entry frequency list if it passed both tests.
The checker compares that order with the original registration. The 32,768-entry list failed coverage.
Only the 49,152-entry frequency list qualified for the speed test.

The timing amendment uses blocks because measurements in one pass share timing variation.
The team chose blocks during the second base model control block, before the candidate and speed tests.
The checker compares the amendment time with the time limits for pass B4.
It checks the three sample intervals in the amendment against the first control results.
The checker verifies identical greedy outputs on 12 prompts in eight base-model control passes.
The interval from individual samples excludes zero.
The amendment specified two base model blocks for the timing control.
The saved analysis added a third block with one Uncensored pass per version.
The checker verifies the size, source and hash of the same 65,536-entry list in all ten control passes.
It uses those ten pass records to calculate the block gains. Each pass includes 12 greedy and 12 sampled runs.
It checks that both the planned and the recorded block intervals include zero.
The checker calculates the block gains and intervals. It checks the two speed requirements separately from the greedy output comparison.
A speed increase cannot establish that two answers have the same quality.

The [extraction code](evidence.py) shows how each calculation works. The record lists the input paths, fields and SHA-256 hashes.
A hash identifies the version that a reviewer saw. It cannot detect a mistake that the reviewer accepted.

Check the counters before you use a configuration name as a description. For example, Experiment 10 calls one run a chain. The greedy counters record branches in 304 of 486 rounds. The separate sampling test does not record that counter.

For Part I, multiply each recorded greedy mean for B and C by 255/256 to exclude the first token.
The verifier checks all 32 greedy trials in Figure 4 for the same output length and the extra target call.
It averages the two ratios for each prompt. All four prompts have equal weight.
Do not recalculate these means from the rounded decode times.

Experiment 05 used 12 blocks per prompt in the first run, 15 in the repeat and 10 on AC power.
Compare each result with the first control in its own session.
At eight rows, every prompt had to save at least 3% in that session.
The verifier checks the recorded rule and finds at least one miss in each session.
The first run recorded one time per program per block. Both later runs measured the control twice under different labels.
For those runs, use the median of three calls per label in each block. Then take the median across blocks.

For Part II, keep the two dates separate. The 29 November summary gives split positions.
The benchmark starts at zero. Add one for the positions in Table 5. The 30 November replay gives token text. The verifier checks both positions against the replay sequences.
It checks the benchmark code for the two-run average of round times and the first-run token ratios.
It compares the archived hashes of both programs and both records with the files used for publication.

For the coverage test, combine chat and structured tasks before you calculate the rates.
The verifier checks both the token counts and the matches against the two component groups.

For Table 6 in Part III, use the paired results for both score gaps in each row.
The full-vocabulary controls list only differences from the old list.
The verifier checks the number of prompts, the old token sequences and the token IDs at each difference.
Only then can it count an omitted prompt as a match with the old list.

For the four-user forecast, compare the saved token records with the experiment report.
The 256-token run starts with the same 128 tokens as the short run.
The forecast uses only the tokens that decoding supplied within the output limit.
The verifier compares the prefix hash, checks the round counts and calculates both rates. Keep four decimal places in the estimated round time so readers can reproduce both forecasts.

For causal claims, list what changed between runs. The verifier reads the assignments in the Experiment 11 benchmark and compares them with the recorded settings. It checks for one target load and the expected switches. A reviewer must still check which code ran and what caused a change.

## Revise a claim

1. Edit the matching `.md.in` manuscript. Use `@{key}` for a measured value from the extraction code.
2. Record the test conditions, comparison and source. Label a forecast or an archived summary at first use.
3. Run `python3 publish.py draft` to generate the Markdown and figures. This step needs `rsvg-convert`.
4. Build the PDFs with the Spice PDF toolkit. Keep each margin note within its 280-byte limit.
5. Repair the PDF destinations and check the finished files.
6. Compare the proposed record with the last review. Check each changed claim against the original run.
7. Review the wording for causation, omitted failures, sample size and scope. Reject unsupported claims.
8. Replace the record only after review. Run the local copy command and the verification tests again.

```sh
spice="$HOME/Projects/spice-pdf"
for article in *.md.in; do
  source_file="${article%.in}"
  "$spice/.venv/bin/spice-pdf-lint" "$source_file" || exit 1
  "$spice/.venv/bin/spice-pdf-build" --profile digital "$source_file" || exit 1
done
"$spice/.venv/bin/python" pdf_navigation.py
"$spice/.venv/bin/python" pdf_navigation.py --check
for article in *.md.in; do
  source_file="${article%.in}"
  "$spice/.venv/bin/python" "$spice/scripts/check_pdf_flow.py" "$source_file" "${source_file%.md}.pdf" || exit 1
done
candidate="$(mktemp)"
python3 publish.py record --site "$site" > "$candidate"
diff -u publication.lock.json "$candidate"
```

The unnumbered headings in the original Spice output can inherit a destination from the preceding section.
The [navigation script](pdf_navigation.py) matches each bookmark to the visible heading and updates the shared PDF destination.
It also corrects the two appendix headers and adds the cover links. It checks whether a line of text overlaps an italic margin note.
Inspect the final pages for other collisions. This step requires PyMuPDF and the Libertinus Sans font from TeX Live.
The general Spice QA command rebuilds a separate copy without this step. Run the flow check above on the files that readers receive.

A difference requires review. The record command writes to standard output. It cannot authorize its own changes.

After review, these commands update the two local checkouts. They do not deploy the website.

```sh
cp "$candidate" publication.lock.json
python3 publish.py sync --site "$site"
(cd "$site" && pnpm exec playwright test tests/writing.e2e.spec.ts --project=unit --project=page)
```

Keep new evidence in a separate run file. Update the file selection in the extraction code if two runs match a pattern.
