# Qwen4-35B-A3B on Metal · Sequential Two-Ink Riso Monograph

This directory holds **Series 2** (`qwen4-35b-a3b-on-metal`), a chronological Two-Ink Riso Tufte Reader monograph covering **Experiments 16–19** sequentially, compiled with **Next Chapter v1.0.0** (`palette: riso`, `edition: reader`, `paper: letter`, `tables: flow`, `--profile digital`, no `NC_WRITING_STYLE`).

It is intentionally isolated from Series 1 (Inkling-2-Mini Parts I–III in `docs/paper/`) so all existing `publication.lock.json`, `publish.py`, `pdf_navigation.py`, and `shriramsunder-site` checks remain untouched until the multi-series site upgrade runs.

## Commands

Run from `docs/paper/qwen4/`:

```sh
# Rebuild figures, Markdown, Two-Ink Riso PDF, HTML preview, evidence index, and site_bundle.json
python3 publish.py build

# Verify SHA-256 lock, numeric parity, privacy, 2-font SVGs, destinations, and margins
python3 publish.py verify

# Run fail-closed corruption, sequential-order, and honesty tests
python3 -m unittest -v test_qwen4_publication

# Print candidate lock record after an intentional manuscript/evidence revision
python3 publish.py record
```
