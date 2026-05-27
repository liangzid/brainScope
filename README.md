# BrainScope

BrainScope extracts token-level sparse MoE routing telemetry and aligns it with
human social cognition and Theory-of-Mind ratings from narrative datasets.

The current experiment design is tracked in:

`../paper_brainScope/records/experiment-design.org`

Default large outputs should be written outside the repository, for example:

`/data2/zi/brainScope`

## Initial commands

```bash
uv sync
uv run brainscope inspect-miao \
  --zip ../paper_brainScope/data/zenodo/Miao2025_social-tom-v1.0.zip \
  --out /data2/zi/brainScope/miao2025/inspection
```
