# Albanian Subtitles

**For:** Albanian video makers and small media, whose language general speech tools handle badly.
**Goal:** drop in a video and get correct, well-timed Albanian subtitles that can be corrected before export. Everything runs on one laptop.

## Steps
1. [ ] Find out how much free Albanian speech there is (`DATA.md`)
2. [ ] Data pipeline: cleaning, alignment, agreement filter, separate speakers and sources, near-copies removed
3. [ ] Baselines on development and test sets
4. [ ] LoRA training of Whisper large-v3 on 6 GB, with resume
5. [ ] Quantization, speed, word times, line breaks, uncertain words
6. [ ] App, zip, README, SKILLS, handoff

## Decisions
- 22 Dec: the parliament speech (WorldSpeech) is licensed CC BY-NC 4.0, so the trained model is **for non-commercial use only**. Said in the README, the handoff and the app's About.
- 22 Dec: only every 5th parliament training file is used, plus all published test files, because the network is slow and shared.
- 22 Dec: base model Whisper large-v3 (1.55 billion parameters): the largest open speech model that knows Albanian and trains in 6 GB with LoRA.
- 22 Dec: test sets fixed before training: Common Voice test (128 speakers), whole parliament sittings, YouTube videos with subtitles typed by the uploader, and the second Gheg speaker.
- 22 Dec: gated or unlicensed Albanian datasets are not used for training. Open Albanian models are measured as baselines only.

## Where it stands, 22 December 2026, 14:35 (pick up here)

Done
- Parliament prepared: 102 h, of which 76.6 h pass the text checks (`why_not` in `pipeline/select.py`). 5.1 h of audiobooks left out.
- Development and test sets fixed before any scoring: `evals/sets.json`. Ten test videos, 121 min.
- Own conversion of Whisper large-v3 has the same SHA-256 as Systran's published file, so the add-on plan works.
- App, `start.py`, `make_zip.py`, `titra/addon.py`, `evals/video.py` written. 13 tests passed. Not tried: editing and export in the browser, `start.py`, the zip.


Next
1. Read `runs/logs/b1.log` (Whisper medium on dev-cv) and `runs/logs/bench.log` (memory and speed of training at batch 4, 2, 6). Both were waiting for the card.
2. `python -m pipeline.voices sq_al-train sq_al-test sq_xk-train sq_xk-test`, then `python -m pipeline.select train`.
3. Baselines on all dev sets: small, medium, turbo, large-v3, futo, Flutra. Score with `evals.score`.
4. Train in slots of at most 90 minutes, choose the checkpoint on dev, then steps 6 to 8 of the plan. The test sets are scored once, at the end.

**Libraries are kept offline (23 December).** The first training speed test hung for four minutes at 0% on the card: transformers looked online for an optional speed-up and the connection timed out. Training now sets HF_HUB_OFFLINE=1 and turns those add-ons off. A tiny training step with the network blocked runs and makes no lookups.
