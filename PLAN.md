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
