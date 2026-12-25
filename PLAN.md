# Albanian Subtitles

**For:** Albanian video makers and small media, whose language general speech tools handle badly.
**Goal:** drop in a video and get correct, well-timed Albanian subtitles that can be corrected before export. Everything runs on one laptop.

## Steps
1. [x] Find out how much free Albanian speech there is (`DATA.md`)
2. [x] Data pipeline: cleaning, alignment, agreement filter, separate speakers and sources, near-copies removed
3. [x] Baselines on development and test sets
4. [x] LoRA training of Whisper large-v3 on 6 GB, with resume
5. [x] Quantization, speed, word times, line breaks, uncertain words
6. [x] App, zip, README, SKILLS, handoff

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

**Voices kept apart by person, not by clip (23 December, before any test set was scored).** The first filter compared single 6-second voice prints and took the best match over a few thousand test clips. That kept only 7.2 hours. Averaging the clips of each person showed two groups with a gap near .65: about 20 hours were other people, dropped by mistake, and about 45 hours really were the same chairs and ministers as in the tests. So:
- Clips of one sitting are grouped into people. A training person is dropped when the average voice is closer than .60 to a test person. On Common Voice, averages of 3 clips put 99% of same-person pairs above .62 and 99% of other pairs below .48.
- The two parliament tests were redrawn from the same held-out sittings, from the people who speak least outside them, at most 4 minutes each: 198 clips, 48 min, 25 people (Albania) and 194 clips, 48 min, 20 people (Kosovo). The other test and development sets did not change.
- Kept for training: 60.8 hours in 10,960 windows (Albania 30.1, Kosovo 25.3, Common Voice 3.6, Gheg 1.8).
- Limits: the split is by voice, so a few people could still be on both sides. People in the parliament development sets may also speak in training, so development scores there can look a little too good. Test scores are the ones to trust.

**First baseline speeds do not count (23 December).** When the stuck speed test was stopped at 12:00, its script went on to the next batch size and shared the card with the baseline run until 12:40, outside the queue. Baseline texts and accuracy are not affected, but the speeds logged in that time are too low (Whisper medium took 33 minutes for one small set). Speed is measured again, alone on the card, in step 5.

**Training speed and settings (23 December, alone on the card).** Batch 2, 4 and 6: 2.4, 4.5 and 6.5 seconds per step, 3.7, 4.2 and 4.7 GB. That is about 1.1 seconds per 28-second window whatever the batch, so the smaller, safer 4 is used, with 4 batches per update. Run `sq1`: LoRA rank 16 on every attention and feed-forward layer of Whisper large-v3, 28.8 million numbers trained, learning rate 2e-4 falling to near zero, 2 passes over 60.8 hours, 1,370 updates, about 7 hours in turns of 80 minutes (`work/slots.sh`).

**Existing models on the development sets (words wrong):**

| | Common Voice | Gheg | Parliament AL | Parliament XK | Videos |
|---|---|---|---|---|---|
| FUTO small, Albanian | 38.7% | 60.8% | 43.0% | 47.3% | 42.0% |
| Whisper large-v3 | 58.1% | 63.1% | 46.8% | 52.2% | 43.4% |
| Whisper turbo | 66.3% | 65.7% | 46.8% | 48.7% | 44.6% |
| Whisper medium | 96.2% | 82.9% | 136.1% | 125.6% | 74.0% |
| Whisper small | to redo | 88.2% | 96.6% | 101.4% | 85.5% |

**App tried in the browser (23 December, small stand-in model on the processor).** Example video, checking marked words, editing, splitting, joining, moving times, deleting, undo and both downloads work, in Albanian and English, at 1600 and 375 pixels wide. Fixed: the phone header squashed the title, and opening a video by its own link said there were no words to check. The two examples come from Wikimedia Commons (T7, CC BY 3.0; Vyolltsa, CC BY 4.0), made smaller, credits in `app/examples/credits.json`. Neither is in the training speech.

**One example kept.** The second (Vyolltsa) read less well and was taken out, so `credits.json` lists one.

**Zip started from an empty folder (25 December, processor only).** Packages and small files were really downloaded and the trained model was put together there, byte for byte the same as mine. The 3.1 GB Whisper file was copied from this laptop, so that one download was not tried.

**App tried with the real model on the card (25 December).** The 2.4-minute example was ready in about 10 seconds, 17 words marked. Checking a word, correcting a name, the corrected SRT, both languages, 1600 and 375 pixels wide: all work. One wrong name (KECI instead of KEDS) was not marked, and is kept in the handoff as a miss.

**The model to beat is Flutra (23 December).** `Flutra/whisper-large-v3-turbo-sq-v2` on the development sets, words wrong: videos 28.9% (25.9% and 32.0% on the two), parliament 31.9% in both countries, Gheg 56.0%, Common Voice 3.8%.
- The Common Voice number does not count: its card names Common Voice 19 as training data and sets no test speakers aside, so it has most likely seen these clips. In every table that number is marked. FUTO small learned from Flutra, so its Common Voice number may be helped a little too.
- Flutra states no licence. It is used for comparison only: nothing is trained from it, on its output, or shipped with it.
- Aim for our model: clearly below Flutra on the videos, parliament and Gheg. If it is not, the report says so.

**Training finished (24 December).** `sq1` ran all 1,370 updates over 60.8 hours of speech twice, in turns from 23 December 14:22 to 24 December 21:10, about 8.3 hours of training steps (average of the logged times) plus loading and checks; the rest was waiting for the card. Stopping and going on worked every time. The check loss on people and sittings not trained on fell to the last step:

| | before | step 341 | step 700 | step 1,100 | step 1,370 |
|---|---|---|---|---|---|
| Common Voice | 0.84 | 0.36 | 0.29 | 0.27 | **0.26** |
| Gheg | 1.44 | 0.70 | 0.59 | 0.54 | **0.53** |
| Parliament AL | 1.11 | 0.54 | 0.47 | 0.45 | **0.44** |
| Parliament XK | 1.00 | 0.44 | 0.36 | 0.34 | **0.34** |

It never rose again, so the last step is the model. The curve is nearly flat at the end because the learning rate runs out; more or different data would be the next lever, not more passes.

**The add-on lands in the right place (24 December).** Patching Systran's published file with NumPy was compared, weight by weight, with merging in PyTorch and converting with CTranslate2's own tool: 1,046 weights, 352 changed by the training, largest difference between the two ways 0.00003, which is 16-bit rounding. 13 tests pass.

**The trained model on the development sets (24 December, words wrong):**

| | Common Voice | Gheg | Parliament AL | Parliament XK | Videos |
|---|---|---|---|---|---|
| Whisper large-v3, before | 58.1% | 63.1% | 46.8% | 52.2% | 43.4% |
| Flutra, best existing | 3.8% (most likely trained on these clips) | 56.0% | 31.9% | 31.9% | 28.9% |
| **Titra** | **23.3%** | **31.8%** | **20.5%** | **17.3%** | **18.6%** |

Read with care: the Gheg speaker answers the same questions as the training speaker, and the parliament clips share their style of transcript with the training speech. The videos are the fair comparison: nothing like them was trained on. Whisper small on Common Voice, redone: 99.2%.
A second training round on YouTube speech is left out: the aim (clearly below Flutra on videos) is met on development, and only about two usable hours of it exist.

**Subtitles came half a second early, repaired (24 December, on development videos only).** Whisper ignores silence, so the first word after a pause was placed in the pause. `titra/timing.py` moves such words to where the voice detector hears speech. Same words, first word of a subtitle within 0.3 s of the hand-made one: 26% before, about 90% after. The uploaders' own times are the reference, and there are only two development videos, so the test decides.

## Rules for the final test, written before any test set was scored (24 December, 22:20)

- Settings from the development videos: 8-bit weights with 16-bit arithmetic (`int8_float16`), 2 readings kept at a time (beam 2), 8 windows at once, words placed by the voice detector, words under 0.7 confidence marked.
  - Words wrong on development videos: 16-bit 19.1%, 8-bit 18.6% (no loss); beam 2 18.1% at 17x real time; beam 5 18.0% at 13x. The differences are small, so the quicker one is used.
  - Marking under 0.7: about 1 word in 10 is marked, half of the marked words are wrong, and they are a third of all wrong words.
- Every model gets the same settings, the same voice detection and the same cutting into windows. This helps the older models too.
- The model is `sq1` step 1,370. No other version is scored on the tests.
- **Main number: words wrong on the 10 test videos**, with a 95% range. Then parliament AL and XK, Gheg, Common Voice; letters wrong; ë/ç, names and numbers; start times with and without the voice detector; 8-bit against 16-bit; speed alone on the card.
- Each set is scored once. If a fault is found in our code afterwards, it is written down and both numbers are given.

**Examples (24 December).** The trained model reads the news report nearly without mistakes (19 of 333 words marked, mostly names). The second example, a noisy school play about Wikipedia, is read badly (179 of 645 marked, several lines make no sense). It is taken out of the app, and the README says that noisy recordings and people acting or talking over each other are still hard. On the processor alone the news report took 4 minutes for 2.4 minutes of video, with other work running.

## Two faults found during the final test (24 December, 23:30)

**1. Part of the video test is not Albanian speech.** Our model got 63.9% of words wrong over the 10 test videos. Reading the output showed why: several videos from North Macedonia are spoken in Macedonian and only their subtitles are Albanian, a translation. They were chosen by reading the subtitles, not by the spoken language. That is my mistake. No model can score there.
- The repair, decided before any other model's test result was looked at: plain Whisper large-v3, not our model, is asked which language is spoken (`evals/language.py`). **A video counts only if more than half of its speech is heard as Albanian.** The same rule for every model.
- It was found after seeing our score, so both numbers are reported: all 10 videos as planned, and the videos that pass. The hard Albanian ones stay in: the council debate (its subtitles are an edited version of what was said) and the testimony (spoken Gheg, subtitles in standard Albanian).

**2. The test was interrupted.** At 23:17 another session stopped every Python program on the laptop by accident. The Common Voice step of our model was lost and is run again; that is the same scoring, not a second try. Our script then shared the card with the next test for about 5 minutes, until I stopped it. Speeds measured after 23:17 in that run do not count. Our model's video, parliament and Gheg results were finished before that and are complete.

## Results of the final test (25 December)

Which videos count: plain Whisper hears Albanian in 90 to 100% of the speech of four videos and in 0 or 1% of the other six, so the rule left no doubtful case. Both practice videos are Albanian (99 and 100%).

**Ten videos, words wrong:** see `evals/results/test-video-report.json` for ranges, letters and times.

| Model | Four videos in Albanian, 99 min | Letters wrong | All ten, 121 min |
|---|---|---|---|
| **Titra** | 57.6% (53% to 62%) | 38.4% | 63.9% (60% to 69%) |
| Flutra (Whisper turbo) | 65.0% (60% to 70%) | 41.4% | 71.6% (67% to 76%) |
| FUTO small | 72.4% (68% to 77%) | 43.4% | 79.2% (74% to 84%) |
| Whisper large-v3 | 72.4% (68% to 77%) | 43.3% | 76.4% (73% to 80%) |
| Whisper turbo | 72.9% (69% to 77%) | 43.5% | 77.5% (74% to 82%) |
| Whisper medium | 84.4% (81% to 88%) | 48.0% | 86.7% (84% to 90%) |
| Whisper small | 92.4% (91% to 94%) | 52.6% | 93.6% (92% to 95%) |

- On the same minutes, Titra has 7.4 points fewer words wrong than Flutra (range 6.0 to 8.7).
- The aim (clearly below the best existing model on videos, parliament and Gheg) is met. A low number on real videos in general is not shown: only the two short videos with word-for-word subtitles are near it.
- The debate's subtitles also type ë where ç belongs ("kyëur" for "kyçur"). Repairing that would lower that video by 0.4 points for us and 0.3 for Flutra. Left as it is.
- The ranges come from drawing whole minutes (videos), sittings (parliament: only 4 and 6 sittings) or speakers (Common Voice) again and again. One Gheg speaker gives no range.

**Clips, words wrong:**

| Model | Parliament of Albania | Parliament of Kosovo | Gheg speaker | Common Voice |
|---|---|---|---|---|
| **Titra** | 19.2% | 11.9% | 47.0% | 18.3% |
| Flutra (Whisper turbo) | 32.5% | 23.3% | 63.8% | 2.9%\* |
| FUTO small | 43.1% | 35.9% | 70.5% | 31.4%\* |
| Whisper large-v3 | 48.7% | 42.1% | 71.8% | 50.8% |
| Whisper turbo | 49.8% | 41.3% | 76.6% | 60.1% |
| Whisper medium | 95.2% | 82.8% | 91.7% | 76.1% |
| Whisper small | 93.7% | 89.2% | 98.2% | 94.6% |

\* Flutra most likely trained on these clips; FUTO small learned from Flutra.

**Where Titra's mistakes are:** names 27% wrong (Albania), 16% (Kosovo), 24% (Common Voice), 51% (Gheg), against 15, 10, 16 and 42% of all words. Numbers 27% (Albania) and 1% (Kosovo). Only ë, ç or an apostrophe wrong: 0.2 to 1.3% of words.

**8-bit against 16-bit:** videos 57.6 and 57.9%, Albania 19.2 and 19.6%, Kosovo 11.9 and 11.8%, Gheg 47.0 and 46.3%. No clear difference.

**Speed:** the same settings took 724 s and 447 s for the same 121 minutes on two occasions, plugged in and alone in the queue; what else the laptop was doing was not recorded. So the honest figure is 10 to 17 times real time.
