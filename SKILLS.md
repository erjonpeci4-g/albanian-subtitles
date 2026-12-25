# Skills shown, where they are, and what each one changed

Effects come from `evals/results`. "Practice" means the development sets, "test" the sets scored once at the end.

| Skill | Where | Measured effect |
|---|---|---|
| Finding out what data really exists | `DATA.md`, `get_data.py` | About 17 hours of free Albanian speech with human text besides the parliaments; 434 hours with them |
| Cleaning by agreement: a clip is dropped when a recogniser hears something other than its transcript | `pipeline/select.py` (`why_not`) | 18 hours of parliament speech dropped. The recogniser's text came with the dataset. A check by a second model of our own is in the code but was not used. The effect on accuracy was not measured |
| Keeping people and sittings apart between training and test | `pipeline/voices.py`, `pipeline/select.py` | 5.5 hours dropped because the voice was close to a person in a test. Comparing the average voice of each person instead of single clips saved about 20 hours that the first version dropped by mistake |
| Near-copy check | `pipeline/select.py` (`runs`) | 1.2 hours sharing 8 words in a row with a test text dropped |
| Noise, music, echo and speed changes under training speech | `train/augment.py` | Not measured on its own |
| Fine-tuning a 1.55-billion-weight model on a 6 GB card with LoRA, checkpoints and resume | `train/lora.py`, `train/model.py` | Test, words wrong: 48.7% to 19.2% (Albania), 42.1% to 11.9% (Kosovo), 72.4% to 57.6% (videos). About 4.6 GB, about 8 hours, stopped and resumed 6 times |
| Shipping only the training: 58 MB added to the public 3.1 GB file with NumPy | `titra/addon.py`, `start.py` | Same weights as the standard tools, largest difference 0.00003 |
| 8-bit weights | `titra/engine.py` | No loss. Test videos 57.6% wrong against 57.9% at 16-bit; Gheg 47.0% against 46.3%. It did not make it faster on this card (17x against 17 to 19x) |
| Cutting at pauses, reading eight pieces at once | `titra/engine.py` (`speech`, `windows`) | 10 to 17 times faster than the video plays. Not compared with other ways of cutting |
| Moving words out of pauses with the voice detector | `titra/timing.py` | Lines that start within 0.3 s: 26% to 90% on practice videos. Test: 25% to 88% (speech in parliament), 84% to 88% (essay), 36% to 51% (interview), 28% to 29% (debate, whose subtitles are not exact) |
| Marking unsure words | `titra/engine.py`, `app.py` (`UNSURE`) | Practice: 1 word in 10 marked, half of them wrong, a third of all mistakes caught. Test videos: 13% marked, 69% wrong, 20% of the mistakes caught |
| Keeping more readings open (beam) | `titra/engine.py` | Hardly helped: 18.6% with 1, 18.1% with 2, 18.0% with 5, which is a fifth slower. 2 is used |
| Lines that are easy to read | `titra/lines.py` | Checked by tests: at most 2 lines of 42 letters, no line ending in a small word such as "të". No viewers were asked |
| Testing with ranges, written rules and an error breakdown | `evals/score.py`, `evals/video.py`, `evals/report.py` | On the same minutes of the test videos, 7.4 points fewer words wrong than the best open Albanian model found (range 6.0 to 8.7) |
| Finding a fault in our own test | `evals/language.py` | Six of ten test videos were not spoken in Albanian. Found after scoring; both numbers are reported |
