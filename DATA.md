# How much free Albanian speech really exists

Looked at on 21 and 22 December 2026. "Free" here means: anyone can download it without an account or a form, and a licence is written next to it.
Hours are counted from the files where I downloaded them, and otherwise taken from the publisher's own table.

| Source | Licence | Hours | What it is | Good for |
|---|---|---|---|---|
| [Common Voice 22](https://huggingface.co/datasets/fsicoli/common_voice_22_0) | CC0 | 8.75 checked by people: train 3.82, dev 2.22, test 2.69 | People reading single sentences at home | Testing: 128 different voices. Weak for training: 2,658 clips but only **2 speakers** |
| [WorldSpeech](https://huggingface.co/datasets/disco-eth/WorldSpeech), Albanian parliament | CC BY-NC 4.0 | 257.4 | Real speeches with the official transcript | Training, testing. **Non-commercial use only** |
| WorldSpeech, Kosovo parliament | CC BY-NC 4.0 | 176.6 | The same, with Kosovo accents | Training, testing. **Non-commercial use only** |
| [YODAS 3.1](https://huggingface.co/datasets/espnet/yodas3.1) | CC BY 4.0 | 51.9 with YouTube's automatic captions, 4.1 with subtitles by the uploader | Real YouTube videos | The uploader-subtitled ones for testing. Reading the subtitles left about 2 hours, but a later check of the sound showed that six of those videos are spoken in Macedonian with translated subtitles (22 minutes) |
| [Meta omnilingual, Gheg](https://huggingface.co/datasets/facebook/omnilingual-asr-corpus) | CC BY 4.0 | 3.92 | Two people answering the same 298 questions in Gheg | One speaker for training, the other for testing |
| [kujto.al testimonies](https://commons.wikimedia.org/) on Wikimedia Commons | CC BY-SA 4.0 | about 13 | Long interviews with survivors of the communist prisons | Testing: one interview has Albanian subtitles written by people |
| FLEURS | CC BY 4.0 | 0 | The usual test set for 102 languages | Albanian is not among them |

## What this means

- **There is little clean, varied, freely usable Albanian speech.** Without the parliaments, everything above that has human text adds up to about 17 hours, and most of its
  training part is two people reading.
- **The parliaments carry the training.** They are large and real, but everyone there speaks in the same kind of room about the same kind of things, and the official transcript is
  an edited version of what was said: false starts are gone and sentences are tidied.
- **Because the parliament speech is non-commercial, so is the model trained on it.** It must not be sold or used in paid work.
- Gheg exists as 3.92 hours from two people. That is enough to notice a problem, not enough to say how well Gheg works in general.

## Left out, and why

- Datasets behind a form or an account (several Albanian ones on Hugging Face): not opened.
- Datasets and models with no licence: not trained on. Two open Albanian models are measured for comparison only.
- WorldSpeech also contains Albanian audiobooks of translated novels. The rights to those texts and recordings are unclear, so they are left out.
- The kujto.al interviews are not trained on. They are people's own accounts of what was done to them; one is used, once, as a test.
- YouTube videos in this set carry scrambled ids, so their authors cannot be credited one by one, only through YODAS.

## What was used

Written by the scripts themselves: [evals/sets.json](evals/sets.json) for the development and test sets, and
[evals/results/training-data.json](evals/results/training-data.json) for every hour kept or dropped and the reason.

- Parliament: every 5th training file, spread over the whole period, and all published test files. Taking all 434 hours would have cost four times the download for more of the same rooms.
- Test sets are chosen before any training: whole sittings, whole videos, whole people.
- Lesson: check the spoken language of a video from its sound, not from its subtitles. `evals/language.py` does that now.
- A training clip is dropped if it shares 8 words in a row with a test text, or if its voice is close to a voice in a test set.
