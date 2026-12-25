# Titra: Albanian Subtitles

For Albanian video makers and small media. Drop in a video, get Albanian subtitles with times, correct the words it was unsure about, and save them as SRT or VTT. Everything runs on your own computer.

**Non-commercial use only.** Most of the speech it learned from is parliament speech with a non-commercial licence (CC BY-NC 4.0). See `LICENSE.md`.

## Results

Titra is OpenAI's Whisper large-v3 with 60.8 hours of extra Albanian training, done on one laptop. Words wrong, on recordings it never saw, scored once with settings fixed beforehand:

| Test | Whisper large-v3, before | Flutra, best open Albanian model found | **Titra** |
|---|---|---|---|
| Parliament of Albania, 48 min | 48.7% | 32.5% | **19.2%** (range 14 to 21%) |
| Parliament of Kosovo, 48 min | 42.1% | 23.3% | **11.9%** (10 to 13%) |
| Four YouTube and archive videos, 99 min | 72.4% | 65.0% | **57.6%** (53 to 62%) |
| One Gheg speaker, 55 min | 71.8% | 63.8% | **47.0%** |
| People reading single sentences, 2.7 h | 50.8% | 2.9%, not a fair number* | **18.3%** (17 to 20%) |

*Flutra has most likely trained on these same recordings.

**Why the video number is so high.** The four videos differ a lot:

| Video | Whisper | Flutra | Titra |
|---|---|---|---|
| Essay read aloud, 4 min | 28.8% | 9.3% | **6.6%** |
| Speech in parliament, 8 min | 40.2% | 31.1% | **21.9%** |
| Old survivor speaking Gheg, 15 min | 75.1% | 69.8% | **61.3%** |
| Council debate, 72 min | 78.6% | 71.9% | **64.6%** |

- The debate is most of the test, and its subtitles rewrite what was said. Correct words count as wrong there, for every model, so nobody can come near 0%.
- The survivor's interview is really misheard in many places. Strong dialect and old voices are still hard.

**A mistake in my test.** I had chosen ten videos. Six turned out to be spoken in Macedonian with translated Albanian subtitles. I noticed after seeing Titra's score. Plain Whisper then decided the language of each video, by one rule for all models. Over all ten as first planned: Whisper 76.4%, Flutra 71.6%, Titra 63.9%.

**Also measured**
- **Speed:** 10 to 17 times faster than the video plays, on an RTX 4050 laptop card. On the processor alone, the 2.4-minute example took 1.5 to 4 minutes.
- **Smaller weights (8-bit):** no loss. 57.6% wrong against 57.9% at 16-bit.
- **Times:** in the two videos with exact subtitles, 88% of lines start within 0.3 seconds of the hand-made ones.
- **Unsure words:** about 1 word in 10 is marked on practice videos. Half of those are wrong, and they are only a third of all mistakes. In the test videos the marks found a fifth of them. So read the rest too.
- **Names** go wrong most often: 27% in the parliament of Albania. Leaving out ë or ç is rare, 0.2 to 1.3% of words.

**Still hard:** noise, several people at once, strong dialect. Not tested: real video makers using it.

## Run it

You need the zip (the training is too large for this repository), Python 3.11 or newer, and 9 GB free (5 GB stay in use). An NVIDIA card with 6 GB makes it fast. Only tried on Windows.

```
python start.py
```

The first start downloads about 3.3 GB and the Python packages. After that it opens at http://127.0.0.1:8016 and needs no internet.

## How it works

1. A voice detector finds the speech and cuts it at pauses, at most 28 seconds a piece.
   Plain Whisper base then checks the language, because the trained model writes Albanian whatever it hears. A video in another language is refused, with a button to go on anyway. On 150 short Albanian practice clips it refused none, but its limits were set on those same clips.
2. The trained model writes down each piece, eight at a time.
3. Each word gets a time and a confidence. Words that landed in a pause are moved to where the voice is.
4. Words are joined into lines that are short enough to read, broken where a sentence breaks.

## Repeat the measurements

```
python get_data.py                                      # speech, 6.8 GB
python get_models.py                                    # the models compared
python -m pipeline.prepare cv gheg yodas commons parliament noise
python -m pipeline.select train                         # what is kept for training, and why
python -m train.lora sq1                                # about 8 hours on an RTX 4050; stops every 80 minutes, run it again to go on
python -m evals.video titra-sq test-video
python -m evals.score data/sets/test-sq_al.jsonl
python -m evals.report
python -m pytest
```

`DATA.md` shows how much free Albanian speech exists. `PLAN.md` has every decision, the test rules and all models. `SKILLS.md` says what each part changed.

## Credits

- [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) by OpenAI, Apache 2.0, run by [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and [CTranslate2](https://github.com/OpenNMT/CTranslate2), MIT.
- Voice detector: [Silero VAD](https://github.com/snakers4/silero-vad), MIT.
- Speech: [WorldSpeech](https://huggingface.co/datasets/disco-eth/WorldSpeech), CC BY-NC 4.0; [Common Voice 22](https://huggingface.co/datasets/fsicoli/common_voice_22_0), CC0; [Meta omnilingual](https://huggingface.co/datasets/facebook/omnilingual-asr-corpus) and [YODAS](https://huggingface.co/datasets/espnet/yodas3.1), CC BY 4.0; one [kujto.al](https://commons.wikimedia.org/) interview, CC BY-SA 4.0.
- Noise: [MUSAN](https://www.openslr.org/17/). Example video: T7, CC BY 3.0.
- Compared with [Flutra](https://huggingface.co/Flutra/whisper-large-v3-turbo-sq-v2) and FUTO's Albanian model. Neither was used in training.
