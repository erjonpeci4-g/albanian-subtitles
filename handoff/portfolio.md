# Albanian Subtitles (the app is called Titra)

**One line:** drop in an Albanian video, get timed Albanian subtitles with the unsure words marked, for Albanian video makers and small media, running entirely on one laptop.

**Repository (private):** https://github.com/erjonpeci4-g/albanian-subtitles

## Three numbers

| Number | Before (Whisper large-v3) | Best open Albanian model found (Flutra) | Titra | How it was measured |
|---|---|---|---|---|
| Words wrong, parliament of Kosovo | 42.1% | 23.3% | **11.9%** | 194 clips, 48 minutes, sittings never used in training. Range 10 to 13% |
| Words wrong, parliament of Albania | 48.7% | 32.5% | **19.2%** | 198 clips, 48 minutes, same way. Range 14 to 21% |
| Words wrong, whole videos | 72.4% | 65.0% | **57.6%** | Four YouTube and archive videos, 99 minutes. Range 53 to 62%. From 7% (an essay read aloud) to 65% (a debate) |

All scored once, with settings fixed beforehand. Ranges are 95%.

## Say this next to the numbers

- **Non-commercial use only.** Most of the training speech has a non-commercial licence (CC BY-NC 4.0). Never call it ready for media companies to use commercially.
- The video number is high for every model. 72 of the 99 minutes are a debate whose subtitles rewrite what was said, so correct words count as wrong.
- Ten videos were chosen, and six turned out to be spoken in Macedonian. That was noticed after the score was seen. Over all ten: Whisper 76.4%, Flutra 71.6%, Titra 63.9%.
- Strong dialect is still hard: 47.0% wrong for one Gheg speaker (Whisper 71.8%).
- Unsure marks find only part of the mistakes, about a third on practice videos and a fifth on the test videos. The rest must be read too.
- No video maker has tried it yet.

## Built with

Whisper large-v3 with our own LoRA training (60.8 hours of openly licensed Albanian speech, about 8 hours on an RTX 4050 with 6 GB), CTranslate2 and faster-whisper in 8-bit, Silero voice detector, PyTorch, FastAPI, plain HTML.

## Size and speed

- Zip: 61 MB (`dist/albanian-subtitles.zip`, made by `make_zip.py`). It holds the training; the repository does not.
- First start downloads about 3.1 GB and the Python packages. Keep 9 GB free; 5 GB stay in use. Windows, Python 3.11 or newer.
- 10 to 17 times faster than the video plays, on an RTX 4050 laptop card. On the processor alone, the 2.4-minute example took 1.5 to 4 minutes.

## Files here

- `demo.json`: real results. All scores for the three models, the first 25 seconds of each Albanian test video as each model heard it (not picked, mistakes included), and the example video with times and confidence for every word, from all three models.
- The example video is `app/examples/lajme.mp4`: T7, CC BY 3.0, made smaller. Always show that credit and the [link](https://commons.wikimedia.org/wiki/File:POSTA,_KEK-u_e_KED-si_VAZHDOJN%C3%8B_PUN%C3%8BN.webm). It is not a test video; it was chosen because it reads well.
- `shots/` (1600x1000): `start`, `result`, `check` (an unsure word), `missed` (a wrong name that was not marked), `corrected`, `albanian`, and `phone`. The video picture in them needs the same credit.
