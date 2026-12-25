# What you may do with this

- **The trained add-on** (`models/titra-sq-lora.safetensors`): **non-commercial use only**, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
  Most of its training speech is parliament speech from [WorldSpeech](https://huggingface.co/datasets/disco-eth/WorldSpeech), which has that licence.
- It is added to [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) by OpenAI (Apache 2.0), in the
  [faster-whisper version](https://huggingface.co/Systran/faster-whisper-large-v3) by Systran (MIT).
- The language check uses [Whisper base](https://huggingface.co/Systran/faster-whisper-base), also by OpenAI and Systran (MIT).
- Other training speech: [Common Voice 22](https://huggingface.co/datasets/fsicoli/common_voice_22_0) (CC0) and
  [Meta's omnilingual corpus](https://huggingface.co/datasets/facebook/omnilingual-asr-corpus), Gheg part (CC BY 4.0).
- Background noise and music mixed under it: [MUSAN](https://www.openslr.org/17/), public domain and Creative Commons.
- The letters on the page: Atkinson Hyperlegible Next, SIL Open Font License, see `app/fonts/OFL.txt`.
- The example videos: their makers and licences are in `app/examples/credits.json` and shown in the app.
