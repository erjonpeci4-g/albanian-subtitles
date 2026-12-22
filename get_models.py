"""Downloads the open models that are compared or trained here (about 11 GB). python get_models.py [name ...]"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from get_data import HF, curl, fetch
from pathlib import Path

MODELS = Path(__file__).resolve().parent / 'models'
SMALL = ('.json', '.txt', '.model')
WANTED = {  # folder: (repo, subfolder, weights file)
    'whisper-small-ct2': ('Systran/faster-whisper-small', '', 'model.bin'),
    'whisper-medium-ct2': ('Systran/faster-whisper-medium', '', 'model.bin'),
    'whisper-turbo-ct2': ('deepdml/faster-whisper-large-v3-turbo-ct2', '', 'model.bin'),
    'whisper-large-v3': ('openai/whisper-large-v3', '', 'model.safetensors'),
    'flutra-turbo-sq': ('Flutra/whisper-large-v3-turbo-sq-v2', '', 'model.safetensors'),
    'futo-small-sq': ('mandododo/whisper-small-albanian-futo', 'transformers/', 'model.safetensors'),
    'speaker': ('Wespeaker/wespeaker-voxceleb-resnet34-LM', '', 'voxceleb_resnet34_LM.onnx'),  # tells voices apart
}

if __name__ == '__main__':
    for name in sys.argv[1:] or WANTED:
        repo, sub, weights = WANTED[name]
        tree = json.loads(curl(f'{HF}/api/models/{repo}/tree/main?recursive=true'))
        jobs = [(f'{HF}/{repo}/resolve/main/{f["path"]}', MODELS / name / f['path'][len(sub):], f['size']) for f in tree
                if f['type'] == 'file' and f['path'].startswith(sub) and '/' not in f['path'][len(sub):]
                and (f['path'][len(sub):] == weights or f['path'].endswith(SMALL)) and 'fp32' not in f['path']]
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(fetch, jobs))
        print(name, 'done', flush=True)
