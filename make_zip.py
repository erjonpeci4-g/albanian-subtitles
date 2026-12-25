"""Builds dist/albanian-subtitles.zip with only what someone needs to run the app.

python make_zip.py
Whisper itself is not in it: start.py downloads it and adds the trained add-on.
"""
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
FILES = ['start.py', 'app.py', 'requirements.txt', 'README.md', 'LICENSE.md', 'app/page.html', 'models/titra-sq-lora.safetensors',
         *[f'titra/{f}.py' for f in ('__init__', 'addon', 'engine', 'gpu', 'language', 'lines', 'media', 'timing')],
         *[str(p.relative_to(HERE)).replace('\\', '/') for d in ('app/examples', 'app/fonts') for p in sorted((HERE / d).iterdir())]]

if __name__ == '__main__':
    out = HERE / 'dist' / 'albanian-subtitles.zip'
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(HERE / f, f'albanian-subtitles/{f}')
    print(out, f'{out.stat().st_size / 2**20:.1f} MB')
