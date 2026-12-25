"""Sets everything up and opens Titra. Run it again any time; only the first start is slow.

python start.py

First start: installs the Python packages, downloads Whisper large-v3 (3.1 GB), adds my Albanian training to it and opens the
page. After that nothing leaves your computer. With an NVIDIA card it is fast; without one it works, but slowly.
"""
import hashlib, shutil, socket, subprocess, sys, threading, time, urllib.request, venv, webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = HERE / '.venv-app'
PY = ENV / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
URL = 'http://127.0.0.1:8016'
WHISPER = 'https://huggingface.co/Systran/faster-whisper-large-v3/resolve/main/'
SHA = '69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1'
LISTENER = 'https://huggingface.co/Systran/faster-whisper-base/resolve/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66/'  # only tells which language is spoken
LISTENER_SHA = 'd01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9'
LANGUAGE, MODEL, ADDON = HERE / 'models/language', HERE / 'models/titra-sq', HERE / 'models/titra-sq-lora.safetensors'
CARD = ['nvidia-cublas-cu12==12.9.2.10'] if sys.platform == 'win32' else ['nvidia-cublas-cu12', 'nvidia-cudnn-cu12']


def get(url):
    try:
        return urllib.request.urlopen(url, timeout=3).read()
    except OSError:
        return None


def ipv4_first():
    """Some home networks offer IPv6 that does not work, and Python then waits a long time for it."""
    normal = socket.getaddrinfo
    socket.getaddrinfo = lambda *a, **k: sorted(normal(*a, **k), key=lambda r: r[0] != socket.AF_INET)


def packages():
    card = CARD if shutil.which('nvidia-smi') else []
    done, wanted = ENV / 'installed.txt', (HERE / 'requirements.txt').read_text() + ' '.join(card)
    if PY.exists() and done.exists() and done.read_text() == wanted:
        return
    print('Installing the Python packages (the first time this takes a few minutes)...', flush=True)
    if not PY.exists():
        venv.create(ENV, with_pip=True)
    if subprocess.run([PY, '-m', 'pip', '--version'], capture_output=True).returncode:
        subprocess.run([PY, '-m', 'ensurepip'], check=True, capture_output=True)
    subprocess.run([PY, '-m', 'pip', 'install', '-q', '--disable-pip-version-check', '--retries', '10', '-r', HERE / 'requirements.txt', *card], check=True)
    done.write_text(wanted)


def download(name, path, source=WHISPER):
    """Goes on where it stopped if the connection breaks."""
    if path.exists():
        return
    part, tries = path.with_name(path.name + '.part'), 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        try:
            r = urllib.request.urlopen(urllib.request.Request(source + name, headers={'Range': f'bytes={have}-'} if have else {}), timeout=60)
            size, last = have + int(r.headers.get('Content-Length', 0)), 0
            with r, open(part, 'ab' if have else 'wb') as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    have, tries = have + len(chunk), 0
                    if size > 50e6 and time.time() - last > 3:
                        print(f'  {have / 1e9:.2f} of {size / 1e9:.2f} GB', flush=True)
                        last = time.time()
            if have >= size:
                return part.replace(path)
        except OSError:
            tries += 1
            if tries > 8:
                raise
            time.sleep(3 * tries)


def model():
    if (MODEL / 'ready.txt').exists():
        return
    MODEL.mkdir(parents=True, exist_ok=True)
    print('Downloading Whisper large-v3 from Hugging Face (3.1 GB, only the first time)...', flush=True)
    for name in ('config.json', 'preprocessor_config.json', 'tokenizer.json', 'vocabulary.json'):
        download(name, MODEL / name)
    plain, work = MODEL / 'whisper.bin', MODEL / 'model.bin'
    if not plain.exists():
        download('model.bin', plain)
        with open(plain, 'rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != SHA:
                plain.unlink()
                sys.exit('The download was damaged. Run this again.')
    print('Adding the Albanian training to it...', flush=True)
    if work.exists():
        work.unlink()
    shutil.copyfile(plain, work)
    subprocess.run([PY, '-c', f'from titra.addon import add; add(r"{work}", r"{ADDON}")'], check=True, cwd=HERE)
    (MODEL / 'ready.txt').write_text('ok')
    plain.unlink()


def language():
    if (LANGUAGE / 'model.bin').exists():
        return
    LANGUAGE.mkdir(parents=True, exist_ok=True)
    print('Downloading the small model that checks the language (0.15 GB, only the first time)...', flush=True)
    for name in ('config.json', 'tokenizer.json', 'vocabulary.txt'):
        download(name, LANGUAGE / name, LISTENER)
    new = LANGUAGE / 'new.bin'
    download('model.bin', new, LISTENER)
    with open(new, 'rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != LISTENER_SHA:
            new.unlink()
            sys.exit('The download was damaged. Run this again.')
    new.replace(LANGUAGE / 'model.bin')


def open_page():
    for _ in range(600):
        if get(URL + '/api/state') is not None:
            print(f'Ready: {URL}  (press Ctrl+C here to stop)', flush=True)
            return webbrowser.open(URL)
        time.sleep(1)


if __name__ == '__main__':
    if sys.version_info < (3, 11):
        sys.exit('This needs Python 3.11 or newer: https://www.python.org/downloads')
    if get(URL + '/api/state') is not None:
        print(f'Already running: {URL}')
        webbrowser.open(URL)
        sys.exit()
    ipv4_first()
    try:
        packages()
        model()
        language()
        threading.Thread(target=open_page, daemon=True).start()
        subprocess.run([PY, '-X', 'utf8', HERE / 'app.py'], cwd=HERE)
    except subprocess.CalledProcessError as e:
        sys.exit(f'This step failed: {" ".join(map(str, e.cmd))}')
    except OSError as e:
        sys.exit(f'Something went wrong: {e}. Check your internet connection and run this again.')
    except KeyboardInterrupt:
        pass
