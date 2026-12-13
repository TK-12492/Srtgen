# Hinglish Lyrics Sync

Turns a song and your pasted lyrics into `.srt` and `.lrc` subtitle files for CapCut. Your spelling is never changed. Processing happens on your own device.

- [Windows PC](#windows-pc)
- [Android (Termux)](#android-termux)
- [Using the app](#using-the-app)
- [Troubleshooting](#troubleshooting)

---

## Windows PC

These steps use `F:\srtgen`; any drive works.

### Get the files

In Command Prompt (replace `YOUR_USERNAME` and `REPO_NAME`):

```
winget install Git.Git
```

Close the window, open it again, then:

```
git clone https://github.com/YOUR_USERNAME/REPO_NAME.git F:\srtgen
```

The folder must be empty or not exist yet. Or download the repo as a ZIP from GitHub and extract it there.

### Install (once)

Open **Command Prompt** (not PowerShell). If your prompt starts with `PS`, type `cmd` and press Enter.

```
winget install Python.Python.3.12
winget install Gyan.FFmpeg
```

Close the window, open Command Prompt again, then:

```
cd /d F:\srtgen
py -3.12 -m venv venv
venv\Scripts\activate.bat
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install demucs
```

`demucs` is only needed for vocal separation.

### Start (every time)

```
cd /d F:\srtgen
venv\Scripts\activate.bat
set XDG_CACHE_HOME=F:\srtgen\models
set TORCH_HOME=F:\srtgen\models\torch
set HF_HOME=F:\srtgen\models\huggingface
python app.py
```

The three `set` lines keep downloaded models on F: instead of C:. The app opens at http://127.0.0.1:7860. Press Ctrl+C to stop.

**One-click start:** save the "Start" commands above in a file named `start.bat` inside `F:\srtgen`, with `call` in front of `venv\Scripts\activate.bat`. Then double-click it.

### NVIDIA GPU (optional)

Open https://pytorch.org/get-started/locally/, choose Windows, Pip and CUDA, and run the shown command for `torch` and `torchaudio` with `--force-reinstall` added.

---

## Android (Termux)

You need a 64-bit phone and several GB of free storage.

### Install (once)

In Termux:

```
termux-setup-storage
pkg update
pkg install proot-distro
proot-distro install ubuntu
proot-distro login ubuntu
```

You are now inside Ubuntu:

```
apt update
apt install -y git python3 python3-venv python3-pip ffmpeg
git clone https://github.com/YOUR_USERNAME/REPO_NAME.git ~/srtgen
cd ~/srtgen
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install stable-ts gradio
pip install demucs==4.0.1
```

Replace `YOUR_USERNAME` and `REPO_NAME` with yours. If `~/srtgen` already exists with your app in it, you're already set up.

Use `demucs==4.0.1` on Android. Newer versions are likely to fail while installing.

### Start (every time)

```
termux-wake-lock
proot-distro login ubuntu
cd ~/srtgen && source venv/bin/activate && python app.py
```

Open http://127.0.0.1:7860 in your browser. Keep Termux running.

**One-word start:** run this once in Termux, outside Ubuntu:

```
echo "alias lyrics='termux-wake-lock; proot-distro login ubuntu -- bash -c \"cd /root/srtgen && venv/bin/python app.py\"'" >> ~/.bashrc
source ~/.bashrc
```

After that, just type `lyrics`.

### What your phone can handle (estimates)

| RAM | Try |
|---|---|
| 4 GB | `base`, no vocal separation |
| 6 to 8 GB | `small`, separation may work |
| 12 GB or more | `small` or `medium` with separation |

### Backup and restore

Backup (outside Ubuntu, may be several GB):

```
proot-distro backup ubuntu --output /sdcard/Download/ubuntu-backup.tar.gz
```

Restore:

```
pkg install proot-distro
termux-setup-storage
proot-distro restore /sdcard/Download/ubuntu-backup.tar.gz
```

Uninstalling Termux, clearing its data, or running `proot-distro remove` or `reset` deletes the installation.

---

## Getting updates

If you installed with `git clone`, run this inside the `srtgen` folder:

```
git pull
```

---

## Using the app

1. Upload an MP3, WAV, M4A or MP4.
2. Paste the lyrics, one subtitle per line, including repeated choruses in the order sung. Lines in [square brackets] are ignored.
3. Pick a model. `small` and `medium` are slower but usually more accurate.
4. Tick **Separate Vocals First** if the music is loud.
5. Click **Generate Synced Subtitles**.
6. Check the preview. Lines marked ⚠ have estimated times.
7. Download the `.srt` and `.lrc` right away; the app keeps them only temporarily.

**CapCut:** import the `.srt` through Captions, then align it to the start of the same audio on the timeline.

**Offline use:** each model is downloaded the first time you use it. Use every option you need once while online.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `The system cannot find the path specified` | Check the folder exists and contains `app.py` |
| `A positional parameter cannot be found` on `cd /d` | You are in PowerShell. Type `cmd` first |
| `FFmpeg was not found` (PC) | Install it, then open a new window |
| `Could not get lock ... dpkg` (Termux) | Wait. If stuck, force stop Termux, reopen and run `dpkg --configure -a` |
| `Killed` or Termux closes | Turn off separation or use a smaller model |
| Vocal separation failed | The app continues with the original mix. Check internet on first use |
