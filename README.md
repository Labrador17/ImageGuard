# ImageGuard

ImageGuard checks a digital image for **copy-move manipulation**, where part of an image is copied and pasted elsewhere in the same image. It shows the original image beside a marked copy with the suspicious regions highlighted.

## Features

- Desktop app for opening, analyzing and saving images
- Command-line mode for scripts and quick checks
- Reads JPG, PNG, BMP, TIFF and WebP, including PNGs with transparent backgrounds
- Finds copies that were moved, rotated, resized, mirrored, blurred or JPEG-compressed
- Reports several copied regions per image and outlines each one along its actual shape
- Reports a verdict, a confidence estimate, and how each copy was moved and edited
- Automated tests run on GitHub for Python 3.10–3.13

## Requirements

- **Python 3.10 or newer.** Check with `python --version` (Windows) or `python3 --version` (macOS/Linux).
- **Tkinter**, for the desktop app only. The command-line mode works without it.
  - Windows and macOS (python.org installer): included.
  - Ubuntu/Debian/WSL: `sudo apt install python3-tk python3-venv`
  - Fedora: `sudo dnf install python3-tkinter`
  - macOS with Homebrew Python: `brew install python-tk`

## Quick start

Run these commands from the project folder (the folder that contains `app.py`).

### Windows (PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

If PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.

### macOS / Linux / WSL

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

After activating the environment, your prompt starts with `(.venv)`. Activate it again every time you open a new terminal.

> **WSL:** The desktop window needs Windows 11 or Windows 10 build 19044 or later, which include WSLg. Check that `echo $DISPLAY` prints something. On older Windows versions, use the command-line mode below.

## Using the desktop app

1. Run `python app.py`.
2. Click **Open image…**, click the empty **Original** panel, or press `Ctrl+O`, then choose a photo. Analysis starts automatically.
3. Read the result:
   - The **Analysis** panel shades suspicious areas red and outlines each region in yellow. When there is more than one copied region, the two areas of each pair share a number.
   - The **Result** card on the right shows the verdict, the confidence, the number of copied regions and consistent matches, how far the main copy was moved (for example `→ 330  ↓ 200 px`), and how it was edited (for example *Mirrored, rotated 15°*).
4. Double-click either image to open it at full size. Drag to pan, and press `Esc` to close.
5. To re-run the analysis, change **Sensitivity**:
   - **High** catches smaller copies but gives more false alarms.
   - **Low** reports only strong evidence.
6. Click **Save result…** or press `Ctrl+S` to export the marked image.
7. Click **Clear** or press `Ctrl+W` to remove the image and results and start again. This also cancels an analysis in progress and closes full-size views. Your image file is not affected.

| Shortcut | Action |
| --- | --- |
| `Ctrl+O` | Open an image |
| `Ctrl+Enter` or `F5` | Analyze again |
| `Ctrl+S` | Save the marked image |
| `Ctrl+W` | Clear the image and results |
| Double-click an image | View it at full size |

The window stays responsive during analysis, because the analysis runs in the background.

## Using the command line

```bash
python app.py INPUT_IMAGE --output RESULT.png
```

Try it with the included sample:

```bash
python app.py demo_manipulated.png --output imageguard_result.png
```

Expected output:

```text
Possible copy-move manipulation detected: 1 copied region (… consistent matches).
Manipulation suspected: yes
Confidence: …%
Region 1: area at (360, 230) size 140×121 matches area at (30, 30) size 140×121; moved only; … matches
Marked image: imageguard_result.png
```

- If you leave out `--output`, the result is saved as `imageguard_result.png`.
- If the output name has no extension, `.png` is added.
- On error (for example, a missing or unreadable file), the program prints a message and exits with status 1.

## Running the tests

```bash
python -m pip install -r requirements.txt   # includes pytest
python -m pytest -q
```

The desktop interface tests in `tests/test_app_gui.py` are skipped automatically when no display is available. To run them on a headless Linux machine, use `xvfb-run -a python -m pytest -q`.

## Visual Studio Code

1. Open the project folder with **File > Open Folder**.
2. Install the recommended **Python** extension when prompted.
3. Run **Terminal > Run Task… > Create environment and install dependencies**.
4. Press `Ctrl+Shift+P`, choose **Python: Select Interpreter**, and pick the `.venv` interpreter.
5. Open **Run and Debug** and start one of these:
   - **ImageGuard: Desktop App** opens the window.
   - **ImageGuard: Demo CLI** analyzes `demo_manipulated.png` and writes `imageguard_result.png`.

The **Run tests** and **Run demo (command line)** tasks are also available under **Terminal > Run Task…**.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'cv2'` (or `numpy`, `PIL`) | The virtual environment is not active, or dependencies are not installed. Activate `.venv` and run `python -m pip install -r requirements.txt`. |
| `the desktop interface needs Tkinter` | Install Tkinter (see Requirements), or use the command-line mode. |
| `could not open a window` / `no display name` | No graphical display is available (SSH, older WSL, headless server). Use the command-line mode. |
| `error: externally-managed-environment` | You are installing into the system Python. Create and activate `.venv` first. |
| `python` not found on Windows | Use `py` instead of `python`, or reinstall Python with **Add python.exe to PATH** checked. |
| `ImportError: libGL.so.1` on Linux | Run `sudo apt install libgl1`, or replace `opencv-python` with `opencv-python-headless` (CLI only). |

## How it works

1. **Find points.** ImageGuard finds thousands of distinctive points (SIFT features). It uses a low contrast threshold so faint detail in flat areas such as sky or walls still counts, and spreads the points evenly over the image.
2. **Match points.** It compares every point with every other point in the same image. It also compares each point with a mirrored version of the image, to catch copies that were flipped before pasting.
3. **Fit a transform.** Every point in a pasted copy relates to its source by the same movement, which may include rotation, resizing or mirroring. ImageGuard fits that movement to groups of matches (RANSAC) and keeps each group that agrees closely. Each kept group becomes a copied region, so one image can report several.
4. **Rule out natural symmetry.** A group is discarded if the "copy" overlaps or touches its source. This happens with faces, wheels, building fronts and repeating textures, which mirror or repeat onto themselves.
5. **Outline the copy.** The copy is lined up with its source using the fitted transform, and the two are compared pixel by pixel. The area where they match becomes the outline.

Large photos are analyzed at up to 1600 pixels on the longest side, which takes about 2 seconds for a 12-megapixel photo. Transparent areas of PNG images are excluded.

## Scope and limitations

ImageGuard is a screening and teaching tool, not forensic proof.

- Naturally repeated content, such as windows, tiles, leaves or grass, can cause false warnings.
- It can miss copies in very smooth areas (clear sky, plain walls), especially after blurring or JPEG compression, because there is too little detail to match.
- It can miss very small copies (under about 50 pixels across) and copies that were heavily retouched after pasting.
- It cannot tell which of the two areas is the original and which is the copy.
- The confidence value is a heuristic based on the number of matches, not a probability.
- It only looks for content copied within the same image. It does not detect material pasted in from another photo or AI-generated edits.

Use a result to guide a closer look, not to replace one.

## Project structure

```text
ImageGuard/
├── .github/workflows/tests.yml  # Runs the tests on GitHub for every push and pull request
├── .vscode/                     # VS Code launch configurations, tasks and settings
├── tests/test_detector.py       # Detector and command-line tests
├── tests/test_app_gui.py        # Desktop interface tests
├── app.py                       # Desktop app and command-line entry point
├── detector.py                  # Image loading and copy-move detection
├── demo_manipulated.png         # Sample manipulated image
├── demo_result.png              # Marked result for the sample (output of the command above)
├── pyproject.toml               # Project metadata and pytest settings
├── requirements.txt             # Python dependencies
└── README.md
```
