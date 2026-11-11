# ImageGuard

ImageGuard is a Python application that screens a digital image for **copy-move manipulation**—an edit in which part of an image is copied and placed elsewhere in the same image. It displays the original image beside a marked result and highlights suspicious regions.

## Features

- Desktop interface for opening, analyzing, and saving images
- Command-line mode for repeatable demonstrations
- Supports JPG, PNG, BMP, and TIFF images
- Highlights both the likely source and copied region
- Reports a screening verdict, confidence estimate, and consistent-match count
- Includes automated tests with a synthetic manipulated image

## Open in Visual Studio Code

1. Download and extract the project ZIP.
2. Open Visual Studio Code.
3. Select **File > Open Folder** and choose the extracted `ImageGuard_Project` folder.
4. Install the recommended Microsoft Python extension when prompted.
5. Open **Terminal > New Terminal** and run the Windows commands below:

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

You can also select **Run and Debug** and choose **ImageGuard: Desktop App**. The included Visual Studio Code settings provide launch configurations, test discovery, recommended extensions, and setup tasks.

> If you mean the full Microsoft Visual Studio IDE rather than Visual Studio Code, open the folder using **File > Open > Folder**, install the Python development workload, select the `.venv` interpreter, and set `app.py` as the startup file.

## Installation from any terminal

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Tkinter is included with standard Windows and macOS Python installations. On Ubuntu/Debian, install it with `sudo apt install python3-tk` if needed.

## Run the desktop application

```bash
python app.py
```

Select **Open Image**, choose a photograph, and select **Analyze**. Red shading and yellow boxes mark suspicious regions. Use **Save Marked Image** to export the result.

## Run from the command line

```bash
python app.py input.jpg --output result.png
```

## Run the tests

```bash
pytest -q
```

## Publish to GitHub

Create an empty repository on GitHub without adding a README or `.gitignore`. Then run these commands from the project folder, replacing the example URL with your repository URL:

```bash
git init
git add .
git commit -m "Initial ImageGuard implementation"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/ImageGuard.git
git push -u origin main
```

The included `.gitignore` prevents the virtual environment, caches, and generated results from being uploaded. GitHub Actions automatically runs the tests with Python 3.10, 3.11, and 3.12 after every push or pull request.

## How it works

The program locates distinctive visual points, compares their local appearance, and groups matches that share the same movement across the image. A sufficiently large group suggests that a region may have been copied and repositioned. The marked output helps a person review the evidence.

## Scope and limitations

ImageGuard is a screening and educational tool, not a forensic guarantee. Naturally repeated patterns—windows, tiles, leaves, or brickwork—can cause false warnings. Very smooth areas, very small copies, major rotations, or heavy editing may be missed. A result should support, not replace, human investigation.

## Project structure

```text
ImageGuard_Project/
├── .github/workflows/tests.yml  # Automatic GitHub testing
├── .vscode/                     # VS Code launch, tasks, and settings
├── tests/test_detector.py       # Automated tests
├── app.py                       # Desktop interface and CLI
├── detector.py                  # Copy-move detection logic
├── demo_manipulated.png         # Sample input
├── demo_result.png              # Expected marked result
├── pyproject.toml               # Project metadata
├── requirements.txt             # Python dependencies
└── README.md                    # Setup and usage guide
```

- `app.py` — desktop interface and command-line entry point
- `detector.py` — copy-move detection logic
- `tests/test_detector.py` — automated tests
- `requirements.txt` — Python dependencies
