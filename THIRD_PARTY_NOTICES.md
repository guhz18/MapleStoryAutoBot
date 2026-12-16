# Third-party notices

This repository does not bundle Python packages or EasyMaple. The packages
below are installed by the user through pip, except Tcl/Tk, which ships with
the standard Python distribution and powers the control-room panel's Tkinter
GUI. Their own licenses apply.

| Component | Role | License (verify at source) |
|---|---|---|
| Tcl/Tk (via `tkinter`, bundled with Python) | Night Orchard control-panel GUI | Tcl/Tk License (BSD-style) |
| Python | Runtime | PSF License Agreement |
| NumPy | Numerical arrays | BSD-3-Clause |
| OpenCV (`opencv-python`) | Screen/image processing; GUI crop tool | Apache-2.0 |
| Pillow | Screenshot handling | HPND |
| mss | Fast capture used by the lie-detector runner | MIT |
| RapidOCR (`rapidocr-onnxruntime`) / PP-OCR models | Offline text recognition of the game chat bar | Apache-2.0 (verify upstream/model terms) |
| ONNX Runtime | Inference engine used by RapidOCR | MIT |
| Windows Runtime Python projection (`winrt-*`) | Access to the Windows built-in OCR engine for party-invite dialogs | MIT |
| Windows OCR / Chinese OCR language pack | Built-in OS text recognition used for party invites | Microsoft Windows terms and installed language-pack terms |
| PyTorch (optional) | Inference backend for EasyMaple's solver | BSD-3-Clause |
| pytest (development only) | Unit tests | MIT |

Links for verification: [NumPy license](https://numpy.org/doc/stable/license.html),
[OpenCV license](https://github.com/opencv/opencv/blob/4.x/LICENSE),
[Pillow license](https://github.com/python-pillow/Pillow/blob/main/LICENSE),
[mss license](https://github.com/BoboTiG/python-mss/blob/master/LICENSE),
[PyTorch license](https://github.com/pytorch/pytorch/blob/main/LICENSE),
[RapidOCR license](https://github.com/RapidAI/RapidOCR/blob/main/LICENSE),
[ONNX Runtime license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE),
[pywinrt license](https://github.com/pywinrt/pywinrt/blob/main/LICENSE),
[Python license](https://docs.python.org/3/license.html),
[Tcl/Tk license](https://www.tcl.tk/software/tcltk/license.html).

## DeepSeek API and chat content

The optional chat assistant calls the third-party DeepSeek API
(<https://api-docs.deepseek.com/>) using an API key supplied and stored locally
by the user. The API key and chat content are not included in this repository;
when enabled, the current normal-chat sender name/content is sent to DeepSeek
to generate a reply. Users are responsible for checking DeepSeek's terms,
privacy policy, availability and API charges. This project does not bundle the
DeepSeek model or API credentials.

## EasyMaple

The optional lie-detector auto-solver integrates with
[wanliAlex/easymaple](https://github.com/wanliAlex/easymaple), which is **not
included** in this repository or its release archive. At the time of the
research that upstream repository had no root LICENSE file. Its source,
model weights and any other assets remain the property of their authors and
are subject to whatever terms those authors impose. Users who choose to
obtain it are responsible for checking those terms. The tested upstream
commit was `14417172595ac955d00a6159b76b4727e4fe7267`.

## Game interface assets

`bot/lie_detector.png` and `bot/lie_success_dialog.png` are small crops of the
tested game's user interface, included only as configuration templates needed
to recognise the same UI. They are not authored by this project. Game names,
characters, art and trademarks belong to their respective rights holders.
This repository is not affiliated with or endorsed by them. Replace or remove
these crops if your distribution or jurisdiction requires it.

The character nameplate template (`bot/nameplate.png`) is user-specific and is
not included. No game videos or personal evidence captures are included.

## Night Orchard UI assets

`assets/app.ico` is an original icon drawn for this project. The control-panel
theme, layout and vector mark were authored for this repository. The preview
image `docs/assets/dashboard-preview.png` was captured from the panel's
`--demo` mode and contains only synthetic task data, not a real account or
game footage. These UI assets are not authored by the game's rights holders
and do not imply affiliation.

## No bundling / no endorsement

Installing the Python packages and optional EasyMaple is done by the user
outside this repository. References to external projects are for attribution
and technical context only and do not imply endorsement or warranty.
