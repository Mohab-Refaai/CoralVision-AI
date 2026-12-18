# Deploying CoralVision AI to Hugging Face Spaces (prepared, NOT deployed)

**Status:** the project is prepared for a Gradio Space, but **nothing has been deployed or pushed**. There is no public URL. Deploying needs the owner's explicit approval and the owner's Hugging Face account.

## What the Space needs

| File | Purpose |
|---|---|
| `app.py` | Gradio entry point. It loads the checkpoint once at start-up and never trains. |
| `requirements.txt` | Pinned runtime packages. |
| `src/` | Model, preprocessing, post-processing and app logic. Training-only modules are not imported by the app. |
| `configs/config.yaml` | Preprocessing sizes, threshold and app limits. |
| `data/samples/*.jpg` + `data/samples/README.md` | 4 test-split sample images with attribution. |
| `checkpoints/best_model.pt` | Selected ResNet34-U-Net weights, normalisation stats and validation-tuned threshold (about 93 MB). |
| `README.md` | Needs the Space YAML header (below) at the top. |

Device: the app uses CUDA when the Space has a GPU and the CPU otherwise. `CORALVISION_DEVICE=cpu|cuda` forces one or the other. The ResNet34 encoder is built **without** downloading ImageNet weights at start-up, because all weights come from the checkpoint.

### Local deployment test (2026-12-18, done)

`python scripts/prepare_space.py` builds `deploy/space/` (95 MB, self-contained). Then, inside that folder:
- run `CORALVISION_DEVICE=cpu python app.py`;
- result: the model loaded on CPU, and all 4 samples were analysed in about 540 ms each;
- the coverage numbers matched the GPU run exactly;
- a non-image upload was rejected with a message;
- the UI was checked in a browser.

On Windows the server log can show a harmless asyncio `ConnectionResetError` when a browser tab closes. This does not happen on Linux Spaces.

## Model weights (checkpoint > 10 MB)

Hugging Face rejects plain-git files over 10 MB, so pick one of these:

1. **Git LFS in the Space repo (simplest).** Run `git lfs install`, then `git lfs track "*.pt"`, then commit `.gitattributes` and `checkpoints/best_model.pt`.
2. **Separate model repo.** Upload `best_model.pt` to a model repo, for example `<user>/coralvision-unet`. Then set the Space variable `CORALVISION_CHECKPOINT` to a local path and download it at start-up with `huggingface_hub.hf_hub_download`. That download is a one-line change in `app.py`; it is not wired in yet, to avoid hard-coding an account.

## Space README header

```yaml
---
title: CoralVision AI
emoji: 🪸
colorFrom: blue
colorTo: pink
sdk: gradio
sdk_version: 6.12.0
app_file: app.py
license: apache-2.0
---
```

## Steps (for the owner, after approval)

1. On huggingface.co, create a Space with SDK = Gradio and CPU basic hardware (free).
2. `git clone https://huggingface.co/spaces/<user>/coralvision-ai`, then copy in the contents of `deploy/space/` (it already contains `.gitattributes` for LFS and the README header).
3. `git lfs track "*.pt"`, then `git add .`, `git commit`, `git push`.
4. Wait for the build, then open the Space URL and run each sample. Only then is it "deployed".

Do not upload `data/raw/` or `data/processed/`: they are large, and the dataset is already public on the Hub.

## Live deployment (Streamlit Community Cloud), done 2026-12-18

Hugging Face refused the Gradio Space (`402 Payment Required`: Gradio and Docker Spaces on free CPU now need PRO). The project was therefore deployed with Streamlit:
- **Code:** https://github.com/Mohab-Refaai/CoralVision-AI (public; includes `checkpoints/best_model.pt`, 93 MB)
- **App:** https://coralvision-ai.streamlit.app (entry point `streamlit_app.py`, Python 3.11, CPU wheels from `requirements.txt`)
- **Verified live:** the site22 sample gave 2.7% coverage, 9 regions, and 163 ms inference on CPU, identical to the local run.
