# SIFTA video adapter

Research use only. Upstream snapshot [zodumair/sifta-deepfake-detector](https://huggingface.co/zodumair/sifta-deepfake-detector/tree/ab290e8237f7011af4afa8603f37c6c0777b1d87) goes in `ml/weights/sifta`. Keep the exact bytes of the handler, both configuration files, the YuNet ONNX detector and the Safetensors model. The adapter verifies their identities before loading.

Use a separate virtual environment at `storage/sifta-env` with `ml/requirements-sifta.txt`. In VS Code use **Terminal > Run Task > SIFTA: Analyze one MP4 (research)** and enter a local path without quotes. For PowerShell from the project root:

```powershell
.\storage\sifta-env\Scripts\python.exe -m ml.sifta "data\samples\test.mp4.mp4"
```

The CLI passes one video to the pinned local handler. It samples up to four clips of eight frames, applies YuNet face crops and X-CLIP inference, and reports the largest-face score averaged over usable clips. The selected identity can change between clips. The handler creates a temporary MP4 and removes it after decoding. The adapter omits thumbnails from JSON and keeps the verdict inconclusive. The upstream threshold is for reference only.

This experiment is independent of the FastAPI server, image scoring, frontend and other model environments. No automatic fallback or ensemble is enabled. No validation on project data is implied.