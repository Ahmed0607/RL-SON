# Manual Google Colab Fallback (Phase C / D)

If `google-colab-cli` OAuth or execution fails on Windows, run the GPU ray-tracing job manually in Google Colab:

1. Open [Google Colab](https://colab.research.google.com/) and create a new notebook with **Runtime -> Change runtime type -> T4 GPU**.
2. Upload `colab/build_gain_banks.py` using the left **Files** sidebar (or drag-and-drop into `/content/`).
3. Run `!python /content/build_gain_banks.py` in a code cell (it installs `sionna`, skips existing outputs, and saves `.npz` files to `/content/out/`).
4. Download all `gain_bank_seed*.npz` files from `/content/out/` into the local `data/` directory.
5. Locally, run `.\.venv\Scripts\python.exe -c "from son.gain_bank import load_gain_bank; ..."` or `pytest -q` to validate shapes.
