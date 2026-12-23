# Depth check against laser scans

Compares this project's distance, size and depth formulas with [CARD](https://huggingface.co/CARD-Data), a public dataset of road photos with laser-scanned road shape. Nothing is trained. Results are for German roads and CARD's camera, not for Indian roads.

**Status:** the scripts pass tests on made-up roads with known potholes. They have not yet run on real CARD files.

## Steps on Windows

You need about 3 GB of free disk space. Run everything in PowerShell, in the project folder.

1. Make a free account at https://huggingface.co/join.
2. While logged in, open https://huggingface.co/datasets/CARD-Data/CARD-Germany-Batch1 and accept the terms.
3. Install what the scripts need:
   ```powershell
   py -3.12 -m venv card_venv
   .\card_venv\Scripts\python.exe -m pip install -r depth_validation\requirements.txt
   ```
4. Log in. This opens your browser. Never share a token or put it in a file here.
   ```powershell
   .\card_venv\Scripts\hf.exe auth login
   ```
5. Try one road first (at most about 0.3 GB), then check it:
   ```powershell
   .\card_venv\Scripts\python.exe depth_validation\download_card.py --one-road
   .\card_venv\Scripts\python.exe depth_validation\evaluate_formulas.py
   ```
6. Open a few pictures in `data\card\check_pictures`. Green boxes are real dips with their depth, red boxes were rejected with the reason. The boxes should sit on the potholes.
7. If they do, get all seven roads (about 2 GB) and check again:
   ```powershell
   .\card_venv\Scripts\python.exe depth_validation\download_card.py
   .\card_venv\Scripts\python.exe depth_validation\evaluate_formulas.py
   ```

If a download stops, run the same command again. Finished files are skipped. Add `--plan` to see the size first.

## What it reports

Results go to `depth_validation/results/`: `card_formula_check.json` (summary), `card_potholes.csv` and `card_boxes.csv`.

- **Distance:** the formula with the assumed camera setup, and with CARD's real camera height, horizon and focal length. The second one tests the equation itself.
- **Depth:** the formula against the laser, next to a plain guess (the median depth on the other roads). The formula is only useful if it beats that guess.

## How a pothole is measured

- A flat plane is fitted to the road around each box. Depth is measured below that plane, averaged over 4 cm cells to reduce laser noise.
- The hole starts where the surface is 0.7 cm or more below the road.
- Boxes without a dip of 1.5 cm, or without flat road around them, are not scored. An earlier project found that most CARD pothole boxes are grass strips or 1 cm patches.
- Repeated views of one pothole are counted once, using the car's recorded position.
- The 95% ranges resample whole roads, because potholes on one road are alike.

These limits were chosen before seeing any CARD result. If you change one after seeing results, say so in the paper.

## Credit

CARD's German part is CC BY 4.0: cite [the paper](https://arxiv.org/abs/2605.05014) and state any changes. The seven roads and the file formats follow [dashcam-pothole3d](https://github.com/ArunarkSingh/dashcam-pothole3d).
