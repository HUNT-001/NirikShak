# Camera path: printed boards under a phone

Six DeepPCB test boards, each printed as a good (A) and a defective (B) sheet: [print/nirikshak_sheets.pdf](print/nirikshak_sheets.pdf), 12 pages A4.

## How it works

1. Four square markers around the board give its number, position, turn, tilt and scale. Three are enough if the whole board is in view.
2. The photo is straightened to 640 x 640 and divided by the local paper white, which removes shadows and uneven light.
3. Out of focus, cut off, two boards at once, too far away, bent, or an untaught board: ESCALATE with the reason, never PASS.
4. The straightened photo then goes through the same golden-image inspection as before. Nothing was retrained.

With a live camera each board is judged once, when it has been still for two frames. An empty table is ignored.

The markers also say whether a sheet is the A or the B print. That is used only to refuse a B sheet as golden and to score test runs. The inspector is given the board number, not the copy.

## Use

Print at 100% ("Actual size") on matt white paper and check the 100 mm line with a ruler. Then, on the phone:

```
nirikshak --config configs/phone.toml station
```

The dashboard opens in the browser with the phone's own camera. Tap **Start camera**, tap **Teach good boards** and show the six A sheets, then tap **Inspect** and show any sheet. No other camera app is needed. Photos are accepted only from the page on the phone itself; a laptop on the same Wi-Fi can open the dashboard but cannot feed the camera or teach.

One-tap start: install the Termux:Widget app, run `bash scripts/install_shortcut.sh` once, and add its widget to the home screen.

An external camera still works:

```
nirikshak golden --source http://CAMERA/shot.jpg --sheets products/sheets
nirikshak --config configs/phone.toml run --source http://CAMERA/shot.jpg --sheets products/sheets --serve 8000
```

`--source` can also be a folder of ordinary photos.

## Rehearsal on simulated photos (not real-photo evidence)

`python scripts/sim_camera.py --shots 4`: 24 good and 24 defective photos per row. Ink, paper, lens and light are simple models, so this only shows that the software copes with the geometry. Real photos come next and will be reported separately.

| Simulated setup | Good boards | Defective boards | Defects found |
|---|---|---|---|
| steady rig, 1080p | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 235 / 236 |
| tilted 15 deg, 1080p | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 235 / 236 |
| tilted 30 deg, 1080p | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 234 / 236 |
| strong side light, 1080p | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 236 / 236 |
| strong lens distortion, 1080p | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 235 / 236 |
| slightly out of focus, 1080p | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 232 / 236 |
| clearly out of focus, 1080p | 0 pass, 0 reject, 24 escalate | 0 reject, 0 pass, 24 escalate | not judged |
| 720p | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 235 / 236 |
| steady rig, 12 MP | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 234 / 236 |

Not simulated: glossy reflections, paper curl, printer streaks, a hand in the picture, autofocus hunting.
