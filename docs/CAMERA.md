# Camera path: printed boards under a phone

Six DeepPCB test boards, each printed as a good (A) and a defective (B) sheet: [print/nirikshak_sheets.pdf](print/nirikshak_sheets.pdf), 12 pages A4.

## How it works

1. Four square markers around the board give its number, position, turn, tilt and scale. Three are enough if the whole board is in view.
2. The photo is straightened to 640 x 640 and divided by the local paper white, which removes shadows and uneven light.
3. Out of focus, cut off, two boards at once, too far away, bent, or an untaught board: ESCALATE with the reason, never PASS.
4. The straightened photo then goes through the same golden-image inspection as before. Nothing was retrained. A smooth bend of the paper or lens is followed first; big differences of an unknown kind go to a person.

With a live camera each board is judged once, when it has been still for two frames. An empty table is ignored.

The markers also say whether a sheet is the A or the B print. That is used only to refuse a B sheet as golden and to score test runs. The inspector is given the board number, not the copy.

## Use

Print at 100% ("Actual size") on matt white paper and check the 100 mm line with a ruler. Then, on the phone:

```
nirikshak --config configs/phone.toml station
```

The dashboard opens in the browser with the phone's own camera. Tap **Start camera**, tap **Teach good boards** and show the six A sheets, then tap **Inspect boards** and show any sheet. No other camera app is needed. Photos are accepted only from the page on the phone itself; a laptop on the same Wi-Fi can open the dashboard but cannot feed the camera or teach.

One-tap start: install the Termux:Widget app, run `bash scripts/install_shortcut.sh` once, and add its widget to the home screen.

### Multilayer boards, layer by layer

A camera cannot see inside a pressed board. But every inner layer is a flat copper pattern before pressing, and one bad layer scraps the whole board. So the station can check the layers one by one:

```
nirikshak --config configs/phone.toml station --layers 0,1,2,3
```

The numbers are the board numbers of layer 1, 2, 3 and 4, each taught with its own good sheet. The page shows "NOT YET", "DO NOT PRESS: replace layer 2" or "READY TO PRESS: all 4 layers passed". A rejected layer stays rejected, also after a restart, until the operator taps **Replaced**; photographing it again does not clear it. An unclear layer needs a person's yes. Every step is logged with its time (`stack_events`).

This checks each layer's copper. It does not check drilling, how the layers line up with each other, or a board that is already pressed. The printed sheets are six different boards standing in for layers; they are not the layers of one real design.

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
| steady rig, 1080p | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 236 / 236 |
| tilted 15 deg, 1080p | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 235 / 236 |
| tilted 30 deg, 1080p | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 234 / 236 |
| strong side light, 1080p | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 236 / 236 |
| strong lens distortion, 1080p | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 235 / 236 |
| slightly out of focus, 1080p | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 235 / 236 |
| clearly out of focus, 1080p | 0 pass, 0 reject, 24 escalate | 0 reject, 0 pass, 24 escalate | not judged |
| 720p | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 236 / 236 |
| steady rig, 12 MP | 24 pass, 0 reject, 0 escalate | 24 reject, 0 pass, 0 escalate | 234 / 236 |

Not simulated: glossy reflections, paper curl, printer streaks, a hand in the picture, autofocus hunting.

## Real photos of the printed sheets (24 Dec 2026): a development set

70 hand-held photos of all 12 sheets, OnePlus N6, 12 MP: straight, turned, dim light, blurred, cut off, one with a pen across the board. Reproduce with `scripts/score_photos.py`; every photo is listed in [photos_24dec.json](photos_24dec.json).

| | Result |
|---|---|
| Defective sheets, board readable (22) | **22 reject**, 0 pass; 230 of 230 defects found |
| Good sheets, board readable (23, plus 6 used as references) | 21 pass, 2 to a person, 0 reject |
| Not usable: markers cut off or blurred (19) | all to a person |

**These numbers are optimistic.** The changes below were made while looking at these photos. The first version of the changes had only seen 44 of them; on the other 26 it gave: defective 2 of 2 rejected, good 3 pass, 2 to a person, 1 wrongly rejected. Fresh photos are needed for a fair figure. The defects were printed, not etched.

What the photos showed, and what changed:

- **Paper is not flat.** Lifted corners and folds move tracks by up to about 10 px, which looked like notches, spurs and cuts. `flatten_warp` follows the bend.
- **What looked like a dim light problem was partly the bend correction.** One board has an area without copper. The fitted surface ran off there by 100 px and more, so the whole correction was dropped, although it was right wherever there are tracks. With the surface kept calm in empty areas and one finer last pass, 3 of 5 dim photos of good sheets pass (before: 1), and 18 of 18 in normal light (before: 17). The two sheets still sent to a person are both dim ones.
- **Copper at the edge of the board** was cut differently in each photo. 10 px of bare margin are now kept around it.
- **An unknown defect was dismissed.** A 171 px long extra line got 0.25 from the model, because DeepPCB has no such defect. Differences of 60 solid px or more now go to a person.
- **A small reference photo loses thin tracks**, so a reference must show the board at least 640 px wide.

With each good photo in turn as the reference (224 comparisons): defective 110 of 110 rejected; good 101 pass, 8 to a person, 5 rejected.

**Live on the phone, 27 Dec 2026** (hand-held, 4 boards shown again and again, before the bend fix): the defective sheet was rejected 7 of 7 times; good sheets passed 55 of 56 times. The one wrong reject had a confidence of 0.52. The readable defective sheets above score 1.0 and the wrong rejects 0.50 to 0.61, so a reject below 0.8 must now show in a second photo too, or a person decides. It never becomes a pass. A board is also judged once, not each time the hand moves.

41 photos of assembled boards (Arduino, ESP32, STM32, Raspberry Pi and others, no markers) were also tried: the station sends all 41 to a person, and compared by force with each of the six references, 246 of 246 go to a person. Assembled boards are outside the scope.
