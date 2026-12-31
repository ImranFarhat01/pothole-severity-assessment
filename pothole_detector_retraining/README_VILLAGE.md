# The detector on real village roads in Madhya Pradesh

Until now false alarms per km were counted only on Brazilian highways ([README_SECOND.md](README_SECOND.md)). This counts them on real village roads: roads from the [village ranking](../village_access/README.md) that are the only way out for people living there. Nothing is trained or tuned.

## Rules, fixed on 31 December 2026 before any detector saw these photos

- **Photos:** public street photos from [Mapillary](https://www.mapillary.com) (CC BY-SA 4.0), taken with a 360 degree GoPro on a car roof. 131 of the 18,130 candidate roads have such photos along at least half their length.
- **Road pieces:** one random piece of about 300 m from each road, from one drive, with 4 to 16 m between photos. Two roads had no such piece that did not overlap another, a photo looked at earlier, or a gap. Two more were left out because the camera sat on a motorcycle, so its height and tilt differ. Left: 125 roads, 3,485 photos, 38.2 km, 21 blocks, 2020 to 2022 (`splits/village_photos.csv`).
- **Seen before:** Claude looked at 96 other photos of these roads, and at one photo per piece to find the direction of travel. No detector was run on any of them.
- **Forward view:** cut out of each 360 degree photo, 1,280 x 720 pixels, 75 degrees wide, looking 10 degrees down. About the sharpness of the original.
- **Detectors:** the three `halves-india` runs (new) and the three `gentle` runs (old, whole photo), each with the confidence and overlap locked on validation photos. Every number is the average of three runs.
- **Shrinking:** photos are shrunk by the detector's own code, as in the final test, because the confidence limits were locked that way. The smoother shrinking tried in PR 28 is **not** used. It matters little for the new detector, which shrinks its half photos only from 720 to 640 pixels. The old one shrinks 1,280 to 640.
- **Each metre once:** a box counts only if its lower edge meets the ground between 5 m ahead and 5 m plus the distance to the next photo. The camera height, 2.3 m, was measured from how far the road surface moves between photos (393 clear pairs, middle value 2.36 m, half between 2.1 and 2.7 m). The count is repeated with 2.0 and 2.7 m.
- **Judging:** nobody labelled these photos, so Claude alone judges every counted box by eye, on mixed sheets that do not say which model drew it. Boxes of several models on the same thing (IoU 0.5) are judged once.
  - *pothole*: a hole with the surface gone and a visible edge or depth, also a clear bowl in a dirt road
  - *other damage*: cracks, patches, broken edges, peeled surface without visible depth
  - *nothing*: shadow, stain, dung, stone, leaf, water without a visible hole, vehicle, anything else
  - *unclear*
- **False alarm:** *other damage* or *nothing*, as in the Brazil count, where only labelled potholes were right. *Nothing* alone, and *unclear* counted as wrong too, are reported beside it.
- **If there are more than 1,200 different things** to judge, a random 1,200 are judged and the counts are scaled up. 100 are judged twice to see how steady the judging is.
- **Real potholes:** before any detector is run, Claude marks every pothole in the counting strip of 360 random photos. This gives potholes per km and a rough share found (a box, widened by a quarter, covers the mark). Few are expected, so this share will be uncertain.
- **Answer:** false alarms per km with a 95% range from resampling blocks. The Brazil number to compare with is 14.6 per km (3.2 to 30.5) for the new detector and 4.9 (1.7 to 11.0) for the old one. There is no pass or fail. The result is reported whatever it is, run once, and nothing is changed afterwards.

**Known limits:** only roads somebody happened to photograph, mostly in the west and south of the state, most of them by one person. Judged by one judge, an AI, from photos. The camera is higher than a dashcam, the photos are soft, and one pothole is seen in one or two photos. Flat ground is assumed, so hills and bends shift the strip. The car's bonnet hides part of it in some photos.

## Result, 31 December 2026 (run once)

Saved boxes were judged after both the rules and the pothole marks were on GitHub. 576 different things, none left out. Full numbers: [village_road.json](village_road.json). Every judged box: [village_verdicts.csv](village_verdicts.csv).

| Per km of village road, average of three runs | New detector | Old detector |
|---|---|---|
| False alarms | **1.6** (95% range 1.3 to 2.1) | **2.0** (1.3 to 2.7) |
| of these, nothing there at all | 0.8 (0.6 to 1.1) | 0.6 (0.4 to 0.8) |
| if unclear ones count as wrong too | 2.2 (1.5 to 2.9) | 2.4 (1.6 to 3.2) |
| Correct alarms | 1.0 (0.3 to 2.1) | 0.4 (0.1 to 0.7) |
| Marked potholes found, of 26 | 3, 3 and 4 | 1, 1 and 1 |

With the camera at 2.0 or 2.7 m the false alarms are 1.4 and 2.1 (new), 1.7 and 2.4 (old).

- **False alarms are far fewer than on the Brazilian highways** (new 14.6, old 4.9 per km), so the Brazil number does not carry over to these roads.
- **But the new detector finds only about 1 in 8 of the potholes marked by eye** (Brazil: 82%). It is quiet here, not accurate. A road with few alarms is not shown to be a good road.
- **New against old:** the difference in false alarms is not clear (new minus old -0.4 per km, range -0.9 to +0.2). The new one gives more correct alarms (+0.6, 0.1 to 1.4). This comparison was added after the result.
- **What the wrong alarms are** (new, all runs together): 94 with nothing there (dung, shadows, trees, water, raindrops on the lens) and 92 other damage (peeled patches, cracks, broken edges).

**Limits of this result**

- The share found rests on 26 marks in 15 photos, 17 of them in one block, so it is rough. Correct alarms are uneven too: one road gave 50 of the 119 of the new detector.
- The 100 repeats all got the same verdict. This does **not** show the judging is steady: the judge had seen the same pictures shortly before and remembered them. A second person has not checked it. 60 of the new detector's 365 alarms were unclear.
- The view differs from the training photos: higher camera, softer picture, cut out of a 360 degree photo. How much of the low share found comes from the view and how much from the roads is not known. A phone behind a windscreen may do better or worse.
- Brazil's false alarms were counted against its own labels, these by eye, so the two numbers are not made in exactly the same way.

**Looked at after the result, not a new setting:** lowering the new detector's confidence limit to 0.10 would cover 7 to 11 of the 26 marks, with 10 to 13 alarms per km of any kind instead of about 3. These photos are now used up: they must not be used to choose a limit and then to test it.

**One change after the rules, before the run:** on this processor OpenVINO rounded to 16 bits by itself, which moved confidences by up to 0.017. Full precision was forced. On 40 other photos the boxes then matched the normal code.

Photos: Mapillary contributors, CC BY-SA 4.0. They are not stored here, only their numbers.
