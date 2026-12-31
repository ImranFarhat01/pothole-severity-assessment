# Third round: more Indian roads, and things that look like potholes

The second detector found only 3 or 4 of 26 potholes marked by eye on village roads ([README_VILLAGE.md](README_VILLAGE.md)), and most of its false alarms on real drives were real things such as manhole covers and worn patches ([README_VIDEO.md](README_VIDEO.md)). README_SECOND.md said that no recipe would follow. The user reopened that on 31 December 2026. This round trains the **same network with the same learning rate**. What changes is the training photos.

## Rules, fixed on 31 December 2026 before any test photo was marked or searched

**Training photos**

- Everything the second detector learned from.
- Tests that are used up and can no longer judge anything: the test part of RDD2022 India, RoadAb-India, the Brazil test part and the Turkish clips. Their patches, covers, cracks and clean roads stay in as examples of what is not a pothole. They can never be quoted as a test again.
- Mapillary village photos from the training blocks only, marked by Claude by eye.
- Indian Roads (Kaggle) stays out, because its licence is unknown.
- **Start:** each of the three runs continues from one of the three `halves-india` models, so it already knows what the second detector learned. At most 40 epochs, stopping after 12 without a better score (`third_kaggle.py`). Fixed before training.

**Validation photos** (they choose the best epoch, the confidence and the overlap): the RDD2022 India and Brazil validation photos as before, plus village photos from training blocks that are kept out of training.

**Fresh test**

- Mapillary village roads in 8 blocks of Madhya Pradesh (90, 1885, 2853, 5692, 5729, 7111, 7112, 7114) and the eastern half of block 2929 (6 roads). No training photo comes from these roads. The nearest training road is 12.7 km away.
- Photos within 20 m of one used in README_VILLAGE.md are left out. The rest are at least 15 m apart, so one pothole is hardly ever counted twice.
- **Damaged roads are chosen on purpose**, so the share of photos with potholes is much higher than on village roads in general. The list is `splits/third_test.csv`:
  - part 1, 540 photos: random photos, up to 150 from each road that looked damaged in 10 small pictures, up to 10 from each other road.
  - part 2, 878 photos: random photos from three roads where part 1 showed much damage, and from the eastern half of block 2929, where README_VILLAGE.md found most potholes (up to 60 per road).
- **Marking:** before any detector sees a test photo, Claude marks by eye every pothole whose lower edge is 4.7 to 12 m ahead. A pothole is a hole with the surface gone and a visible edge or depth, also a clear bowl in a dirt road. Unclear damage and potholes across the edge of the strip are marked as unclear: a box there counts neither for nor against. Photos where the road ahead can't be seen are left out. The marks go to GitHub before any detector runs.
- **Changed twice while marking, before any detector ran:** the first list (commit 055c2c3) had other blocks and showed 1 pothole in 60 photos. The second (up to 2,802 photos, strip from 5 m) showed 8 clear potholes in its first 540. A test with so few potholes can't tell two detectors apart, so part 2 was added and the strip was made 0.3 m longer. Only Claude's own look and the earlier village test were used for this. That test's potholes were found partly by the second detector, so roads where it does well may be favoured. This makes the test harder for the new one, not easier.
- **Marks, 31 December 2026:** 117 potholes in 83 photos and 300 unclear places (`splits/third_marks.json`). All 1,418 photos were looked at once, small; about 260 were then enlarged to draw the boxes. One photo is left out, because the road can't be seen. Three roads hold 101 of the 117 potholes. Most are filled with water, since the photos were taken in the rainy season; flat puddles without a visible hole were marked unclear. Resampling whole roads stays the rule, even though so few roads make the range wide.
- **Second look:** small potholes can be missed by eye. After the runs, every box above the locked confidence that matches no mark is judged by eye on mixed sheets that do not say which model drew it. The result with these corrections is reported beside the main one and does not decide.
- Forward view as in README_VILLAGE.md: 1,280 x 720 pixels, 75 degrees wide, 10 degrees down, camera 2.3 m high.
- Only boxes whose lower edge is in the strip count, or that match a marked pothole.

**Deciding**

- Three new runs with different random starts against the three `halves-india` runs of the second round. Each wide photo is searched as two halves by both.
- **Main number:** AP50, average of three runs, all test photos together.
- **The new detector is better only if** the gain is above zero over the whole 95% range, resampling whole roads.
- Also reported, whatever they show: potholes found, precision and false alarms per photo at a confidence locked on the same validation photos for both, AP at the looser overlap 0.3 (small flat boxes drawn by eye can't be exact), the damaged and other roads apart, each photographer apart, and the first detector (`gentle`).
- The test is run once. Nothing is changed afterwards, and the result is reported whatever it is.

**Known limits:** one judge, an AI, marks the potholes. A few photographers took nearly all photos, and one of them also took most of the training ones. The view is cut out of a 360 degree photo from a car roof, so it is higher and softer than a dashcam. The test says how well the detector works on such photos, not on every camera.

## Training set, fixed on 31 December 2026 before training

| Source | Training pictures | Potholes | Patches | Validation pictures |
| --- | ---: | ---: | ---: | ---: |
| RDD2022 India, old training and test part | 6,935 | 2,875 | 0 | 771 |
| Brazil training part (halves) | 2,047 | 418 | 1,739 | 1,400 |
| Brazil test part, a selection (halves) | 915 | 501 | 534 | 0 |
| RoadAb-India | 1,871 | 547 | 0 | 0 |
| Turkish clips, road squares | 2,454 | 1,688 | 0 | 0 |
| Licensed Indian photos of the second round (`splits/india.csv`) | 871 | 379 | 0 | 0 |
| Mapillary village photos (halves, those with a pothole three times) | 772 | 783 | 0 | 154 |
| **All** | **15,865** | **7,191** | **2,273** | **2,325** |

One pothole can be in both halves of a photo and is then counted twice. Links and licences of the older sources are in README_SECOND.md and README_VIDEO.md.

**Village photos** (`splits/third_village.json`): 8,169 forward and backward views from the training blocks were searched with the second detector. The 300 best (at most 150 per road) were judged by eye by Claude, three were left out. Training has 220 photos from which 190 real potholes come. Things the detector wrongly took for a pothole, such as shadows, goats, painted stones and the car's own roof, stay in as examples of what is not one. 267 unclear places are painted grey. The other 77 photos, with 47 potholes, are validation: all photos of roads 870259, 876305 and 869761.

**Limits:** nearly all of these potholes were found by the second detector first, so the ones it misses completely are hardly in the training. No check for the same place seen in two sources was made in this round, except that no test road or test photo is in the training list.

Photos: Mapillary contributors, CC BY-SA 4.0. They are not stored here, only their numbers.
