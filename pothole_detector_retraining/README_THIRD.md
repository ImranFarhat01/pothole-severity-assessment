# Third round: more Indian roads, and things that look like potholes

The second detector found only 3 or 4 of 26 potholes marked by eye on village roads ([README_VILLAGE.md](README_VILLAGE.md)), and most of its false alarms on real drives were real things such as manhole covers and worn patches ([README_VIDEO.md](README_VIDEO.md)). README_SECOND.md said that no recipe would follow. The user reopened that on 31 December 2026. This round trains the **same network with the same settings**. Only the training photos change.

## Rules, fixed on 31 December 2026 before any test photo was marked or searched

**Training photos**

- Everything the second detector learned from.
- Tests that are used up and can no longer judge anything: the test part of RDD2022 India, RoadAb-India, the Brazil test part and the Turkish clips. Their patches, covers, cracks and clean roads stay in as examples of what is not a pothole. They can never be quoted as a test again.
- Mapillary village photos from the training blocks only, marked by Claude by eye.
- Indian Roads (Kaggle) stays out, because its licence is unknown.

**Validation photos** (they choose the best epoch, the confidence and the overlap): the RDD2022 India and Brazil validation photos as before, plus village photos from training blocks that are kept out of training.

**Fresh test**

- Mapillary village roads in 8 blocks of Madhya Pradesh: 90, 1885, 2853, 5692, 5729, 7111, 7112 and 7114. No training photo comes from these blocks. The nearest other road in the collection is 34 km away.
- Photos within 20 m of one used in README_VILLAGE.md are left out. The rest are at least 15 m apart, so one pothole is hardly ever counted twice.
- **Damaged roads are chosen on purpose.** Claude looked at 10 small pictures of each road and noted which look damaged. Up to 150 random photos come from each of those, up to 10 from each other road. The list, in random order, is `splits/third_test.csv`. So the share of photos with potholes is higher than on village roads in general. `share` is the part of each road's photos that was picked, for scaling back.
- **Marking:** before any detector sees a test photo, Claude looks at the photos in the listed order and marks every pothole whose lower edge is 5 to 12 m ahead, in batches of 540, and stops after the batch that reaches 100 potholes, or at the end of the list. A pothole is a hole with the surface gone and a visible edge or depth, also a clear bowl in a dirt road. Unclear damage and potholes across the edge of the strip are marked as unclear: a box there counts neither for nor against. Photos where the road ahead can't be seen are left out. The marks go to GitHub before any detector runs.
- **Changed once, still before any detector and before any mark was kept:** the first list (commit 055c2c3) had other blocks. In its first 60 photos Claude saw one pothole, so all 1,655 would have held far too few. The blocks were swapped using only what the earlier village test had found, not any new detector result.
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

Photos: Mapillary contributors, CC BY-SA 4.0. They are not stored here, only their numbers.
