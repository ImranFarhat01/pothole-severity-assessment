# Fewer false alarms from video

The second detector finds 82% of real potholes on the Brazilian drives but raises about 15 false alarms per km, too many to choose which road to repair first ([README_SECOND.md](README_SECOND.md)). This tries to cut them **without training again**. A real pothole stays in view for several frames, while many false alarms appear only for a moment.

## Rules, fixed on 29 December 2026 before the detector saw any of these clips

- **Clips:** Pothole Road Video Sequence Dataset (Elmi and Tokat 2026, https://doi.org/10.5281/zenodo.22643629, CC BY 4.0). Daytime driving video from Turkey, 582 clips with potholes and 1,164 without, 16 frames each. Never used for training or tuning here.
- **Harder than normal road:** its makers kept every pothole-free clip with a manhole cover, patch or strong shadow and filled up with random road. So false alarms per clip are higher than on a normal drive. The clips give no distance, so no number per km comes from them.
- **Two parts:** 40% of the clips for practice, 60% for the test. Clips that look like the same place go to the same part (`splits/video_clips.csv`): 699 clips for practice and 1,047 for the test, from 429 places.
- **Detectors:** the three `halves-india` runs, unchanged. Every number is their average.
- **Counting:** boxes of at least 0.05 confidence are joined across frames into one track, with a break of one missing frame allowed. A track counts as a pothole if at least N of its frames have a confidence of at least S.
- **Found:** a labelled pothole is found if a counted track touches it (IoU 0.1) in at least one frame. **False alarm:** a counted track in a clip without potholes. Extra tracks in pothole clips are reported on their own, because small potholes there may be unlabelled.
- **Today's way:** N = 1 and each model's own locked confidence.
- **Choosing N and S:** on practice clips only, the fewest false alarms among settings that still find at least 80% of the potholes found today ("careful"), and at least 50% ("strict"). Tried: N of 1, 2, 3, 4, 6, 8, 10, 12 and S from 0.05 to 0.80 in steps of 0.05.
- **Is it the video or only the strictness?** The same choice is also made with N = 1, and both are compared on the test clips.
- **It works only if,** on the test clips, the careful video setting leaves less than half of today's false alarms, with the whole 95% range below half, and still finds at least 70% of the potholes found today. The range resamples places.
- **Once:** the test clips are scored once, and the result is reported whatever it is.
- **Per km:** the Brazilian test photos lie about 5 m apart, so the frame rule cannot be used there. The N = 1 settings are applied to them once, only as an extra, because those drives are used up and gave us the reason for this work.
- **How it runs:** in the cloud through OpenVINO at full precision, as in the final test of the second detector.

## Settings chosen on the practice clips, before any test clip was scored

Locked in `splits/video_settings.json`. False alarms per pothole-free practice clip, average of three runs:

| | Potholes found | False alarms per clip |
|---|---|---|
| Today | 37% | 0.52 |
| Careful, video: 8 frames at 0.15 | 31% | 0.34 |
| Careful, one frame at 0.30 | 35% | 0.45 |
| Strict, video: 10 frames at 0.25 | 19% | 0.13 |
| Strict, one frame at 0.40 | 23% | 0.23 |

**This already warns that the idea may not work well enough.** The careful video setting leaves 65% of the false alarms, and the rule asks for less than half. Pictures of the practice clips show why: most false alarms are not flashes but real things that stay in view, such as manhole covers, worn patches and dirt. A few look like potholes the labellers left out.

**Added on 29 December 2026 after seeing the practice clips, before scoring any test clip:** "three together". Boxes of the three runs are joined in every frame, and a track counts if its confidence, averaged over the three runs and all 16 frames, is high enough. It was the best of the ways compared on the practice clips that use all three runs (highest confidence, average of the best 4 or 8 frames, average of all frames, and two small models on shape and position). It is an extra: the pass rule above still judges the careful video setting. On practice clips it leaves 0.32 false alarms per clip in the careful setting and 0.16 in the strict one.

The three runs differ a lot here: on practice clips they find 59%, 22% and 31% of the potholes. The boxes match those of the normal code, so this is not a conversion mistake. The same recipe gives an uneven result on a new kind of road.

## Result: it helps, but not enough, so it did not pass

The test clips were scored once on 29 December 2026: 1,047 clips from 258 places, 544 labelled potholes, 698 clips without potholes. Averages of the three runs, 95% ranges over places.

| | Potholes found | False alarms per pothole-free clip | False alarms left | Potholes kept |
|---|---|---|---|---|
| Today | 36% | 0.52 | 100% | 100% |
| **Careful, video (the one that decides)** | 31% | 0.31 | **59%** (54 to 64%) | **84%** (77 to 90%) |
| Careful, one frame | 34% | 0.45 | 87% (85 to 89%) | 94% (91 to 96%) |
| Careful, three together (extra) | 33% | 0.30 | 57% (50 to 64%) | 89% (80 to 98%) |
| Strict, video | 19% | 0.14 | 26% (22 to 30%) | 53% (44 to 60%) |
| Strict, one frame | 23% | 0.24 | 45% (41 to 49%) | 64% (56 to 70%) |
| Strict, three together (extra) | 25% | 0.17 | 32% (26 to 37%) | 69% (59 to 78%) |

- **The rule asked for less than half of the false alarms. 59% are left, so it did not pass.**
- The video settings leave fewer false alarms than the one-frame settings, but they also lose more potholes. On the practice clips, at about the same share of potholes found, the gain over simply being stricter was small.
- False alarms can be cut to about a third or a quarter, but then 3 to 5 of every 10 potholes found today are lost.
- The three runs differ a lot: today they find 51%, 29% and 29% of the potholes here.
- In clips with potholes there are 143, 66 and 69 extra tracks today, and 77, 42 and 30 with the careful video setting.

**Extra, on the Brazilian drives (used up before, not a fair new test):** being stricter in one photo gives 13.9 false alarms per km with 82% of potholes found (confidence 0.30), or 10.5 per km with 78% found (confidence 0.40). Today it is 14.6 per km with 82%. Ranges are wide ([count_road_strict.json](count_road_strict.json)).

**What this means for choosing roads:** a check after the road test said false alarms must fall about 30 to 100 times while the detector still finds 82% of potholes ([village_access](../village_access/README.md)). Here they fall 1.7 times at best with most potholes kept. Counting frames cannot close that gap, because most false alarms are real objects that stay in view.

**Limits:** Turkish roads, not Indian. The pothole-free clips hold more manhole covers and patches than normal road. Clips last only 16 frames. Some false alarms may be real potholes without a label. The method was not tried with measured depth, because the camera of these clips is not described.

Every number: [video_filter.json](video_filter.json).
