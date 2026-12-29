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
