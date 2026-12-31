# Smoother shrinking of big photos

The detector looks at a 640 px copy of each photo. YOLO makes that copy by skipping pixels, which leaves false speckle on big photos. Here a photo is first shrunk to 1,280 px by averaging nearby pixels (`shrink_smoothly`). Nothing is trained.

On RoadAb-India this raised AP50 from 0.062 to 0.109 (2026-12-30). That was found by accident, so it needs a test on other photos.

## Rules, written before any of these photos were searched

- Detector: the app's file (`unified_pothole_pipeline/models/best_pothole_model.pt`) with the app's settings: confidence 0.15, overlap 0.35, boxes under 10 px dropped. Only the shrinking differs. No tuning: 1,280 px stays.
- Photos, two Indian sets of big photos (Kaggle):
  - CMIRD, vehicle camera, 1080p and 4K.
  - DataCluster, phone photos taken on foot. It has no pothole-free photos.
- True potholes: the boxes judged "clearly right" by eye on 2026-12-26 by Claude alone, before this idea existed. Boxes judged unclear count neither as right nor as wrong. Photos with unboxed damage are left out.
- Pothole-free photos: every third CMIRD frame without a pothole label. They were not checked by eye, but both ways see the same photos.
- Main number: the AP50 gain, averaged over the two sets. The 95% range resamples videos (CMIRD) and groups of photos by the same person less than 10 minutes apart (DataCluster).
- **Pass**, only if all three hold:
  1. the whole 95% range of the average gain is above zero;
  2. neither set loses more than 0.02;
  3. the share of pothole-free photos with a false alarm rises by no more than 0.05.
- Also reported, deciding nothing: the labels as published, on all photos; and the same comparison with `gentle`, the first retrained detector.
- `halves-india` is left out, because it was trained on some of these photos.
- Known limit: the app detector's training script names RDD2022, Indian Roads and Bharat Pothole, not these two sets. The photo list itself is lost, so an overlap can't be ruled out fully.
- The result is reported whatever it shows.
