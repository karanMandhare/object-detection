# Demo Script — 3–5 Minute Verbal Walkthrough
## Multi-Object Detection & Persistent ID Tracking Pipeline

> **Instructions for recording:**
> - Record your screen showing the code + output video side-by-side.
> - Speak the lines below naturally — don't read robotically.
> - Total time target: ~4 minutes.
> - Sections marked with ⏱ show approximate timing.

---

## ⏱ 0:00–0:30 — Pipeline Architecture (30 seconds)

> *[Show the project folder structure on screen]*

"Hi, I'm [Your Name] and I'll walk you through my Multi-Object Detection and Tracking pipeline for sports video analysis.

The pipeline has four modular components.
`detector.py` runs YOLOv8 on each frame to find all players.
`tracker.py` uses ByteTrack to assign and maintain unique IDs.
`annotator.py` draws the bounding boxes, labels, and trajectory trails you'll see in the output.
And `main.py` orchestrates the entire loop — download, detect, track, annotate, save.

Everything is configurable from a single `config.py` file, so you can swap the video URL, tracker, or confidence threshold without touching the logic."

---

## ⏱ 0:30–1:30 — Detection + Tracking Loop (60 seconds)

> *[Open detector.py, point to the detect() method. Then open tracker.py.]*

"Let me show you what happens each frame.

In `detector.py`, I feed the raw BGR frame into YOLOv8m at 1280×1280 resolution.
I chose 1280 instead of the default 640 because sports cameras capture the full pitch, so players can be as small as 40 pixels tall. Larger input gives better recall on those small objects.

The confidence threshold is set to 0.25 — intentionally low. When a player is partially occluded or motion-blurred, their detection confidence drops to 0.3 or 0.4. If I set the threshold to 0.5, I'd lose those weak detections entirely. ByteTrack specifically needs them.

Now in `tracker.py` — ByteTrack runs a two-stage match every frame.
Stage 1 matches high-confidence detections — above 0.5 — to existing tracks using an IOU cost matrix. Most players are matched here.
Stage 2 takes the tracks that weren't matched in Stage 1 and tries to match them against the remaining *low*-confidence detections — between 0.25 and 0.5. This is exactly the occluded or blurry player scenario.

Each track also has a Kalman filter running constantly. Even when there's zero detection for a player, the Kalman filter predicts where they should be using their velocity from previous frames — keeping the track alive for up to 30 frames, which is about 2 seconds at our effective frame rate."

---

## ⏱ 1:30–2:15 — How I Handle Occlusion (45 seconds)

> *[Open tracker.py, scroll to IDMemoryBuffer class]*

"Occlusion is the hardest challenge. Let me show the three-layer defence.

Layer 1 is ByteTrack's Stage-2 match — it handles partial occlusion where the player still produces a weak detection.

Layer 2 is the Kalman filter — it handles full occlusion up to 30 frames by predicting the player's position with no detection at all.

Layer 3 is my custom `IDMemoryBuffer` class here. After the Kalman tracker kills a track — because the player was gone more than 30 frames — this buffer remembers the last bounding box of that dead track. When a new detection appears nearby, I compute IOU between the new box and the dead track's last position. If IOU is above 0.25, I restore the old ID instead of issuing a new one.

The result is that IDs start at 1 and never reset. The `_id_map` dictionary in ByteTrackBackend maps the tracker's internal IDs — which can be non-monotonic — to our stable external IDs. Once ID 7 is assigned to a player, it stays ID 7 for the entire video."

---

## ⏱ 2:15–3:15 — Showing the Output Video (60 seconds)

> *[Play the output_annotated.mp4 video, full screen]*

"Here's the output video. Each player gets a unique colour-coded bounding box — the colour is deterministically generated from the ID so it's consistent across every frame.

You can see the ID labels — format is: ID number, class label, confidence score, and speed in pixels per frame.

Watch this moment around frame 120 — [pause / slow down video] — you can see player ID 3 and ID 7 overlapping. They come out the other side with the same IDs they went in with. That's ByteTrack's two-stage match working.

The trajectory trails behind each player show their motion path — the trail fades going back in time, so the thicker end shows current direction.

And in the top-left corner you can see the debug overlay: frame number, active track count, and processing FPS.

After the video finishes, the pipeline also saves a heatmap — [switch to heatmap.png] — showing which zones of the pitch had the most player activity. Red zones are highest density. This came entirely for free from accumulating Gaussian blobs at each player centroid."

---

## ⏱ 3:15–4:00 — Failure Cases & Improvements (45 seconds)

> *[Return to code or slide, speak calmly]*

"I want to be transparent about where this pipeline fails.

The most common failure is crowd merging — when 4 or 5 players cluster tightly together, YOLO sometimes outputs one large bounding box instead of individual detections. ByteTrack can't split a merged detection, so those players temporarily share an ID.

The second failure is identical-motion crossing — two players running side by side at the same speed, then crossing. Since ByteTrack uses position and IOU rather than appearance, the Hungarian assignment can swap their IDs at the crossing point.

Both of these have known solutions. For identical-motion crossing, switching to DeepSORT adds a 128-dimensional appearance embedding per player — so even if positions swap, the ReID features keep the IDs separate. You switch by setting `--tracker deepsort`.

For camera motion compensation, BoTrack's global motion compensation transforms all bounding boxes into a stabilised coordinate frame before Kalman matching — directly improving IOU accuracy during fast pans.

Overall this pipeline correctly maintains IDs through occlusion events of up to 2 seconds, processes a 2-minute video in about 10 minutes on a CPU laptop, and produces a clean annotated output ready for analysis. Thank you."

---

## Quick Reference Card (keep open while recording)

| Timestamp | Topic | Key point to emphasise |
|-----------|-------|----------------------|
| 0:00 | Architecture | 4 modular files, single config.py |
| 0:30 | Detection | imgsz=1280, conf=0.25 LOW intentionally |
| 1:00 | ByteTrack | Two-stage: high-conf first, LOW-conf second |
| 1:30 | Kalman | Predicts position during full occlusion, 30 frames |
| 1:45 | IDMemoryBuffer | Restores old IDs after >30 frame gaps via IOU |
| 2:15 | Output video | Colour = ID, label format, trajectory trail |
| 3:15 | Failures | Crowd merge, identical-motion crossing |
| 3:35 | Improvements | DeepSORT appearance, BoTrack GMC |
