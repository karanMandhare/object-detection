# Screenshot Capture Guide
## Exactly What to Capture from the Output Video

---

After running `python main.py`, open `output/output_annotated.mp4` in VLC or any video player.
Use **VLC → Video → Take Snapshot** (Shift+S) or pause + screenshot.

---

## Screenshot 1 — Occlusion Survival (Frame ~120)
**What you're capturing:** Two players overlapping with clearly DISTINCT IDs.

**How to find this frame:**
- Seek to approximately 4 seconds into the output video (120 ÷ 30 fps).
- Look for the moment two bounding boxes overlap or touch.
- The overlapping region shows two different colour boxes with different IDs.

**What to verify:**
- Both IDs are visible and different (e.g., `ID:03` and `ID:07`)
- Both bounding boxes have their own colour
- Neither ID flickers or changes during the overlap

**What to say about it:**
> "Frame 120 shows players ID:03 and ID:07 overlapping. ByteTrack's two-stage
> matching resolved both detections independently — ID:03 stayed ID:03 through
> the partial occlusion."

---

## Screenshot 2 — Wide Shot (Frame ~300)
**What you're capturing:** Maximum number of simultaneous tracked subjects — ideally 7–8 visible bounding boxes.

**How to find this frame:**
- Seek to ~10 seconds into the output video.
- Find a frame where the camera is zoomed out (showing most of the pitch/court).
- Should show 6+ coloured bounding boxes simultaneously.

**What to verify:**
- Every visible player has a bounding box
- All IDs are unique (no two players share the same ID number)
- Trajectory trails show recent movement paths
- Debug overlay shows correct active count

**What to say about it:**
> "Frame 300 shows 8 simultaneous tracked players — each with a unique
> colour-coded ID and trajectory trail. The debug overlay confirms 8 active
> tracks at this moment."

---

## Screenshot 3 — ID Restoration After Occlusion (Frame ~450)
**What you're capturing:** A player who disappeared for 15+ frames re-appearing with their ORIGINAL ID.

**How to find this frame:**
- This requires a bit of searching. Look for a player who runs behind a group
  or off the edge of the frame for a few seconds, then returns.
- Check `output/tracking_log.csv`: find a track_id that has a gap of 10+ frames,
  then look at the frame where it reappears.

**Example to look for in the CSV:**
```
frame_idx=230, track_id=5  ← last seen
frame_idx=248, track_id=5  ← same ID restored after 18-frame gap ✓
```

**What to verify:**
- The track_id number is identical before and after the gap
- The bounding box colour matches what it was before the occlusion
- No new ID was created for this player

**What to say about it:**
> "Frame 450 shows player ID:05 re-entering the frame after 18 frames of full
> occlusion. The IDMemoryBuffer matched the new detection's bounding box
> against the last known position of ID:05 using IOU, restoring the original
> ID without creating a new one."

---

## Bonus Screenshot — Heatmap (output/heatmap.png)
**What you're capturing:** The accumulated spatial activity heatmap.

**Where to find:** `output/heatmap.png` — open directly, no video seeking needed.

**What to verify:**
- Red/yellow regions correspond to areas of high player activity (centre of pitch/court)
- Blue/cool regions are low-activity zones (penalty area, sidelines)
- Heatmap roughly matches the sport's expected play distribution

**What to say about it:**
> "The heatmap accumulates a Gaussian blob at each player centroid across the
> entire video. Red zones indicate the highest density of player activity —
> here concentrated in the central midfield area, consistent with the football
> match's flow of play."

---

## Quick VLC Shortcuts for Frame-Accurate Seeking

| Action | Windows/Linux | macOS |
|--------|--------------|-------|
| Forward 1 frame | E | E |
| Forward 10 sec | Alt+→ | Cmd+→ |
| Back 10 sec | Alt+← | Cmd+← |
| Take snapshot | Shift+S | Shift+S |
| Pause | Space | Space |

Snapshots save to `~/Pictures/` (Windows) or `/home/user/` (Linux) by default.
Configure in VLC → Tools → Preferences → Video → Snapshot directory.
