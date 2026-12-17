"""
Museum Surveillance - Zone Intrusion & Loitering Detection
-------------------------------------------------------------
This builds on top of YOLOv8 person tracking (the test.py you already
got working). It adds two things your inception report asks for:

1. Restricted-zone intrusion: did a person's position enter a zone
   that is off-limits?
2. Prolonged loitering: has a person stayed inside a monitoring zone
   longer than a time threshold (e.g. 5 seconds for testing)?

HOW TO USE:
- Run this file the same way you ran test.py: python zone_detection.py
- A window will open showing your webcam with a colored rectangle
  drawn on screen. That rectangle is the "restricted zone" for testing.
- Walk into that rectangle on camera to see an INTRUSION alert appear.
- Stay inside it for a few seconds to see a LOITERING alert appear.
- Press 'q' to quit the window.

Everything below is intentionally simple and commented so you can
see exactly how it works and explain it in your report/demo.
"""

from ultralytics import YOLO
import cv2
import time

# ---------------------------------------------------------
# SETTINGS - change these numbers to tune the system
# ---------------------------------------------------------

# This defines the restricted zone as a rectangle on screen.
# Instead of hardcoding pixel numbers (which break if your webcam's
# resolution is different than expected), we calculate the zone as
# a percentage of the actual frame size, read from the first frame
# below. This zone covers the middle 50% of your video, so standing
# in the center of your webcam view should always trigger it.
ZONE_X1 = ZONE_Y1 = ZONE_X2 = ZONE_Y2 = None  # set automatically below

# How many seconds a person must stay inside the zone before we
# call it "loitering". Your report uses a real threshold like 10-30s;
# keep it small (e.g. 5) for now so you can test quickly.
LOITER_THRESHOLD_SECONDS = 5

# ---------------------------------------------------------
# SETUP
# ---------------------------------------------------------

model = YOLO('yolov8n.pt')  # the same small pretrained model as before

# This dictionary remembers, for each tracked person ID, the time
# they FIRST entered the zone. We use it to measure how long they've
# been inside.
zone_entry_times = {}

# Open the webcam (source=0). Change to a video file path, e.g.
# 'test_video.mp4', if you want to test on a recorded clip instead.
cap = cv2.VideoCapture(0)

print("Starting detection. Press 'q' in the video window to quit.")

# ---------------------------------------------------------
# MAIN LOOP - runs once per video frame
# ---------------------------------------------------------

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # The very first time through the loop, we now know the real
    # frame size (frame.shape gives height, width). Use it to set
    # the zone to the middle 50% of the actual video, so it always
    # lines up with what you see on screen regardless of webcam
    # resolution.
    if ZONE_X1 is None:
        frame_height, frame_width = frame.shape[:2]
        ZONE_X1 = int(frame_width * 0.25)
        ZONE_X2 = int(frame_width * 0.75)
        ZONE_Y1 = int(frame_height * 0.25)
        ZONE_Y2 = int(frame_height * 0.75)
        print(f"Camera resolution detected: {frame_width}x{frame_height}")
        print(f"Zone set to: ({ZONE_X1},{ZONE_Y1}) to ({ZONE_X2},{ZONE_Y2})")

    # Run YOLO tracking on this single frame. persist=True tells it
    # to remember IDs across frames (so "person 1" stays "person 1").
    results = model.track(frame, persist=True, classes=[0], verbose=False)
    # classes=[0] means "only detect people" (class 0 in YOLO's default
    # list is 'person') - this ignores cars, chairs, etc.

    # Draw the restricted zone rectangle so you can see it on screen.
    cv2.rectangle(frame, (ZONE_X1, ZONE_Y1), (ZONE_X2, ZONE_Y2), (0, 0, 255), 2)
    cv2.putText(frame, "RESTRICTED ZONE", (ZONE_X1, ZONE_Y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # results[0].boxes holds every detected person in this frame.
    boxes = results[0].boxes

    # We collect any alert messages generated this frame into a list,
    # then draw them all in a fixed spot at the top of the screen
    # (rather than next to each person), so they're always visible
    # even if someone is standing very close to the camera.
    active_alerts = []

    if boxes is not None and boxes.id is not None:
        # boxes.xyxy gives coordinates, boxes.id gives each person's
        # tracking ID (the number you saw next to "person").
        for box, track_id in zip(boxes.xyxy, boxes.id):
            x1, y1, x2, y2 = map(int, box)
            track_id = int(track_id)

            # Find the CENTER point of this person's box - we use the
            # center (not the whole box) to decide if they're "in" the zone.
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Draw the person's own box and ID for visibility.
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
            cv2.putText(frame, f"ID {track_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            # Draw a small dot at the exact center point being checked
            # against the zone, so you can visually confirm whether
            # it's really landing inside the red rectangle or not.
            cv2.circle(frame, (center_x, center_y), 6, (0, 255, 0), -1)

            # Check: is this person's center point inside the zone rectangle?
            inside_zone = (ZONE_X1 < center_x < ZONE_X2) and (ZONE_Y1 < center_y < ZONE_Y2)

            if inside_zone:
                # --- INTRUSION CHECK ---
                # The moment they're inside the zone at all, that's
                # already a restricted-zone intrusion event.
                active_alerts.append(f"ID {track_id}: INTRUSION ALERT")

                # --- LOITERING CHECK ---
                # If this is the first frame we've seen them inside the
                # zone, record the current time as their "entry time".
                if track_id not in zone_entry_times:
                    zone_entry_times[track_id] = time.time()

                # How long have they been inside, in seconds?
                duration = time.time() - zone_entry_times[track_id]

                if duration >= LOITER_THRESHOLD_SECONDS:
                    active_alerts.append(f"ID {track_id}: LOITERING ({duration:.1f}s)")
            else:
                # They've left the zone - forget their entry time so
                # the timer restarts if they come back in later.
                if track_id in zone_entry_times:
                    del zone_entry_times[track_id]

    # Draw all collected alerts in a fixed banner area at the very top
    # of the frame, so they're always readable regardless of where the
    # person is standing or how close they are to the camera.
    for i, alert_text in enumerate(active_alerts):
        color = (0, 140, 255) if "LOITERING" in alert_text else (0, 0, 255)
        cv2.putText(frame, alert_text, (10, 25 + (i * 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Show the video window with everything drawn on it.
    cv2.imshow("Museum Surveillance - Zone Detection", frame)

    # Press 'q' to quit cleanly.
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
