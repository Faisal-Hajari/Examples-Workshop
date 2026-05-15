import os

import cv2

VIDEO_PATH = "vido.mp4"
OUTPUT_DIR = "images"
INTERVAL_SEC = 5


def extract_frames(video_path: str, output_dir: str, interval_sec: float) -> int:
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    duration_sec = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    saved = 0
    t = 0.0

    while t <= duration_sec:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break

        out_path = os.path.join(output_dir, f"frame_{int(t):04d}s.jpg")
        cv2.imwrite(out_path, frame)
        print(f"Saved {out_path}")
        saved += 1
        t += interval_sec

    cap.release()
    return saved


if __name__ == "__main__":
    if not os.path.isfile(VIDEO_PATH):
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    count = extract_frames(VIDEO_PATH, OUTPUT_DIR, INTERVAL_SEC)
    print(f"Extracted {count} frames to {OUTPUT_DIR}/")
