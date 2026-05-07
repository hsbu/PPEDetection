from pathlib import Path
import cv2
from ultralytics import YOLO

PERSON_WEIGHTS = Path('results/runs/detect/person_det/weights/best.pt')
PPE_WEIGHTS    = Path('results/runs/detect/ppe_det/weights/best.pt')
VIDEO_DIR      = Path('data/test_videos')
OUTPUT_DIR     = Path('results/inference')
PERSON_CONF    = 0.25
PPE_CONF       = 0.20
FRAME_SAMPLE_N = 30

PPE_NAMES = ['bare_head', 'bare_shirt', 'helmet', 'safety_vest']


def detect_persons(model, frame):
    results = model.predict(frame, conf=PERSON_CONF, verbose=False)
    boxes = []
    if results and results[0].boxes is not None:
        for box in results[0].boxes.xyxy.cpu().numpy():
            boxes.append([int(v) for v in box])
    return boxes


def check_ppe(model, frame, box):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return {'helmet': True, 'safety_vest': True,
                'missing': [], 'compliant': True, 'label': 'OK'}

    results = model.predict(crop, conf=PPE_CONF, verbose=False)
    detected = set()
    if results and results[0].boxes is not None:
        for cls_id in results[0].boxes.cls.cpu().numpy().astype(int):
            if 0 <= cls_id < len(PPE_NAMES):
                detected.add(PPE_NAMES[cls_id])

    bare_head  = 'bare_head'  in detected
    bare_shirt = 'bare_shirt' in detected
    missing = []
    if bare_head:
        missing.append('helmet')
    if bare_shirt:
        missing.append('vest')

    compliant = len(missing) == 0
    label = 'OK' if compliant else f'MISS: {", ".join(missing)}'
    return {'helmet': not bare_head, 'safety_vest': not bare_shirt,
            'missing': missing, 'compliant': compliant, 'label': label}


def annotate_frame(frame, boxes, statuses):
    n_persons  = len(boxes)
    violations = sum(1 for s in statuses if not s['compliant'])
    cv2.putText(frame, f'Persons: {n_persons} | Violations: {violations}',
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    for box, status in zip(boxes, statuses):
        x1, y1, x2, y2 = box
        color = (0, 200, 0) if status['compliant'] else (0, 0, 220)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label_y = max(y1 - 8, 15)
        cv2.putText(frame, status['label'], (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def process_video(person_model, ppe_model, video_path, output_dir):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f'ERROR: Cannot open {video_path}')
        return {}

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    if w == 0 or h == 0:
        print(f'ERROR: Could not read frame dimensions from {video_path}')
        cap.release()
        return {}

    out_path   = output_dir / f'{video_path.stem}_out.mp4'
    frames_dir = output_dir / 'frames' / video_path.stem
    frames_dir.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    frame_idx = 0
    total_persons = 0
    person_frames = 0
    violation_frames = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            boxes = detect_persons(person_model, frame)
            statuses = [check_ppe(ppe_model, frame, box) for box in boxes]
            annotate_frame(frame, boxes, statuses)
            writer.write(frame)

            if boxes:
                person_frames += 1
                total_persons += len(boxes)
                if any(not s['compliant'] for s in statuses):
                    violation_frames += 1

            if frame_idx % FRAME_SAMPLE_N == 0:
                cv2.imwrite(str(frames_dir / f'frame_{frame_idx:04d}.png'), frame)

            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    violation_rate = violation_frames / person_frames if person_frames > 0 else 0.0
    return {
        'frames': frame_idx,
        'persons': total_persons,
        'person_frames': person_frames,
        'violation_frames': violation_frames,
        'violation_rate': violation_rate,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    videos = sorted(VIDEO_DIR.glob('*.mp4'))
    if not videos:
        print(f'No .mp4 files found in {VIDEO_DIR}')
        return

    print('Loading models...')
    person_model = YOLO(str(PERSON_WEIGHTS))
    ppe_model    = YOLO(str(PPE_WEIGHTS))

    for video_path in videos:
        print(f'\nProcessing {video_path.name}...')
        stats = process_video(person_model, ppe_model, video_path, OUTPUT_DIR)
        if stats:
            print(f'{video_path.name}')
            print(f'  Frames processed : {stats["frames"]}')
            print(f'  Total persons    : {stats["persons"]}')
            vf = stats['violation_frames']
            pf = stats['person_frames']
            print(f'  Violations       : {vf}/{pf} frames ({stats["violation_rate"]:.1%})')


if __name__ == '__main__':
    main()

