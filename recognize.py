"""Local face matching with a single-face gallery."""
import argparse
from pathlib import Path
import numpy as np


def match(query, gallery, names, threshold=0.4):
    q = np.asarray(query, dtype=float)
    g = np.asarray(gallery, dtype=float)
    if not len(names) or len(names) != len(g) or g.ndim != 2 or q.shape != g.shape[1:]:
        raise ValueError("Invalid gallery or query dimensions")
    norms = np.linalg.norm(g, axis=1) * np.linalg.norm(q)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Invalid embedding")
    distances = 1 - np.clip((g @ q) / norms, -1, 1)
    i = int(distances.argmin())
    return (str(names[i]) if distances[i] <= threshold else "Unknown", float(distances[i]))


def faces(path):
    import cv2
    from retinaface import RetinaFace
    from deepface import DeepFace

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read {path}")
    detections = RetinaFace.detect_faces(image)
    if not isinstance(detections, dict):
        return []
    h, w = image.shape[:2]
    result = []
    for detection in detections.values():
        x, y, right, bottom = map(int, detection["facial_area"])
        crop = image[max(y, 0):min(h, max(0, bottom)), max(x, 0):min(w, max(0, right))]
        if not crop.size:
            continue
        vector = DeepFace.represent(img_path=crop, model_name="Facenet512",
                                    detector_backend="skip", enforce_detection=False)[0]["embedding"]
        result.append(((x, y, right, bottom), vector))
    return result


def photos(root):
    for path in sorted(root.glob("*/*")):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".bmp", ".png"}:
            yield path.parent.name, path


def single(root):
    for name, path in photos(root):
        found = faces(path)
        if len(found) == 1:
            yield name, found[0][1]
        else:
            print("Skipped", path, "detections", len(found))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "predict", "evaluate"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--db", default="gallery.npz")
    parser.add_argument("--threshold", type=float, default=0.4)
    args = parser.parse_args()
    if args.action == "build":
        rows = list(single(args.path))
        if not rows:
            parser.error("No single-face samples")
        names, vectors = zip(*rows)
        if "Unknown" in names:
            parser.error("Unknown is reserved for test images")
        np.savez(args.db, names=names, vectors=vectors)
        print("Gallery size", len(rows))
        return
    with np.load(args.db, allow_pickle=False) as db:
        names, vectors = db["names"], db["vectors"]

    def identify(vector):
        return match(vector, vectors, names, args.threshold)

    if args.action == "predict":
        found = faces(args.path)
        print("Faces", len(found))
        for box, vector in found:
            print(box, *identify(vector))
        return
    counts = dict(known=0, correct=0, unknown=0, false_accept=0, skipped=0)
    for name, path in photos(args.path):
        if name != "Unknown" and name not in names:
            parser.error(f"Missing gallery identity: {name}")
        found = faces(path)
        if len(found) != 1:
            counts["skipped"] += 1
            continue
        predicted, _ = identify(found[0][1])
        if name == "Unknown":
            counts["unknown"] += 1
            counts["false_accept"] += int(predicted != name)
        else:
            counts["known"] += 1
            counts["correct"] += int(predicted == name)
    print(counts)


if __name__ == "__main__":
    main()
