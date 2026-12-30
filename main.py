import argparse
import logging
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="ReachTrack AI")
    parser.add_argument("--camera", type=int, help="use this one camera for both views")
    parser.add_argument("--front", type=int, help="Front View camera number")
    parser.add_argument("--back", type=int, help="Back View camera number")
    parser.add_argument("--video", help="use a video file instead of the cameras")
    parser.add_argument("--download-models", action="store_true", help="fetch model files and exit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(Path(__file__).with_name("reachtrack_log.txt"),
                                                      mode="w", encoding="utf-8")])

    if args.download_models:
        from src.detector import MODEL_URLS, ensure_model
        for name in MODEL_URLS:
            print("Ready:", ensure_model(name))
        return

    try:
        import torch  # noqa: F401  (must load before Qt on some Windows setups)
    except (ImportError, OSError) as exc:
        logging.warning("object finder unavailable: %s", exc)
    from PySide6.QtWidgets import QApplication
    from src.gui import MainWindow, load_settings

    import cv2
    cv2.setNumThreads(2)
    app = QApplication(sys.argv)
    source, back = args.video or args.camera, None
    if args.camera == 0 and not args.video:
        source = 0        # camera number 0 is a real choice
    if source is None and (args.front is not None or args.back is not None):
        saved = load_settings()
        source = saved["front_camera"] if args.front is None else args.front
        back = saved["back_camera"] if args.back is None else args.back
    window = MainWindow(source, back=back)
    window.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
