"""Train (Ultralytics YOLO, local) and Deploy (ONNX CPU runtime package).

Submodules are imported explicitly so that the light runtime never pulls in torch:
- cognitix.ml.train    -> train_yolo, ultralytics_available, TrainingUnavailable
- cognitix.ml.runtime  -> Detector, IouTracker, run_video, run_package_dir, benchmark
- cognitix.ml.package  -> build_package
"""
