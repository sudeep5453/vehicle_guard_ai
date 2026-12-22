# Limitations and Future Scope

## Current Technical Limitations
1. **Monocular Relative Depth Scale:** `Intel/dpt-large` predicts affine-invariant inverse relative depth rather than metric distance in meters. Without camera intrinsics/extrinsics or LiDAR calibration, depth consistency checks rely on relative normalized depth differences.
2. **CPU vs GPU Throughput:** Running `Intel/dpt-large` on CPU introduces high per-inference latency compared with GPU execution; configurable frame-interval caching (`depth_interval_frames`) mitigates this overhead during real-time monitoring.
3. **Lack of Labeled Theft/Vandalism Ground Truth in Public Datasets:** Public surveillance benchmarks (VIRAT, MEVA) contain legitimate vehicle interactions (loading, opening trunks, entering/exiting) rather than criminal vandalism. Accordingly, red alerts represent behavioral review triggers rather than automated criminal classification.
4. **Severe Occlusion and Low-Light Conditions:** Heavy mutual occlusion, nighttime glare, or uncalibrated wide-angle fisheye distortion can reduce bounding-box IoU and depth accuracy.

## Future Scope
- **Action-Recognition Head:** Fine-tune a temporal skeleton/pose or video-transformer classifier on consented staged tampering simulations to distinguish aggressive force (window striking, prying) from normal door entry.
- **Multi-Camera Re-Identification (ReID):** Integrate cross-camera appearance embeddings across parking lot camera topologies (leveraging MEVA multi-view calibration).
- **TensorRT / ONNX FP16 Quantization:** Export YOLO11 and depth backbones to TensorRT/ONNX Runtime for 60+ FPS edge deployment on NVIDIA Jetson devices.
- **Automated Ground-Plane Calibration UI:** Interactive 4-point parking lot calibration overlay in the web UI for homography-assisted metric distance estimation.
