# Viva Questions and Answers — VEHICLE GUARD AI (VVIT Batch A9)

**Q1. What problem does VEHICLE GUARD AI solve compared to traditional CCTV motion alerts?**
A: Traditional motion detection triggers constant false alarms from shadows, headlights, or passing pedestrians, and basic 2D pixel distance checks fail because camera perspective makes distant pedestrians appear close to foreground parked cars. VEHICLE GUARD AI combines YOLO11 detection, ByteTrack tracking, adaptive perspective scaling, Intel DPT-Large 3D relative depth verification, and temporal loitering timers to filter false alarms and highlight review-worthy interactions.

**Q2. Why did you remap COCO class IDs to custom class IDs?**
A: Pretrained COCO models output 80 classes where `person=0, bicycle=1, car=2, motorcycle=3, bus=5, truck=7`. Our project focuses strictly on 6 surveillance classes (`0: person, 1: car, 2: motorcycle, 3: truck, 4: bus, 5: bicycle`). Remapping both training annotations and COCO inference outputs ensures seamless interchangeability between `yolo11n.pt`/`yolo11s.pt` and custom-trained `models/best.pt`.

**Q3. Explain the difference between ByteTrack, StrongSORT-inspired, and OC-SORT-inspired features in your tracker.**
A: ByteTrack performs two-stage association matching high-confidence detections first and recovering occluded objects using low-confidence detections. Our StrongSORT-inspired layer adds EMA-updated HSV appearance cosine distance into the matching cost, while our OC-SORT-inspired layer preserves last true observation boxes, interpolates virtual observations across occlusion gaps, and checks velocity direction consistency during track recovery.

**Q4. How do Method A, Method B, and Method C differ spatially?**
A: Method A checks fixed pixel distance between ground-contact points. Method B normalizes foot-to-vehicle-footprint distance by local object scale and rejects distant pedestrians via vertical ground-plane alignment (plus optional homography). Method C fuses Method B with relative median depth consistency from Intel DPT-Large (`|d_person - d_vehicle| <= threshold`) to suppress cross-depth false overlaps.

**Q5. Does Intel DPT-Large output exact distance in meters?**
A: No. Monocular depth models like DPT-Large output affine-invariant inverse relative depth. We normalize depth maps robustly (2nd–98th percentile) and compare relative depth differences rather than claiming metric meters without camera calibration.

**Q6. Why do you use real elapsed video timestamps instead of fixed frame counts in the activity state machine?**
A: Live webcams, CCTV feeds, and CPU/GPU pipelines operate at varying FPS. Measuring elapsed timestamps ensures a 10-second loitering threshold corresponds to 10 real seconds regardless of whether the pipeline runs at 8 FPS or 30 FPS.

**Q7. How do you avoid data leakage when splitting VIRAT and MEVA datasets?**
A: We group extracted frames by scene/camera ID before assigning splits (`70% train / 15% val / 15% test`), ensuring frames from the same camera/clip never appear in both training and test sets.

**Q8. How does the system uphold ethical AI and privacy principles?**
A: Red alerts denote behavioral interactions requiring human review, never proof of theft or criminal intent. The system never infers ownership, authorization, or intent from appearance, and supports human confirmation/dismissal of false alarms.
