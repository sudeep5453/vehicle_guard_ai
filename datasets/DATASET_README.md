# VEHICLE GUARD AI — Dataset Documentation & Provenance

## Official Surveillance Datasets

1. **VIRAT Video Dataset Release 2.0 (Ground Camera Data)**
   - Official Website: https://viratdata.org/
   - Public Repository: https://data.kitware.com/#collection/56f56db28d777f753209ba9f
   - Content: Stationary outdoor CCTV footage across parking lots and facility entrances with human-annotated object bounding boxes (`*.viratdata.objects.txt`) and event intervals (`*.viratdata.events.txt`).
   - License: Subject to the VIRAT Video Dataset Protection Agreement.

2. **MEVA (Multiview Extended Video with Activities)**
   - Official Website: https://mevadata.org/
   - AWS Open Data Registry: https://registry.opendata.aws/mevadata/
   - Video Storage: Public S3 bucket `s3://mevadata-public-01/drops-123-r13` and `examples/videos` (anonymous access).
   - Annotations: Kitware KPF YAML files (`*.geom.yml`, `*.types.yml`, `*.activities.yml`) in `https://gitlab.kitware.com/meva/meva-data-repo`.
   - License: CC-BY-4.0.

## Custom Class Schema (`datasets/dataset.yaml`)

| Class ID | Name | VIRAT Source Mapping | MEVA Source Mapping |
|---|---|---|---|
| `0` | `person` | `1: person` | `Person` |
| `1` | `car` | `2: car` | `Car`, `Vehicle`, `Sedan`, `SUV` |
| `2` | `motorcycle` | *(unmapped/custom)* | `Motorcycle`, `Motorbike` |
| `3` | `truck` | `3: vehicles` | `Truck`, `Pickup`, `Van` |
| `4` | `bus` | *(unmapped/custom)* | `Bus` |
| `5` | `bicycle` | `5: bike/bicycle` | `Bicycle`, `Bike` |

## Annotation Provenance Separation

Every sample records an explicit `annotation_origin` field:
- `dataset_original`: Converted directly from VIRAT / MEVA official ground-truth files.
- `human_reviewed`: Verified or updated through the Dashboard's Annotation Review Interface.
- `pseudo_label`: Unreviewed model-assisted bounding boxes (if generated).
- `synthetic_demo`: Synthetic scenes generated solely for pipeline testing.

Normal vehicle interactions (opening doors, trunks, entering/exiting vehicles) are labeled `Vehicle interaction` or `Normal activity` and are **never** mislabeled as theft or vandalism.

## Splitting Policy

Splits (`70% train`, `15% val`, `15% test`) are assigned strictly at the **scene / camera / clip level** to prevent temporal data leakage across evaluation splits.
