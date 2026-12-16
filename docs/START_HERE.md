# Using IMI V4

[Build the workspace or install a CLI](BUILDING.md). The [IMI API guide](API_SURFACE.md)
covers native samples, Cargo features, and the common codec adapter.

| What you want to do | Where to start |
| --- | --- |
| Read or write the entire primary image in memory | `imij::decode` and `ImiEncoderConfig` in the [API guide](API_SURFACE.md). Use `decode_into` when you own the output buffer. |
| Read a crop of the primary image | `RegionReader` in the [region guide](PLANES_AND_ROI.md). It uses positional reads to get the required encoded units. |
| Read an existing reduced level or named view inside one image file | `PlaneSetReader` in the [native pyramid guide](PLANES_AND_ROI.md#native-original-and-pyramid-views-v4). Choose a stored level and then a region. |
| Encode or decode native planar components such as subsampled YCbCr | [`Feature::Planar` and its wire declaration](../SPEC_V4.md). Use `PlanarInfo` and `PlaneSlice` to describe components, sampling, and siting. |
| Pack many images or blobs, or select a pyramid level stored as an archive entry | [imij-set](../imij-set/README.md). Select the archive level and open its entry source before passing it to the image reader. |
| Package and read an approved held-out image and score split | [Governed datasets](GOVERNED_DATASETS.md). |
| Write or query typed columns | [imij-table](../imij-table/README.md) and the [tabular convention](TABULAR_CONVENTION.md). Enable Arrow interoperability if needed. |
| Stream rows, pages, or frames | [Streaming](STREAMING_AND_SETS.md), [frame and page controls](FRAMES_AND_INTRA.md), and [decoder budgets](DECODE_RESOURCE_POLICY.md). |
| Attach structured or scientific metadata | [Structured data](STRUCTURED_DATA.md) and [scientific metadata](SCIENCE_METADATA.md). |
| Verify a whole file or implement a reader | [Strict validation](VALIDATION.md), the [V4 wire specification](../SPEC_V4.md), and the [archive format](../imij-set/FORMAT.md). |

For compression choices, see [lossy coding](LOSSY.md), [Quick lossless](QUICK_PIXELS.md),
and [sample types](SAMPLE_TYPES.md). For release qualification, see
[shipping status](SHIPPING_STATUS.md) and [implementation coverage](V4_IMPLEMENTATION.md).
