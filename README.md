# APRILTAG_WGPU

English | [中文](README.zh.md)

> An AprilTag detector implemented with Python + WebGPU: the detection chain runs entirely on the GPU, processes video offline in batches of frames, and reads back results only once, at the end of the whole video.

> **Research prototype, no longer maintained.** The algorithm differs substantially from the classical implementation, and neither its behavior nor its performance has been rigorously tested.

## Introduction

This project implements an AprilTag detector aimed at offline processing of long videos: it takes an MJPEG-encoded video as input and produces a `.TAGS` file that records, for each frame, the ID of every detected tag together with that tag's four floating-point corners. It detects the standard-layout 25h9 and 36h11 families (one of the two per run), does not implement pose estimation, and provides no real-time streaming interface.

The design follows these goals:

- **High throughput** — the host side decodes directly into staging buffers and, by default, uploads 16 frames per batch to a texture array. In the first half of the GPU pipeline, each group of 4 frames is packed into one `rgba8` texture layer, and `vec4` operations process the pixels at the same position in all 4 frames simultaneously; the second half runs in parallel over the contour points or bounding boxes of the whole batch.
- **GPU-driven** — the dispatch control flow and the required resources are statically computed and allocated at initialization; work sizes are driven by the GPU, avoiding data readback.
- **Compatibility** — no optional WebGPU features are requested. No 64-bit arithmetic is used (including emulation), and line fitting is moved to the end of the pipeline to limit the numerical range.

## Features

A classical AprilTag detector implementation usually sorts the contour points by polar angle first, then uses cumulative statistics to accelerate PCA line-fit error computation in local windows, extracts candidate corners by convolution smoothing of the fit error followed by local-maximum computation, and finally selects, from combinations of candidate points, the quadrilateral with the best line-fit quality.

The differences between this algorithm and the classical implementation lie mainly in the geometric representation of contours and in the criteria designed around numerical-range limits:

1. **Contour parameterization**
- **Discrete contour elements and outward-normal definition:** a horizontally or vertically adjacent pair of differently colored pixels is treated as a discrete contour element, and its center point is taken as the contour position (represented in doubled coordinates). The direction from foreground to background is defined as the outward normal. Consequently, the outward normal of a contour element takes only one of four orthogonal directions: up, down, left, or right.

- **Descriptor allocation:** for each connected component, `2(W+H)` fixed slots are allocated according to its bounding-box width and height, organized clockwise into four ordered segments — top, right, bottom, and left. The four segment boundaries `0, W, W+H, 2W+H` give the slot mapping within each segment in closed form. This layout determines the descriptor's index domain (length and slot order), both of which are decoupled from contour complexity. Its advantages are: the allocation comes first, so the payload is implicitly sorted as it is filled; memory is compact with no empty slots, and multiple domains can be laid out and addressed contiguously in a global array.

- **Filling the payload:** contour elements are first classified into the corresponding slot segment according to their outward normal, then mapped to a specific slot by the tangential-axis component of the element coordinates. Since every row and every column of a connected component contains at least one foreground pixel, every slot receives at least one element. Within a slot, the element with the greatest depth along the outward normal is kept, resolving the multi-valued overlap caused by concavities or folds; the resulting discrete outer-contour envelope is the descriptor payload.

2. **Global prefix sum**
- **Layout:** an array of metadata structs is maintained, holding each descriptor's global base address, length, and bounding-box width and height; a separate many-to-one lookup table maps slot indices to metadata indices. The former is written during descriptor allocation, the latter while filling the payload.

- **Decoding:** for each slot, the in-domain index is recovered from the global base address, and the 2D coordinates of the contour element are recovered from the bounding-box width and height, the in-domain index, and the slot envelope.

- **Rules:** an inclusive prefix sum is computed over all coordinates, with no segmentation logic, because the metadata already carries segment identity. Prefix values are stored as `vec2u` and allowed to wrap around in place of 64-bit accumulation; the upper bounds considered in the design are: `descriptor length, coordinates, and query interval ≤ 65535`.

3. **Candidate corners**
- **Window:** each slot takes `min(16, L/12)` slots before and after it along the contour to form a local window (`L` is the descriptor length). The cap of 16 suppresses the corner-response smearing caused by the window growing with scale. The window mean is obtained by dividing the interval sum of the global prefix sum by the interval length.

- **Response:** the centroids of the previous and next window descriptor point sets and the current slot are joined head-to-tail to obtain the two vectors `prev -> cur -> next`; after normalization, `SCORE = ¼|u₁−u₂|² = sin²(Δ/2)` (`Δ` is the turning angle). The response is scale-independent with range `[0, 1]`; the threshold `0.125 ≤ SCORE < 0.85` corresponds to turning angles of about `[41.4°, 134°)`: the low end rejects near-zero responses on straight edges, and the high end rejects extreme responses on jagged edges. The whole path uses only first moments and direction normalization, so the numerical range always stays within 32 bits.

- **Angle buckets:** with the centroid of the current domain's descriptor point set as the pole, slots are assigned by polar angle to 128 fixed-length buckets; the polar angle is defined as `L1 = |dx|+|dy|`, `q = (dx, dy) / L1`. The bucket resolution is selected from `(16, 32, 64, 128)` according to the descriptor length; each bucket keeps only the candidate with the largest `L1`, so coarse buckets both compress the candidate set and perform one directional non-maximum suppression by angle. Response computation and angle-bucket filling can be done in the same kernel, avoiding the convolution smoothing and local-maximum computation that require neighbor access.

- **Sorting:** first the top 10 candidates are taken in descending `L1` order, then the topology is restored by ascending angle-bucket index; the number of non-empty entries is the candidate count. Sorting is done on fixed-length arrays in shared memory: the former is sized to the bucket resolution, the latter is fixed at 16.

4. **Candidate quadrilaterals**
- **Enumeration:** all `C(10, 4) = 210` combinations are pre-generated into a lookup table in colex order, with each quadruple packed into 16 bits and stored in a uniform buffer. Colex order places combinations with the same largest element together and orders them by increasing largest element, so the combinations needed for `n` candidates are exactly the first `C(n, 4)` entries of the table. An "oriented edge lookup table" with the same property can be derived from this table, avoiding repeated line fitting on the same edges during enumeration. (The line-fitting scheme is not currently used.)

- **Criterion:** the active threads in the workgroup (i.e. `C(n, 4)`) sum the four side lengths for each corner quadruple, and a workgroup reduction selects the quadrilateral with the largest perimeter; the winner is then geometrically validated: the cosine of the angle between adjacent edges satisfies `|cos| ≤ 0.9` (about `[25.8°, 154.2°]`), and the length ratio of the two lines connecting the midpoints of opposite edges is `≤ 2`.

5. **Refinement**
- **refine edges:** the core logic is the same as the classical algorithm; it is moved to the end of the pipeline (after tag detection) to recover sub-pixel accuracy that is missing upstream. Sample points are distributed uniformly along the line between corners (avoiding the endpoints), with the number of samples per edge limited to `min(64, l)`; the sub-pixel offset is taken as the gradient-weighted centroid within a ±4 pixel window along the outward normal. The criterion is the per-edge mean gradient amplitude `Σ max(ΔI, 0) / sample count < 0.12` (`0.12` corresponds to about a `15/255` step contrast, the same order of magnitude as the binarizer's low-contrast threshold); if any edge falls below it, the quadrilateral is rejected. This removes noise components that happen to decode to a legal tag id, as well as real tags whose corners are badly offset or whose edges are partially occluded. Being a first-order, non-squared statistic, its sum cancels zero-mean noise and is nearly invariant to the sampling-window width, so the window can be widened to tolerate initial corner error without weakening the rejection.

## Performance

Whole-video processing throughput recorded by the author on the development machine (Vulkan backend):

| GPU | 1280 x 720 | 1600 x 1200 |
| --- | ---: | ---: |
| GTX 1050 2 GB | 1695 fps | 980 fps |
| GTX 1060 6 GB | 2445 fps | 1523 fps |
| RTX 5060 Ti 16 GB | 4125 fps | 2236 fps |

These are the author's own measurements, without a standardized test procedure. The 1600 x 1200 numbers include the undistortion kernel.

The RTX 5060 Ti numbers may be inaccurate: that graphics card is PCIe 4.0 ×8, while the test platform is PCIe 3.0 (it actually ran at PCIe 3.0 ×8).

## Runtime Environment

| Item | Details |
| --- | --- |
| OS | Windows (the author's development/testing environment) |
| Python | 3.11 (the author's development environment) |
| wgpu-py | 0.33.0 (a specific version may be required; see Known Issues) |
| numpy |  |
| opencv-python | Optional; used to generate the undistortion lookup table |
| av | PyAV; used for demuxing |
| libturbojpeg | `libturbojpeg.dll`, used for JPEG decoding; the repository does not include this DLL, so you must provide it yourself and make sure it can be loaded |

## Limitations

- The doubled-coordinate limit is 65535, a single descriptor length is limited to 65535, and the number of slots per batch is limited to 16776960.
- Detected tags are discarded when they exceed the preset save capacity.
- Only the standard-layout 25h9 / 36h11 families are supported.
- Connected components whose width or height is less than 32 pixels are discarded.
- Connected components are built only from dark pixels, so tags with inverted polarity (black background, white border) are not detected.
- Runs at full resolution without decimation.
- No pose estimation is implemented.

## Known Issues
- Most parameters are hard-coded in the shaders.

- Relies on the experimental wgpu-py API `_experimental_get_mapped_range` to decode directly into the staging buffer.

- During decoding, the first 4 pixels of frame 0 of each batch are used to store the batch's starting frame number (the batch base for `PAK_IDX`).

## File Formats

### Input Video

The container type is unrestricted (the demo uses `.NUT`), as long as the video stream is frame-by-frame JPEG. The program demuxes with PyAV and then hands each packet as-is to libturbojpeg for decoding. The frame index is merely the demux sequence number; PTS is not used.

### Calibration File (Optional)

Passing `--PATH_CALIB_CONF` enables GPU undistortion. The mapping table is generated at startup and uploaded once as an `rg32float` texture; every frame is then bilinearly sampled on the GPU. With undistortion enabled, output corners are in the undistorted image coordinate system.

**JSON fields:**

- `W` / `H`: image size at calibration time. If the input video resolution differs but the aspect ratio is the same, `K` and `NEW_K` are scaled proportionally; a mismatched aspect ratio raises an error.
- `K` / `NEW_K`: 3×3 camera matrices, row-major flattened.
- `D`: distortion coefficients; the length depends on the distortion model, with 4 terms for fisheye.
- `IS_FISH`: when `true`, `cv2.fisheye.initUndistortRectifyMap` is used; otherwise `cv2.initUndistortRectifyMap`.
- `IS_FLIPLR`: whether the calibration data comes from a mirrored image. This overrides the command-line `--IS_FLIPLR` and prints a notice.

### Output File

**16-byte header (little-endian):**

| Offset | Type | Field | Description |
| ---: | --- | --- | --- |
| 0 | `u32` | `MAGIC` | `2509` (tag25h9) or `3611` (tag36h11) |
| 4 | `u32` | `CT_TAGS` | Total number of detected tags |
| 8 | `u32` | `W` | Video width |
| 12 | `u32` | `H` | Video height |

**40 bytes per record:**

```python
T_TAG = np.dtype([
    ('PAK_IDX', '<u4'),         # frame index
    ('TAG_ID',  '<u4'),         # detected tag ID
    ('CORNERS', '<f4', (4, 2))  # A, B, C, D
])
```

The corner order in tag coordinates is: A = top-left, B = top-right, C = bottom-right, D = bottom-left, arranged clockwise in the image.

One connected component corresponds to one quadrilateral; duplicate tag IDs in the image are recorded as-is.

### Tag LUT Files

- The original images come from [AprilRobotics/apriltag-imgs](https://github.com/AprilRobotics/apriltag-imgs), with the unrotated original image defined as rotation 0.
- Payload pixels (25 or 36 bits) are taken in row-major, least-significant-bit-first order and padded to 32 or 64 bits.
- `LUT_25H9_ROT4.bin`: 35 tags × 4 counter-clockwise rotation variants (0°, 90°, 180°, 270°), with the 4 variants of each tag packed into one `vec4u`.
- `LUT_36H11_NONROT.bin`: non-rotated raw codes of 587 tags; each tag occupies 2 × `u32` (36 bits).

## References and Acknowledgments

Parts of this project's algorithms come from, or are inspired by, the following work:

- **AprilTag**: [AprilRobotics/apriltag](https://github.com/AprilRobotics/apriltag)
- **Contour descriptor**: [Realtime-GPU-Contour-Curves-from-3D-Mesh](https://github.com/JiangWZW/Realtime-GPU-Contour-Curves-from-3D-Mesh), [リアルタイムベクトルストローク⽣成⼿法 StrokeGen を徹底解剖 CEDEC2024](https://www.siliconstudio.co.jp/wp-content/uploads/2026/08/CEDEC2024_StrokeGen_submit.pdf). An earlier stage of this project adopted the "parallel potrace" algorithm mentioned in that work (see `CODE/DRAFT/`), and the contour descriptor was designed with inspiration from its contour representation.
- **Connected components**: the `labeling_allegretti_2019_BKE` algorithm from [Team766/apriltags_cuda](https://github.com/Team766/apriltags_cuda).
