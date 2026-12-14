# DSOpus

**DSOpus** is a desktop image-processing application for astrophotography, built with **Rust**, **GTK4** and **libadwaita**. It provides a guided workflow for preparing astronomical images, correcting gradients and noise, developing tonal and colour data, working with stars and masks, and exporting the result.

> This README describes the functionality visible in the supplied source files. Build dependencies and packaging details should be checked against the project's `Cargo.toml` and distribution files.

## Features

### Image loading and export

- Open FITS images (`.fit`, `.fits`, `.fts`), 32-bit TIFF, PNG and JPEG.
- FITS support includes one- and three-plane images and common integer and floating-point sample formats.
- Preserve relevant FITS header metadata when saving FITS files.
- Export to:
  - 32-bit FITS
  - 32-bit TIFF
  - 16-bit PNG
  - JPEG
- Preview large images using a reduced-resolution proxy while retaining the full-resolution image for processing and export.

### Guided processing workflow

The interface organizes the workflow into seven steps:

1. **Open & Crop** – open an image, auto-crop, crop manually, rotate and correct optical distortion.
2. **Background Extraction** – remove background gradients using the built-in tool or GraXpert.
3. **Denoising** – reduce luminance and colour noise using the built-in wavelet denoiser or GraXpert; repair selected image defects with a brush.
4. **Stretch** – apply automatic stretch, Levels and Curves.
5. **Camera FITS** – adjust exposure, contrast, highlights, shadows, whites, blacks, temperature, tint, vibrance, saturation, texture, clarity and dehaze.
6. **Star Processing** – remove colour fringes, reduce star halos and adjust detected stars.
7. **Save** – add a text watermark and export the image.

### Image development

- Automatic display stretch, with linked or independent RGB channels.
- Exposure and tonal controls.
- RGB and per-channel Levels and Curves.
- Texture, Clarity and Dehaze adjustments.
- Histogram and channel inspection.
- Clipping visualization.
- Before/after preview and zoom controls.

### Background extraction and colour calibration

The built-in background tool:

- Estimates the background from tile samples.
- Fits a two-dimensional polynomial model.
- Rejects outlier samples during fitting.
- Can optionally perform a basic colour calibration using the background and unsaturated stars.

The built-in method is intended for **linear data**, before stretching. Its colour calibration is not a substitute for photometric calibration.

### Noise and defect removal

- Built-in luminance and chrominance noise reduction using starlet (à trous) B3-spline wavelets.
- A non-negative garrote thresholding approach to retain strong structures and edges.
- A paint-based repair tool for hot, cold and dead pixels, as well as selected cosmic-ray or muon trails.
- Repairs are restricted to the painted area and use surrounding image information to reconstruct detected defects.

### Star and optical tools

- Star-aware colour-fringe correction for magenta, blue and red fringes.
- Optional restriction of fringe correction to stars.
- Star halo reduction.
- Star reduction and saturation controls.
- Lens distortion correction.
- Correction of elongated star shapes near image corners.
- Star inspector with a before/after comparison preview.

### Masks

The mask system is non-destructive and can target individual Develop adjustments.

Available mask sources include:

- Colour range
- Saturation range
- Brightness range
- Luminance range
- Brush strokes
- Ellipse
- Rectangle
- Linear gradient
- Radial gradient

Mask layers can be added, subtracted or intersected. Masks also support inversion and refinement operations. Their geometry is stored in normalized image coordinates, allowing the same mask definition to be used for preview and full-resolution output.

Masks can be assigned to the thirteen Develop adjustments, Levels and Curves. The mask renderer uses an in-memory cache.

### Interface

- Native GTK4/libadwaita interface.
- Seven-step processing navigation.
- Collapsible, reorderable right-side panels.
- Histogram, statistics, star inspector and mask editor panels.
- Automatic suggestions for relevant panels during the workflow.
- Image preview with pan, zoom, crop and on-image mask/brush interaction.

## Optional GraXpert integration

DSOpus includes built-in background extraction and denoising, so GraXpert is **not required** for those operations.

If GraXpert is installed, DSOpus can invoke its command-line interface for:

- Background extraction
- Denoising

The GraXpert executable must be located/configured from the application. The built-in processing options remain available without it.

## Building

DSOpus is a Rust application. Build it from the project directory with Cargo:

```bash
cargo build --release
```

Run the development build with:

```bash
cargo run
```

The application uses GTK4 and libadwaita. On Linux, install the development packages for GTK4 and libadwaita, along with the Rust toolchain, before building.

The exact system package names vary by distribution. Consult the project's Cargo manifest and your distribution's GTK/libadwaita development-package documentation if the build reports missing system libraries.

## Running tests

Run the Rust test suite with:

```bash
cargo test
```

The regression tests exercise processing through application-level load, preview and export paths, including tests for Develop effects, masks, stretching and watermarks.

## Project structure

The source is organized into modules:

| Module | Responsibility |
| --- | --- |
| `main.rs` | Application entry point, application state, image view, rendering and top-level wiring |
| `processing.rs` | Core RGB image representation, preview scaling, stretch and base processing |
| `io.rs` | FITS and standard image loading and saving |
| `steps.rs` | Seven-step workflow and processing controls |
| `develop.rs` | Levels, Curves, Develop pipeline, geometry operations and GraXpert bridge |
| `background.rs` | Built-in background extraction and basic colour calibration |
| `denoise.rs` | Built-in starlet wavelet denoising |
| `hotpixel.rs` | Painted defect and trail repair |
| `optics.rs` | Star halo and optical-shape corrections |
| `local.rs` | Texture, Clarity and Dehaze |
| `mask.rs` | Mask definitions, rendering, refinement and cache |
| `maskui.rs` | Mask editor and on-image mask interaction |
| `panel.rs` | Right-side widget dock, statistics and panel state |
| `ui.rs` | GTK/libadwaita UI helpers, histogram drawing and shared widgets |
| `watermark.rs` | Text watermark rendering |
| `regression.rs` | Regression tests for image-processing workflows |

## Notes and limitations

- DSOpus is an astrophotography image-development tool; it is not a stacking application.
- The built-in background extraction and colour calibration are intended as practical image-processing tools, not photometric calibration.
- JPEG export is 8-bit; the other listed export formats retain higher bit depth.
- Some operations modify the current working image, while Develop adjustments are applied through the development pipeline.
- GraXpert is an optional external dependency for its AI-powered processing features.

## License

A license has not been specified in the source files provided for this README. Add the project's chosen license and corresponding `LICENSE` file before distributing DSOpus.
