<p align="center">
  <img src="data/icon.png" alt="DSOpus application icon" width="120" />
</p>

# DSOpus

**DSOpus** is a desktop image-processing application for astrophotography, built with **Rust**, **GTK4** and **libadwaita**. It provides a guided workflow for preparing astronomical images, correcting gradients and noise, developing tonal and colour data, working with stars and masks, and exporting the result.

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

The interface organizes image development into eight steps:

1. **Open & Crop** – open an image, debayer raw colour frames, crop and rotate.
2. **Background Extraction** – remove background gradients using the built-in tool or GraXpert.
3. **Denoising** – reduce luminance and colour noise using the built-in wavelet denoiser or GraXpert; repair hot, cold and dead pixels and cosmic-ray trails with the repair brush.
4. **Stretch** – apply automatic stretch, Levels and Curves.
5. **Camera FITS** – adjust light and colour, texture, clarity and dehaze, and mix eight colour ranges with the Color Mixer.
6. **Star Processing** – correct colour fringes, reduce halos, adjust stars and correct optical distortion.
7. **Tricks and Effects** – build an interactive 3D scene from an image, catalogue stars and optional dust maps; use the other available effect tools.
8. **Save** – add a text watermark and export the image.

### Image development

- Automatic display stretch, with linked or independent RGB channels.
- Exposure and tonal controls.
- RGB and per-channel Levels and Curves.
- Texture, Clarity and Dehaze adjustments.
- Color Mixer (HSL, eight colour ranges).
- Histogram and channel inspection.
- Clipping visualization.
- Before/after preview and zoom controls.

### Color Mixer

Step 5 includes an 8-colour HSL mixer in the style of Camera Raw.

- Three tabs – **Hue**, **Saturation** and **Luminance** – each with eight sliders from -100 to +100: Red, Orange, Yellow, Green, Aqua, Blue, Purple and Magenta. Each slider track is drawn in its own colour.
- The two colour ranges on either side of a pixel's hue share its adjustment in proportion, so there are no visible steps between ranges.
- Hue moves a colour by up to 30° at ±100. Saturation moves it towards grey or towards full colour. Luminance uses a curve that keeps pure black and white fixed.
- Grey pixels are left unchanged, and very weak colour is faded in gradually, so colour noise in dark sky is not tinted.
- The group has an on/off switch (settings are kept while it is off) and a mask button: the mixer is a mask slot of its own, so it can be limited to part of the image.
- The mixer runs after Saturation and Vibrance in the Develop pipeline and is included in the preview, the star inspector and saved files.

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

#### Repair brush (hot, cold and dead pixels, cosmic-ray and muon trails)

Paint over an artifact to rebuild it from the surrounding image. The brush size (3–100 px) and a **Sample radius** (1–3 px, how many pixels are averaged on each side of a sampling point) are adjustable; Esc leaves the tool.

- **Single pixels and long strokes.** A single click on one hot, cold or dead pixel changes exactly that pixel. A long painted stroke follows a trail of any length.
- **Only defects are rebuilt.** Pixels under the brush are replaced only where they clearly stand out from their surroundings, in either direction (hot or cold), together with the fainter wings of a trail. Clean sky, grain and fine nebula detail under the brush are left as they were.
- **Directional interpolation.** Each defect is interpolated from clean pixels on opposite sides, favouring the direction in which both sides agree, so background gradients and filaments continue through the repair. A little matching noise is added so the patch is not smoother than the sky.
- **Stars are preserved.** A round, soft, star-like spot beside the stroke is left untouched, even when its halo touches a trail. To remove a spot (for example a round muon hit), click on or stroke through its centre.
- Very long strokes with the largest brush on very large images can take several seconds; the work runs in the background.

Limitations: a trail fainter than a few times the noise level may be left in place, and where a trail crosses the core of a star the hidden part of the star can only be estimated.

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

Masks can be assigned to the thirteen Develop adjustments, Levels, Curves and the Color Mixer. The mask renderer uses an in-memory cache.

### Interface

- Native GTK4/libadwaita interface.
- Seven-step processing navigation.
- Collapsible, reorderable right-side panels.
- Histogram, statistics, star inspector and mask editor panels.
- Automatic suggestions for relevant panels during the workflow.
- Image preview with pan, zoom, crop and on-image mask/brush interaction.

### Languages

The interface is available in **English** and **Polish**. Polish is selected automatically when the system language is Polish (`LANGUAGE`, `LC_ALL`, `LC_MESSAGES` or `LANG`); in any other language the interface is in English. There is no language setting in the application.

Translations live in `src/i18n.rs`: the English text is the key and a missing entry falls back to English. Only displayed text is translated; names used internally (such as mask slot names) stay English. To add a language, extend the lookup table there. GTK's own dialog buttons (for example in the file chooser) follow the system locale and need that locale installed.

### Desktop integration ("Open with")

DSOpus registers itself as a handler for FITS, TIFF, PNG and JPEG images, so it appears in the file manager's **Open with** list.

- On every start the application writes its own desktop entry and icon to the user's data directory (`~/.local/share`) and refreshes the desktop database (`update-desktop-database`, from `desktop-file-utils`, when available). **Run DSOpus once** after building or moving the binary so that the entry exists and points to it. If the list does not update, log out and back in.
- Registered types: `image/fits`, `application/fits`, `image/tiff`, `image/png` and `image/jpeg`.
- A file can also be passed on the command line: `dsopus image.fits`.
- If DSOpus is already running, a file opened with it again loads in the existing window instead of opening a second one.
- DSOpus works on one image at a time: when several files are opened together, only the first is loaded.
- DSOpus is offered in **Open with** but is not made the default application for any file type.

## Optional GraXpert integration

DSOpus includes built-in background extraction and denoising, so GraXpert is **not required** for those operations.

If GraXpert is installed, DSOpus can invoke its command-line interface for:

- Background extraction
- Denoising

The GraXpert executable must be located/configured from the application. The built-in processing options remain available without it.

## Building

Install the Rust toolchain, a C compiler and `pkg-config`. The GTK4 and libadwaita development libraries are required; package names vary by operating system. Then build from the project directory with Cargo:

```bash
cargo build --release
```

Run the development build with:

```bash
cargo run
```

The "Open with" integration additionally uses `update-desktop-database` from `desktop-file-utils` at run time when available. The release workflow documents the platform-specific GTK and libadwaita build setup.

## Release builds

Pushing a version tag beginning with `v` (for example, `v0.2.0`) starts GitHub Actions builds for Intel macOS, Apple Silicon macOS, Windows x64 and Linux x64. Once all four builds finish, the workflow creates or updates the GitHub Release for that tag and attaches the packaged builds. macOS and Linux archives contain the application binary and README. Those systems need GTK4 and libadwaita installed to run it. The Windows ZIP includes GTK runtime files.

## Running tests

Run the Rust test suite with:

```bash
cargo test
```

The regression tests exercise processing through application-level load, preview and export paths, including tests for Develop effects, masks, stretching and watermarks. Further tests cover the repair brush (long trails of different widths, single hot and dead pixels, stars beside and under the stroke, untouched nebula detail), the Color Mixer (range isolation, greys, continuity across the hue circle, masking) and the Polish translation table.

## Project structure

The application is a Rust crate. The main modules include:

| Module | Responsibility |
| --- | --- |
| `main.rs`, `steps.rs` | GTK application, eight-step workflow and top-level wiring |
| `processing.rs`, `io.rs`, `fitshdr.rs`, `debayer.rs` | Image representation, preview, FITS and standard image I/O, metadata and debayering |
| `develop.rs`, `stretch_*.rs`, `mtf_estimator.rs`, `asinh_estimator.rs` | Develop pipeline, tone controls and stretch estimation |
| `background.rs`, `denoise.rs`, `hotpixel.rs`, `optics.rs`, `local*.rs` | Background extraction, denoising, repair brush, optical corrections and local contrast |
| `mask.rs`, `maskui.rs`, `panel.rs`, `ui.rs` | Masks, editing panels and shared interface components |
| `renderer3d/`, `scene3d.rs`, `astronomy.rs`, `gaia.rs`, `dust_*.rs` | 3D scene generation, rendering, catalogue matching and dust-map support |
| `altair*.rs`, `starnet.rs`, `model_download.rs` | External model and tool integrations |
| `i18n.rs`, `settings.rs`, `watermark.rs` | Translations, settings and watermarking |

The static site and its Three.js model viewer are in `index.html` and `website/`.

## 3D scenes and website viewer

The **Tricks and Effects** step includes a 3D scene workflow. It can use an image, a matching starless image, an astrometric WCS solution and Gaia catalogue sources to build a scene. Nebula scenes can use published distance information from SIMBAD or a distance supplied by the user. Galaxy scenes use an illustrative geometry model; inferred depth and structure remain approximate.

Scenes can be exported as GLB for glTF 2.0 viewers. Exported coordinates use a uniform physical scale before axis normalization, with the parsec conversion stored in `asset.extras.parsecsPerUnit`. The repository website can display published scenes: put a GLB in `website/models/` and add its title and filename to `website/models/manifest.json`. The viewer supports orbit and flight navigation, camera settings, scale, grid and layer toggles.

Optional 3D dust maps can be downloaded from within the app and stored under the user data directory at `dsopus/dust`. Supported sources include Edenhofer, Leike, Bayestar, DECaPS and Wang maps. Some map formats require the HDF5 runtime library; map coverage and depth vary by source. Dust maps are a visualization aid and do not directly measure the depth of emitting gas.

Build the website viewer bundle after changing its source with:

```bash
npm ci --prefix website
npm run build --prefix website
```

GitHub Pages deploys the repository on pushes to `main`.

## Notes and limitations

- DSOpus is an astrophotography image-development tool; it is not a stacking application.
- The built-in background extraction and colour calibration are intended as practical image-processing tools, not photometric calibration.
- JPEG export is 8-bit; the other listed export formats retain higher bit depth.
- Some operations modify the current working image (including the repair brush), while Develop adjustments, the Color Mixer included, are applied through the development pipeline.
- Develop and Color Mixer settings apply to the current session and are not saved with the image.
- GraXpert is an optional external dependency for its AI-powered processing features.

## License

A license has not been specified in the source files provided for this README. Add the project's chosen license and corresponding `LICENSE` file before distributing DSOpus.
