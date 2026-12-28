<p align="center">
  <img src="data/icon.png" alt="DSOpus application icon" width="120" />
</p>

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
3. **Denoising** – reduce luminance and colour noise using the built-in wavelet denoiser or GraXpert; repair hot, cold and dead pixels and cosmic-ray trails with the repair brush.
4. **Stretch** – apply automatic stretch, Levels and Curves.
5. **Camera FITS** – adjust exposure, contrast, highlights, shadows, whites, blacks, temperature, tint, vibrance, saturation, texture, clarity and dehaze, and mix eight colour ranges with the Color Mixer.
6. **Star Processing** – remove colour fringes, reduce star halos and adjust detected stars.
7. **Save** – add a text watermark and export the image.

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

DSOpus is a Rust application. Build it from the project directory with Cargo:

```bash
cargo build --release
```

Run the development build with:

```bash
cargo run
```

The application uses GTK4 and libadwaita. On Linux, install the development packages for GTK4 and libadwaita, along with the Rust toolchain, before building. The "Open with" integration additionally uses `update-desktop-database` (package `desktop-file-utils`) at run time, if present.

The exact system package names vary by distribution. Consult the project's Cargo manifest and your distribution's GTK/libadwaita development-package documentation if the build reports missing system libraries.

## Release builds

Pushing a version tag beginning with `v` (for example, `v0.2.0`) starts GitHub Actions builds for Intel macOS, Apple Silicon macOS, Windows x64 and Linux x64. Once all four builds finish, the workflow creates or updates the GitHub Release for that tag and attaches the packaged builds. macOS and Linux packages contain the application binary and README; those systems need GTK4 and libadwaita installed to run it. The Windows ZIP includes the GTK runtime files.

## Running tests

Run the Rust test suite with:

```bash
cargo test
```

The regression tests exercise processing through application-level load, preview and export paths, including tests for Develop effects, masks, stretching and watermarks. Further tests cover the repair brush (long trails of different widths, single hot and dead pixels, stars beside and under the stroke, untouched nebula detail), the Color Mixer (range isolation, greys, continuity across the hue circle, masking) and the Polish translation table.

## Project structure

The source is organized into modules:

| Module | Responsibility |
| --- | --- |
| `main.rs` | Application entry point, application state, image view, rendering, file opening (dialog and "Open with") and top-level wiring |
| `processing.rs` | Core RGB image representation, preview scaling, stretch and base processing |
| `io.rs` | FITS and standard image loading and saving |
| `steps.rs` | Seven-step workflow and processing controls, including the Color Mixer controls |
| `develop.rs` | Levels, Curves, Develop pipeline (including the Color Mixer), geometry operations and GraXpert bridge |
| `background.rs` | Built-in background extraction and basic colour calibration |
| `denoise.rs` | Built-in starlet wavelet denoising |
| `hotpixel.rs` | Repair brush: defect detection, directional interpolation and the brush tool |
| `optics.rs` | Star halo and optical-shape corrections |
| `local.rs` | Texture, Clarity and Dehaze |
| `mask.rs` | Mask definitions, rendering, refinement and cache |
| `maskui.rs` | Mask editor and on-image mask interaction |
| `panel.rs` | Right-side widget dock, statistics and panel state |
| `ui.rs` | GTK/libadwaita UI helpers, histogram drawing, slider track colours and shared widgets |
| `i18n.rs` | Interface language selection and the Polish translation table |
| `watermark.rs` | Text watermark rendering |
| `regression.rs` | Regression tests for image-processing workflows |

## Rekonstrukcja 3D i Gaia

### Eksport i podgląd w przeglądarce

Po wygenerowaniu sceny otwórz **Przestrzeń 3D** i wybierz **Eksport GLB…**. Plik zawiera geometrię gwiazd, teksturę i warstwy objętości. Można go otworzyć w programie obsługującym glTF 2.0. Eksport korzysta ze skali fizycznej sceny przed normalizacją osi. Współrzędne są względne i jednolicie przeskalowane, a przelicznik parseków zapisano w `asset.extras.parsecsPerUnit`.

Głębia jest przybliżona. Eksport wykorzystuje teksturowane warstwy, więc wygląd przezroczystości może się różnić między przeglądarkami modeli. Przy nieznanej odległości położenie panelu pozostaje umowne. Gwiazdy mają przybliżone rozmiary i kolory. Eksport nie zapisuje ustawień kamery ani dynamicznych efektów renderera.

Sekcja **Podgląd 3D** na stronie wyświetla wyłącznie opublikowane sceny. Aby udostępnić model odwiedzającym, umieść plik w `website/models/` i dodaj wpis do `website/models/manifest.json`, na przykład:

```json
[
  { "title": "NGC 281", "file": "ngc281.glb" }
]
```

Podgląd oferuje obrót, tryb statku kosmicznego, ustawienia kamery, skalę, siatkę i przełączniki warstw. W trybie lotu kliknij widok i używaj myszy, WASD oraz Q/E. Kółko zmienia prędkość, a Shift przyspiesza lot. Stronę lokalnie można uruchomić poleceniem `python3 -m http.server` w katalogu projektu. Po zmianie kodu podglądu uruchom `npm ci --prefix website` i `npm run build --prefix website`. Gotowy pakiet jest zapisany w repozytorium.

Sekcja **Przestrzeń 3D** znajduje się w kroku **Triki i efekty**. Do generowania potrzebne są otwarte zdjęcie, odpowiadająca mu warstwa starless (ze StarNet++ lub z pliku) oraz lokalny indeks SkyShot. Dialog pokazuje bieżącą czynność i liczbę ukończonych etapów. Pasek przedstawia postęp etapów, więc czas poszczególnych kroków może się znacznie różnić.

### Dopasowanie gwiazd

1. SkyShot wyznacza rozwiązanie astrometryczne WCS zdjęcia, czyli odwzorowanie współrzędnych nieba na piksele.
2. Program pobiera źródła Gaia DR4 do jasności G = 15 dla pola powiększonego dwukrotnie. Pozycje katalogowe są rzutowane przez WCS i filtrowane do granic pola.
3. Dla źródeł wewnątrz oryginalnego zdjęcia program szuka pobliskiego lokalnego maksimum jasności w obrazie użytym do rozwiązania WCS. Próg uwzględnia lokalne tło i szum. Następnie oblicza centroid ważony jasnością ponad tłem. Jedno maksimum może zostać przypisane tylko jednemu źródłu. Gdy nie ma odpowiedniego maksimum, pozostaje pozycja z WCS. Gwiazdy poza zdjęciem zachowują pozycje katalogowe.
4. Odległość gwiazdy jest szacowana z paralaksy Gaia. Do sceny trafiają przestrzenne pozycje z użyteczną odległością. Dopasowanie centroidu zmienia pozycję obrazu gwiazdy, a nie współrzędne katalogowe ani paralaksę. Ruch własny jest przechowywany, ale nie jest propagowany do epoki zdjęcia. W gęstych polach i na rozmytych gwiazdach lokalne dopasowanie może być błędne.

### Rekonstrukcja galaktyk

W kreatorze przestrzeni 3D wybierz **Rodzaj obiektu → Galaktyka**. Podaj nazwę w SIMBAD lub odległość w parsekach. Przy pustej odległości program szuka opublikowanego pomiaru w SIMBAD. Gdy pomiaru brakuje, potrzebna jest odległość ręczna.

W sekcji **Model galaktyki** można włączyć dopasowanie elipsy jasności zdjęcia starless. Program szacuje środek, nachylenie i kąt pozycyjny. Po wyłączeniu dopasowania można ustawić orientację ręcznie. Nachylenie 0° oznacza widok z góry, a 90° widok z boku. Kąt pozycyjny jest mierzony od północy ku wschodowi. Przełącznik strony bliższej odwraca nachylenie. Grubość dysku, udział zgrubienia i promień można regulować.

Podczas obracania renderer pokazuje wykładniczy dysk i centralne zgrubienie. Kolory oraz widoczna struktura ramion pochodzą ze zdjęcia. Model jest przybliżeniem geometrycznym. Zdjęcie nie pozwala jednoznacznie ustalić strony bliższej, grubości ani kształtu niewidocznych struktur. Dopasowanie elipsy najlepiej działa dla galaktyk dyskowych z wyraźnym tłem. Galaktyki eliptyczne i oddziałujące wymagają ostrożnej interpretacji.

Gwiazdy Gaia znajdujące się w polu pozostają obiektami pierwszego planu. Mapy pyłu Drogi Mlecznej są pomijane przy modelowaniu galaktyki. Rekonstrukcja nie odtwarza indywidualnych gwiazd ani rzeczywistych odległości wewnątrz galaktyki.

### Dane przestrzenne mgławic

Program wyszukuje mgławicę w SIMBAD według podanej nazwy lub w pobliżu środka zdjęcia. Sprawdza jej położenie w polu i pobiera opublikowane odległości wraz z informacją o źródle. Przy braku wiarygodnej odległości wyświetla panel podglądu bez fizycznego umiejscowienia mgławicy. WCS i odległość pozwalają wyznaczyć rozmiary płaszczyzny zdjęcia w parsekach.

W kreatorze można też wpisać własną odległość w parsekach. Wartość ręczna ma pierwszeństwo przed SIMBAD i jest oznaczana jako podana przez użytkownika.

W sekcji **Triki i efekty → Mapy pyłu 3D** można pobrać wybrane źródła. Pobieranie można anulować i wznowić. Program sprawdza sumę kontrolną przed instalacją. Pliki trafiają do katalogu danych użytkownika w `dsopus/dust`.

| Źródło | Pokrycie i format |
| --- | --- |
| [Edenhofer i in.](https://doi.org/10.5281/zenodo.8187943) | Całe niebo do około 1,25 kpc, FITS, 3,25 GB |
| [Edenhofer, wariant 2 kpc](https://doi.org/10.5281/zenodo.10658339) | Większy zasięg przy mniejszej ilości danych wejściowych, FITS, 4,12 GB |
| [Leike, Glatzle i Enßlin](https://doi.org/10.5281/zenodo.3993082) | Lokalny prostopadłościan Galaktyki, siatka kartezjańska HDF5, 2,37 GB |
| [Bayestar 2019](https://doi.org/10.7910/DVN/2EJ9TX) | Około 3/4 nieba, skumulowane poczerwienienie HDF5, około 0,73 GB z kopii akademickiej |
| [DECaPS 3D](https://doi.org/10.7910/DVN/J9JCKO) | Południowa płaszczyzna Galaktyki, skumulowane poczerwienienie HDF5, około 8 GB |
| [Wang i in. 2025, Gaia + LAMOST](https://arxiv.org/abs/2509.07640) | Model poczerwienienia w kierunkach całego nieba, FITS HEALPix RING, 0,42 GB pobierania i 1,06 GB po rozpakowaniu |

Mapy HDF5 wymagają biblioteki uruchomieniowej HDF5 dostępnej w systemie. Pobranie DECaPS wymaga dostępu do Harvard Dataverse. Bayestar korzysta z [kopii Flatiron Institute](https://users.flatironinstitute.org/~apricewhelan/data/surveys/dustmaps/bayestar/).

Tryb automatyczny sprawdza pobrane mapy, wybiera pierwszą z użytecznym pokryciem w kolejności Leike, Edenhofer, Edenhofer 2 kpc, DECaPS, Bayestar, Wang i podaje zakresy głębokości z pozostałych dostępnych źródeł. Można wybrać pojedyncze źródło. Mapy mają różne skale ekstynkcji, dlatego program nie uśrednia ich wartości. Dla Bayestar i DECaPS gęstość jest szacowana z przyrostu skumulowanego poczerwienienia w przedziale odległości. Mapa Wang udostępnia parametry profilu w każdym kierunku. Program oblicza pochodną profilu i pomija odległości przekraczające limit danego piksela. Pokrycie całego nieba nie oznacza jednakowej głębokości wiarygodnych danych.

Przy generowaniu sceny program odczytuje średnią gęstość pyłu na siatce kierunków WCS i odległości wokół odległości SIMBAD. Wykorzystuje ją do modulacji przezroczystości warstw renderera. W statusie podaje zakres odległości obejmujący środkowe 80% całkowanej gęstości pyłu w badanym oknie. Różnica granic jest przybliżoną głębokością rozkładu pyłu w tym oknie. Próbkowanie kątowe używa najbliższego piksela HEALPix, a odległości są interpolowane liniowo. Wartości są normalizowane do wizualizacji.

Mapy opisują pył międzygwiazdowy. Nie mierzą bezpośrednio głębokości gazu emitującego światło i mogą obejmować pył przed mgławicą lub za nią. Poza zakresem map lub przy braku danych program zachowuje dotychczasową wizualizację. Bez mapy używa przybliżonej głębokości renderowania.

## Notes and limitations

- DSOpus is an astrophotography image-development tool; it is not a stacking application.
- The built-in background extraction and colour calibration are intended as practical image-processing tools, not photometric calibration.
- JPEG export is 8-bit; the other listed export formats retain higher bit depth.
- Some operations modify the current working image (including the repair brush), while Develop adjustments, the Color Mixer included, are applied through the development pipeline.
- Develop and Color Mixer settings apply to the current session and are not saved with the image.
- GraXpert is an optional external dependency for its AI-powered processing features.

## License

A license has not been specified in the source files provided for this README. Add the project's chosen license and corresponding `LICENSE` file before distributing DSOpus.
