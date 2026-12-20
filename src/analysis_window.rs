//! "Analyze Image": runs the HDR analyzer on the full-resolution working image in the
//! background and shows the numbers in its own window. The window opens at once with a
//! spinner; the results replace it when the analysis is done. The analysis works on a
//! snapshot (`Arc<Doc>`), so editing the image meanwhile does not disturb it.
use crate::{
    analyzer::{self, Analysis, Options, BINS},
    i18n::tr,
    ui, App,
};
use adw::prelude::*;
use gtk::cairo;

/// Bins of the histogram drawn on screen (the analysis keeps 65,536).
const DISPLAY_BINS: usize = 256;

/// Opens the analysis window for the current image, or says that no image is open.
pub fn open(s: &App) {
    let Some(doc) = s.doc.borrow().clone() else {
        return crate::toast(s, tr("Open an image first"));
    };
    let view = adw::ToolbarView::new();
    view.add_top_bar(&adw::HeaderBar::new());
    let spinner = gtk::Spinner::builder().spinning(true).width_request(32).height_request(32).build();
    let wait = adw::StatusPage::builder()
        .title(tr("Analysing…"))
        .description(tr("Reading every pixel of the full-resolution image."))
        .build();
    wait.set_child(Some(&spinner));
    view.set_content(Some(&wait));
    let window = adw::Window::builder()
        .title(tr("Image Analysis"))
        .transient_for(&s.window)
        .default_width(480)
        .default_height(680)
        .content(&view)
        .build();
    crate::theme::style_window(window.upcast_ref());
    window.present();

    let done = view.clone();
    analyzer::analyze_in_background(doc, Options::default(), move |result| {
        let page = match result {
            Some(a) => results(&a),
            None => unavailable(),
        };
        done.set_content(Some(&page));
    });
}

fn unavailable() -> gtk::Widget {
    adw::StatusPage::builder()
        .icon_name("dialog-information-symbolic")
        .title(tr("Nothing to analyse"))
        .description(tr("The image has no valid pixels."))
        .build()
        .upcast()
}

fn results(a: &Analysis) -> gtk::Widget {
    let page = adw::PreferencesPage::new();
    let p = a.pixels;

    let g = group(&page, "Image");
    row(&g, "Size", &format!("{} × {} px", a.width, a.height));
    row(&g, "Type", if a.mono { tr("Monochrome") } else { tr("Colour") });
    row(&g, "Valid pixels", &format!("{} of {}", p.valid, p.total));

    let g = group(&page, "Empty Borders");
    g.set_description(Some(tr("Zeros connected to the border: stacking or rotation canvas. Zeros inside the picture count as data.")));
    row(&g, "Empty pixels", &format!("{} ({:.1} %)", p.empty, percent(p.empty, p.total)));
    row(&g, "Invalid pixels", &format!("{} ({} NaN and {} ∞ samples)", p.invalid, p.nan_samples, p.infinite_samples));

    let g = group(&page, "Dynamic Range");
    match a.dynamic_range {
        Some(d) => {
            row(&g, "Ratio (signal to noise, 99.99th percentile)", &format!("{:.1} : 1", d.ratio));
            row(&g, "Stops", &format!("{:.2}", d.stops));
            row(&g, "Decibels", &format!("{:.1} dB", d.decibels));
            row(&g, "Peak ratio (maximum)", &format!("{:.1} : 1", d.peak_ratio));
        }
        None => row(&g, "Value", tr("Not available: no background noise or no signal above it.")),
    }

    let g = group(&page, "Background Level");
    match a.background {
        Some(b) => {
            for (name, v) in CHANNELS.iter().zip(b.level) {
                row(&g, name, &format!("{v:.5}"));
            }
            row(&g, "Gradient spread (95th − 5th percentile)", &format!("{:.5}", b.spread));
            row(&g, "Tiles used", &format!("{} of {} (darkest quarter)", b.tiles_used, b.tiles_total));
        }
        None => row(&g, "Value", tr("Not available: no tile has enough valid pixels.")),
    }

    let g = group(&page, "Noise Level");
    g.set_description(Some(tr("Standard deviation of the pixel noise, from neighbouring differences.")));
    match a.background {
        Some(b) => {
            for (name, v) in CHANNELS.iter().zip(b.noise) {
                row(&g, name, &format!("{v:.6}  ({:.1} of 65535)", v * 65535.0));
            }
        }
        None => row(&g, "Value", tr("Not available.")),
    }

    let g = group(&page, "Clipping");
    for (name, c) in ["R", "G", "B"].iter().zip(&a.channels) {
        let k = c.clipping;
        let saturated = match k.saturated {
            Some(n) => format!("{n} saturated"),
            None => tr("saturation level unknown").to_owned(),
        };
        let flat = if k.flat_top { tr(" · flat top at maximum") } else { "" };
        row(
            &g,
            name,
            &format!(
                "{} negative · {} zero · {} above 1 · {} at maximum · {saturated}{flat}",
                k.negative, k.zero, k.above_one, k.at_max
            ),
        );
    }
    row(&g, "Pixels with any channel saturated", &count_or_unknown(a.clipped_any));
    row(&g, "Pixels with all channels saturated", &count_or_unknown(a.clipped_all));

    let lum = &a.luminance;
    let g = group(&page, "Histogram");
    g.set_description(Some(&format!(
        "{} {} · {}: {} · {}: {}",
        tr("Luminance, linear 0–1,"),
        tr("square-root scale"),
        tr("below 0"),
        lum.below,
        tr("above 1"),
        lum.above
    )));
    let bins = coarse(&lum.histogram);
    let area = gtk::DrawingArea::builder().content_height(160).content_width(272).build();
    area.set_draw_func(move |_, cr, w, h| draw_histogram(cr, &bins, w, h));
    g.add(&ui::card(&area));

    page.upcast()
}

const CHANNELS: [&str; 4] = ["R", "G", "B", "Luminance"];

fn group(page: &adw::PreferencesPage, title: &str) -> adw::PreferencesGroup {
    let g = adw::PreferencesGroup::builder().title(tr(title)).build();
    page.add(&g);
    g
}

fn row(g: &adw::PreferencesGroup, title: &str, value: &str) {
    g.add(&adw::ActionRow::builder().title(tr(title)).subtitle(value).build());
}

fn percent(part: usize, total: usize) -> f64 {
    part as f64 * 100.0 / total.max(1) as f64
}

fn count_or_unknown(n: Option<usize>) -> String {
    n.map_or_else(|| tr("unknown (no saturation level)").to_owned(), |n| n.to_string())
}

/// Sums the analysis histogram into `DISPLAY_BINS` bins for the screen.
fn coarse(hist: &[u32]) -> Vec<u32> {
    hist.chunks((BINS / DISPLAY_BINS).max(1)).map(|c| c.iter().sum()).collect()
}

/// Same look as the histogram of the Develop tools: 1 px per bin, square-root height.
fn draw_histogram(cr: &cairo::Context, bins: &[u32], w: i32, h: i32) {
    let (x0, base, top) = (ui::hist_x0(w), h as f64 - 4.0, 4.0);
    let max = bins.iter().copied().max().unwrap_or(0).max(1) as f64;
    let step = ui::HIST_W / bins.len().max(1) as f64;
    cr.move_to(x0, base);
    for (i, &n) in bins.iter().enumerate() {
        let y = base - (n as f64 / max).sqrt() * (base - top);
        let x = x0 + i as f64 * step;
        cr.line_to(x, y);
        cr.line_to(x + step, y);
    }
    cr.line_to(x0 + ui::HIST_W, base);
    cr.close_path();
    let (r, g, b) = ui::HIST_COLORS[0];
    cr.set_source_rgb(r, g, b);
    let _ = cr.fill();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_bins_keep_every_count() {
        let hist = vec![1u32; BINS];
        let bins = coarse(&hist);
        assert_eq!(bins.len(), DISPLAY_BINS);
        assert!(bins.iter().all(|&n| n == (BINS / DISPLAY_BINS) as u32));
        assert_eq!(bins.iter().map(|&n| n as usize).sum::<usize>(), BINS);
    }

    #[test]
    fn percentages_do_not_divide_by_zero() {
        assert_eq!(percent(0, 0), 0.0);
        assert_eq!(percent(1, 4), 25.0);
    }
}
