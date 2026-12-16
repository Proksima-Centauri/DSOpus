//! App settings (appearance and language): stored in the config folder, edited in a dialog.
use crate::{i18n::tr, App};
use adw::prelude::*;
use gtk::{gdk, glib};

/// Saved names, in the order of the choices in the dialog.
const THEMES: [&str; 4] = ["system", "fusion", "graphite", "light"];
const LANGUAGES: [&str; 3] = ["system", "pl", "en"];

/// Indices into `THEMES` and `LANGUAGES`; 0 (the default) follows the system.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Settings {
    pub theme: usize,
    pub language: usize,
}

impl Settings {
    /// Unknown lines and values are ignored, so they fall back to "follow system".
    fn parse(text: &str) -> Self {
        let mut s = Self::default();
        for (key, value) in text.lines().filter_map(|l| l.split_once(' ')) {
            let find = |list: &[&str]| list.iter().position(|v| *v == value).unwrap_or(0);
            match key {
                "theme" => s.theme = find(&THEMES),
                "language" => s.language = find(&LANGUAGES),
                _ => {}
            }
        }
        s
    }

    fn text(&self) -> String {
        format!("theme {}\nlanguage {}\n", THEMES[self.theme], LANGUAGES[self.language])
    }

    /// The chosen interface language code, `None` to follow the system.
    pub fn language_code(&self) -> Option<&'static str> {
        (self.language > 0).then(|| LANGUAGES[self.language])
    }
}

fn config() -> std::path::PathBuf {
    glib::user_config_dir().join("dsopus-settings")
}

pub fn load() -> Settings {
    Settings::parse(&std::fs::read_to_string(config()).unwrap_or_default())
}

fn save(s: Settings) -> std::io::Result<()> {
    std::fs::create_dir_all(glib::user_config_dir())?;
    std::fs::write(config(), s.text())
}

/// Named libadwaita colours replaced by the two custom dark themes.
fn palette(theme: usize) -> &'static str {
    match THEMES[theme] {
        // The colours of Qt's Fusion style in its usual dark palette.
        "fusion" => "
            @define-color window_bg_color #353535;    @define-color window_fg_color #eeeeee;
            @define-color view_bg_color #2a2a2a;      @define-color view_fg_color #eeeeee;
            @define-color headerbar_bg_color #353535; @define-color headerbar_fg_color #eeeeee;
            @define-color card_bg_color #404040;      @define-color card_fg_color #eeeeee;
            @define-color popover_bg_color #404040;   @define-color dialog_bg_color #353535;
            @define-color accent_bg_color #2a82da;    @define-color accent_color #64aef5;",
        // Neutral, low-contrast greys with a muted accent.
        "graphite" => "
            @define-color window_bg_color #1f2023;    @define-color window_fg_color #d6d7da;
            @define-color view_bg_color #18191b;      @define-color view_fg_color #d6d7da;
            @define-color headerbar_bg_color #27282c; @define-color headerbar_fg_color #d6d7da;
            @define-color card_bg_color #2b2d31;      @define-color card_fg_color #d6d7da;
            @define-color popover_bg_color #2b2d31;   @define-color dialog_bg_color #222326;
            @define-color accent_bg_color #6b7280;    @define-color accent_color #b4bac6;",
        _ => "",
    }
}

/// Switches the appearance at once.
pub fn apply_theme(theme: usize) {
    thread_local! {
        static CSS: gtk::CssProvider = {
            let css = gtk::CssProvider::new();
            if let Some(display) = gdk::Display::default() {
                gtk::style_context_add_provider_for_display(&display, &css, gtk::STYLE_PROVIDER_PRIORITY_APPLICATION);
            }
            css
        };
    }
    adw::StyleManager::default().set_color_scheme(match THEMES[theme] {
        "fusion" | "graphite" => adw::ColorScheme::ForceDark,
        "light" => adw::ColorScheme::ForceLight,
        _ => adw::ColorScheme::Default,
    });
    CSS.with(|css| css.load_from_string(palette(theme)));
}

pub fn show(s: &App) {
    let current = load();
    let row = |title: &str, names: &[&str], selected: usize| {
        adw::ComboRow::builder().title(tr(title)).model(&gtk::StringList::new(names)).selected(selected as u32).build()
    };
    let theme = row("App mode", &[tr("Follow system"), "Fusion Dark", "Graphite", tr("Light")], current.theme);
    // Language names are written in their own language.
    let language = row("Language", &[tr("Follow system"), "Polski", "English"], current.language);
    language.set_subtitle(tr("Takes effect after restarting DSOpus"));

    let group = adw::PreferencesGroup::new();
    group.add(&theme);
    group.add(&language);
    let page = adw::PreferencesPage::new();
    page.add(&group);
    let window = adw::PreferencesWindow::builder()
        .title(tr("Settings"))
        .transient_for(&s.window)
        .modal(true)
        .search_enabled(false)
        .default_width(520)
        .default_height(260)
        .build();
    window.add(&page);

    let changed = {
        let (theme, language, window) = (theme.clone(), language.clone(), window.downgrade());
        move || {
            let new = Settings { theme: theme.selected() as usize, language: language.selected() as usize };
            apply_theme(new.theme);
            if let (Err(e), Some(w)) = (save(new), window.upgrade()) {
                w.add_toast(adw::Toast::new(&tr("Save failed: {}").replace("{}", &e.to_string())));
            }
        }
    };
    let f = changed.clone();
    theme.connect_selected_notify(move |_| f());
    language.connect_selected_notify(move |_| changed());
    window.present();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip_and_default_to_system() {
        let s = Settings { theme: 2, language: 1 };
        assert_eq!(Settings::parse(&s.text()), s);
        assert_eq!(Settings::parse("theme neon\nnonsense"), Settings::default());
    }
}
