//! App settings (appearance and language): stored in the config folder, edited in a dialog.
use crate::{i18n::tr, App};
use adw::prelude::*;
use gtk::glib;

/// Saved names, in the order of the choices in the dialog.
const THEMES: [&str; 6] = ["system", "fusion", "graphite", "light", "dsopus", "claude"];
pub const CLAUDE_THEME: usize = 5;
const LANGUAGES: [&str; 3] = ["system", "pl", "en"];
const ACCENTS: [&str; 4] = ["violet", "mint", "ocean", "aurora"];

/// Indices into `THEMES` and `LANGUAGES`; 0 (the default) follows the system.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Settings {
    pub theme: usize,
    pub language: usize,
    pub accent: usize,
}

impl Default for Settings {
    fn default() -> Self { Self { theme: 0, language: 0, accent: 0 } }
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
                "accent" => s.accent = find(&ACCENTS),
                _ => {}
            }
        }
        s
    }

    fn text(&self) -> String {
        format!("theme {}\nlanguage {}\naccent {}\n", THEMES[self.theme], LANGUAGES[self.language], ACCENTS[self.accent])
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
    std::fs::read_to_string(config()).map_or(
        Settings { theme: 4, language: 0, accent: 0 },
        |text| Settings::parse(&text),
    )
}

fn save(s: Settings) -> std::io::Result<()> {
    std::fs::create_dir_all(glib::user_config_dir())?;
    std::fs::write(config(), s.text())
}

/// Switches the appearance at once.
pub fn apply_theme(theme: usize, accent: usize, window: &adw::ApplicationWindow) {
    crate::theme::apply(theme, accent, window.upcast_ref());
}

pub fn show(s: &App) {
    let current = load();
    let row = |title: &str, names: &[&str], selected: usize| {
        adw::ComboRow::builder().title(tr(title)).model(&gtk::StringList::new(names)).selected(selected as u32).build()
    };
    let theme = row("App mode", &[tr("Follow system"), "Fusion Dark", "Graphite", tr("Light"), "DSOpus", "Claude"], current.theme);
    let accent = row("Accent Theme", &["Violet", "Mint", "Ocean", "Aurora"], current.accent);
    let accent_preview = adw::ActionRow::builder()
        .title(tr("Accent preview"))
        .subtitle(if current.theme == CLAUDE_THEME { "Claude" } else { ["Violet", "Mint", "Ocean", "Aurora"][current.accent.min(3)] })
        .build();
    let swatch = gtk::Label::builder().label("●").css_classes(["accent-preview"]).build();
    swatch.add_css_class(if current.theme == CLAUDE_THEME { "accent-claude" } else { ["accent-violet", "accent-mint", "accent-ocean", "accent-aurora"][current.accent.min(3)] });
    accent.set_sensitive(current.theme != CLAUDE_THEME);
    // Language names are written in their own language.
    let language = row("Language", &[tr("Follow system"), "Polski", "English"], current.language);
    language.set_subtitle(tr("Takes effect after restarting DSOpus"));

    let group = adw::PreferencesGroup::new();
    group.add(&theme);
    group.add(&accent);
    accent_preview.add_suffix(&swatch);
    group.add(&accent_preview);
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
    crate::theme::style_window(window.upcast_ref());
    window.add(&page);

    let changed = {
        let (theme, language, accent, accent_preview, swatch, settings_window, app_window) =
            (theme.clone(), language.clone(), accent.clone(), accent_preview.clone(), swatch.clone(), window.downgrade(), s.window.clone());
        move || {
            let new = Settings { theme: theme.selected() as usize, language: language.selected() as usize, accent: accent.selected() as usize };
            apply_theme(new.theme, new.accent, &app_window);
            let accents = ["Violet", "Mint", "Ocean", "Aurora"];
            accent.set_sensitive(new.theme != CLAUDE_THEME);
            accent_preview.set_subtitle(if new.theme == CLAUDE_THEME { "Claude" } else { accents[new.accent.min(3)] });
            for class in ["accent-violet", "accent-mint", "accent-ocean", "accent-aurora", "accent-claude"] {
                swatch.remove_css_class(class);
            }
            swatch.add_css_class(if new.theme == CLAUDE_THEME { "accent-claude" } else { ["accent-violet", "accent-mint", "accent-ocean", "accent-aurora"][new.accent.min(3)] });
            if let (Err(e), Some(w)) = (save(new), settings_window.upgrade()) {
                w.add_toast(adw::Toast::new(&tr("Save failed: {}").replace("{}", &e.to_string())));
            }
        }
    };
    let f = changed.clone();
    theme.connect_selected_notify(move |_| f());
    let f = changed.clone();
    accent.connect_selected_notify(move |_| f());
    language.connect_selected_notify(move |_| changed());
    window.present();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip_and_default_to_system() {
        let s = Settings { theme: 2, language: 1, accent: 2 };
        assert_eq!(Settings::parse(&s.text()), s);
        let claude = Settings { theme: CLAUDE_THEME, ..s };
        assert_eq!(Settings::parse(&claude.text()), claude);
        assert_eq!(Settings::parse("theme neon\nnonsense"), Settings::default());
    }
}
