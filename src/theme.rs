//! Central GTK style provider and the DSOpus visual theme.
use gtk::{gdk, prelude::*};
use std::cell::{Cell, RefCell};

const TOKENS: &str = include_str!("../data/styles/tokens.css");
const WINDOW: &str = include_str!("../data/styles/window.css");
const CONTROLS: &str = include_str!("../data/styles/controls.css");
const CARDS: &str = include_str!("../data/styles/cards.css");
const SPECIAL: &str = include_str!("../data/styles/special.css");
const CLAUDE: &str = include_str!("../data/styles/claude.css");
const ACCENT: &str = include_str!("../data/styles/accent.css");
const ACCENT_CLASSES: [&str; 4] = ["accent-violet", "accent-mint", "accent-ocean", "accent-aurora"];

fn accent_class(index: usize) -> &'static str {
    ACCENT_CLASSES[index.min(ACCENT_CLASSES.len() - 1)]
}

thread_local! {
    static PROVIDER: RefCell<Option<gtk::CssProvider>> = const { RefCell::new(None) };
    static ACTIVE: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

/// Installs the single application provider. Theme changes reload this provider in place.
pub fn install() {
    PROVIDER.with(|slot| {
        if slot.borrow().is_some() {
            return;
        }
        let provider = gtk::CssProvider::new();
        if let Some(display) = gdk::Display::default() {
            gtk::style_context_add_provider_for_display(
                &display,
                &provider,
                gtk::STYLE_PROVIDER_PRIORITY_APPLICATION,
            );
        }
        *slot.borrow_mut() = Some(provider);
    });
}

/// Applies a saved theme index while keeping all app CSS under this module's control.
pub fn apply(theme: usize, accent: usize, window: &gtk::Window) {
    install();
    ACTIVE.with(|active| active.set((theme, accent.min(ACCENT_CLASSES.len() - 1))));
    for top_level in gtk::Window::list_toplevels() {
        if let Ok(top_level) = top_level.downcast::<gtk::Window>() {
            set_window_classes(&top_level, theme, accent);
        }
    }
    set_window_classes(window, theme, accent);
    let claude = theme == crate::settings::CLAUDE_THEME;
    let dsopus = theme == 4 || claude;
    adw::StyleManager::default().set_color_scheme(match theme {
        1 | 2 | 4 | 5 => adw::ColorScheme::ForceDark,
        3 => adw::ColorScheme::ForceLight,
        _ => adw::ColorScheme::Default,
    });
    let mut css = String::new();
    if dsopus {
        css.push_str(TOKENS);
        css.push_str(WINDOW);
        css.push_str(CONTROLS);
        css.push_str(CARDS);
    } else {
        css.push_str(match theme {
            1 => "@define-color window_bg_color #353535; @define-color window_fg_color #eeeeee; @define-color view_bg_color #2a2a2a; @define-color view_fg_color #eeeeee; @define-color headerbar_bg_color #353535; @define-color headerbar_fg_color #eeeeee; @define-color card_bg_color #404040; @define-color card_fg_color #eeeeee; @define-color popover_bg_color #404040; @define-color dialog_bg_color #353535; @define-color accent_bg_color #2a82da; @define-color accent_color #64aef5;",
            2 => "@define-color window_bg_color #1f2023; @define-color window_fg_color #d6d7da; @define-color view_bg_color #18191b; @define-color view_fg_color #d6d7da; @define-color headerbar_bg_color #27282c; @define-color headerbar_fg_color #d6d7da; @define-color card_bg_color #2b2d31; @define-color card_fg_color #d6d7da; @define-color popover_bg_color #2b2d31; @define-color dialog_bg_color #222326; @define-color accent_bg_color #6b7280; @define-color accent_color #b4bac6;",
            _ => "",
        });
    }
    if claude {
        css = claude_palette(&css);
    }
    css.push_str(SPECIAL);
    if claude {
        css.push_str(CLAUDE);
    }
    let light = theme == 3 || (theme == 0 && !adw::StyleManager::default().is_dark());
    css.push_str(&accent_css(if claude { 4 } else { accent }, light));
    css.push_str(ACCENT);
    css.push_str(&mixer_css());
    PROVIDER.with(|slot| {
        if let Some(provider) = slot.borrow().as_ref() {
            provider.load_from_string(&css);
        }
    });
}

/// Applies the current theme and accent classes to an app-owned secondary window.
pub fn style_window(window: &gtk::Window) {
    let (theme, accent) = ACTIVE.with(Cell::get);
    set_window_classes(window, theme, accent);
}

fn set_window_classes(window: &gtk::Window, theme: usize, accent: usize) {
    window.add_css_class("accent-themed");
    let claude = theme == crate::settings::CLAUDE_THEME;
    if theme == 4 || claude {
        window.add_css_class("dsopus-theme");
    } else {
        window.remove_css_class("dsopus-theme");
    }
    if claude {
        window.add_css_class("claude-theme");
    } else {
        window.remove_css_class("claude-theme");
    }
    for class in ACCENT_CLASSES {
        window.remove_css_class(class);
    }
    window.remove_css_class("accent-claude");
    window.add_css_class(if claude { "accent-claude" } else { accent_class(accent) });
}

/// Recolors the shared dark layout while preserving semantic status colors.
fn claude_palette(css: &str) -> String {
    let mut out = String::new();
    let mut rest = css;
    while let Some(pos) = rest.find('#') {
        out.push_str(&rest[..pos]);
        rest = &rest[pos..];
        if rest.len() >= 7 && rest.as_bytes()[1..7].iter().all(u8::is_ascii_hexdigit) {
            let color = &rest[..7];
            let replacement = match color.to_ascii_lowercase().as_str() {
                "#090b10" => "#141413",
                "#0d1119" | "#0e1119" | "#0e121b" | "#10141d" | "#101520" => "#1a1917",
                "#121722" | "#131923" | "#141827" | "#151725" | "#151a25" | "#151b27" => "#211f1c",
                "#111322" | "#17182b" | "#171d2a" | "#19202d" | "#1a2130" | "#1c2433" => "#292622",
                "#202638" | "#242a37" | "#252b39" | "#302d50" => "#332e28",
                "#4b4388" => "#87432f",
                "#f3f5fa" => "#f0eee6",
                "#f7f5ff" | "#e6e5ff" => "#faf9f5",
                "#9aa4b6" => "#b5afa4",
                "#aeb8d0" | "#b2bdd6" | "#b5bfd5" | "#b8c2db" | "#bbc4da" | "#b7bcde" => "#b8afa0",
                "#a9a0ff" | "#aaa0ff" | "#aaa1ff" | "#bcb4ff" | "#c4bdff" | "#c6c0ff" | "#d3ceff" => "#d97757",
                "#637be0" | "#7065da" | "#7185ed" | "#7189f0" | "#766de0" | "#7770de" |
                "#7d8cff" | "#8175ed" | "#8279e8" | "#8292f4" | "#877bf0" | "#8980f1" |
                "#8e82ff" | "#8f82ff" | "#8f83ff" | "#9387ff" | "#9a91ff" | "#9d94ff" |
                "#665cff" | "#6683e6" | "#786bf0" => "#c96442",
                _ => color,
            };
            out.push_str(replacement);
            rest = &rest[7..];
        } else {
            out.push('#');
            rest = &rest[1..];
        }
    }
    out.push_str(rest);
    out
}

fn accent_css(index: usize, light: bool) -> String {
    let (primary, secondary, readable, foreground) = match index {
        1 => ("#9bd6b2", "#58c9ad", "#286d52", "#10251b"),
        2 => ("#69c8f4", "#6687f3", "#25628e", "#101d2a"),
        3 => ("#d991f3", "#73d5c2", "#804398", "#25152b"),
        4 => ("#d97757", "#c96442", "#a04629", "#141413"),
        _ => ("#a9a0ff", "#7d8cff", "#5146aa", "#17142b"),
    };
    let text_accent = if light { readable } else { primary };
    format!(
        "@define-color opus_accent {primary};\n\
         @define-color opus_accent_secondary {secondary};\n\
         @define-color opus_on_accent {foreground};\n\
         @define-color opus_glow alpha({primary}, 0.18);\n\
         @define-color opus_border_hover alpha({primary}, 0.34);\n\
         @define-color accent_bg_color {primary};\n\
         @define-color accent_fg_color {foreground};\n\
         @define-color accent_color {text_accent};\n\
         @define-color theme_selected_bg_color {primary};\n\
         @define-color theme_selected_fg_color {foreground};\n"
    )
}

fn mixer_css() -> String {
    let colors = &crate::ui::MIXER_COLORS;
    let mut css = String::new();
    for (i, (_, color)) in colors.iter().enumerate() {
        let previous = colors[(i + colors.len() - 1) % colors.len()].1;
        let next = colors[(i + 1) % colors.len()].1;
        let stops = [
            format!("{previous}, {color}, {next}"),
            format!("#8a8a8a, {color}, {color}"),
            format!("#1c1c1c, {color}, #f2f2f2"),
        ];
        for (mode, gradient) in stops.iter().enumerate() {
            let mode = ["h", "s", "l"][mode];
            css.push_str(&format!("scale.mix{mode}{i} trough {{ background-image: linear-gradient(to right, {gradient}); }}\n"));
        }
    }
    css
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::RefCell, rc::Rc};

    #[test]
    fn embedded_stylesheets_parse_without_errors() {
        gtk::init().expect("GTK must initialize to validate the application stylesheets");
        let provider = gtk::CssProvider::new();
        let errors = Rc::new(RefCell::new(Vec::new()));
        let captured = errors.clone();
        provider.connect_parsing_error(move |_, section, error| {
            captured.borrow_mut().push(format!("line {}: {}", section.start_location().lines() + 1, error))
        });
        let mut css = String::new();
        for sheet in [SPECIAL, TOKENS, WINDOW, CONTROLS, CARDS] {
            css.push_str(sheet);
        }
        css.push_str(&claude_palette(&css.clone()));
        css.push_str(CLAUDE);
        css.push_str(&accent_css(4, false));
        css.push_str(ACCENT);
        css.push_str(&mixer_css());
        provider.load_from_string(&css);
        assert!(
            errors.borrow().is_empty(),
            "CSS parsing errors: {}",
            errors.borrow().join("; ")
        );
    }

    #[test]
    fn accent_selection_maps_to_all_four_workflow_palettes() {
        assert_eq!(accent_class(0), "accent-violet");
        assert_eq!(accent_class(1), "accent-mint");
        assert_eq!(accent_class(2), "accent-ocean");
        assert_eq!(accent_class(3), "accent-aurora");
        assert_eq!(accent_class(99), "accent-aurora");
    }

    #[test]
    fn claude_palette_preserves_semantic_colors() {
        assert_eq!(
            claude_palette("#090b10 #a9a0ff #f3f5fa #ff777f"),
            "#141413 #d97757 #f0eee6 #ff777f"
        );
    }

    #[test]
    fn accent_palettes_define_native_and_application_colors() {
        for index in 0..5 {
            let css = accent_css(index, false);
            assert!(css.contains("@define-color opus_accent "));
            assert!(css.contains("@define-color accent_bg_color "));
            assert!(css.contains("@define-color accent_fg_color "));
        }
        assert!(accent_css(4, false).contains("#d97757"));
        assert_ne!(accent_css(0, true), accent_css(0, false));
    }
}
