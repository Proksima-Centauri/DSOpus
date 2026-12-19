//! Central GTK style provider and the DSOpus visual theme.
use gtk::{gdk, prelude::*};
use std::cell::RefCell;

const TOKENS: &str = include_str!("../data/styles/tokens.css");
const WINDOW: &str = include_str!("../data/styles/window.css");
const CONTROLS: &str = include_str!("../data/styles/controls.css");
const CARDS: &str = include_str!("../data/styles/cards.css");
const SPECIAL: &str = include_str!("../data/styles/special.css");

thread_local! {
    static PROVIDER: RefCell<Option<gtk::CssProvider>> = const { RefCell::new(None) };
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
pub fn apply(theme: usize, window: &gtk::Window) {
    install();
    let dsopus = theme == 4;
    if dsopus {
        window.add_css_class("dsopus-theme");
    } else {
        window.remove_css_class("dsopus-theme");
    }
    adw::StyleManager::default().set_color_scheme(match theme {
        1 | 2 | 4 => adw::ColorScheme::ForceDark,
        3 => adw::ColorScheme::ForceLight,
        _ => adw::ColorScheme::Default,
    });
    let mut css = String::from(SPECIAL);
    css.push_str(&mixer_css());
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
    PROVIDER.with(|slot| {
        if let Some(provider) = slot.borrow().as_ref() {
            provider.load_from_string(&css);
        }
    });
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
        provider.connect_parsing_error(move |_, _, error| {
            captured.borrow_mut().push(error.to_string())
        });
        let mut css = String::new();
        for sheet in [SPECIAL, TOKENS, WINDOW, CONTROLS, CARDS] {
            css.push_str(sheet);
        }
        css.push_str(&mixer_css());
        provider.load_from_string(&css);
        assert!(
            errors.borrow().is_empty(),
            "CSS parsing errors: {}",
            errors.borrow().join("; ")
        );
    }
}
