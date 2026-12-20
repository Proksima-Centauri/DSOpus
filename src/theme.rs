//! Central GTK style provider and the DSOpus visual theme.
use gtk::{gdk, prelude::*};
use std::cell::{Cell, RefCell};

const TOKENS: &str = include_str!("../data/styles/tokens.css");
const WINDOW: &str = include_str!("../data/styles/window.css");
const CONTROLS: &str = include_str!("../data/styles/controls.css");
const CARDS: &str = include_str!("../data/styles/cards.css");
const SPECIAL: &str = include_str!("../data/styles/special.css");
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
    let dsopus = theme == 4;
    adw::StyleManager::default().set_color_scheme(match theme {
        1 | 2 | 4 => adw::ColorScheme::ForceDark,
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
    css.push_str(SPECIAL);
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
    if theme == 4 {
        window.add_css_class("dsopus-theme");
    } else {
        window.remove_css_class("dsopus-theme");
    }
    for class in ACCENT_CLASSES {
        window.remove_css_class(class);
    }
    window.add_css_class(accent_class(accent));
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

    #[test]
    fn accent_selection_maps_to_all_four_workflow_palettes() {
        assert_eq!(accent_class(0), "accent-violet");
        assert_eq!(accent_class(1), "accent-mint");
        assert_eq!(accent_class(2), "accent-ocean");
        assert_eq!(accent_class(3), "accent-aurora");
        assert_eq!(accent_class(99), "accent-aurora");
    }
}
