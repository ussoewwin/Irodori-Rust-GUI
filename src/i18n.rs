//! Six-language UI strings (Japanese, English, Simplified Chinese, Traditional
//! Chinese, French, Spanish). Keys are the original Japanese UI strings; the
//! tables live in the `ui`, `models` and `backend` submodules.

use std::sync::atomic::{AtomicUsize, Ordering};

pub type Lang = usize;

pub mod backend;
pub mod models;
pub mod ui;

pub const LANG_NAMES: [&str; 6] = [
    "Japanese",
    "English",
    "ChineseSimp",
    "ChineseTrad",
    "French",
    "Spanish",
];
pub const LANG_LABELS: [&str; 6] = [
    "日本語",
    "English",
    "简体中文",
    "繁體中文",
    "Français",
    "Español",
];

pub fn lang_index(name: &str) -> Lang {
    LANG_NAMES
        .iter()
        .position(|n| n.eq_ignore_ascii_case(name.trim()))
        .unwrap_or(0)
}

pub fn is_valid_language(name: &str) -> bool {
    LANG_NAMES.iter().any(|n| n.eq_ignore_ascii_case(name.trim()))
}

static CURRENT: AtomicUsize = AtomicUsize::new(0);

pub fn set_lang(lang: Lang) {
    CURRENT.store(lang.min(LANG_NAMES.len() - 1), Ordering::Relaxed);
}

pub fn current() -> Lang {
    CURRENT.load(Ordering::Relaxed)
}

fn lookup(key: &'static str) -> Option<&'static [&'static str; 5]> {
    for table in [ui::TABLE, models::TABLE, backend::TABLE] {
        if let Some((_, vals)) = table.iter().find(|(k, _)| *k == key) {
            return Some(vals);
        }
    }
    None
}

/// Look up a UI string by its Japanese key. Unknown keys fall back to Japanese.
pub fn t(key: &'static str) -> &'static str {
    let l = current();
    if l == 0 {
        return key;
    }
    match lookup(key) {
        Some(vals) => vals[l - 1],
        None => key,
    }
}

/// True when the message reports a user cancellation, in any UI language.
pub fn is_cancel_message(text: &str) -> bool {
    if text.contains("中止") || text.contains("取消") {
        return true;
    }
    let lower = text.to_lowercase();
    lower.contains("cancel") || lower.contains("annul")
}

/// Translate a template key (`{}` placeholders) and fill it with the arguments.
#[macro_export]
macro_rules! trf {
    ($key:literal $(, $arg:expr)* $(,)?) => {{
        let mut __out = $crate::i18n::t($key).to_string();
        $(
            let __arg = format!("{}", $arg);
            if let Some(__pos) = __out.find("{}") {
                __out.replace_range(__pos..__pos + 2, &__arg);
            }
        )*
        __out
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn languages_cover_all_tables() {
        for table in [ui::TABLE, models::TABLE, backend::TABLE] {
            for (key, vals) in table {
                assert!(!key.is_empty());
                for (i, v) in vals.iter().enumerate() {
                    assert!(!v.is_empty(), "empty translation for {key} at lang {}", i + 1);
                    let placeholders = key.matches("{}").count();
                    let got = v.matches("{}").count();
                    assert_eq!(placeholders, got, "placeholder mismatch for {key} at lang {}", i + 1);
                }
            }
        }
    }

    #[test]
    fn all_languages_switch() {
        for (i, name) in LANG_NAMES.iter().enumerate() {
            set_lang(lang_index(name));
            assert_eq!(current(), i);
            assert!(!t("保存").is_empty());
        }
        set_lang(0);
    }
}
