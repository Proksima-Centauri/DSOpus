//! FITS header cards as the assistant sees and edits them: 80-character ASCII records.
//! Structural keywords (SIMPLE, BITPIX, NAXIS*, BZERO, BSCALE, EXTEND, BLANK, END) belong to
//! `io.rs`, which writes them itself, so they are neither listed nor editable here.
use serde_json::{json, Value};

const RESERVED: [&str; 8] = ["SIMPLE", "BITPIX", "NAXIS", "BZERO", "BSCALE", "EXTEND", "BLANK", "END"];

fn key_of(card: &str) -> &str {
    card.get(..8).unwrap_or(card).trim_end()
}

fn is_text_card(key: &str) -> bool {
    ["COMMENT", "HISTORY", ""].contains(&key)
}

fn reserved(key: &str) -> bool {
    RESERVED.contains(&key) || (key.starts_with("NAXIS") && key[5..].chars().all(|c| c.is_ascii_digit()))
}

/// One card as JSON: `{key, value, comment}`; COMMENT / HISTORY cards carry `text` instead.
pub fn describe(card: &str) -> Value {
    let key = key_of(card);
    if is_text_card(key) || card.get(8..10) != Some("= ") {
        return json!({ "key": key, "text": card.get(8..).unwrap_or("").trim_end() });
    }
    let field = &card[10..];
    let (raw, comment) = if let Some(rest) = field.trim_start().strip_prefix('\'') {
        let (mut text, mut chars, mut end) = (String::new(), rest.char_indices().peekable(), rest.len());
        while let Some((i, c)) = chars.next() {
            if c == '\'' {
                if chars.peek().is_some_and(|(_, n)| *n == '\'') {
                    text.push('\'');
                    chars.next();
                } else {
                    end = i + 1;
                    break;
                }
            } else {
                text.push(c);
            }
        }
        let after = rest.get(end..).unwrap_or("");
        (Value::String(text.trim_end().to_owned()), after.split_once('/').map_or("", |x| x.1))
    } else {
        let (v, c) = field.split_once('/').unwrap_or((field, ""));
        let v = v.trim();
        let value = match v {
            "T" => Value::Bool(true),
            "F" => Value::Bool(false),
            _ => v
                .parse::<i64>()
                .map(Value::from)
                .or_else(|_| v.replace(['D', 'd'], "E").parse::<f64>().map_err(|_| ()).and_then(|f| serde_json::Number::from_f64(f).map(Value::Number).ok_or(())))
                .unwrap_or_else(|_| Value::String(v.to_owned())),
        };
        (value, c)
    };
    let mut out = json!({ "key": key, "value": raw });
    if !comment.trim().is_empty() {
        out["comment"] = Value::String(comment.trim().to_owned());
    }
    out
}

fn pad(mut s: String) -> String {
    s.truncate(80);
    format!("{s:<80}")
}

/// Cards for one assignment. COMMENT / HISTORY may yield several cards (72 characters each).
pub fn build(key: &str, value: &Value, comment: Option<&str>) -> Result<Vec<String>, String> {
    let key = key.trim().to_ascii_uppercase();
    if key.is_empty() || key.len() > 8 || !key.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '-' || c == '_') {
        return Err(format!("invalid keyword '{key}': 1-8 characters from A-Z, 0-9, '-' and '_'"));
    }
    if reserved(&key) {
        return Err(format!("{key} is a structural keyword managed by the program"));
    }
    let ascii = |s: &str| s.chars().all(|c| (' '..='~').contains(&c));
    if is_text_card(&key) {
        let text = value.as_str().ok_or("COMMENT and HISTORY need a text value")?;
        if !ascii(text) {
            return Err("FITS text must be printable ASCII".into());
        }
        let chars: Vec<char> = text.chars().collect();
        return Ok(chars.chunks(72).map(|c| pad(format!("{key:<8}{}", c.iter().collect::<String>()))).collect());
    }
    let field = match value {
        Value::String(s) => {
            if !ascii(s) {
                return Err("FITS strings must be printable ASCII".into());
            }
            let q = s.replace('\'', "''");
            if q.len() > 68 {
                return Err("string value too long (max 68 characters); use several HISTORY / COMMENT cards".into());
            }
            format!("{:<10}", format!("'{q:<8}'"))
        }
        Value::Bool(b) => format!("{:>20}", if *b { "T" } else { "F" }),
        Value::Number(n) => {
            let text = match n.as_f64().filter(|_| !n.is_i64() && !n.is_u64()) {
                Some(f) if f.is_finite() => {
                    let t = format!("{f:?}");
                    t.replace("e", "E")
                }
                Some(_) => return Err("number is not finite".into()),
                None => n.to_string(),
            };
            format!("{text:>20}")
        }
        _ => return Err("value must be a string, number or boolean".into()),
    };
    let mut card = format!("{key:<8}= {field}");
    if let Some(c) = comment.map(str::trim).filter(|c| !c.is_empty()) {
        if !ascii(c) {
            return Err("FITS comments must be printable ASCII".into());
        }
        if card.len() + 3 < 80 {
            card += " / ";
            card += c;
        }
    }
    Ok(vec![pad(card)])
}

/// Sets `(key, value, comment)` entries and removes keywords. Returns what changed.
pub fn apply(cards: &mut Vec<String>, set: &[(String, Value, Option<String>)], delete: &[String]) -> Result<Vec<String>, String> {
    let mut log = Vec::new();
    let mut next = cards.clone();
    for key in delete {
        let key = key.trim().to_ascii_uppercase();
        if reserved(&key) {
            return Err(format!("{key} is a structural keyword and cannot be deleted"));
        }
        let before = next.len();
        next.retain(|c| key_of(c) != key);
        log.push(if next.len() < before { format!("deleted {key}") } else { format!("{key} not present") });
    }
    for (key, value, comment) in set {
        let built = build(key, value, comment.as_deref())?;
        let name = key.trim().to_ascii_uppercase();
        if is_text_card(&name) {
            next.extend(built);
            log.push(format!("added {name}"));
        } else if let Some(i) = next.iter().position(|c| key_of(c) == name) {
            next[i] = built[0].clone();
            let mut seen = false;
            next.retain(|c| key_of(c) != name || !std::mem::replace(&mut seen, true));
            log.push(format!("updated {name}"));
        } else {
            next.push(built[0].clone());
            log.push(format!("added {name}"));
        }
    }
    *cards = next;
    Ok(log)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cards_round_trip() {
        for (v, c) in [(json!("M 31"), Some("target")), (json!(120.5), None), (json!(300), Some("s")), (json!(true), None), (json!("it's"), None)] {
            let card = &build("OBJECT", &v, c).unwrap()[0];
            assert_eq!(card.len(), 80);
            let d = describe(card);
            assert_eq!(d["value"], v, "{card}");
            assert_eq!(d["comment"].as_str(), c);
        }
    }

    #[test]
    fn edits_replace_and_reject_structural() {
        let mut cards = build("EXPTIME", &json!(10), None).unwrap();
        apply(&mut cards, &[("exptime".into(), json!(20), None), ("HISTORY".into(), json!("edited"), None)], &[]).unwrap();
        assert_eq!(cards.len(), 2);
        assert_eq!(describe(&cards[0])["value"], 20);
        assert!(apply(&mut cards, &[("NAXIS1".into(), json!(1), None)], &[]).is_err());
        apply(&mut cards, &[], &["EXPTIME".into()]).unwrap();
        assert_eq!(cards.len(), 1);
    }
}
