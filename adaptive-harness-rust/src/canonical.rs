use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const MAX_SAFE_INTEGER: i64 = (1i64 << 53) - 1;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CanonicalError {
    #[error("non-finite floating point number is not representable in canonical JSON")]
    NonFiniteNumber,
    #[error("integer {0} exceeds IEEE-754 safe integer range")]
    UnsafeInteger(i128),
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn escape_json_string(s: &str) -> String {
    serde_json::to_string(s).expect("valid UTF-8 string serializes to JSON")
}

fn format_canonical_f64(v: f64) -> Result<String, CanonicalError> {
    if !v.is_finite() {
        return Err(CanonicalError::NonFiniteNumber);
    }
    if v == 0.0 {
        return Ok("0".to_string());
    }
    let abs_v = v.abs();
    if (1e-4..1e16).contains(&abs_v) {
        if v.fract() == 0.0 && abs_v <= (MAX_SAFE_INTEGER as f64) {
            return Ok(format!("{}", v as i64));
        }
        return Ok(format!("{v}"));
    }
    let sign = if v < 0.0 { "-" } else { "" };
    let sci = format!("{abs_v:e}");
    let (mant, exp_str) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp_str.parse().unwrap_or(0);
    let digits_raw: String = mant.chars().filter(|c| *c != '.').collect();
    let trimmed = digits_raw.trim_end_matches('0');
    let digits = if trimmed.is_empty() { "0" } else { trimmed };
    let k = digits.len() as i32;
    let n = exp + 1;
    let body = if k <= n && n <= 21 {
        format!("{digits}{}", "0".repeat((n - k) as usize))
    } else if 0 < n && n <= 21 {
        let split = n as usize;
        format!("{}.{}", &digits[..split], &digits[split..])
    } else if -6 < n && n <= 0 {
        format!("0.{}{digits}", "0".repeat((-n) as usize))
    } else {
        let e = n - 1;
        let m = if digits.len() == 1 {
            digits.to_string()
        } else {
            format!("{}.{}", &digits[..1], &digits[1..])
        };
        let esign = if e >= 0 { "+" } else { "-" };
        format!("{m}e{esign}{}", e.abs())
    };
    Ok(format!("{sign}{body}"))
}

pub fn canonicalize_value(value: &Value) -> Result<String, CanonicalError> {
    match value {
        Value::Null => Ok("null".to_string()),
        Value::Bool(b) => Ok(if *b { "true" } else { "false" }.to_string()),
        Value::Number(num) => {
            if let Some(i) = num.as_i64() {
                if i.unsigned_abs() > (MAX_SAFE_INTEGER as u64) {
                    return Err(CanonicalError::UnsafeInteger(i as i128));
                }
                Ok(i.to_string())
            } else if let Some(u) = num.as_u64() {
                if u > (MAX_SAFE_INTEGER as u64) {
                    return Err(CanonicalError::UnsafeInteger(u as i128));
                }
                Ok(u.to_string())
            } else if let Some(f) = num.as_f64() {
                format_canonical_f64(f)
            } else {
                Err(CanonicalError::NonFiniteNumber)
            }
        }
        Value::String(s) => Ok(escape_json_string(s)),
        Value::Array(items) => {
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                parts.push(canonicalize_value(item)?);
            }
            Ok(format!("[{}]", parts.join(",")))
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_by(|a, b| {
                let au: Vec<u16> = a.encode_utf16().collect();
                let bu: Vec<u16> = b.encode_utf16().collect();
                au.cmp(&bu)
            });
            let mut parts = Vec::with_capacity(keys.len());
            for k in keys {
                let v_str = canonicalize_value(&map[k])?;
                parts.push(format!("{}:{}", escape_json_string(k), v_str));
            }
            Ok(format!("{{{}}}", parts.join(",")))
        }
    }
}

pub fn canonical_sha256(value: &Value) -> Result<String, CanonicalError> {
    let canon = canonicalize_value(value)?;
    Ok(sha256_hex(canon.as_bytes()))
}
