//! Zero-dependency Pure-Rust Deterministic Tools & Optional Tier-3 Remote Escalation Client.
//!
//! Provides exact, sub-microsecond evaluation inside System-2 `<|think|>` reasoning for:
//!   - `calc(expr)` — arithmetic (`+ - * / ^ %`, unary, parens, `min/max/abs/round/floor/ceil/sqrt/pow/sum`, `%` suffix)
//!   - `days_between(d1, d2)` — exact Gregorian signed calendar days
//!   - `weekday(d)` — exact weekday (`Monday`..`Sunday`)
//!   - `add_days(d, n)` — exact shifted date + weekday
//!   - `bdays(d1, d2, [holidays...])` — exact Mon-Fri business days in `[d1, d2)` excluding optional holidays
//!   - `add_bdays(d, n, [holidays...])` — exact date after adding/subtracting `n` business days
//!   - `tz_diff_min(ts1, off1, ts2, off2)` — exact signed minutes `(ts2 - off2) - (ts1 - off1)`
//!   - `merge_minutes(r1, r2, ...)` — exact union duration in minutes of overlapping `HH:MM-HH:MM` intervals

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

// ---------------------------------------------------------------------------
// Howard Hinnant Exact Civil-Date Algorithms (all Gregorian dates, leap exact)
// ---------------------------------------------------------------------------

fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m64 = m as u64;
    let d64 = d as u64;
    let doy = (153 * (if m64 > 2 { m64 - 3 } else { m64 + 9 }) + 2) / 5 + d64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + (doe as i64) - 719468
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

/// 0 = Monday .. 6 = Sunday (1970-01-01 was Thursday = 3)
fn weekday_index(days: i64) -> usize {
    ((days + 3).rem_euclid(7)) as usize
}

fn weekday_name(days: i64) -> &'static str {
    const NAMES: [&str; 7] = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ];
    NAMES[weekday_index(days)]
}

fn parse_iso_date(s: &str) -> Result<i64, String> {
    let cleaned = s.trim().trim_matches(|c| c == '"' || c == '\'' || c == '`');
    let parts: Vec<&str> = cleaned.split('-').collect();
    if parts.len() != 3 {
        return Err(format!("invalid ISO date '{cleaned}' (expected YYYY-MM-DD)"));
    }
    let y: i64 = parts[0].parse().map_err(|_| format!("bad year in '{cleaned}'"))?;
    let m: u32 = parts[1].parse().map_err(|_| format!("bad month in '{cleaned}'"))?;
    let d: u32 = parts[2].parse().map_err(|_| format!("bad day in '{cleaned}'"))?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return Err(format!("date out of range '{cleaned}'"));
    }
    Ok(days_from_civil(y, m, d))
}

fn fmt_iso_date(days: i64) -> String {
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02} ({})", weekday_name(days))
}

fn parse_iso_datetime_minutes(s: &str) -> Result<i64, String> {
    let cleaned = s.trim().trim_matches(|c| c == '"' || c == '\'' || c == '`');
    let mut sp = cleaned.split(|c| c == ' ' || c == 'T');
    let date_part = sp.next().ok_or_else(|| format!("missing date in '{cleaned}'"))?;
    let time_part = sp.next().ok_or_else(|| format!("missing time in '{cleaned}'"))?;
    let days = parse_iso_date(date_part)?;
    let tp: Vec<&str> = time_part.split(':').collect();
    if tp.len() < 2 {
        return Err(format!("bad time '{time_part}'"));
    }
    let hh: i64 = tp[0].parse().map_err(|_| format!("bad hour in '{time_part}'"))?;
    let mm: i64 = tp[1].parse().map_err(|_| format!("bad minute in '{time_part}'"))?;
    Ok(days * 1440 + hh * 60 + mm)
}

// ---------------------------------------------------------------------------
// Recursive-Descent Arithmetic Evaluator
// ---------------------------------------------------------------------------

struct ExprParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ExprParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { bytes: s.as_bytes(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_expr(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_term()?;
        while let Some(ch) = self.peek() {
            match ch {
                b'+' => {
                    self.pos += 1;
                    lhs += self.parse_term()?;
                }
                b'-' => {
                    self.pos += 1;
                    lhs -= self.parse_term()?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_pow()?;
        while let Some(ch) = self.peek() {
            match ch {
                b'*' => {
                    self.pos += 1;
                    lhs *= self.parse_pow()?;
                }
                b'/' => {
                    self.pos += 1;
                    let rhs = self.parse_pow()?;
                    if rhs.abs() < 1e-15 {
                        return Err("division by zero".to_string());
                    }
                    lhs /= rhs;
                }
                b'%' => {
                    self.pos += 1;
                    let rhs = self.parse_pow()?;
                    if rhs.abs() < 1e-15 {
                        return Err("modulo by zero".to_string());
                    }
                    lhs %= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_pow(&mut self) -> Result<f64, String> {
        let base = self.parse_unary()?;
        if self.peek() == Some(b'^') {
            self.pos += 1;
            let exp = self.parse_pow()?;
            return Ok(base.powf(exp));
        }
        // Support Python `**` power operator too
        if self.pos + 1 < self.bytes.len() && self.bytes[self.pos] == b'*' && self.bytes[self.pos + 1] == b'*' {
            self.pos += 2;
            let exp = self.parse_pow()?;
            return Ok(base.powf(exp));
        }
        Ok(base)
    }

    fn parse_unary(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'-') => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err("unexpected end of expression".to_string());
        }
        let ch = self.bytes[self.pos];
        if ch == b'(' {
            self.pos += 1;
            let v = self.parse_expr()?;
            if self.peek() != Some(b')') {
                return Err("missing closing ')'".to_string());
            }
            self.pos += 1;
            return Ok(v);
        }
        if ch.is_ascii_alphabetic() || ch == b'_' {
            let start = self.pos;
            while self.pos < self.bytes.len()
                && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
            {
                self.pos += 1;
            }
            let ident = std::str::from_utf8(&self.bytes[start..self.pos])
                .unwrap_or("")
                .to_ascii_lowercase();
            if ident == "pi" {
                return Ok(std::f64::consts::PI);
            }
            if ident == "e" {
                return Ok(std::f64::consts::E);
            }
            if self.peek() != Some(b'(') {
                return Err(format!("unknown identifier '{ident}'"));
            }
            self.pos += 1;
            let mut args = Vec::new();
            if self.peek() != Some(b')') {
                loop {
                    args.push(self.parse_expr()?);
                    if self.peek() == Some(b',') {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
            }
            if self.peek() != Some(b')') {
                return Err(format!("missing ')' after {ident}(...)"));
            }
            self.pos += 1;
            return match ident.as_str() {
                "abs" if args.len() == 1 => Ok(args[0].abs()),
                "sqrt" if args.len() == 1 => Ok(args[0].sqrt()),
                "floor" if args.len() == 1 => Ok(args[0].floor()),
                "ceil" if args.len() == 1 => Ok(args[0].ceil()),
                "round" if args.len() == 1 => Ok(args[0].round()),
                "round" if args.len() == 2 => {
                    let f = 10f64.powf(args[1].round());
                    Ok((args[0] * f).round() / f)
                }
                "pow" if args.len() == 2 => Ok(args[0].powf(args[1])),
                "min" if !args.is_empty() => Ok(args.into_iter().fold(f64::INFINITY, f64::min)),
                "max" if !args.is_empty() => Ok(args.into_iter().fold(f64::NEG_INFINITY, f64::max)),
                "sum" => Ok(args.into_iter().sum()),
                _ => Err(format!("unsupported function '{ident}' with {} args", args.len())),
            };
        }
        // Number literal (optional leading '$', optional trailing '%' -> /100)
        if ch == b'$' {
            self.pos += 1;
        }
        let start = self.pos;
        let mut has_digit = false;
        while self.pos < self.bytes.len() {
            let c = self.bytes[self.pos];
            if c.is_ascii_digit() {
                has_digit = true;
                self.pos += 1;
            } else if c == b'.' || c == b'_' {
                self.pos += 1;
            } else if (c == b'e' || c == b'E') && has_digit {
                self.pos += 1;
                if self.pos < self.bytes.len() && (self.bytes[self.pos] == b'+' || self.bytes[self.pos] == b'-') {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
        if !has_digit {
            return Err(format!("expected number at pos {}", self.pos));
        }
        let num_s = std::str::from_utf8(&self.bytes[start..self.pos])
            .unwrap_or("")
            .replace('_', "");
        let mut val: f64 = num_s.parse().map_err(|_| format!("bad number '{num_s}'"))?;
        // Check postfix `%` only if NOT followed by digit/space+digit (or treat `15%` directly as `0.15`)
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'%' {
            let next_is_num = self
                .bytes
                .get(self.pos + 1)
                .map(|c| c.is_ascii_digit())
                .unwrap_or(false);
            if !next_is_num {
                self.pos += 1;
                val /= 100.0;
            }
        }
        Ok(val)
    }
}

pub fn eval_calc(expr: &str) -> Result<f64, String> {
    let cleaned = expr.trim().replace('×', "*").replace('÷', "/").replace('−', "-");
    let mut p = ExprParser::new(&cleaned);
    let v = p.parse_expr()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing syntax near '{}'", &cleaned[p.pos..]));
    }
    if !v.is_finite() {
        return Err("non-finite result".to_string());
    }
    Ok(v)
}

fn split_args(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    let mut in_q: Option<char> = None;
    for ch in s.chars() {
        if let Some(q) = in_q {
            if ch == q {
                in_q = None;
            }
            cur.push(ch);
        } else {
            match ch {
                '"' | '\'' => {
                    in_q = Some(ch);
                    cur.push(ch);
                }
                '(' | '[' => {
                    depth += 1;
                    cur.push(ch);
                }
                ')' | ']' => {
                    depth -= 1;
                    cur.push(ch);
                }
                ',' if depth == 0 => {
                    out.push(cur.trim().to_string());
                    cur.clear();
                }
                _ => cur.push(ch),
            }
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// Evaluate a single tool call string like `calc(120 * 1.15 + 35)` or `bdays("2026-03-01", "2026-03-15")`.
pub fn eval_tool_call(raw: &str) -> Result<String, String> {
    let s = raw.trim().trim_end_matches(';').trim();
    let open = s.find('(');
    let close = s.rfind(')');
    if let (Some(o), Some(c)) = (open, close) {
        if c > o {
            let fname = s[..o].trim().to_ascii_lowercase();
            let inner = s[o + 1..c].trim();
            match fname.as_str() {
                "calc" | "eval" | "math" => {
                    let v = eval_calc(inner)?;
                    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e15 {
                        return Ok(format!("{:.0}", v.round()));
                    }
                    return Ok(format!("{:.6}", v).trim_end_matches('0').trim_end_matches('.').to_string());
                }
                "weekday" => {
                    let d = parse_iso_date(inner)?;
                    return Ok(fmt_iso_date(d));
                }
                "days_between" => {
                    let args = split_args(inner);
                    if args.len() != 2 {
                        return Err("days_between expects (d1, d2)".to_string());
                    }
                    let d1 = parse_iso_date(&args[0])?;
                    let d2 = parse_iso_date(&args[1])?;
                    return Ok(format!("{} days", d2 - d1));
                }
                "add_days" => {
                    let args = split_args(inner);
                    if args.len() != 2 {
                        return Err("add_days expects (date, n)".to_string());
                    }
                    let d = parse_iso_date(&args[0])?;
                    let n = eval_calc(&args[1])?.round() as i64;
                    return Ok(fmt_iso_date(d + n));
                }
                "bdays" => {
                    let args = split_args(inner);
                    if args.len() < 2 {
                        return Err("bdays expects (start_date, end_date, [holidays...])".to_string());
                    }
                    let d1 = parse_iso_date(&args[0])?;
                    let d2 = parse_iso_date(&args[1])?;
                    let mut hols = Vec::new();
                    for a in &args[2..] {
                        for tok in a.trim_matches(|c| c == '[' || c == ']').split(',') {
                            let t = tok.trim();
                            if !t.is_empty() {
                                hols.push(parse_iso_date(t)?);
                            }
                        }
                    }
                    let (lo, hi, sign) = if d2 >= d1 { (d1, d2, 1i64) } else { (d2, d1, -1i64) };
                    let mut cnt = 0i64;
                    for day in lo..hi {
                        if weekday_index(day) < 5 && !hols.contains(&day) {
                            cnt += 1;
                        }
                    }
                    return Ok(format!("{} business days", cnt * sign));
                }
                "add_bdays" => {
                    let args = split_args(inner);
                    if args.len() < 2 {
                        return Err("add_bdays expects (date, n, [holidays...])".to_string());
                    }
                    let mut cur = parse_iso_date(&args[0])?;
                    let n = eval_calc(&args[1])?.round() as i64;
                    let mut hols = Vec::new();
                    for a in &args[2..] {
                        for tok in a.trim_matches(|c| c == '[' || c == ']').split(',') {
                            let t = tok.trim();
                            if !t.is_empty() {
                                hols.push(parse_iso_date(t)?);
                            }
                        }
                    }
                    let step = if n >= 0 { 1 } else { -1 };
                    let mut left = n.abs();
                    while left > 0 {
                        cur += step;
                        if weekday_index(cur) < 5 && !hols.contains(&cur) {
                            left -= 1;
                        }
                    }
                    return Ok(fmt_iso_date(cur));
                }
                "tz_diff_min" => {
                    let args = split_args(inner);
                    if args.len() != 4 {
                        return Err("tz_diff_min expects (ts1, off1_hours, ts2, off2_hours)".to_string());
                    }
                    let m1 = parse_iso_datetime_minutes(&args[0])?;
                    let o1 = (eval_calc(&args[1])? * 60.0).round() as i64;
                    let m2 = parse_iso_datetime_minutes(&args[2])?;
                    let o2 = (eval_calc(&args[3])? * 60.0).round() as i64;
                    let diff = (m2 - o2) - (m1 - o1);
                    return Ok(format!("{diff} min ({:.2} hours)", (diff as f64) / 60.0));
                }
                "merge_minutes" => {
                    let args = split_args(inner);
                    let mut ivs: Vec<(i64, i64)> = Vec::new();
                    for a in args {
                        let c = a.trim().trim_matches(|ch| ch == '"' || ch == '\'' || ch == '`');
                        let parts: Vec<&str> = c.split(['-', '–']).collect();
                        if parts.len() != 2 {
                            return Err(format!("bad interval '{c}' (expected HH:MM-HH:MM)"));
                        }
                        let p_hm = |t: &str| -> Result<i64, String> {
                            let v: Vec<&str> = t.trim().split(':').collect();
                            if v.len() != 2 {
                                return Err(format!("bad HH:MM '{t}'"));
                            }
                            let hh: i64 = v[0].parse().map_err(|_| format!("bad hour '{t}'"))?;
                            let mm: i64 = v[1].parse().map_err(|_| format!("bad min '{t}'"))?;
                            Ok(hh * 60 + mm)
                        };
                        let s0 = p_hm(parts[0])?;
                        let e0 = p_hm(parts[1])?;
                        if e0 > s0 {
                            ivs.push((s0, e0));
                        }
                    }
                    ivs.sort_by_key(|x| x.0);
                    let mut merged: Vec<(i64, i64)> = Vec::new();
                    for (s0, e0) in ivs {
                        if let Some(last) = merged.last_mut() {
                            if s0 <= last.1 {
                                last.1 = last.1.max(e0);
                                continue;
                            }
                        }
                        merged.push((s0, e0));
                    }
                    let total: i64 = merged.iter().map(|(a, b)| b - a).sum();
                    return Ok(format!("{total} min"));
                }
                "comb" => {
                    let args = split_args(inner);
                    if args.len() != 2 {
                        return Err("comb expects (n, k)".to_string());
                    }
                    let n = eval_calc(&args[0])?.round() as i64;
                    let k = eval_calc(&args[1])?.round() as i64;
                    if n < 0 || k < 0 || k > n || n > 1000 {
                        return Err(format!("invalid comb({n}, {k})"));
                    }
                    let kk = k.min(n - k) as u64;
                    let mut res = 1.0f64;
                    for i in 1..=kk {
                        res = res * ((n as u64 - kk + i) as f64) / (i as f64);
                    }
                    return Ok(format!("{:.0}", res.round()));
                }
                "perm" => {
                    let args = split_args(inner);
                    if args.len() != 2 {
                        return Err("perm expects (n, k)".to_string());
                    }
                    let n = eval_calc(&args[0])?.round() as i64;
                    let k = eval_calc(&args[1])?.round() as i64;
                    if n < 0 || k < 0 || k > n || n > 170 {
                        return Err(format!("invalid perm({n}, {k})"));
                    }
                    let mut res = 1.0f64;
                    for i in 0..k {
                        res *= (n - i) as f64;
                    }
                    return Ok(format!("{:.0}", res.round()));
                }
                "bayes" => {
                    let args = split_args(inner);
                    if args.len() != 3 {
                        return Err("bayes expects (p_h, p_e_given_h, p_e_given_not_h)".to_string());
                    }
                    let ph = eval_calc(&args[0])?;
                    let peh = eval_calc(&args[1])?;
                    let penh = eval_calc(&args[2])?;
                    let num = ph * peh;
                    let den = num + (1.0 - ph) * penh;
                    if den.abs() < 1e-15 {
                        return Err("bayes denominator is zero".to_string());
                    }
                    let post = num / den;
                    return Ok(format!("{:.6} ({:.2}%)", post, post * 100.0));
                }
                "compound" => {
                    let args = split_args(inner);
                    if args.len() != 3 {
                        return Err("compound expects (principal, rate_pct, periods)".to_string());
                    }
                    let p = eval_calc(&args[0])?;
                    let r = eval_calc(&args[1])? / 100.0;
                    let n = eval_calc(&args[2])?;
                    let v = p * (1.0 + r).powf(n);
                    return Ok(format!("{:.4}", v));
                }
                "solve_linear" => {
                    let args = split_args(inner);
                    if args.len() != 3 {
                        return Err("solve_linear expects (a, b, c) for a*x + b = c".to_string());
                    }
                    let a = eval_calc(&args[0])?;
                    let b = eval_calc(&args[1])?;
                    let c = eval_calc(&args[2])?;
                    if a.abs() < 1e-15 {
                        return Err("solve_linear: a == 0".to_string());
                    }
                    let x = (c - b) / a;
                    return Ok(format!("{:.6}", x).trim_end_matches('0').trim_end_matches('.').to_string());
                }
                "stats" => {
                    let args = split_args(inner);
                    let mut vals = Vec::with_capacity(args.len());
                    for a in args {
                        vals.push(eval_calc(&a)?);
                    }
                    if vals.is_empty() {
                        return Err("stats expects at least 1 number".to_string());
                    }
                    vals.sort_by(|a, b| a.total_cmp(b));
                    let sum: f64 = vals.iter().sum();
                    let mean = sum / vals.len() as f64;
                    let med = if vals.len() % 2 == 1 {
                        vals[vals.len() / 2]
                    } else {
                        0.5 * (vals[vals.len() / 2 - 1] + vals[vals.len() / 2])
                    };
                    return Ok(format!(
                        "n={} sum={:.4} mean={:.4} median={:.4} min={:.4} max={:.4}",
                        vals.len(), sum, mean, med, vals[0], vals[vals.len() - 1]
                    ));
                }
                _ => {}
            }
        }
    }
    // Fallback: treat bare expression as `calc(...)`
    let v = eval_calc(s)?;
    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e15 {
        Ok(format!("{:.0}", v.round()))
    } else {
        Ok(format!("{:.6}", v).trim_end_matches('0').trim_end_matches('.').to_string())
    }
}

/// Automatically extract deterministic calendar/date & time-interval reference facts from arbitrary context text.
/// Zero hardcoded domain knowledge — strictly Gregorian calendar weekdays, day deltas, business-day counts, and interval unions!
pub fn precompute_context_facts(text: &str) -> Option<String> {
    let mut dates: Vec<(String, i64)> = Vec::new();
    let bytes = text.as_bytes();
    // 1. Scan ISO dates YYYY-MM-DD
    if bytes.len() >= 10 {
        let mut i = 0;
        while i + 10 <= bytes.len() {
            if bytes[i..i + 4].iter().all(|b| b.is_ascii_digit())
                && bytes[i + 4] == b'-'
                && bytes[i + 5..i + 7].iter().all(|b| b.is_ascii_digit())
                && bytes[i + 7] == b'-'
                && bytes[i + 8..i + 10].iter().all(|b| b.is_ascii_digit())
            {
                let ds = &text[i..i + 10];
                if let Ok(days) = parse_iso_date(ds) {
                    if !dates.iter().any(|(_, d)| *d == days) {
                        dates.push((ds.to_string(), days));
                    }
                }
                i += 10;
            } else {
                i += 1;
            }
        }
    }
    // 2. Scan natural dates like "March 2, 2026" or "Feb 29, 2024"
    const MONTHS: [(&str, u32); 24] = [
        ("january", 1), ("jan", 1), ("february", 2), ("feb", 2), ("march", 3), ("mar", 3),
        ("april", 4), ("apr", 4), ("may", 5), ("june", 6), ("jun", 6), ("july", 7), ("jul", 7),
        ("august", 8), ("aug", 8), ("september", 9), ("sep", 9), ("sept", 9),
        ("october", 10), ("oct", 10), ("november", 11), ("nov", 11), ("december", 12), ("dec", 12),
    ];
    let toks: Vec<&str> = text.split_whitespace().collect();
    for w in 0..toks.len().saturating_sub(2) {
        let m_tok = toks[w].trim_matches(|c: char| !c.is_ascii_alphanumeric()).to_ascii_lowercase();
        if let Some(&(_, m_num)) = MONTHS.iter().find(|&&(nm, _)| nm == m_tok) {
            let d_clean = toks[w + 1].trim_matches(|c: char| !c.is_ascii_digit());
            let y_clean = toks[w + 2].trim_matches(|c: char| !c.is_ascii_digit());
            if let (Ok(day), Ok(yr)) = (d_clean.parse::<u32>(), y_clean.parse::<i64>()) {
                if (1..=31).contains(&day) && (1900..=2100).contains(&yr) {
                    let days = days_from_civil(yr, m_num, day);
                    let iso = format!("{yr:04}-{m_num:02}-{day:02}");
                    if !dates.iter().any(|(_, d)| *d == days) {
                        dates.push((iso, days));
                    }
                }
            }
        }
    }

    // 3. Scan HH:MM-HH:MM intervals
    let mut ivs: Vec<(i64, i64)> = Vec::new();
    for tok in &toks {
        let c = tok.trim_matches(|ch: char| ch == ',' || ch == '.' || ch == ';' || ch == '(' || ch == ')' || ch == '"' || ch == '\'');
        if let Some(dash) = c.find(['-', '–']) {
            let (lhs, rhs) = (&c[..dash], &c[dash + c[dash..].chars().next().map(|x| x.len_utf8()).unwrap_or(1)..]);
            let p_hm = |s: &str| -> Option<i64> {
                let mut it = s.split(':');
                let hh: i64 = it.next()?.parse().ok()?;
                let mm: i64 = it.next()?.parse().ok()?;
                if it.next().is_none() && (0..=24).contains(&hh) && (0..=59).contains(&mm) {
                    Some(hh * 60 + mm)
                } else {
                    None
                }
            };
            if let (Some(a), Some(b)) = (p_hm(lhs), p_hm(rhs)) {
                if b > a {
                    ivs.push((a, b));
                }
            }
        }
    }

    if dates.is_empty() && ivs.len() < 2 {
        return None;
    }

    let mut lines = Vec::new();
    if !dates.is_empty() {
        let mut d_strs = Vec::new();
        for (iso, days) in dates.iter().take(6) {
            d_strs.push(format!("{iso}={}", weekday_name(*days)));
        }
        lines.push(format!("Calendar weekdays: {}", d_strs.join(", ")));
        if dates.len() >= 2 && dates.len() <= 5 {
            let mut spans = Vec::new();
            for p in 0..dates.len() - 1 {
                let (ref s1, d1) = dates[p];
                let (ref s2, d2) = dates[p + 1];
                let diff = d2 - d1;
                if diff.abs() <= 4000 {
                    let (lo, hi) = if d1 <= d2 { (d1, d2) } else { (d2, d1) };
                    let mut bdays = 0i64;
                    for day in lo..hi {
                        if weekday_index(day) < 5 {
                            bdays += 1;
                        }
                    }
                    spans.push(format!("{s1}->{s2}: {diff} cal days, {bdays} Mon-Fri weekdays"));
                }
            }
            if !spans.is_empty() {
                lines.push(format!("Date spans: {}", spans.join("; ")));
            }
        }
    }
    if ivs.len() >= 2 {
        ivs.sort_by_key(|x| x.0);
        let mut merged: Vec<(i64, i64)> = Vec::new();
        for (s0, e0) in ivs {
            if let Some(last) = merged.last_mut() {
                if s0 <= last.1 {
                    last.1 = last.1.max(e0);
                    continue;
                }
            }
            merged.push((s0, e0));
        }
        let total: i64 = merged.iter().map(|(a, b)| b - a).sum();
        lines.push(format!("Merged interval union duration: {total} min ({:.2} hours)", total as f64 / 60.0));
    }
    Some(lines.join("\n"))
}

/// Scan generated text for `TOOL: <call>` lines (including bullet/inline occurrences) and execute every unique call deterministically.
pub fn extract_and_run_tools(text: &str) -> Vec<(String, String)> {
    let mut results = Vec::new();
    let mut seen = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        let rest_opt = trimmed
            .strip_prefix("TOOL:")
            .or_else(|| trimmed.strip_prefix("tool:"))
            .or_else(|| trimmed.strip_prefix("- TOOL:"))
            .or_else(|| trimmed.strip_prefix("* TOOL:"))
            .or_else(|| trimmed.find("TOOL:").map(|pos| &trimmed[pos + 5..]));
        if let Some(rest) = rest_opt {
            let call = rest.trim().trim_matches(|c| c == '`' || c == '*' || c == '.').to_string();
            if call.is_empty() || seen.contains(&call) {
                continue;
            }
            seen.push(call.clone());
            let out = match eval_tool_call(&call) {
                Ok(v) => v,
                Err(e) => format!("ERROR: {e}"),
            };
            results.push((call, out));
        }
    }
    results
}

// ---------------------------------------------------------------------------
// Zero-Dependency HTTP/1.1 Tier-3 OpenAI-Compatible Escalation Client
// ---------------------------------------------------------------------------

/// Call an OpenAI-compatible `/v1/chat/completions` endpoint (Tier-3 remote/LAN escalation).
/// Uses native `std::net::TcpStream` for `http://` (zero external dependencies) and falls back
/// to `curl` only for `https://`.
pub fn call_tier3_chat(
    endpoint_url: &str,
    model: &str,
    api_key: Option<&str>,
    prompt: &str,
    max_tokens: usize,
) -> Result<String, String> {
    let full_url = if endpoint_url.ends_with("/chat/completions") {
        endpoint_url.to_string()
    } else {
        format!("{}/chat/completions", endpoint_url.trim_end_matches('/'))
    };
    let body = serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    })
    .to_string();

    let raw_json = if let Some(rest) = full_url.strip_prefix("http://") {
        let (host_port, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, "/v1/chat/completions"),
        };
        let addr = if host_port.contains(':') {
            host_port.to_string()
        } else {
            format!("{host_port}:80")
        };
        let mut stream = TcpStream::connect(&addr).map_err(|e| format!("tier3 connect {addr}: {e}"))?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(90)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
        let auth_hdr = api_key
            .filter(|k| !k.is_empty())
            .map(|k| format!("Authorization: Bearer {k}\r\n"))
            .unwrap_or_default();
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\n{auth_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(req.as_bytes()).map_err(|e| format!("tier3 write: {e}"))?;
        let mut resp_bytes = Vec::new();
        stream.read_to_end(&mut resp_bytes).map_err(|e| format!("tier3 read: {e}"))?;
        let resp_str = String::from_utf8_lossy(&resp_bytes);
        let Some(split_pos) = resp_str.find("\r\n\r\n") else {
            return Err("tier3 malformed HTTP response".to_string());
        };
        let hdrs = &resp_str[..split_pos].to_ascii_lowercase();
        let payload = &resp_str[split_pos + 4..];
        if hdrs.contains("transfer-encoding: chunked") {
            decode_chunked(payload)
        } else {
            payload.to_string()
        }
    } else {
        // HTTPS fallback via system `curl` (no TLS crate bloat in pure-Rust engine)
        let mut cmd = std::process::Command::new("curl");
        cmd.arg("-sS")
            .arg("--max-time")
            .arg("90")
            .arg("-H")
            .arg("Content-Type: application/json");
        if let Some(k) = api_key.filter(|k| !k.is_empty()) {
            cmd.arg("-H").arg(format!("Authorization: Bearer {k}"));
        }
        cmd.arg("-d").arg(&body).arg(&full_url);
        let out = cmd.output().map_err(|e| format!("tier3 curl exec: {e}"))?;
        if !out.status.success() {
            return Err(format!("tier3 curl failed: {}", String::from_utf8_lossy(&out.stderr)));
        }
        String::from_utf8_lossy(&out.stdout).to_string()
    };

    let val: serde_json::Value = serde_json::from_str(&raw_json)
        .map_err(|e| format!("tier3 json parse error: {e} (body: {})", &raw_json[..raw_json.len().min(200)]))?;
    let msg = val
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c0| c0.get("message"));
    let content = msg
        .and_then(|m| m.get("content"))
        .and_then(|s| s.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let reasoning = msg
        .and_then(|m| m.get("reasoning_content"))
        .and_then(|s| s.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    Ok(content.or(reasoning).unwrap_or("").to_string())
}

fn decode_chunked(s: &str) -> String {
    let mut out = String::new();
    let bytes = s.as_bytes();
    let mut pos = 0;
    while pos < bytes.len() {
        let Some(nl) = s[pos..].find("\r\n") else { break };
        let len_hex = s[pos..pos + nl].split(';').next().unwrap_or("").trim();
        let Ok(sz) = usize::from_str_radix(len_hex, 16) else { break };
        pos += nl + 2;
        if sz == 0 || pos + sz > bytes.len() {
            break;
        }
        out.push_str(&s[pos..pos + sz]);
        pos += sz + 2;
    }
    out
}

/// ReTool Safe Sandboxed Python Micro-Evaluator (Experiment #3).
/// Extracts fenced ```python ... ``` code blocks from System-2 reasoning and executes them
/// under a strict AST whitelist (math/datetime/fractions/decimal/statistics/itertools/re only;
/// zero filesystem, network, subprocess, or dunder escape) with a hard 1.5s wall-clock cap.
pub fn extract_and_run_retool_python(text: &str) -> Option<(String, String)> {
    let mut blocks: Vec<String> = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("```python") {
        let after = &rest[start + 9..];
        let after = after.strip_prefix('\r').unwrap_or(after);
        let after = after.strip_prefix('\n').unwrap_or(after);
        if let Some(end) = after.find("```") {
            let code = after[..end].trim();
            if !code.is_empty() && code.len() <= 3500 {
                blocks.push(code.to_string());
            }
            rest = &after[end + 3..];
        } else {
            break;
        }
    }
    if blocks.is_empty() {
        return None;
    }
    let code = blocks.last()?.clone();
    let py_bin = std::env::var("QUARTZ_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let runner = r#"
import ast, io, sys, contextlib, math, datetime, fractions, decimal, statistics, itertools, re
code = sys.stdin.read()
ALLOWED_MODS = {"math", "datetime", "fractions", "decimal", "statistics", "itertools", "re"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir", "breakpoint", "input", "memoryview"}
try:
    tree = ast.parse(code, mode="exec")
except SyntaxError as e:
    print(f"SyntaxError: {e}")
    sys.exit(0)
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        for a in node.names:
            if a.name.split(".")[0] not in ALLOWED_MODS:
                print(f"Blocked import: {a.name}")
                sys.exit(0)
    elif isinstance(node, ast.ImportFrom):
        if (node.module or "").split(".")[0] not in ALLOWED_MODS:
            print(f"Blocked import: {node.module}")
            sys.exit(0)
    elif isinstance(node, ast.Attribute):
        if node.attr.startswith("__"):
            print(f"Blocked attr: {node.attr}")
            sys.exit(0)
    elif isinstance(node, ast.Name):
        if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
            print(f"Blocked name: {node.id}")
            sys.exit(0)
def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] not in ALLOWED_MODS:
        raise ImportError(f"Module not allowed: {name}")
    return __import__(name, globals, locals, fromlist, level)
safe_builtins = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "divmod": divmod,
    "enumerate": enumerate, "filter": filter, "float": float, "frozenset": frozenset,
    "int": int, "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "pow": pow, "print": print, "range": range, "reversed": reversed,
    "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
    "zip": zip, "__import__": safe_import,
}
env = {
    "__builtins__": safe_builtins,
    "math": math, "datetime": datetime, "date": datetime.date, "timedelta": datetime.timedelta,
    "fractions": fractions, "Fraction": fractions.Fraction,
    "decimal": decimal, "Decimal": decimal.Decimal,
    "statistics": statistics, "itertools": itertools, "re": re,
}
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(tree, "<retool>", "exec"), env, env)
    out = buf.getvalue().strip()
    if not out:
        # Print last expression value if user didn't call print()
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            val = eval(compile(ast.Expression(tree.body[-1].value), "<retool>", "eval"), env, env)
            if val is not None:
                out = repr(val)
    print(out[:1200] if out else "(no output)")
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")
"#;
    let mut child = std::process::Command::new(&py_bin)
        .args(["-I", "-c", runner])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        let _ = stdin.write_all(code.as_bytes());
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(1500);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Some((code, "Error: Timeout (>1.5s)".to_string()));
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                return None;
            }
        }
    }
    let output = child.wait_with_output().ok()?;
    let out_str = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if out_str.is_empty() {
        return None;
    }
    Some((code, out_str))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calc_and_calendar_tools() {
        assert_eq!(eval_tool_call("calc((100 * 22 + 50 * 18) * 0.9 * 1.1 + 50)").unwrap(), "3119");
        assert_eq!(eval_tool_call("calc(round(1000 * 15% + 2.345, 2))").unwrap(), "152.35");
        assert_eq!(eval_tool_call("weekday(2024-02-29)").unwrap(), "2024-02-29 (Thursday)");
        assert_eq!(eval_tool_call("days_between(2024-02-26, 2024-03-02)").unwrap(), "5 days");
        assert_eq!(
            eval_tool_call("bdays(2026-03-02, 2026-03-09, 2026-03-04)").unwrap(),
            "4 business days"
        );
        assert_eq!(
            eval_tool_call("add_bdays(2026-03-06, 2)").unwrap(),
            "2026-03-10 (Tuesday)"
        );
        assert_eq!(
            eval_tool_call("tz_diff_min(\"2026-03-10 14:00\", -4, \"2026-03-10 19:30\", 0)").unwrap(),
            "90 min (1.50 hours)"
        );
        assert_eq!(
            eval_tool_call("merge_minutes(\"09:00-09:30\", \"09:20-09:50\", \"11:00-11:15\")").unwrap(),
            "65 min"
        );
        let hits = extract_and_run_tools("Step 1:\nTOOL: calc(2 + 2 * 5)\n- TOOL: weekday(2026-07-04)\n");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].1, "12");
        assert_eq!(hits[1].1, "2026-07-04 (Saturday)");
        assert_eq!(eval_tool_call("comb(10, 3)").unwrap(), "120");
        assert_eq!(eval_tool_call("perm(5, 3)").unwrap(), "60");
        assert!(eval_tool_call("bayes(0.01, 0.99, 0.05)").unwrap().starts_with("0.166667"));
        assert_eq!(eval_tool_call("compound(1000, 10, 2)").unwrap(), "1210.0000");
        assert_eq!(eval_tool_call("solve_linear(3, -6, 15)").unwrap(), "7");
        assert!(eval_tool_call("stats(10, 20, 30, 40)").unwrap().contains("mean=25.0000"));
        let facts = precompute_context_facts(
            "Meeting scheduled from 2026-03-02 to March 9, 2026. Slots: 09:00-09:30 and 09:20-10:00.",
        )
        .unwrap();
        assert!(facts.contains("2026-03-02=Monday"));
        assert!(facts.contains("7 cal days, 5 Mon-Fri weekdays"));
        assert!(facts.contains("60 min"));
        let py_res = extract_and_run_retool_python(
            "Let's check:\n```python\nfrom datetime import date\nprint((date(2026, 3, 9) - date(2026, 3, 2)).days)\n```\n",
        )
        .unwrap();
        assert_eq!(py_res.1, "7");
        let blocked = extract_and_run_retool_python("```python\nimport os\nprint(os.listdir('.'))\n```").unwrap();
        assert!(blocked.1.contains("Blocked import"));
    }
}
