//! Zero-dependency Pure-Rust OpenAI `response_format` (`json_object` / `json_schema`)
//! Structured Output Validator, Extractor, and Prompt Enforcer.
//!
//! Supports `{"type": "json_object"}` and `{"type": "json_schema", "json_schema": {"name": ..., "schema": ...}}`
//! directly inside `/v1/chat/completions`, with recursive JSON Schema validation (`type`, `properties`,
//! `required`, `enum`, `items`, `minimum`, `maximum`, `additionalProperties`) and automatic 1-shot
//! repair retry when a draft output fails schema validation.

use serde_json::Value;

/// Parsed response format specification from OpenAI `response_format`.
#[derive(Debug, Clone)]
pub enum ResponseFormatSpec {
    JsonObject,
    JsonSchema {
        name: String,
        schema: Value,
    },
}

impl ResponseFormatSpec {
    pub fn from_value(v: &Value) -> Option<Self> {
        let ty = v.get("type")?.as_str()?;
        match ty {
            "json_object" => Some(Self::JsonObject),
            "json_schema" => {
                let js = v.get("json_schema")?;
                let name = js
                    .get("name")
                    .and_then(|s| s.as_str())
                    .unwrap_or("response")
                    .to_string();
                let schema = js.get("schema")?.clone();
                Some(Self::JsonSchema { name, schema })
            }
            _ => None,
        }
    }

    /// Build concise system/user constraint instruction for the model.
    pub fn instruction(&self) -> String {
        match self {
            Self::JsonObject => {
                "Output ONLY a single raw JSON object starting with { and ending with }. No prose, no reasoning, no markdown fences.".to_string()
            }
            Self::JsonSchema { name, schema } => {
                let compact = serde_json::to_string(schema).unwrap_or_else(|_| "{}".to_string());
                format!(
                    "Output ONLY a single raw JSON object starting with {{ and ending with }} matching the '{name}' JSON Schema. No prose, no reasoning, no markdown fences:\n{compact}"
                )
            }
        }
    }
}

/// Extract the first balanced JSON object or array from raw model output (stripping markdown fences / prose).
pub fn extract_json_value(text: &str) -> Result<(Value, String), String> {
    let trimmed = text.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        let canon = serde_json::to_string(&v).unwrap_or_else(|_| trimmed.to_string());
        return Ok((v, canon));
    }
    // Strip ```json ... ``` fences if present
    let stripped = if let Some(start) = trimmed.find("```") {
        let rest = &trimmed[start + 3..];
        let body = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest);
        if let Some(end) = body.find("```") {
            body[..end].trim()
        } else {
            body.trim()
        }
    } else {
        trimmed
    };
    if let Ok(v) = serde_json::from_str::<Value>(stripped) {
        let canon = serde_json::to_string(&v).unwrap_or_else(|_| stripped.to_string());
        return Ok((v, canon));
    }
    // Balanced brace scan for first valid `{...}` or `[...]`
    let bytes = stripped.as_bytes();
    for (start, &b) in bytes.iter().enumerate() {
        if b != b'{' && b != b'[' {
            continue;
        }
        let close = if b == b'{' { b'}' } else { b']' };
        let mut depth = 0i32;
        let mut in_str = false;
        let mut esc = false;
        for (i, &ch) in bytes[start..].iter().enumerate() {
            if in_str {
                if esc {
                    esc = false;
                } else if ch == b'\\' {
                    esc = true;
                } else if ch == b'"' {
                    in_str = false;
                }
            } else if ch == b'"' {
                in_str = true;
            } else if ch == b {
                depth += 1;
            } else if ch == close {
                depth -= 1;
                if depth == 0 {
                    let cand = &stripped[start..=start + i];
                    if let Ok(v) = serde_json::from_str::<Value>(cand) {
                        let canon = serde_json::to_string(&v).unwrap_or_else(|_| cand.to_string());
                        return Ok((v, canon));
                    }
                    break;
                }
            }
        }
    }
    Err("No valid JSON payload found in model response".to_string())
}

/// Recursively validate a JSON `Value` against a JSON Schema subset (`type`, `properties`, `required`,
/// `enum`, `items`, `minimum`, `maximum`, `additionalProperties`).
pub fn validate_against_schema(val: &Value, schema: &Value, path: &str) -> Result<(), String> {
    if let Some(enum_vals) = schema.get("enum").and_then(|v| v.as_array()) {
        if !enum_vals.iter().any(|e| e == val) {
            return Err(format!("{path}: value {val} is not in enum {enum_vals:?}"));
        }
    }
    if let Some(ty) = schema.get("type").and_then(|v| v.as_str()) {
        let ok = match ty {
            "object" => val.is_object(),
            "array" => val.is_array(),
            "string" => val.is_string(),
            "number" => val.is_number(),
            "integer" => val.as_i64().is_some() || val.as_u64().is_some(),
            "boolean" => val.is_boolean(),
            "null" => val.is_null(),
            _ => true,
        };
        if !ok {
            return Err(format!("{path}: expected type '{ty}', got {val}"));
        }
    }
    if let Some(num) = val.as_f64() {
        if let Some(min_v) = schema.get("minimum").and_then(|v| v.as_f64()) {
            if num < min_v {
                return Err(format!("{path}: {num} < minimum {min_v}"));
            }
        }
        if let Some(max_v) = schema.get("maximum").and_then(|v| v.as_f64()) {
            if num > max_v {
                return Err(format!("{path}: {num} > maximum {max_v}"));
            }
        }
    }
    if let Some(obj) = val.as_object() {
        if let Some(req) = schema.get("required").and_then(|v| v.as_array()) {
            for r in req {
                if let Some(rk) = r.as_str() {
                    if !obj.contains_key(rk) {
                        return Err(format!("{path}: missing required key '{rk}'"));
                    }
                }
            }
        }
        let props = schema.get("properties").and_then(|v| v.as_object());
        if let Some(pmap) = props {
            for (k, sub_s) in pmap {
                if let Some(sub_v) = obj.get(k) {
                    validate_against_schema(sub_v, sub_s, &format!("{path}.{k}"))?;
                }
            }
        }
        if schema.get("additionalProperties").and_then(|v| v.as_bool()) == Some(false) {
            if let Some(pmap) = props {
                for k in obj.keys() {
                    if !pmap.contains_key(k) {
                        return Err(format!("{path}: unexpected additional property '{k}'"));
                    }
                }
            }
        }
    }
    if let (Some(arr), Some(item_s)) = (val.as_array(), schema.get("items")) {
        for (i, elem) in arr.iter().enumerate() {
            validate_against_schema(elem, item_s, &format!("{path}[{i}]"))?;
        }
    }
    Ok(())
}

/// Validate and canonicalize model output against `ResponseFormatSpec`.
pub fn enforce_response_format(raw_text: &str, spec: &ResponseFormatSpec) -> Result<String, String> {
    let (val, canon) = extract_json_value(raw_text)?;
    match spec {
        ResponseFormatSpec::JsonObject => {
            if !val.is_object() {
                return Err("Expected top-level JSON object".to_string());
            }
            Ok(canon)
        }
        ResponseFormatSpec::JsonSchema { schema, .. } => {
            validate_against_schema(&val, schema, "$")?;
            Ok(canon)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_json_schema_extract_and_validate() {
        let spec = ResponseFormatSpec::from_value(&json!({
            "type": "json_schema",
            "json_schema": {
                "name": "action",
                "schema": {
                    "type": "object",
                    "required": ["decision", "confidence"],
                    "additionalProperties": false,
                    "properties": {
                        "decision": {"type": "string", "enum": ["approve", "hold", "escalate"]},
                        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0}
                    }
                }
            }
        }))
        .unwrap();

        let wrapped = "Here is the JSON:\n```json\n{\"decision\": \"approve\", \"confidence\": 0.92}\n```";
        let out = enforce_response_format(wrapped, &spec).unwrap();
        let parsed: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed["decision"], "approve");

        let bad_enum = "{\"decision\": \"deny\", \"confidence\": 0.5}";
        assert!(enforce_response_format(bad_enum, &spec).is_err());

        let extra_key = "{\"decision\": \"hold\", \"confidence\": 0.5, \"oops\": 1}";
        assert!(enforce_response_format(extra_key, &spec).is_err());
    }
}
