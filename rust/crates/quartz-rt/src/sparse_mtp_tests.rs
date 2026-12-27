use super::*;
use quartz_kernels::ReferenceCpuBackend;
use serde_json::json;

// A one-layer FP32 model with two independent draft heads. Fixed weights make
// the verifier sensitive to the contents of the four-token attention window.
fn tiny_model() -> Result<MappedModel> {
    let mut bytes = vec![0u8; 8192];
    let mut tensors = Vec::new();
    let mut seed = 1u32;
    let mut weight = |name: &str, shape: &[usize]| {
        let offset = bytes.len();
        for _ in 0..shape.iter().product::<usize>() {
            let value = if shape.len() == 1 {
                1.0
            } else {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) / 4294967296.0
            };
            bytes.extend(value.to_le_bytes());
        }
        tensors.push(json!({"name": format!("{name}.weight"), "dtype": "fp32",
            "shape": shape, "offset": offset, "byte_len": bytes.len() - offset}));
    };
    weight("backbone.language_model.embed_tokens", &[8, 8]);
    weight("backbone.language_model.norm", &[8]);
    weight("lm_head", &[8, 8]);
    let layer = "backbone.language_model.layers.0";
    for norm in [
        "input_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ] {
        weight(&format!("{layer}.{norm}"), &[8]);
    }
    for proj in [
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.o",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
    ] {
        weight(&format!("{layer}.{proj}_proj"), &[8, 8]);
    }
    for i in 0..2 {
        for norm in ["h", "e", "mlp", "final"] {
            weight(&format!("mtp.heads.{i}.{norm}_norm"), &[8]);
        }
        weight(&format!("mtp.heads.{i}.fusion_proj"), &[8, 16]);
        for proj in ["gate", "up", "down"] {
            weight(&format!("mtp.heads.{i}.{proj}_proj"), &[8, 8]);
        }
    }
    let tokenizer = serde_json::to_vec(&json!({"version":"1.0",
        "model":{"type":"WordLevel","unk_token":"unknown",
        "vocab":{"unknown":0,"a":1,"b":2,"c":3,"d":4,"e":5,"f":6,"g":7}}}))?;
    let manifest = serde_json::to_vec(&json!({
        "format_version":1, "quant_mode":"fp32", "hidden_size":8, "intermediate_size":8,
        "vocab_size":8, "ple_hidden_size":0, "ple_vocab_size":0, "num_layers":1,
        "sliding_window":4, "num_attention_heads":1, "num_key_value_heads":1,
        "num_kv_shared_layers":0, "use_double_wide_mlp":false, "rms_norm_eps":1e-6,
        "layer_types":["sliding_attention"], "layer_head_dims":[8], "layer_kv_heads":[1],
        "kv_sharing_modes":[null], "rope_sliding_theta":10000.0, "rope_full_theta":10000.0,
        "rope_full_partial_rotary_factor":0.25, "num_ponder_tokens":0,
        "head_layers_evidence":0, "head_layers_cross_field":0, "head_num_heads":1,
        "head_dtype":"fp32", "tokenizer_offset":bytes.len(), "tokenizer_byte_len":tokenizer.len(),
        "special_tokens":{"bos_token_id":1,"pad_token_id":0,"eos_token_id":7,
            "boi_token_id":0,"eoi_token_id":0,"image_token_id":0,"boa_token_id":0,
            "eoa_token_id":0,"audio_token_id":0},
        "quartz":{"mtp_num_steps":2,"max_loops":1}, "tensors":tensors
    }))?;
    assert!(16 + manifest.len() <= 8192);
    bytes[..8].copy_from_slice(quartz_format::QUARTZ_MAGIC);
    bytes[8..16].copy_from_slice(&(manifest.len() as u64).to_le_bytes());
    bytes[16..16 + manifest.len()].copy_from_slice(&manifest);
    bytes.extend(tokenizer);
    let path = std::env::temp_dir().join(format!("quartz-mtp-{}.qmodel", std::process::id()));
    use std::io::Write;
    std::fs::File::create_new(&path)?.write_all(&bytes)?;
    let model = MappedModel::open(&path);
    std::fs::remove_file(path)?;
    model
}

#[test]
fn sparse_mtp_matches_greedy_past_window() -> Result<()> {
    let engine = QuartzEngine::new(tiny_model()?, Arc::new(ReferenceCpuBackend), None)?;
    // Mounted contexts above 4096 tokens take the sparse path on CPU.
    let mut ctx = PagedContext::new("long".into(), 8, &[], 1, 8, 6);
    let mut embed = [0.; 8];
    engine.model.gather_row_f32(
        "backbone.language_model.embed_tokens.weight",
        1,
        8f32.sqrt(),
        &mut embed,
    )?;
    run_sparse_query_with_loops_pinned(
        engine.backend.as_ref(),
        &engine.model,
        &mut ctx,
        true,
        &engine.contexts.decode_lru,
        &vec![1; 4097],
        &embed.repeat(4097),
        1,
        16,
        0.02,
        &[],
    )?;
    engine.contexts.insert(ctx);
    let mut req: ChatCompletionRequest = serde_json::from_value(json!({
        "context_id":"long", "messages":[{"role":"user","content":"a"}],
        "temperature":0.0, "max_tokens":24, "use_mtp":false
    }))?;
    let greedy = engine.chat_complete(&req)?;
    req.use_mtp = true;
    let speculative = engine.chat_complete(&req)?;
    assert_eq!(greedy.token_ids.len(), req.max_tokens);
    assert_eq!(speculative.token_ids, greedy.token_ids);
    assert!(speculative.mtp_draft_accepted > 0);
    assert!(speculative.mtp_draft_accepted < 2 * speculative.verify_steps);
    Ok(())
}
