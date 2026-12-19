use malleus_model::config::Config;
use std::path::Path;

#[test]
#[ignore = "reads the user's verified real Muse checkpoint"]
fn real_checkpoint_has_the_expected_text_geometry() {
    let source =
        std::env::var("MALLEUS_MUSE_SOURCE").unwrap_or_else(|_| "/home/habs/models/muse-glimmer-1.5-30b/bf16".into());
    let c = Config::from_hf(Path::new(&source)).unwrap();
    let m = c.muse.unwrap();
    assert_eq!(
        (c.hidden, c.n_layers, c.n_heads, c.n_kv, c.head_dim),
        (6656, 52, 32, 2, 128)
    );
    assert_eq!(c.full_attn.iter().filter(|v| **v).count(), 13);
    assert_eq!(m.rope_layers.iter().filter(|v| **v).count(), 39);
    for i in 0..52 {
        assert_eq!(c.full_attn[i], i % 4 == 3);
        assert_eq!(m.rope_layers[i], i % 4 != 3);
    }
    assert_eq!(m.sliding_window, 2048);
    assert_eq!(m.post_norm_eps, 1e-8);
}
