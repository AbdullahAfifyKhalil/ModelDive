    use super::*;

    fn lm() -> Facts {
        Facts { kind: Some(ModelKind::TextGeneration), layers: 28, width: 1536, heads: 12, kv_heads: 2, head_dim: 128, ff: 8960, vocab: 151936, context: 32768, rope: true, rope_theta: 1e6, rms: true, gated: true, act: "SwiGLU".into(), ..Default::default() }
    }

    #[test]
    fn lessons_follow_the_kind() {
        let titles = |f: &Facts| lessons(f).iter().map(|l| l.title).collect::<Vec<_>>();
        let t = titles(&lm());
        assert!(t.contains(&L_TOKENS) && t.contains(&L_FFN) && !t.contains(&L_QUANT));
        let mut moe = lm();
        moe.experts = 64;
        moe.experts_used = 8;
        moe.quant = Some(("Q4_K".into(), 4.5));
        let t = titles(&moe);
        assert!(t.contains(&L_MOE) && t.contains(&L_QUANT) && !t.contains(&L_FFN));
        let cnn = Facts { kind: Some(ModelKind::Network(Family::Convolutional)), family: Some(Family::Convolutional), convs: 2, ..Default::default() };
        assert!(titles(&cnn).contains(&L_CONV));
        let rnn = Facts { kind: Some(ModelKind::Network(Family::Recurrent)), family: Some(Family::Recurrent), recurrent: vec!["LSTM".into()], ..Default::default() };
        assert!(titles(&rnn).contains(&L_RNN));
    }

    #[test]
    fn narration_quotes_real_numbers() {
        let all: String = lessons(&lm()).iter().flat_map(|l| l.scenes.iter().map(|s| s.text.clone())).collect::<Vec<_>>().join(" ");
        assert!(all.contains("28") && all.contains("128") && all.contains("151,936"), "{all}");
    }

    #[test]
    fn numbers_are_grouped_per_language() {
        assert_eq!(local_number("151,936", "en"), "151,936");
        assert_eq!(local_number("151,936", "de"), "151.936");
        assert_eq!(local_number("151,936", "fr"), "151\u{202F}936");
        assert_eq!(local_number("151,936", "fa"), "۱۵۱٬۹۳۶");
        assert_eq!(local_number("151,936", "ar"), "١٥١٬٩٣٦");
        assert_eq!(local_number("151,936", "bn"), "১৫১,৯৩৬");
        assert_eq!(local_number("151,936", "hi"), "151,936");
    }

    #[test]
    fn counts_numbered_blocks() {
        let names = ["model.layers.0.mlp", "model.layers.27.mlp", "encoder.layers.5.x"];
        assert_eq!(count_blocks(&names, "model."), 28);
        assert_eq!(count_blocks(&names, "encoder"), 6);
    }
