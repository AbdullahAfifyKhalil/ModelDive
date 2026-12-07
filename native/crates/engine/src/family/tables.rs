//! The lookup tables behind the registry, kept compact: one line per family, names separated by
//! spaces. Written from the transformers, diffusers, llama.cpp and Hub vocabularies.

use modeldive_core::Json;

/// transformers `model_type` → family.
const MODEL_TYPES: &str = "\
causal-lm: llama mistral qwen qwen2 qwen3 gemma gemma2 gemma3_text gemma3n_text phi phi3 gpt2 gpt_neo gpt_neox gpt_neox_japanese gptj gpt_bigcode codegen opt bloom falcon mpt starcoder2 stablelm persimmon olmo olmo2 olmo3 cohere cohere2 internlm internlm2 internlm3 baichuan chatglm glm glm4 exaone exaone4 granite nemotron minicpm minicpm3 aquila xverse orion ernie4_5 hunyuan_v1_dense smollm3 helium biogpt ctrl transfo-xl xglm reformer openai-gpt open-llama cpmant seed_oss apertus arcee doge bitnet diffllama mobilellm deci yi skywork telechat codeshell plamo plamo2 gpt_sw3 mimo ling megatron-gpt2 stablelm_epoch axk1 axk2 beam chmv2 cwm diffusion_gemma diffusion_gemma_text exaone4_5 glmga gpt-sw3 hrm_text inkling_text jais2 kolibri1 mellum ministral ministral3 modernbert-decoder nanochat solar_open vaultgemma youtu apertus1p5_text dory inkling2_text inkling2_loop_text iquestcoder kolibri1_1 lara_mini sarvam_mla afm7 baichuan_m1 gear iquestloopcoder lille_130m nanbeige nemotron_nas openelm phi3small plamo3 prism_hadamard_qwen35 spark2_5 talkie telechat3 youtu_llm\n\
moe-lm: mixtral qwen2_moe qwen3_moe phimoe olmoe dbrx deepseek_v2 deepseek_v3 granitemoe granitemoeshared jetmoe arctic glm4_moe ernie4_5_moe hunyuan_v1_moe gpt_oss dots1 minimax qwen3_next llama4_text bailing_moe longcat_flash deepseek kimi_k2 grok aria_text step3 flex_olmo afmoe cohere2_moe deepseek_v32 deepseek_v4 exaone_moe glm4_moe_lite glm_moe_dsa hy_v3 hy_v4 kimi_k25 laguna mimo_v2_flash minimax_m2 mistral4 mistral_large4 mistral_large4_text step3p7 dots3_note_text sarvam_moe deepseek_v41 hunyuan klear longcat_flash_ngram phixtral\n\
hybrid-ssm: jamba zamba zamba2 bamba falcon_h1 granitemoehybrid nemotron_h recurrent_gemma lfm2 lfm2_moe hymba bailing_hybrid granite_swa granitemoe_swa jev kimi_linear lfm3 lfm3_vl olmo_hybrid zaya bailing_moe_linear bailing_moe_v3 kimi_k3\n\
mamba: mamba mamba2 falcon_mamba codestral_mamba\n\
rwkv: rwkv rwkv5 rwkv6 rwkv7\n\
xlstm: xlstm\n\
encoder: bert roberta xlm-roberta xlm-roberta-xl distilbert albert electra deberta deberta-v2 camembert flaubert xlm mpnet funnel longformer big_bird nystromformer yoso mra squeezebert mobilebert convbert ernie ernie_m roc_bert roformer canine luke splinter tapas megatron-bert ibert qdqbert nezha xmod data2vec-text modernbert neobert rembert xlnet fnet realm retribert bert-generation herbert phobert bertweet roberta-prelayernorm jina_bert eurobert ettin flint openai_privacy_filter ultrabert\n\
embedding: dpr nomic_bert new cohere_compass cohere_compass_text cohere_compass_vision colmodernvbert colpali colqwen2 embedding_gemma2 embedding_gemma2_text gte jina_embeddings_v3\n\
enc-dec: umt5 pegasus_x led bigbird_pegasus prophetnet xlm-prophetnet nllb-moe switch_transformers longt5 plbart mvp encoder-decoder t5gemma fsmt blt blt_global_transformer blt_local_decoder blt_local_encoder blt_patcher rag t5_gemma_module t5gemma2 t5gemma2_decoder t5gemma2_encoder t5gemma2_text\n\
translation: marian\n\
text2text: t5 mt5 bart mbart pegasus blenderbot blenderbot-small m2m_100 nllb\n\
vlm: llava llava_next llava_next_video llava_onevision video_llava vipllava qwen2_vl qwen2_5_vl qwen3_vl qwen3_vl_moe qwen2_5_omni qwen3_omni_moe idefics idefics2 idefics3 smolvlm paligemma gemma3 gemma3n mllama llama4 pixtral mistral3 internvl internvl_chat chameleon emu3 janus blip-2 blip instructblip instructblipvideo kosmos-2 kosmos-2.5 fuyu florence2 git aria aya_vision molmo phi4_multimodal phi3_v ovis2 got_ocr2 deepseek_vl deepseek_vl_hybrid deepseek_vl_v2 cohere2_vision glm4v glm4v_moe kimi_vl minicpmv perception_lm lfm2_vl bridgetower flava vilt visual_bert lxmert tvp vision-encoder-decoder llava_llama qwen_vl moondream1 moondream2 cogvlm evolla cosmos3_edge cosmos3_edge_text cosmos3_omni emu3_text_model ernie4_5_vl_moe ernie4_5_vl_moe_text fast_vlm gemma4 gemma4_assistant gemma4_text gemma4_unified gemma4_unified_assistant gemma4_unified_text glm46v glm4v_moe_text glm4v_text glm5_next glm5_next_text glm_image glm_image_text hunyuan_vl hunyuan_vl_text hyperclovax inkling_mm_model kosmos_2_5_text_model minicpmv4_6 minicpmv4_7 minimax_m3_vl minimax_m3_vl_text mllama_text_model modernvbert molmo2 molmo2_adapter molmo2_text muse_glimmer muse_glimmer_assistant muse_glimmer_text muse_spark muse_spark_text musicflamingo nemotron_h_omni neomme pix2struct_text_model qwen2_5_omni_text qwen2_5_omni_thinker qwen2_5_vl_text qwen2_vl_text qwen3_5 qwen3_5_moe qwen3_5_moe_text qwen3_5_text qwen3_omni_moe_text qwen3_omni_moe_thinker qwen3_vl_moe_text qwen3_vl_text qwen4_exp qwen4_exp_text shieldgemma2 step3p5 ultravbert video_llama_3 apertus1p5 dots3_note hy_v4_vl hy_v4_vl_text inkling2 inkling2_loop\n\
clip: clip siglip siglip2 chinese_clip align altclip groupvit x_clip metaclip_2 vision-text-dual-encoder clip_text_model siglip_text_model mobileclip eva_clip aimv2_text_model align_text_model align_vision_model altclip_text_model altclip_vision_model blip_text_model bridgetower_text_model bridgetower_vision_model chinese_clip_text_model chinese_clip_vision_model clipseg_text_model clipseg_vision_model flava_text_model groupvit_text_model groupvit_vision_model kosmos_2_text_model metaclip_2_text_model metaclip_2_vision_model owlv2_text_model owlv2_vision_model owlvit_text_model owlvit_vision_model siglip2_text_model tipsv2_text_model videoprism_text_model xclip xclip_text_model xclip_vision_model\n\
vision-encoder: vit deit beit dinov2 dinov2_with_registers dinov3_vit dinov3_convnext swin swinv2 vit_mae vit_msn data2vec-vision pvt pvt_v2 hiera ijepa vitdet vit_hybrid cvt levit mobilevit mobilevitv2 poolformer efficientformer swiftformer focalnet dinat nat imagegpt qwen2_5_vl_vision siglip_vision_model clip_vision_model aimv2 videomae vivit timesformer tvlt swin2sr superpoint superglue lightglue efficientloftr vjepa2 timm_wrapper aimv2_vision_model blip_2_qformer blip_2_vision_model blip_vision_model cosmos3_edge_vision ernie4_5_vl_moe_vision exaone4_5_vision flava_image_model flava_multimodal_model florence_vision gemma3n_vision gemma4_unified_vision gemma4_vision git_vision_model glm4v_moe_vision glm4v_vision glm5_next_vision glm_image_vision granite4_vision granite4_vision_text hgnet_v2 hunyuan_vl_vision hyperclovax_vision_v2 idefics2_perceiver idefics2_vision idefics3_vision idefics_perciever idefics_vision inkling_vision instructblip_qformer instructblip_vision_model instructblipvideo_qformer instructblipvideo_vision_model internvl_vision janus_vision_model kimi_k25_vision kosmos_2_5_vision_model kosmos_2_vision_model lfm3_vl_vision llama4_vision_model minicpmv4_6_vision minicpmv4_7_vision minimax_m3_vl_vision mlcd mlcd_vision_model mllama_vision_model molmo2_vision muse_glimmer_vision muse_spark_vision ovis2_vision pe_video pe_video_encoder perceiver phi4_multimodal_vision pix2struct_vision_model pixio qwen2_5_omni_vision_encoder qwen2_vl_vision qwen3_5_moe_vision qwen3_5_vision qwen3_omni_moe_vision_encoder qwen3_vl_moe_vision qwen3_vl_vision qwen4_exp_vision radio sapiens2 sapiens2_head siglip2_vision_model smolvlm_vision step3p5_vision timm_backbone tipsv2 tipsv2_vision_model video_llama_3_vision videoprism videoprism_vision_model dots3_note_vision_encoder hy_v4_vl_vision inkling2_vision\n\
cnn-vision: resnet regnet convnext convnextv2 efficientnet mobilenet_v1 mobilenet_v2 bit van textnet\n\
detection: detr deformable_detr conditional_detr table-transformer dab-detr rt_detr rt_detr_v2 d_fine yolos grounding-dino mm-grounding-dino owlvit owlv2 omdet-turbo vitpose vitpose_backbone deta lw_detr deimv2 lw_detr_vit rf_detr rf_detr_dinov2 rt_detr_resnet\n\
segmentation: segformer mask2former maskformer oneformer upernet sam sam2 sam_hq seggpt clipseg eomt sam2_video deepseek_ocr2_sam_vision_model edgetam edgetam_mask_decoder edgetam_prompt_encoder edgetam_video edgetam_video_mask_decoder edgetam_video_prompt_encoder edgetam_vision_model eomt_dinov3 maskformer-swin sam2_hiera_det_model sam2_mask_decoder sam2_prompt_encoder sam2_video_mask_decoder sam2_video_prompt_encoder sam2_vision_model sam3 sam3_detr_decoder sam3_detr_encoder sam3_geometry_encoder sam3_lite_text sam3_lite_text_detr_decoder sam3_lite_text_detr_encoder sam3_lite_text_geometry_encoder sam3_lite_text_mask_decoder sam3_lite_text_text_model sam3_mask_decoder sam3_tracker sam3_tracker_mask_decoder sam3_tracker_prompt_encoder sam3_tracker_video sam3_tracker_video_mask_decoder sam3_tracker_video_prompt_encoder sam3_video sam3_vision_model sam3_vit_model sam_hq_mask_decoder sam_hq_prompt_encoder sam_hq_vision_model sam_mask_decoder sam_prompt_encoder sam_vision_model unlimited_ocr_sam_vision_model videomt vitmatte\n\
depth: dpt depth_anything glpn zoedepth depth_pro prompt_depth_anything tipsv2_dpt\n\
document: layoutlm layoutlmv2 layoutlmv3 layoutxlm bros markuplm lilt udop donut-swin pix2struct nougat deepseek_ocr2 deepseek_ocr2_encoder deepseek_ocr2_text deepseek_ocr2_vision glm_ocr glm_ocr_text glm_ocr_vision got_ocr2_vision lighton_ocr mgp-str minicpm_ocr minicpm_ocr_vision paddleocr_vl paddleocr_vl_text paddleocr_vl_vision pp_chart2table pp_chart2table_vision pp_doclayout_v2 pp_doclayout_v3 pp_doclayout_v4 pp_formulanet pp_formulanet_text pp_formulanet_vision pp_lcnet pp_lcnet_v3 pp_lcnet_v4 pp_ocrv5_mobile_det pp_ocrv5_mobile_rec pp_ocrv5_server_det pp_ocrv5_server_rec pp_ocrv6_medium_det pp_ocrv6_small_det pp_ocrv6_small_rec pp_ocrv6_tiny_rec qianfan_ocr qianfan_ocr_vision slanet slanext slanext_vision trocr unlimited_ocr unlimited_ocr_text unlimited_ocr_vision unlimited_ocr_vision_encoder uvdoc uvdoc_backbone granite_docling granite_docling_text granite_docling_vision\n\
asr: whisper wav2vec2 wav2vec2-conformer wav2vec2-bert sew sew-d unispeech unispeech-sat data2vec-audio speech_to_text speech_to_text_2 mctct seamless_m4t seamless_m4t_v2 moonshine qwen2_audio granite_speech kyutai_speech_to_text parakeet_ctc parakeet_encoder voxtral speech-encoder-decoder audioflamingo3 audioflamingo3_encoder canary canary_decoder cohere_asr fun_asr_nano fun_asr_nano_encoder glmasr glmasr_encoder granite_speech5_ctc granite_speech5_encoder granite_speech_encoder granite_speech_plus granite_speech_plus_encoder lasr_ctc lasr_encoder moonshine_streaming moonshine_streaming_encoder moss_transcribe_diarize moss_transcribe_diarize_audio nemo_speechlm nemotron3_5_asr nemotron3_5_transcribe_asr_audio nemotron3_5_transcribe_audio nemotron3_5_transcribe_word_timestamp nemotron_asr_streaming nemotron_asr_streaming_encoder parakeet_rnnt parakeet_tdt qwen3_asr qwen3_asr_encoder voxtral_encoder voxtral_realtime voxtral_realtime_encoder voxtral_realtime_text omniasr omniasr_ctc\n\
audio-encoder: audio-spectrogram-transformer hubert wavlm clap ast beats clap_audio_model clap_text_model gemma3n_audio gemma4_audio gemma4_unified_audio inkling_audio muse_spark_audio nemotron3_diarization nemotron3_diarization_audio pe_audio pe_audio_encoder pe_audio_video pe_audio_video_encoder phi4_multimodal_audio qwen2_5_omni_audio_encoder qwen2_audio_encoder qwen3_omni_moe_audio_encoder dots3_note_audio_encoder omniasr_audio\n\
tts: speecht5 bark vits fastspeech2_conformer csm dia univnet kokoro clvp clvp_decoder clvp_encoder csm_depth_decoder_model dia_decoder dia_encoder fastspeech2_conformer_hifigan fastspeech2_conformer_with_hifigan gradium_phonon_tts pocket_tts pocket_tts_audio_tokenizer pocket_tts_audio_tokenizer_decoder pocket_tts_audio_tokenizer_encoder qwen2_5_omni_bigvgan qwen2_5_omni_dit qwen2_5_omni_talker qwen2_5_omni_token2wav qwen3_omni_moe_talker_code_predictor qwen3_omni_moe_talker_text speecht5_hifigan vibevoice vibevoice_acoustic_tokenizer vibevoice_acoustic_tokenizer_decoder vibevoice_acoustic_tokenizer_encoder vibevoice_asr vibevoice_diffusion wavtokenizer\n\
audio-gen: musicgen musicgen_melody encodec dac mimi pop2piano xcodec moshi higgs_audio_v2 higgs_audio_v2_tokenizer mimi_decoder mimi_encoder moshi_depth musicgen_decoder musicgen_melody_decoder neucodec xcodec2\n\
gnn: graphormer\n\
time-series: time_series_transformer informer autoformer patchtst patchtsmixer timesfm chronos timesfm2_5\n\
rl-policy: decision_transformer trajectory_transformer pi0 pi05\n\
bio: esm esmfold nucleotide_transformer evollamodel esmc esmfold2 cellgemma\n\
tabular: tabpfn\n\
vae: chameleon_vqgan emu3_vqgan flava_image_codebook glm_image_vqmodel janus_vqgan apertus1p5_vision_tokenizer\n\
";

fn table(text: &'static str) -> impl Iterator<Item = (&'static str, &'static str)> {
    text.lines().filter_map(|l| l.split_once(": ")).flat_map(|(fam, names)| names.split_whitespace().map(move |n| (n, fam)))
}

pub fn all_model_types() -> Vec<(&'static str, &'static str)> {
    table(MODEL_TYPES).collect()
}

pub fn model_type_family(mt: &str) -> Option<&'static str> {
    let mt = mt.to_lowercase();
    table(MODEL_TYPES).find(|(n, _)| *n == mt).map(|(_, f)| f)
}

/// From an `architectures` class name: the task head says the family when the type is unknown.
pub fn architecture_family(a: &str, config: &Json) -> Option<&'static str> {
    let has_vision = config.get("vision_config").is_some();
    let ends = |s: &str| a.ends_with(s);
    Some(if ends("ForCausalLM") || ends("LMHeadModel") {
        "causal-lm"
    } else if ends("ForConditionalGeneration") && has_vision {
        "vlm"
    } else if ends("ForSpeechSeq2Seq") || ends("ForCTC") {
        "asr"
    } else if ends("MTModel") {
        "translation"
    } else if ends("ForConditionalGeneration") && config.get("is_encoder_decoder").and_then(Json::as_bool) == Some(true) {
        "enc-dec"
    } else if ends("ForMaskedLM") || ends("ForTokenClassification") || ends("ForQuestionAnswering") || ends("ForMultipleChoice") {
        "encoder"
    } else if ends("ForSequenceClassification") && config.get("is_decoder").and_then(Json::as_bool) != Some(true) {
        "encoder"
    } else if ends("ForImageClassification") {
        "vision-encoder"
    } else if ends("ForObjectDetection") {
        "detection"
    } else if ends("ForSemanticSegmentation") || ends("ForUniversalSegmentation") || ends("ForInstanceSegmentation") || ends("ForMaskGeneration") {
        "segmentation"
    } else if ends("ForDepthEstimation") {
        "depth"
    } else if ends("ForAudioClassification") || ends("ForAudioFrameClassification") {
        "audio-encoder"
    } else if ends("ForTextToSpeech") || ends("ForTextToWaveform") {
        "tts"
    } else if ends("ForPrediction") || ends("ForForecasting") {
        "time-series"
    } else if ends("ForGraphClassification") {
        "gnn"
    } else {
        return None;
    })
}

/// A recognised diffusers class (pipeline or component) → family, or `None` if unknown.
///
/// Pipelines that genuinely belong to `diffusion-other` (Kandinsky 2/2.2/3, DeepFloyd IF,
/// DDPM/DDIM/PNDM/ScoreSdeVe/KarrasVe/RePaint/ConsistencyModel, Würstchen, Stable Cascade)
/// return `Some("diffusion-other")` explicitly so the upstream tracker distinguishes reviewed
/// pipelines from newly added unknown ones.
pub fn diffusers_pipeline_family(class: &str) -> Option<&'static str> {
    let c = class;
    let has = |s: &str| c.contains(s);
    if has("AutoencoderKL") && (has("Video") || has("Wan") || has("Hunyuan") || has("LTX") || has("CogVideo") || has("Mochi")) {
        Some("video-diffusion")
    } else if has("Autoencoder") || has("VQModel") {
        Some("vae")
    } else if has("Flux") {
        Some("flux")
    } else if has("StableDiffusion3") || has("SD3") {
        Some("sd3")
    } else if has("Video")
        || has("CogVideo")
        || has("Wan")
        || has("LTX")
        || has("Mochi")
        || has("AnimateDiff")
        || has("Allegro")
        || has("Latte")
        || has("SkyReels")
        || has("I2V")
        || has("T2V")
        || has("EasyAnimate")
        || has("ConsisID")
        || has("Helios")
        || has("PIAPipeline")
        || has("LucyEdit")
        || has("TextToWorld")
        || has("ChronoEdit")
        || has("Cosmos2_5_")
        || has("Cosmos3Omni")
    {
        Some("video-diffusion")
    } else if has("Audio") || has("Music") || has("DanceDiffusion") || has("AceStep") || has("Spectrogram") {
        Some("audio-gen")
    } else if has("Proteina") {
        Some("bio")
    } else if has("DiffusionGemma") || has("LLaDA") {
        Some("causal-lm")
    } else if has("XL") && has("StableDiffusion") || has("SDXL") || has("Kolors") {
        Some("sdxl")
    } else if has("PixArt")
        || has("Sana")
        || has("DiT")
        || has("Lumina")
        || has("AuraFlow")
        || has("HiDream")
        || has("QwenImage")
        || has("Chroma")
        || has("CogView")
        || has("ZImage")
        || has("HunyuanImage")
        || has("Bria")
        || has("LongCatImage")
        || has("OmniGen")
        || has("OvisImage")
        || has("GlmImage")
        || has("ErnieImage")
        || has("JoyImage")
        || has("Krea")
        || has("Ideogram")
        || has("NucleusMoEImage")
        || has("PRX")
        || has("VisualCloze")
        || has("Cosmos2TextToImage")
        || has("Kandinsky5")
        || has("Kandinsky6")
        || has("AnyFlow")
        || has("DreamLite")
        || has("UniDiffuser")
        || has("VQDiffusion")
        || has("Amused")
        || has("ShapE")
    {
        Some("dit-image")
    } else if has("StableDiffusion")
        || has("UNet2DCondition")
        || has("LatentConsistency")
        || has("AltDiffusion")
        || has("UnCLIP")
        || has("CycleDiffusion")
        || has("VersatileDiffusion")
        || has("PaintByExample")
        || has("Marigold")
        || has("LDM")
        || has("BlipDiffusion")
    {
        Some("sd1")
    } else if has("Kandinsky")
        || c.starts_with("IF")
        || has("Wuerstchen")
        || has("StableCascade")
        || has("DDPM")
        || has("DDIM")
        || has("PNDM")
        || has("ScoreSdeVe")
        || has("KarrasVe")
        || has("RePaint")
        || has("ConsistencyModel")
    {
        Some("diffusion-other")
    } else {
        None
    }
}

/// A diffusers class (pipeline, or a component like `FluxTransformer2DModel`).
pub fn diffusers_family(class: &str) -> &'static str {
    diffusers_pipeline_family(class).unwrap_or("diffusion-other")
}

/// A timm architecture name.
pub fn timm_family(arch: &str) -> &'static str {
    let a = arch.to_lowercase();
    let vit = ["vit", "deit", "beit", "swin", "eva", "cait", "xcit", "levit", "pvt", "twins", "mvit", "hiera", "dino", "maxvit", "coat", "crossvit", "fastvit", "efficientvit"];
    if vit.iter().any(|v| a.starts_with(v)) {
        "vision-encoder"
    } else {
        "cnn-vision"
    }
}

/// llama.cpp `general.architecture` → family, for the names we have looked at. Anything else
/// is taken as a causal LM (`gguf_family`) and listed by the upstream tracker.
pub const GGUF_ARCHES: &str = "\
moe-lm: mixtral qwen2moe qwen3moe deepseek2 dbrx arctic grok olmoe gpt-oss llama4 hunyuan-moe granitemoe phimoe glm4moe ernie4_5-moe bailingmoe dots1 qwen3next flint beam qwen35moe maple cohere2moe muse-spark deepseek32 deepseek4 xing4_0 deepseek41 glm-dsa exaone-moe bailingmoe2 dots3note afmoe laguna hy_v3 hy_v4 smallthinker llada-moe grovemoe minimax-01 minimax-m2 minimax-m3 rnd1 dflash mistral4 mistral-large4 mimo2 step35 maion-coder k2-horizon kolibri1 inkling2 inkling2_loop\n\
mamba: mamba mamba2\n\
rwkv: rwkv6 rwkv7 rwkv6qwen2 arwkv7\n\
hybrid-ssm: jamba falcon-h1 lfm2 nemotron_h granitehybrid plamo2 clef clover_moe glm5-next nemotron_h_moe metis16 granite_swa bailingmoe3 lfm2moe lfm3 zaya1 kimi-linear kimi-k3 kimi-k31\n\
enc-dec: t5 t5encoder\n\
encoder: eurobert\n\
embedding: bert nomic-bert nomic-bert-moe jina-bert-v2 jina-bert-v3 modern-bert neo-bert gemma-embedding gemma-embedding2 llama-embed\n\
clip: clip\n\
asr: whisper\n\
tts: wavtokenizer-dec outetts qwen3tts pockettts zonos3 kokoro tiny-voca\n\
audio-gen: moshi\n\
document: deepseek2-ocr paddleocr\n\
vlm: chameleon qwen2vl qwen3vl qwen3vlmoe qwen35 qwen4exp gemma3n gemma4 gemma4-assistant muse-glimmer hunyuan_vl cogvlm\n\
causal-lm: llama mistral mistral3 granite deci minicpm minicpm3 baichuan orion xverse qwen qwen2 qwen3 gemma gemma2 gemma3 phi2 phi3 falcon gpt2 gptj gptneox starcoder starcoder2 stablelm mpt bloom refact command-r cohere2 olmo olmo2 internlm2 exaone exaone4 deepseek chatglm glm4 codeshell plamo plamo3 smollm3 sensenova_u1 hrm_text vllm-decision2 openelm bitnet jais jais2 nemotron graniteswitch plm arcee ricursive ernie4_5 hunyuan-dense dream llada seed_oss apertus pangu-embedded eagle3 spark2_5 maincoder talkie mellum nanbeige limite domynedge\n\
";

/// Every llama.cpp architecture name in `GGUF_ARCHES`.
pub fn gguf_arches() -> Vec<(&'static str, &'static str)> {
    table(GGUF_ARCHES).collect()
}

/// llama.cpp `general.architecture`.
pub fn gguf_family(arch: &str) -> &'static str {
    table(GGUF_ARCHES).find(|(n, _)| *n == arch).map_or("causal-lm", |(_, f)| f)
}

/// The Hub's `pipeline_tag`.
pub fn pipeline_family(tag: &str) -> Option<&'static str> {
    Some(match tag {
        "text-generation" | "conversational" => "causal-lm",
        "text2text-generation" | "summarization" | "translation" => "enc-dec",
        "fill-mask" | "token-classification" | "text-classification" | "question-answering" | "zero-shot-classification" | "table-question-answering" => "encoder",
        "sentence-similarity" | "feature-extraction" => "embedding",
        "text-ranking" => "reranker",
        "image-text-to-text" | "visual-question-answering" | "video-text-to-text" | "any-to-any" | "image-to-text" | "audio-text-to-text" => "vlm",
        "document-question-answering" => "document",
        "zero-shot-image-classification" => "clip",
        "image-classification" | "image-feature-extraction" | "video-classification" | "keypoint-detection" => "vision-encoder",
        "object-detection" | "zero-shot-object-detection" => "detection",
        "image-segmentation" | "mask-generation" => "segmentation",
        "depth-estimation" => "depth",
        "automatic-speech-recognition" => "asr",
        "audio-classification" | "voice-activity-detection" => "audio-encoder",
        "text-to-speech" => "tts",
        "text-to-audio" | "audio-to-audio" => "audio-gen",
        "text-to-image" | "image-to-image" | "unconditional-image-generation" | "image-to-3d" | "text-to-3d" => "diffusion-other",
        "text-to-video" | "image-to-video" => "video-diffusion",
        "time-series-forecasting" => "time-series",
        "tabular-classification" | "tabular-regression" => "tabular",
        "reinforcement-learning" | "robotics" => "rl-policy",
        "graph-ml" => "gnn",
        _ => return None,
    })
}

/// The Hub's `library_name`.
pub fn library_family(lib: &str) -> Option<&'static str> {
    Some(match lib.to_lowercase().as_str() {
        "sentence-transformers" => "embedding",
        "diffusers" => "diffusion-other",
        "peft" => "adapter",
        "timm" => "cnn-vision",
        "open_clip" => "clip",
        "ultralytics" => "detection",
        "sklearn" | "scikit-learn" | "xgboost" | "lightgbm" | "catboost" | "skops" | "joblib" | "pmml" | "coreml-classical" => "classical",
        "stable-baselines3" | "ml-agents" | "sample-factory" | "lerobot" => "rl-policy",
        "speechbrain" | "nemo" | "espnet" => "asr",
        "pyannote-audio" => "audio-encoder",
        "audiocraft" => "audio-gen",
        "f5-tts" | "coqui" | "kokoro" | "parler-tts" => "tts",
        "chronos-forecasting" | "gluonts" | "timesfm" | "tsfm" => "time-series",
        "pytorch_geometric" | "dgl" | "torch_geometric" => "gnn",
        "torchrec" | "recbole" | "merlin" | "recommenders" => "recommender",
        "tabpfn" | "autogluon" => "tabular",
        "flair" | "spacy" | "span-marker" | "gliner" => "encoder",
        "fasttext" | "model2vec" => "embedding",
        "rwkv" => "rwkv",
        "mamba_ssm" | "mamba-ssm" => "mamba",
        "keras" | "tf-keras" | "fastai" => "network",
        _ => return None,
    })
}

/// A Hub tag.
pub fn tag_family(tag: &str) -> Option<&'static str> {
    Some(match tag.to_lowercase().as_str() {
        "lora" | "peft" | "adapter" => "adapter",
        "sentence-transformers" | "embeddings" | "mteb" => "embedding",
        "reranker" | "cross-encoder" => "reranker",
        "stable-diffusion" => "sd1",
        "stable-diffusion-xl" | "sdxl" => "sdxl",
        "flux" => "flux",
        "gan" | "stylegan" | "esrgan" | "dcgan" => "gan",
        "glow" | "realnvp" | "normalizing-flow" | "normalising-flow" => "flow",
        "mamba" => "mamba",
        "rwkv" => "rwkv",
        "moe" | "mixture-of-experts" => "moe-lm",
        "yolo" | "ultralytics" | "object-detection" => "detection",
        "time-series" | "forecasting" => "time-series",
        "graph-neural-network" | "gnn" => "gnn",
        "recommender" | "recommendation" | "recsys" | "collaborative-filtering" | "recommender-system" => "recommender",
        "tabular" => "tabular",
        "deep-reinforcement-learning" | "reinforcement-learning" => "rl-policy",
        "protein" | "biology" | "dna" | "genomics" => "bio",
        _ => return None,
    })
}

/// Files only some ecosystems write.
pub fn file_family(name: &str) -> Option<&'static str> {
    Some(match name {
        "model_index.json" => "diffusion-other",
        "modules.json" | "config_sentence_transformers.json" => "embedding",
        "adapter_config.json" | "adapter_model.safetensors" | "adapter_model.bin" => "adapter",
        "open_clip_config.json" | "open_clip_pytorch_model.bin" | "open_clip_model.safetensors" => "clip",
        n if n.ends_with(".joblib") || n == "skops.pkl" || n.ends_with(".skops") => "classical",
        n if n.ends_with(".cbm") || n.ends_with(".ubj") || n.ends_with(".pmml") => "classical",
        n if n.starts_with("yolo") && (n.ends_with(".pt") || n.ends_with(".onnx")) => "detection",
        _ => return None,
    })
}

/// An ONNX operator census, when no config says more.
pub fn onnx_family(ops: &[(String, usize)]) -> Option<(&'static str, String)> {
    let count = |name: &str| ops.iter().filter(|(o, _)| o == name).map(|(_, c)| *c).sum::<usize>();
    let total: usize = ops.iter().map(|(_, c)| c).sum::<usize>().max(1);
    let attention = count("Attention") + count("MultiHeadAttention") + count("GroupQueryAttention") + count("Softmax");
    let conv = count("Conv") + count("ConvTranspose");
    // A Loop whose body gates with sigmoids is a recurrent cell (non-unrolled Keras RNNs).
    let rnn = count("LSTM") + count("GRU") + count("RNN") + count("Scan") + if count("Sigmoid") > 0 { count("Loop") } else { 0 };
    let gemm = count("Gemm") + count("MatMul");
    let skip = count("SkipLayerNormalization") + count("LayerNormalization") + count("SimplifiedLayerNormalization") + count("SkipSimplifiedLayerNormalization");
    if rnn > 0 {
        return Some(("rnn", format!("{rnn} recurrent ops")));
    }
    if count("GroupQueryAttention") > 0 || count("RotaryEmbedding") > 0 {
        return Some(("causal-lm", "GroupQueryAttention / RotaryEmbedding".into()));
    }
    if attention > 0 && skip > 0 && conv == 0 {
        return Some(("encoder", format!("{attention} attention/softmax ops, {skip} layer norms")));
    }
    if conv > 0 && attention > 0 {
        return Some(("vision-encoder", format!("{conv} convolutions and {attention} attention ops")));
    }
    if count("ConvTranspose") > 0 && count("Conv") > 0 {
        return Some(("autoencoder", "Conv and ConvTranspose".into()));
    }
    if conv * 20 >= total || conv > 3 {
        return Some(("cnn-vision", format!("{conv} convolutions of {total} ops")));
    }
    if gemm > 0 {
        return Some(("mlp", format!("{gemm} dense ops, no convolution or attention")));
    }
    None
}

/// Tensor-name patterns (single-file checkpoints, bare state dicts).
pub fn tensor_family(names: &[String]) -> Option<(&'static str, String)> {
    if names.is_empty() {
        return None;
    }
    let any = |p: &str| names.iter().find(|n| n.contains(p)).cloned();
    let checks: &[(&str, &str)] = &[
        ("lora_A", "adapter"),
        ("lora_down", "adapter"),
        ("double_blocks.0.img_attn", "flux"),
        ("single_transformer_blocks.0", "flux"),
        ("transformer_blocks.0.attn.add_q_proj", "sd3"),
        ("joint_blocks.0", "sd3"),
        ("conditioner.embedders.1", "sdxl"),
        ("model.diffusion_model.input_blocks", "sd1"),
        ("mapping.fc0", "gan"),
        ("synthesis.b4", "gan"),
        ("RRDB_trunk", "gan"),
        ("body.0.rdb1", "gan"),
        ("time_mix_k", "rwkv"),
        ("att.time_maa", "rwkv"),
        ("att.r_k", "rwkv"),
        ("att.time_faaaa", "rwkv"),
        ("mixer.dt_bias", "mamba"),
        ("ssm_conv1d", "mamba"),
        ("mixer.A_log", "mamba"),
        ("block_experts", "moe-lm"),
        (".experts.0.", "moe-lm"),
        ("ffn_gate_exps", "moe-lm"),
        ("vision_model.encoder", "clip"),
        ("encoder.layer.0.attention.self.query", "encoder"),
        ("decoder.layers.0.encoder_attn", "enc-dec"),
        ("decoder.block.0.layer.1.EncDecAttention", "enc-dec"),
        ("self_attn.q_proj", "causal-lm"),
        ("attn_q.weight", "causal-lm"),
        ("encoder.mid.block_1", "vae"),
        ("quant_conv", "vae"),
        ("layer1.0.conv1", "cnn-vision"),
        ("weight_ih_l0", "rnn"),
    ];
    for (pat, fam) in checks {
        if let Some(n) = any(pat) {
            // Text-and-vision checkpoints with both towers are CLIP-like only with a text model.
            if *fam == "clip" && any("text_model").is_none() {
                continue;
            }
            return Some((fam, n));
        }
    }
    None
}
