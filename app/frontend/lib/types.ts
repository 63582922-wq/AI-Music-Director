export type RunStatus =
  | "QUEUED"
  | "RUNNING"
  | "NEEDS_REVIEW"
  | "SUCCEEDED"
  | "FAILED"
  | "INTERRUPTED"
  | "CANCELLED";

export type CreationMode =
  | "undecided"
  | "vocal_song"
  | "instrumental_music"
  | "screen_score"
  | "game_score"
  | "functional_music"
  | "remix_arrangement"
  | "experimental_sound";

export type VocalMode = "instrumental" | "vocal" | "undecided";

export type LyricsFidelity = "preserve_exact" | "preserve_meaning" | "inspiration_only";

export type CreativeSourceUse =
  | "spark"
  | "meaning"
  | "visual_world"
  | "sonic_reference"
  | "structure"
  | "lyrics_material"
  | "reference_facts";

export type CreativeSourceFidelity =
  | "open_interpretation"
  | "preserve_meaning"
  | "quote_or_fact";

export type AudioSourceRightsBasis =
  | "owned_or_created"
  | "licensed"
  | "public_domain"
  | "authorized_reference_only";

export interface DeterministicAudioAnalysis {
  analyzer: "local-pcm-physical-analysis";
  analyzer_version: "1.0.0";
  decoded_sample_rate_hz: number;
  waveform_peak_envelope: number[];
  peak_dbfs: number;
  rms_dbfs: number;
  silence_fraction: number;
  clipping_fraction: number;
  crest_factor_db: number;
  bpm_estimate: null | {
    value: number;
    unit: string;
    algorithm: string;
    algorithm_version: string;
    confidence: number;
  };
  key_estimate: null | {
    value: number;
    unit: string;
    algorithm: string;
    algorithm_version: string;
    confidence: number;
  };
  section_boundary_candidates: Array<{
    position_ms: number;
    confidence: number;
    algorithm: string;
    algorithm_version: string;
  }>;
  analyzed_at: string;
  evidence_boundary: string;
}

export interface AudioQcReport {
  version: "audio-qc-v2";
  level: "FILE_INTACT" | "TECHNICAL_ATTENTION" | "RELEASE_CANDIDATE";
  file_name: string;
  file_size_bytes: number;
  sha256: string;
  metrics: {
    codec: string;
    container: string | null;
    duration_seconds: number;
    sample_rate_hz: number;
    bit_depth: number | null;
    bitrate_bps: number | null;
    channels: number;
    channel_layout: string | null;
    integrated_lufs: number | null;
    loudness_range_lu: number | null;
    true_peak_dbtp: number | null;
    sample_peak_dbfs: number | null;
    decoded_sample_count: number | null;
    clipped_sample_count: number | null;
    clipped_sample_fraction: number | null;
    leading_silence_seconds: number | null;
    trailing_silence_seconds: number | null;
    spectral_rolloff_hz_p50: number | null;
    spectral_rolloff_hz_p95: number | null;
    spectral_bandwidth_proxy_hz: number | null;
    spectral_bandwidth_method: "p95_of_framewise_85pct_energy_rolloff";
  };
  issues: Array<{
    code: string;
    severity: "INFO" | "ATTENTION";
    message: string;
    observed: number | string | null;
    threshold: number | string | null;
  }>;
  analyzed_at: string;
  analysis_errors: string[];
  evidence_boundary: string;
}

export interface MusicQualityAssessment {
  version: "music-quality-assessment-v1";
  status: "PHYSICAL_PASS" | "PHYSICAL_ATTENTION" | "NOT_ASSESSED";
  physical_score: number;
  dimensions: Record<string, number>;
  observed_facts: string[];
  risks: string[];
  not_assessed: string[];
  next_experiment_variable: string;
  expected_change: string;
  evidence_boundary: string;
  assessed_at: string;
}

export interface CreativeSourceAsset {
  id: string;
  project_id: string;
  revision_added: number;
  filename: string;
  relative_path: string;
  sha256: string;
  media_type: string;
  kind: "text" | "article" | "document" | "image" | "audio";
  creative_use: CreativeSourceUse;
  fidelity: CreativeSourceFidelity;
  user_note: string | null;
  size_bytes: number;
  analysis_status: "READY_TEXT" | "NEEDS_MULTIMODAL_ANALYSIS" | "READY_MULTIMODAL" | "READY_AUDIO_PHYSICAL" | "FAILED";
  analysis_boundary: string;
  extraction_method: string | null;
  extracted_text: string | null;
  extracted_text_sha256: string | null;
  extraction_truncated: boolean;
  image_width: number | null;
  image_height: number | null;
  semantic_analysis: {
    provider: "minimax_vision" | "minimax_m3";
    capability_id: "minimax-token-plan-vlm" | "minimax-m3-multimodal";
    adapter_version: "minimax-vision-v1" | "minimax-m3-source-v1";
    endpoint: "/v1/coding_plan/vlm" | "/anthropic/v1/messages";
    source_sha256: string;
    prompt: string;
    content: string;
    content_sha256: string;
    trace_id: string | null;
    analyzed_at: string;
    evidence_boundary: string;
  } | null;
  audio_rights_basis: AudioSourceRightsBasis | null;
  audio_borrow_intent: string | null;
  audio_avoid_intent: string | null;
  duration_seconds: number | null;
  codec: string | null;
  sample_rate_hz: number | null;
  channels: number | null;
  bitrate_bps: number | null;
  deterministic_audio_analysis: DeterministicAudioAnalysis | null;
  active: boolean;
  created_at: string;
}

export type ProviderId =
  | "minimax_m3"
  | "deepseek"
  | "eleven_music"
  | "minimax_music"
  | "mureka_music"
  | "sunoapi_org"
  | "stable_audio";

export type GenerationAdapterId =
  | "eleven_music"
  | "minimax_music"
  | "mureka_music"
  | "sunoapi_org"
  | "stable_audio";

export type GenerationProviderId =
  | "elevenlabs"
  | "minimax"
  | "mureka"
  | "stability"
  | "sunoapi_org";

export type GenerationModelId =
  | "music_v2"
  | "music-3.0"
  | "music-2.6"
  | "auto"
  | "stable-audio-3"
  | "V4"
  | "V4_5"
  | "V4_5PLUS"
  | "V4_5ALL"
  | "V5"
  | "V5_5";

export type GenerationProjectionRoute =
  | "eleven_music.simple_prompt"
  | "eleven_music.composition_plan"
  | "minimax_music.text_lyrics"
  | "mureka_music.text_lyrics"
  | "mureka_music.instrumental"
  | "stable_audio.text_to_audio"
  | "sunoapi_org.custom_vocal"
  | "sunoapi_org.custom_instrumental";

export type GenerationBillingMode =
  | "metered_usd"
  | "token_plan_quota"
  | "provider_quota";

export interface ProviderStatus {
  provider: ProviderId;
  configured: boolean;
  runtime_status: string;
  model: string;
  base_url: string;
  storage: "macos_keychain" | "render_environment";
  last_verified_at: string | null;
  subscription_tier: string | null;
  subscription_status: string | null;
  available_credits: number | null;
  verification_boundary: string | null;
}

export interface ProviderVerification {
  provider: GenerationAdapterId;
  runtime_status: "CREDENTIAL_VERIFIED";
  subscription_tier: string | null;
  subscription_status: string | null;
  available_credits: number | null;
  verified_at: string;
  boundary: string;
}

export type MusicModelProviderCapabilityStatus =
  | "DOCUMENTED_AVAILABLE"
  | "DOCUMENTED_AVAILABLE_OTHER_ROUTE"
  | "DOCUMENTED_UNAVAILABLE"
  | "UNKNOWN";

export type MusicModelProductSupportStatus =
  | "AVAILABLE"
  | "PROVIDER_ONLY"
  | "GATED"
  | "UNAVAILABLE";

export type MusicModelEvidenceGrade =
  | "G0_UNKNOWN"
  | "G1_DOCUMENTED"
  | "G2_OFFLINE_CONTRACT"
  | "G3_LIVE_PIPELINE"
  | "G4_TASK_BENCHMARKED"
  | "G5_USER_ACCEPTED";

export interface MusicModelAcceptedInput {
  input_key: string;
  provider_field: string;
  modality: "text" | "lyrics" | "structured_plan" | "control";
  provider_capability_status: MusicModelProviderCapabilityStatus;
  product_support_status: MusicModelProductSupportStatus;
  evidence_grade: MusicModelEvidenceGrade;
  boundary: string;
}

export interface MusicModelHardLimit {
  limit_key: string;
  minimum: number | null;
  maximum: number | null;
  exact_value: number | string | boolean | null;
  unit: string;
  scope: "provider" | "product";
  enforcement: "provider_documented" | "local_adapter" | "post_generation_observed";
  evidence_grade: MusicModelEvidenceGrade;
  boundary: string;
}

export interface MusicModelCapabilityEvidence {
  capability_key: string;
  provider_capability_status: MusicModelProviderCapabilityStatus;
  product_support_status: MusicModelProductSupportStatus;
  evidence_grade: MusicModelEvidenceGrade;
  boundary: string;
}

export interface MusicModelCurrentEvidence {
  evidence_id: string;
  capability_keys: string[];
  grade: MusicModelEvidenceGrade;
  observed_at: string;
  evidence_ref: string;
  summary: string;
  boundary: string;
}

export interface MusicModelPassport {
  schema_version: 1;
  passport_version: string;
  provider: "minimax" | "elevenlabs";
  model_id: "music-3.0" | "music_v2";
  route_id: string;
  route_summary: string;
  provider_capability_status: MusicModelProviderCapabilityStatus;
  product_support_status: MusicModelProductSupportStatus;
  route_pipeline_evidence_grade: MusicModelEvidenceGrade;
  route_pipeline_evidence_boundary: string;
  accepted_inputs: MusicModelAcceptedInput[];
  hard_limits: MusicModelHardLimit[];
  fields: {
    direct: string[];
    compiled: string[];
    approximate: string[];
    unsupported: string[];
  };
  capabilities: MusicModelCapabilityEvidence[];
  input_guidance: {
    prompt_strategy: string[];
    high_value_materials: string[];
    preserve_creative_space: string[];
    avoid: string[];
  };
  prompt_compiler: string;
  prompt_compiler_version: string;
  rights_and_billing_gate: string[];
  recommended_for: string[];
  avoid_for: string[];
  not_guaranteed: string[];
  current_evidence: MusicModelCurrentEvidence[];
  observed_at: string;
  source_urls: string[];
}

export interface MusicModelPassportRegistry {
  schema_version: 1;
  registry_version: string;
  observed_at: string;
  evidence_scale: Record<MusicModelEvidenceGrade, string>;
  passports: MusicModelPassport[];
}

export interface ProjectSource {
  title: string;
  inspiration: string;
  creation_mode: CreationMode;
  intent: string;
  keywords: string[];
  style_tags: string[];
  target_duration_seconds: number;
  vocals: VocalMode;
  lyrics_language: string;
  lyrics_seed: string | null;
  lyrics_fidelity: LyricsFidelity;
  vocal_direction: string | null;
  vocal_preference: "agent_decides" | "male_lead" | "female_lead" | "duet";
  voice_profile_id?: string | null;
  reference_notes: string | null;
}

export interface VoiceProfile {
  id: string;
  name: string;
  provider: "mureka";
  provider_voice_id: string;
  sample_sha256: string;
  sample_filename: string;
  rights_confirmed: boolean;
  created_at: string;
  status: "ACTIVE" | "REVOKED";
}

export interface CreativeBrief {
  theme: string;
  narrative: string;
  emotional_thesis: string;
  keywords: string[];
  non_negotiables: string[];
  open_questions: string[];
  creative_freedoms: string[];
  assumptions_to_challenge: string[];
}

export type CreativeStanceMode =
  | "source_faithful"
  | "atmosphere_first"
  | "counter_narrative"
  | "user_directed";

export interface CreativeStance {
  mode: CreativeStanceMode;
  observed_evidence: string[];
  agent_proposal: string;
  must_preserve: string[];
  must_avoid: string[];
  assumptions: string[];
}

export interface EmotionProfile {
  valence: number;
  energy: number;
  tension: number;
  space: number;
  warmth: number;
  dominant: string[];
  central_conflict: string;
  rationale: string[];
}

export interface MusicDNA {
  genre: string;
  bpm: number;
  key_mode: string;
  meter: string;
  texture: string[];
  instrumentation: string[];
  dynamic_arc: string;
  mix_perspective: string;
}

export interface ArrangementSection {
  name: string;
  start_seconds: number;
  end_seconds: number;
  narrative_function: string;
  energy: number;
  sound_actions: string[];
}

export interface LyricSection {
  name: string;
  role: "verse" | "pre_chorus" | "chorus" | "bridge" | "intro" | "interlude" | "solo" | "outro" | "instrumental" | "other";
  section_type: "vocal" | "instrumental";
  purpose: string;
  lyrics: string[];
  vocal_delivery: string;
}

export type LyricExpressionMode = "poetic" | "conversational" | "direct" | "narrative" | "hybrid";

export interface LyricExpressionStrategy {
  mode: LyricExpressionMode;
  directness: number;
  imagery_density: number;
  colloquiality: number;
  rhyme_priority: number;
  rationale: string[];
  hook_strategy: string;
}

export interface SongPlan {
  working_title: string;
  language: string;
  lyrics_origin: "user_provided" | "agent_original" | "mixed";
  perspective: string;
  core_hook: string;
  structure: string[];
  sections: LyricSection[];
  melodic_strategy: string;
  lyrical_arc: string;
  writing_notes: string[];
  avoid: string[];
  lyric_expression_strategy?: LyricExpressionStrategy | null;
  expression_strategy?: LyricExpressionStrategy | null;
}

export interface LyricTranslationLine {
  id: string;
  section_index: number;
  line_index: number;
  section_name: string;
  section_role: LyricSection["role"];
  source_text: string;
  source_line_sha256: string;
  translated_text: string;
}

export interface LyricTranslationArtifact {
  id: string;
  version: "lyric-translation-v1";
  project_id: string;
  run_id: string;
  song_plan_sha256: string;
  lyrics_source_sha256: string;
  source_language: "en";
  target_language: "zh-CN";
  lines: LyricTranslationLine[];
  provider: "minimax_m3" | "deepseek";
  model: string;
  prompt_version: string;
  request_sha256: string;
  response_sha256: string;
  input_tokens: number;
  output_tokens: number;
  created_at: string;
  reused_from_translation_id?: string | null;
  display_only: true;
  eligible_for_music_generation: false;
  evidence_boundary: string;
}

export interface VocalDesign {
  voice_role: string;
  character: string;
  vocal_range: string;
  delivery: string;
  harmony_strategy: string;
  processing: string[];
  pronunciation_notes: string[];
  avoid: string[];
}

export interface SoundPlan {
  foreground: string[];
  midground: string[];
  background: string[];
  spatial_strategy: string;
  dynamic_strategy: string;
  mix_notes: string[];
  avoid: string[];
}

export interface GenerationPackage {
  adapter_mode: "manual_only";
  generation_status: string;
  vocal_status: "required" | "forbidden" | "undecided";
  prompt_zh: string;
  prompt_en: string;
  negative_guidance: string[];
  structural_notes: string[];
  lyric_direction: string | null;
  lyric_content: string | null;
  provenance_note: string;
}

export interface DurationPlan {
  provider?: "eleven_music" | string;
  model_id?: "music_v2" | string;
  project_target_seconds: number;
  arrangement_seconds: number;
  recommended_seconds: number;
  preview_seconds: number;
  minimum_seconds?: number;
  maximum_seconds?: number;
  section_count: number;
  fits_single_generation?: boolean;
  provider_auto_duration_supported?: boolean;
  rationale: string[];
}

export interface Critique {
  overall_score: number;
  dimensions: Record<string, number>;
  strengths: string[];
  risks: string[];
  next_actions: string[];
  human_review_questions: string[];
}

export interface CriticRevisionBasis {
  parent_overall_score: number;
  strengths_to_preserve: string[];
  risks_to_resolve: string[];
  next_actions_to_apply: string[];
  user_instruction: string | null;
}

export interface UserRevisionBasis {
  scope: "lyrics" | "arrangement" | "overall";
  instruction: string;
  section_names: string[];
  replacement_lyrics: string | null;
  lyrics_edit_template: string | null;
  selection_sha256: string;
}

export interface UserRevisionEffect {
  version: "user-revision-effect-v1";
  scope: "lyrics" | "arrangement" | "overall";
  selection_sha256: string;
  changed_fields: string[];
  protected_items: string[];
  summary: string;
  evidence_boundary: "TEXT_PLAN_DIFF_ONLY";
}

export type UserRevisionTargetSurface =
  | "creative_direction"
  | "lyrics"
  | "composition"
  | "arrangement"
  | "vocal_design"
  | "sound_design"
  | "generation_handoff";

export interface FeedbackInterpretationItem {
  text: string;
  source: "user_explicit" | "deterministic_inference";
  target_surface: UserRevisionTargetSurface | null;
}

export interface FeedbackInterpretation {
  version: "feedback-interpretation-v1";
  selection_sha256: string;
  scope: "lyrics" | "arrangement" | "overall";
  original_feedback: string;
  source: "user_plan_revision_instruction";
  parser: "deterministic-feedback-parser-v1";
  keep: FeedbackInterpretationItem[];
  change_targets: FeedbackInterpretationItem[];
  non_goals: FeedbackInterpretationItem[];
  uncertain: FeedbackInterpretationItem[];
  evidence_boundary: "USER_TEXT_INTERPRETATION_ONLY";
  audio_evidence_status: "NOT_LISTENED";
}

export interface ChangeManifestDelta {
  target_surface: UserRevisionTargetSurface;
  requested_text: string;
  changed_fields: string[];
  before_excerpt: string;
  after_excerpt: string;
  before_sha256: string;
  after_sha256: string;
}

export interface ChangeManifestUnresolved {
  target_surface: UserRevisionTargetSurface | null;
  requested_text: string;
  reason: string;
}

export interface ChangeManifest {
  version: "change-manifest-v1";
  selection_sha256: string;
  scope: "lyrics" | "arrangement" | "overall";
  requested: FeedbackInterpretationItem[];
  applied: ChangeManifestDelta[];
  preserved: FeedbackInterpretationItem[];
  unresolved: ChangeManifestUnresolved[];
  summary: string;
  evidence_boundary: "TEXT_PLAN_DELTA_ONLY";
  audio_evidence_status: "NOT_LISTENED";
}

export interface TakeFeedbackExperiment {
  id: string;
  title: string;
  mutual_exclusion_group: "next_version_controlled_variable";
  difference_dimension:
    | "dynamic_section_contrast"
    | "harmonic_turn"
    | "vocal_dramatic_arc"
    | "rhythmic_articulation";
  hypothesis: string;
  preserve: string[];
  change: string[];
  listening_question: string;
  evidence_status: "UNVERIFIED_HYPOTHESIS";
  causal_claim_confirmed: false;
}

export interface TakeFeedbackRevisionBasis {
  basis_type: "take_feedback_selection";
  revision_basis_sha256: string;
  project_id: string;
  parent_run_id: string;
  take_id: string;
  take_sha256: string;
  take_snapshot_sha256: string;
  evaluation_sha256: string;
  source_binding_sha256: string;
  proposal_sha256: string;
  confirmed_user_observation: string;
  selected_experiment: TakeFeedbackExperiment;
  attribution_boundary: "USER_OBSERVATION_PLUS_UNVERIFIED_HYPOTHESIS";
  music_generation_authorized: false;
  credential_reads: 0;
  repository_writes: 0;
  external_requests: 0;
}

export interface TakeFeedbackJointRevisionBasis {
  basis_type: "take_feedback_refinement";
  joint_basis_sha256: string;
  critic_basis: CriticRevisionBasis | null;
  take_feedback_basis: TakeFeedbackRevisionBasis;
  execution_instruction: string;
  evidence_boundary:
    | "TEXT_CRITIC_AND_USER_LISTENING_FEEDBACK_SEPARATE"
    | "USER_LISTENING_FEEDBACK_PRIMARY_CRITIC_OPTIONAL";
  controlled_variable_rule: "ONLY_SELECTED_FEEDBACK_EXPERIMENT_MAY_CHANGE";
  music_generation_authorized: false;
  credential_reads: 0;
  repository_writes: 0;
  external_requests: 0;
}

export interface RevisionSuggestionDisposition {
  suggestion: string;
  source: "risk" | "next_action" | "user_instruction";
  status: "addressed" | "deferred" | "rejected";
  rationale: string;
  text_evidence: string[];
}

export interface RevisionAssessment {
  evidence_boundary: "TEXT_DIRECTION_ONLY";
  dispositions: RevisionSuggestionDisposition[];
  unresolved_items: string[];
  summary: string;
}

export interface TraceStep {
  sequence: number;
  name: string;
  stage_key: string | null;
  status: string;
  engine: string;
  engine_version: string;
  input_summary: string;
  output_summary: string;
  started_at: string;
  completed_at: string | null;
}

export interface RunUsage {
  requests: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  latency_ms: number;
  estimated_cost_usd: number | null;
}

export interface StageAttempt {
  id: string;
  run_id: string;
  stage_key: string;
  ordinal: number;
  status:
    | "QUEUED"
    | "SUBMITTING"
    | "RESPONSE_RECEIVED"
    | "VALIDATING"
    | "SUCCEEDED"
    | "FAILED"
    | "INTERRUPTED"
    | "CANCELLED";
  started_at: string;
  response_received_at: string | null;
  completed_at: string | null;
  provider: string;
  model: string | null;
  attempt_kind:
    | "PLANNED"
    | "STRUCTURAL_REPAIR"
    | "CONTRACT_REPAIR"
    | "TRANSIENT_RETRY"
    | "REFLECTIVE_RECOVERY"
    | "LEGACY";
  initiated_by: "INITIAL" | "AUTOMATIC" | "USER_RESUME" | "PROCESS_RECOVERY" | "LEGACY";
  predecessor_attempt_id: string | null;
  request_sha256: string | null;
  request_prompt_sha256: string | null;
  request_character_count: number | null;
  budget_forecast: StageBudgetForecast | null;
  budget_charge_requests: number;
  budget_charge_tokens: number;
  budget_charge_basis: "OBSERVED" | "RESERVED" | "LEGACY";
  backoff_ms: number | null;
  recovery_contract_sha256: string | null;
  provider_request_id: string | null;
  finish_reason: string | null;
  response_character_count: number | null;
  response_sha256: string | null;
  usage: RunUsage;
  usage_completeness:
    | "COMPLETE"
    | "PROVIDER_OMITTED"
    | "SUBMISSION_UNCONFIRMED"
    | "LEGACY_INCOMPLETE";
  error_code: string | null;
  error_class: string | null;
  retryable: boolean;
  safe_message: string | null;
  repair_of_attempt_id: string | null;
  failure_capsule: {
    version: "stage-failure-capsule-v1";
    failure_class: string;
    error_code: string;
    safe_summary: string;
    response_sha256: string | null;
    response_excerpt: string | null;
    response_excerpt_truncated: boolean;
    validation_issue_codes: string[];
    required_correction: string | null;
    failure_fingerprint_sha256: string;
    recovery_strategy?: string;
    next_action?: string;
  } | null;
}

export interface StageBudgetForecast {
  version: "stage-budget-forecast-v1";
  estimator_version: string;
  stage_key: string;
  estimated_input_tokens: number;
  reserved_output_tokens: number;
  required_tail_input_tokens: number;
  required_tail_output_tokens: number;
  required_tail_requests: number;
  committed_tokens_before: number;
  committed_requests_before: number;
  token_budget_limit: number;
  request_budget_limit: number;
  remaining_tokens_before: number;
  remaining_requests_before: number;
  total_required_tokens: number;
  total_required_requests: number;
  feasible: boolean;
  reason_code: string;
}

export interface AgentRunBudgetPolicy {
  planned_agent_requests: number;
  structural_repair_allowance: 0 | 1;
  resume_request_allowance: number;
  max_agent_requests: number;
  max_total_tokens: number;
  music_generation_authorized: false;
}

export interface AgentRunBudgetPolicyV2 {
  version: "agent-run-budget-v2";
  planned_agent_requests: number;
  automatic_recovery_allowance: number;
  structural_repair_allowance: 0 | 1;
  transient_retry_allowance: 0 | 1;
  resume_request_allowance: number;
  max_agent_requests: number;
  max_total_tokens: number;
  music_generation_authorized: false;
}

export type RunBudgetPolicy = AgentRunBudgetPolicy | AgentRunBudgetPolicyV2;

export interface TaskGraphNode {
  key: string;
  label: string;
  kind: "deterministic" | "agent";
  selected: boolean;
  consumes_agent_request: boolean;
  reason: string;
  skip_reason: string | null;
  depends_on: string[];
}

export interface WorkAcceptanceCriterion {
  id: string;
  layer: "contract" | "creative" | "physical" | "music" | "user";
  dimension: string;
  requirement: string;
  hard_failure: boolean;
  evidence_required:
    | "structured_direction"
    | "provider_receipt"
    | "physical_audio"
    | "audio_review"
    | "human_review";
}

export interface CreativeWorkOrder {
  version: "creative-work-order-v1" | "creative-work-order-v2";
  source_revision: number;
  intent_kernel: string;
  hard_constraints: Array<{
    id: string;
    statement: string;
    category: "fact" | "delivery" | "rights" | "safety" | "budget";
    source: "user" | "project_field" | "source_asset" | "system_policy";
    rationale: string;
  }>;
  soft_preferences: Array<{
    id: string;
    statement: string;
    source: "user" | "project_field" | "source_asset" | "system_policy";
    challengeable: boolean;
  }>;
  challengeable_assumptions: string[];
  open_creative_variables: string[];
  unresolved_questions: string[];
  evidence: Array<{
    id: string;
    source_kind: string;
    provenance: string;
    confidence: "user_stated" | "direct_observation" | "model_observation";
    observation: string;
    boundary: string;
    source_sha256: string | null;
  }>;
  acceptance_rubric: {
    version: "work-rubric-v1";
    criteria: WorkAcceptanceCriterion[];
  };
  provider_boundary: {
    text_engine: "heuristic" | "openai" | "deepseek" | "minimax_m3" | "creative_agent";
    text_model: string | null;
    text_direction_authorized: boolean;
    music_generation_authorized: false;
    external_tools_authorized: false;
    boundary: string;
  };
  budget_boundary: RunBudgetPolicy;
  created_at: string;
}

export interface CreativeContract {
  version: "creative-contract-v1";
  source_revision: number;
  intent_kernel: string;
  active_source_ids: string[];
  hard_constraints: string[];
  soft_preferences: string[];
  open_variables: string[];
  unresolved_questions: string[];
  quality_targets: string[];
  evidence_refs: string[];
  provider_boundary: string;
}

export interface RunPreflightConfirmation {
  preflight_id: string;
  source_revision: number;
  compiled_at: string;
  work_order_sha256: string;
}

export interface DirectionRunPreflight {
  version: "direction-run-preflight-v1";
  preflight_id: string;
  project_id: string;
  source_revision: number;
  run_purpose: "direction" | "critic_refinement" | "take_feedback_refinement" | "user_refinement";
  parent_run_id: string | null;
  active_source_ids: string[];
  engine: "heuristic" | "openai" | "deepseek" | "minimax_m3" | "creative_agent";
  engine_version: string;
  model: string | null;
  runtime_status: string;
  execution_available: boolean;
  task_graph: TaskGraphNode[];
  planned_stages: string[];
  work_order: CreativeWorkOrder;
  work_order_sha256: string;
  budget_policy: RunBudgetPolicy;
  compiled_at: string;
  expires_at: string;
  effect_boundary: string;
}

export interface RunQualityReview {
  version: "run-quality-review-v1";
  scope: "lyrics" | "general";
  run_id: string;
  project_id: string;
  issue_codes: string[];
  user_lyric_line_count: number;
  song_plan_lyric_line_count: number;
  generation_package_lyric_line_count: number;
  missing_user_lyric_lines: string[];
  additional_song_plan_lyric_lines: string[];
  song_plan_lyrics_origin: "user_provided" | "agent_original" | "mixed" | null;
  expected_origin: "user_provided" | "agent_original" | "mixed";
  package_matches_user_lyrics: boolean;
  package_matches_song_plan: boolean;
  summary: string;
  recommended_instruction: string;
  credential_reads: number;
  repository_writes: number;
  external_requests: number;
}

export interface RunRecovery {
  version: "run-recovery-v1" | "run-recovery-v2";
  project_id: string;
  run_id: string;
  status: RunStatus;
  category:
    | "active"
    | "completed_unselected"
    | "ready_to_generate"
    | "ready_to_listen"
    | "quality_review"
    | "review_required"
    | "resumable_failure"
    | "terminal_failure"
    | "cancelled";
  primary_action:
    | "wait"
    | "create_corrective_revision"
    | "resume"
    | "start_new_run"
    | "select_run"
    | "generate"
    | "listen";
  can_resume: boolean;
  can_create_corrective_revision: boolean;
  active_child_run_id?: string | null;
  summary: string;
  effect_boundary: string;
  quality_review: RunQualityReview | null;
  credential_reads: number;
  repository_writes: number;
  external_requests: number;
  reason_code?: string;
  next_stage?: string | null;
  observed_tokens?: number;
  committed_tokens?: number;
  remaining_tokens?: number;
  minimum_required_tokens?: number;
}

export interface DirectionRun {
  id: string;
  project_id: string;
  source_revision: number;
  run_purpose?: "direction" | "critic_refinement" | "take_feedback_refinement" | "user_refinement";
  parent_run_id?: string | null;
  revision_number?: number;
  revision_reason?: string | null;
  revision_instruction?: string | null;
  revision_context_sha256?: string | null;
  revision_basis?: CriticRevisionBasis | TakeFeedbackJointRevisionBasis | UserRevisionBasis | null;
  user_revision_effect?: UserRevisionEffect | null;
  feedback_interpretation?: FeedbackInterpretation | null;
  change_manifest?: ChangeManifest | null;
  revision_dispositions?: RevisionSuggestionDisposition[];
  revision_unresolved_items?: string[];
  search_round_id?: string | null;
  search_role?: SearchRole | null;
  search_instruction?: string | null;
  engine: "heuristic" | "openai" | "deepseek" | "minimax_m3" | "creative_agent";
  engine_version: string;
  workflow_version: string;
  model: string | null;
  status: RunStatus;
  current_stage: string | null;
  planned_stages: string[];
  task_graph: TaskGraphNode[];
  work_order: CreativeWorkOrder | null;
  work_order_sha256: string | null;
  creative_contract: CreativeContract | null;
  creative_contract_sha256: string | null;
  budget_policy: RunBudgetPolicy | null;
  source_snapshot: ProjectSource | null;
  source_asset_snapshot: CreativeSourceAsset[];
  outputs: {
    creative_brief: CreativeBrief | null;
    creative_stance?: CreativeStance | null;
    emotion_profile: EmotionProfile | null;
    music_dna: MusicDNA | null;
    song_plan: SongPlan | null;
    arrangement: ArrangementSection[];
    vocal_design: VocalDesign | null;
    sound_plan: SoundPlan | null;
    generation_package: GenerationPackage | null;
    duration_plan: DurationPlan | null;
    critique: Critique | null;
    revision_assessment?: RevisionAssessment | null;
  };
  trace: TraceStep[];
  stage_attempts: StageAttempt[];
  legacy_usage: RunUsage;
  usage: RunUsage;
  resume_count: number;
  error: { code: string; stage: string; message: string; retryable: boolean } | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export type SearchRole = "core" | "counterfactual" | "minimal" | "wildcard";

export type DifferenceDimension =
  | "arrangement"
  | "harmony"
  | "rhythm"
  | "instrumentation"
  | "vocal_persona"
  | "production";

export interface DeclaredDifference {
  dimension: DifferenceDimension;
  baseline_value: string;
  candidate_value: string;
  rationale: string;
  provider_projection_paths: string[];
}

export interface DirectionHypothesis {
  search_round_id: string;
  run_id: string;
  role: SearchRole;
  thesis: string;
  assumptions_challenged: string[];
  risk_statement: string;
  expected_learning: string;
  declared_differences: DeclaredDifference[];
}

export interface SearchRoleExecution {
  role: SearchRole;
  status: "READY" | "RUNNING" | "SUCCEEDED" | "FAILED" | "INTERRUPTED" | "CANCELLED";
  attempt_run_ids: string[];
  successful_run_id: string | null;
  error: string | null;
  started_at: string | null;
  completed_at: string | null;
}

export interface PairwiseDifferenceAudit {
  left_role: SearchRole;
  right_role: SearchRole;
  differing_dimensions: DifferenceDimension[];
  evidence: Partial<Record<DifferenceDimension, string>>;
  passed: boolean;
}

export interface ProviderProjectionAudit {
  role: SearchRole;
  run_id: string;
  adapter: "eleven_music" | "minimax_music";
  dimension: DifferenceDimension;
  status: "PROJECTABLE" | "UNSUPPORTED";
  provider_paths: string[];
  reason: string;
}

export interface CreativeSearchQualityAudit {
  audit_version: "creative-search-quality-v1";
  status: "NOT_RUN" | "PASSED" | "FAILED";
  minimum_pairwise_differences: 3;
  pairwise: PairwiseDifferenceAudit[];
  provider_projections: ProviderProjectionAudit[];
  issues: string[];
  audited_at: string | null;
}

export interface CreativeSearchIntegration {
  version: "creative-search-integration-v1";
  candidates: Array<{
    role: SearchRole;
    run_id: string;
    thesis: string;
    differentiated_dimensions: DifferenceDimension[];
    tradeoff: string;
  }>;
  unresolved_tensions: string[];
  selection_rule: string;
  evidence_boundary: string;
}

export interface CreativeSearchRound {
  id: string;
  project_id: string;
  source_revision: number;
  source_snapshot: ProjectSource;
  source_asset_snapshot: CreativeSourceAsset[];
  task_graph: TaskGraphNode[];
  work_order: CreativeWorkOrder | null;
  work_order_sha256: string | null;
  engine: "creative_agent" | "deepseek";
  model: string | null;
  status: "DRAFT" | "READY" | "RUNNING" | "PARTIAL" | "COMPLETED" | "FAILED" | "CANCELLED";
  roles_required: SearchRole[];
  budget_policy: {
    max_direction_runs: 4;
    max_agent_requests: number;
    max_total_tokens: number;
    music_generation_authorized: false;
  };
  budget_usage: {
    direction_runs_started: number;
    agent_requests: number;
    total_tokens: number;
  };
  role_executions: SearchRoleExecution[];
  blind_review_state: "NOT_STARTED" | "READY" | "IN_PROGRESS" | "COMPLETED";
  hypotheses: DirectionHypothesis[];
  integration: CreativeSearchIntegration | null;
  quality_audit: CreativeSearchQualityAudit;
  created_at: string;
  updated_at: string | null;
  completed_at: string | null;
}

export interface SunoTimestampedLyricSegment {
  text: string;
  start_seconds: number;
  end_seconds: number;
  alignment_succeeded: boolean;
}

export interface SunoLyricsFidelityReport {
  version: "suno-lyrics-fidelity-v1";
  status: "MATCHED" | "DEVIATED" | "UNAVAILABLE";
  provider: "sunoapi_org";
  provider_task_id: string;
  provider_audio_id: string;
  requested_lyrics_sha256: string;
  provider_prompt_sha256: string | null;
  provider_prompt_matches_request: boolean | null;
  requested_line_count: number;
  actual_segment_count: number;
  ordered_match_count: number;
  ordered_coverage_ratio: number;
  missing_occurrence_count: number;
  extra_occurrence_count: number;
  reordered_occurrence_count: number;
  actual_segments: SunoTimestampedLyricSegment[];
  provider_alignment_value: number | null;
  provider_response_sha256: string | null;
  issues: string[];
  checked_at: string;
  evidence_boundary: string;
}

export interface GenerationTake {
  id: string;
  project_id: string;
  run_id: string;
  filename: string;
  relative_path: string;
  sha256: string;
  mime_type: string;
  size_bytes: number;
  duration_seconds: number | null;
  provider: string;
  provider_job_id: string | null;
  origin: "manual_import" | "generated_api" | "manual_reconciliation";
  generation_job_id: string | null;
  adapter: string | null;
  model_id: string | null;
  output_format: string | null;
  request_sha256: string | null;
  codec: string | null;
  sample_rate_hz: number | null;
  channels: number | null;
  bitrate_bps: number | null;
  audio_qc?: AudioQcReport | null;
  lyrics_fidelity?: SunoLyricsFidelityReport | null;
  deterministic_audio_analysis: DeterministicAudioAnalysis | null;
  quality_assessment: MusicQualityAssessment | null;
  imported_at: string;
  evaluation: { score: number; favorite: boolean; reason: string; created_at?: string } | null;
}

export interface TakeFeedbackProposal {
  version: "take-feedback-proposal-v1";
  proposal_sha256: string;
  project_id: string;
  run_id: string;
  take_id: string;
  take_sha256: string;
  take_snapshot_sha256: string;
  evaluation: { score: number; favorite: boolean; reason: string; created_at: string };
  evaluation_sha256: string;
  source_binding_sha256: string;
  vocal_status: "required" | "forbidden" | "undecided";
  confirmed_user_observation: string;
  attribution_boundary: "USER_OBSERVATION_ONLY";
  unresolved_cause_dimensions: Array<"melody" | "harmony" | "arrangement" | "vocal" | "production">;
  experiments: TakeFeedbackExperiment[];
  selection_rule: "EXACTLY_ONE_EXPERIMENT_REQUIRED";
  effect_boundary: string;
  credential_reads: 0;
  repository_writes: 0;
  external_requests: 0;
  music_generation_authorized: false;
}

export interface TakeFeedbackSelection {
  proposal_sha256: string;
  selected_experiment_ids?: string[];
  custom_instruction?: string;
}

export interface TakeComparisonCandidateSnapshot {
  take_id: string;
  run_id: string;
  sha256: string;
  provider: string;
  generation_job_id: string | null;
  adapter: string | null;
  model_id: string | null;
}

export interface TakeComparisonEvidence {
  version: "take-comparison-v1";
  id: string;
  project_id: string;
  run_id: string;
  candidates: TakeComparisonCandidateSnapshot[];
  selected_take_id: string;
  preferred_over_take_id: string;
  reason: string;
  source: "user_pairwise";
  preference_boundary: "PAIRWISE_CONTEXT_ONLY";
  selection_sha256: string;
  created_at: string;
  record_sha256: string;
}

export type GenerationJobStatus =
  | "AWAITING_AUTHORIZATION"
  | "SUBMITTING"
  | "VERIFIED"
  | "VERIFICATION_FAILED"
  | "REJECTED"
  | "UNKNOWN_SUBMISSION"
  | "RECONCILED_NO_RESULT"
  | "VALIDATION_FAILED";

export type GenerationDurationMode =
  | "agent_recommended"
  | "validation_preview"
  | "custom";

export interface GenerationQuote {
  billing_mode?: GenerationBillingMode;
  rate_usd_per_minute: number | null;
  pricing_observed_at: string;
  pricing_source_url: string;
  estimated_cost_usd: number | null;
  max_cost_usd: number | null;
  catalog_value_cny?: number | null;
  estimated_points_if_fallback?: number | null;
  max_generation_requests?: number | null;
  max_paid_outputs?: number | null;
  estimated_provider_credits?: number | null;
  provider_credit_unit?: string | null;
  quota_statement?: string | null;
  boundary?: string | null;
  expires_at: string;
}

export interface GenerationRouteDecision {
  version: "generation-route-v1" | "generation-route-v2";
  adapter: GenerationAdapterId;
  provider: GenerationProviderId;
  model_id: GenerationModelId;
  reason: string;
  capability_match: string[];
  alternatives_considered: string[];
  evidence_version: string | null;
  candidate_evidence: Array<Record<string, unknown>>;
  search_advisories: string[];
  compiler_version: string;
  created_at: string;
  decision_sha256: string;
}

export interface AutonomousGenerationPreview {
  version: "autonomous-generation-preview-v1";
  project_id: string;
  run_id: string;
  creative_contract_sha256: string;
  route_decision: GenerationRouteDecision;
  quote: GenerationQuote;
  payload_sha256: string;
  max_paid_outputs: number | null;
  external_requests: 0;
  repository_writes: 0;
}

export type GenerationSelectionMode =
  | "agent_recommended"
  | "selected_provider"
  | "selected_providers"
  | "compare_all_compatible";

export interface GenerationBatchRoutePreview {
  adapter: GenerationAdapterId;
  provider: GenerationProviderId;
  model_id: GenerationModelId;
  projection_request: Record<string, unknown>;
  route_decision: GenerationRouteDecision;
  quote: GenerationQuote;
  input_brief_sha256: string;
  intent_sha256: string;
  payload_sha256: string;
  max_paid_outputs: number;
}

export interface GenerationBatchPreview {
  version: "generation-batch-preview-v1";
  project_id: string;
  run_id: string;
  creative_contract_sha256: string;
  mode: GenerationSelectionMode;
  requested_adapter: GenerationAdapterId | null;
  requested_adapters: GenerationAdapterId[];
  routes: GenerationBatchRoutePreview[];
  excluded_routes: Array<Record<string, unknown>>;
  total_generation_requests: number;
  total_paid_outputs: number;
  batch_preview_sha256: string;
  external_requests: 0;
  repository_writes: 0;
}

export interface GenerationBatchRouteBinding {
  adapter: GenerationAdapterId;
  provider: GenerationProviderId;
  model_id: GenerationModelId;
  job_id: string;
  payload_sha256: string;
  route_decision_sha256: string;
  max_paid_outputs: number;
}

export interface GenerationBatch {
  version: "generation-batch-v1";
  id: string;
  project_id: string;
  run_id: string;
  mode: GenerationSelectionMode;
  requested_adapter: GenerationAdapterId | null;
  requested_adapters: GenerationAdapterId[];
  creative_contract_sha256: string;
  batch_preview_sha256: string;
  routes: GenerationBatchRouteBinding[];
  job_ids: string[];
  total_generation_requests: number;
  total_paid_outputs: number;
  status: "AUTHORIZED" | "RUNNING" | "PAUSED" | "COMPLETED" | "PARTIAL" | "FAILED";
  pause_code: string | null;
  pause_message: string | null;
  selected_take_id: string | null;
  selection_reason: string | null;
  selected_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface ResumeGenerationBatchRequest {
  expected_batch_preview_sha256: string;
  authorize: true;
  continue_after_unknown?: true;
  acknowledged_unknown_job_ids?: string[];
  authorized_pending_job_ids?: string[];
  expected_generation_requests?: number;
  expected_max_paid_outputs?: number;
}

export interface GenerationJob {
  id: string;
  project_id: string;
  run_id: string;
  source_revision: number;
  adapter: GenerationAdapterId;
  provider: GenerationProviderId;
  model_id: GenerationModelId;
  output_format: "mp3_48000_192" | "mp3_48000_320" | "mp3_44100_256" | "mp3" | "wav" | "provider_original";
  compiler_version: string;
  vocal_status: "required" | "forbidden" | "undecided";
  duration_mode: GenerationDurationMode;
  duration_ms: number;
  duration_contract?: "exact_requested" | "provider_inferred_target";
  projection_route?: GenerationProjectionRoute | null;
  input_brief_sha256?: string | null;
  intent_sha256?: string | null;
  projection_contract_status?: "LEGACY_HASH_ONLY" | "FROZEN_INTENT_V2";
  input_brief_snapshot?: Record<string, unknown> | null;
  intent_snapshot?: Record<string, unknown> | null;
  projection_coverage_snapshot?: Array<Record<string, unknown>> | null;
  projection_loss_snapshot?: Record<string, unknown> | null;
  projection_coverage_sha256?: string | null;
  authorization_binding_version?: "authorization-binding-v1" | "authorization-binding-v2";
  request_payload: Record<string, unknown>;
  payload_sha256?: string;
  lyrics_sha256?: string | null;
  request_sha256: string;
  local_idempotency_key_hash: string;
  quote: GenerationQuote;
  terms_attested: boolean;
  status: GenerationJobStatus;
  provider_song_id: string | null;
  provider_output_ids: string[];
  provider_completion_status: string | null;
  provider_callback_delivery_status:
    | "NOT_APPLICABLE"
    | "CALLBACK_DELIVERY_NOT_USED"
    | "CALLBACK_DELIVERY_DEGRADED"
    | null;
  provider_reported_duration_ms: number | null;
  take_id: string | null;
  take_ids: string[];
  quarantine_path: string | null;
  quarantine_paths: string[];
  error: { code: string; message: string; ambiguous_submission: boolean } | null;
  created_at: string;
  authorized_at: string | null;
  submitted_at: string | null;
  completed_at: string | null;
}

export interface GenerationProjectionPreview {
  version: "generation-projection-preview-v1";
  input_brief: Record<string, unknown>;
  input_brief_sha256: string;
  intent: Record<string, unknown>;
  intent_sha256: string;
  projection: {
    version: "provider-projection-v1";
    projection_mode: "EXACT_LOCAL_PREVIEW";
    route: GenerationProjectionRoute;
    adapter: GenerationAdapterId;
    provider: GenerationProviderId;
    model_id: GenerationModelId;
    output_format: "mp3_48000_192" | "mp3_44100_256" | "mp3";
    compiler_version: string;
    duration_mode: GenerationDurationMode;
    duration_ms: number;
    duration_contract: "exact_requested" | "provider_inferred_target";
    input_brief_sha256: string;
    intent_sha256: string;
    payload: Record<string, unknown>;
    payload_sha256: string;
    billing: GenerationQuote;
    intent_coverage: Array<Record<string, unknown>>;
    projection_loss: Record<string, unknown>;
    credential_reads: 0;
    repository_writes: 0;
    external_requests: 0;
  };
}

export interface UnknownSubmissionReconciliation {
  version: "unknown-submission-reconciliation-v1";
  contract_sha256: string;
  unknown_job_snapshot_sha256: string;
  job_lineage_sha256: string;
  generation_job_id: string;
  project_id: string;
  run_id: string;
  source_revision: number;
  adapter: GenerationAdapterId;
  provider: GenerationProviderId;
  model_id: GenerationModelId;
  output_format: "mp3_48000_192" | "mp3_44100_256" | "mp3";
  request_sha256: string;
  payload_sha256: string;
  local_idempotency_key_hash: string;
  submitted_at: string;
  unknown_completed_at: string | null;
  provider_result_id: string | null;
  quarantine_path: string | null;
  original_unknown_error: { code: string; message: string; ambiguous_submission: true; error_sha256: string };
  provider_lookup_capability: "NOT_INTEGRATED" | "USER_TASK_ID_REQUIRED" | "GET_ONLY_KNOWN_TASK";
  provider_lookup_external_requests: 0;
  provider_console_review_required: true;
  provider_result_reference_available: boolean;
  quarantined_file_available: boolean;
  allowed_actions: string[];
  forbidden_actions: string[];
  blind_retry_allowed: false;
  automatic_retry_requests: 0;
  new_generation_requires_new_job: true;
  new_generation_requires_new_authorization: true;
  credential_reads: 0;
  repository_writes: 0;
  external_requests: 0;
  effect_boundary: string;
}

export interface GenerationReconciliationRecord {
  version: "generation-reconciliation-record-v1";
  record_sha256: string;
  contract_sha256: string;
  unknown_job_snapshot_sha256: string;
  job_lineage_sha256: string;
  generation_job_id: string;
  project_id: string;
  run_id: string;
  source_revision: number;
  adapter: GenerationAdapterId;
  provider: GenerationProviderId;
  model_id: GenerationModelId;
  output_format: "mp3_48000_192" | "mp3_44100_256" | "mp3";
  request_sha256: string;
  payload_sha256: string;
  local_idempotency_key_hash: string;
  provider_result_id: string | null;
  original_unknown_error: { code: string; message: string; ambiguous_submission: true; error_sha256: string };
  resolution: "MANUAL_AUDIO_IMPORT" | "PROVIDER_RESULT_NOT_FOUND";
  resolved_at: string;
  take_id: string | null;
  filename: string | null;
  file_sha256: string | null;
  file_size_bytes: number | null;
  physical_file_verification: "AUDIO_ASSET_STORE_VERIFIED" | null;
  user_confirmed_no_result: boolean | null;
  confirmation_method: "PROVIDER_CONSOLE" | null;
  take_origin: "manual_reconciliation" | null;
  blind_retry_allowed: false;
  automatic_retry_requests: 0;
  original_authorization_reusable: false;
  new_generation_requires_new_job: true;
  new_generation_requires_new_authorization: true;
  credential_reads: 0;
  repository_writes: 0;
  external_requests: 0;
  evidence_boundary: string;
}

export interface TasteEvidence {
  id: string;
  project_id: string;
  run_id: string;
  take_id: string | null;
  evidence_type: "run_selection" | "take_evaluation" | "take_acceptance";
  reason: string;
  attributes: string[];
  created_at: string;
}

export interface PersonalTasteEvidenceSource {
  evidence_id: string;
  evidence_kind: "take_evaluation" | "take_comparison" | "batch_selection";
  project_id: string;
  project_title: string;
  take_id: string | null;
  reason: string;
  score: number | null;
  favorite: boolean | null;
  created_at: string;
}

export interface PersonalTasteSignal {
  id: string;
  dimension: string;
  title: string;
  statement: string;
  status: "ACTIVE" | "MUTED" | "EVIDENCE_ONLY";
  confidence: "LOW" | "MEDIUM" | "USER_CONFIRMED";
  evidence_count: number;
  project_count: number;
  sources: PersonalTasteEvidenceSource[];
  applied_to_new_runs: boolean;
  control_reason: string | null;
  boundary: string;
}

export interface PersonalTasteProfile {
  version: "personal-taste-profile-v1";
  generated_at: string;
  eligible_project_count: number;
  eligible_evidence_count: number;
  excluded_evidence_count: number;
  active_signal_count: number;
  signals: PersonalTasteSignal[];
  boundary: string;
}

export interface AudioEvidenceMarker {
  id: string;
  project_id: string;
  take_id: string;
  start_ms: number;
  end_ms: number;
  arrangement_section_ref: string | null;
  lyric_section_ref: string | null;
  category:
    | "observation"
    | "issue"
    | "strength"
    | "question"
    | "transition"
    | "lyrics"
    | "vocal"
    | "arrangement"
    | "mix"
    | "other";
  observation: string;
  confidence: number;
  source: "manual" | "deterministic_analysis" | "model_analysis";
  intentional_artifact: boolean;
  user_verdict: "confirmed" | "dismissed" | "preserve" | "fix" | null;
  created_at: string;
  updated_at: string;
}

export interface MediaHealthEntry {
  project_id: string;
  asset_id: string;
  asset_type: "creative_source" | "take";
  filename: string;
  status: "READY" | "MISSING" | "SIZE_MISMATCH" | "CHECKSUM_MISMATCH" | "UNREADABLE";
  reason: string;
  expected_size_bytes: number;
  observed_size_bytes: number | null;
  checksum_verified: boolean;
}

export interface MediaHealthReport {
  status: "READY" | "DEGRADED";
  project_id: string | null;
  checked_at: string;
  checksum_verification: "FULL" | "SKIPPED";
  entries: MediaHealthEntry[];
  ready_count: number;
  degraded_count: number;
}

export interface TakeAcceptanceAssessment {
  id: string;
  project_id: string;
  take_id: string;
  run_id: string;
  work_order_sha256: string;
  criteria: Array<{
    criterion_id: string;
    layer: "contract" | "creative" | "physical" | "music" | "user";
    dimension: string;
    requirement: string;
    hard_failure: boolean;
    status: "PASS" | "FAIL" | "NEEDS_REVIEW" | "NOT_APPLICABLE";
    rationale: string;
    evidence_marker_ids: string[];
    source: "deterministic" | "direction_contract" | "human_review";
  }>;
  user_verdict: "PENDING" | "ACCEPT" | "REJECT";
  user_reason: string | null;
  overall_status: "BLOCKED" | "NEEDS_REVIEW" | "REJECTED" | "ACCEPTED";
  created_at: string;
  updated_at: string;
}

export interface CreativeProject {
  schema_version: 17;
  id: string;
  revision: number;
  status: string;
  generation_status: string;
  created_at: string;
  updated_at: string;
  source: ProjectSource;
  source_assets: CreativeSourceAsset[];
  runs: DirectionRun[];
  selected_run_id: string | null;
  generation_batches?: GenerationBatch[];
  generation_jobs: GenerationJob[];
  takes: GenerationTake[];
  search_rounds: CreativeSearchRound[];
  audio_evidence: AudioEvidenceMarker[];
  take_acceptance: TakeAcceptanceAssessment[];
  taste_evidence: TasteEvidence[];
  take_comparisons?: TakeComparisonEvidence[];
  generation_reconciliations: GenerationReconciliationRecord[];
  lyric_translations: LyricTranslationArtifact[];
}

export interface ProjectSummary {
  id: string;
  title: string;
  display_title?: string | null;
  status: string;
  revision: number;
  created_at: string;
  updated_at: string;
  creation_mode: CreationMode;
  intent: string;
  target_duration_seconds: number;
  vocals: VocalMode;
  run_count: number;
  take_count: number;
  source_count: number;
  selected_run_status: string | null;
  latest_take_id: string | null;
  cover_asset_id: string | null;
  cover_filename: string | null;
}

export interface TrashEntry {
  id: string;
  title: string;
  deleted_at: string;
  purge_at: string;
  revision: number;
  run_count: number;
  take_count: number;
  has_external_submission: boolean;
  restore_available: boolean;
}

export interface DeletePreview {
  id: string;
  title: string;
  can_trash: boolean;
  can_purge: boolean;
  reason: string;
  registered_media_count: number;
  external_submission_count: number;
  purge_warning: string;
}

export interface Health {
  status: "READY" | "DEGRADED";
  components: Record<string, string>;
}

export interface Capabilities {
  input_modalities: string[];
  agent_output_boundary: string;
  audio_understanding: string;
  music_generation: string;
  modes: Array<{
    id: CreationMode;
    label: string;
    vocal_support: "required" | "optional" | "forbidden";
    planned_outputs: string[];
    constraints: string[];
  }>;
}
