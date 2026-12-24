use crate::canonical::canonical_sha256;
use serde_json::json;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

pub const FEATURE_VERSION: &str = "f2";
pub const DIMENSION: usize = 19;

pub const CATEGORIES: [&str; 10] = [
    "research",
    "design",
    "implement",
    "analyze",
    "transform",
    "verify",
    "document",
    "coordinate",
    "explain",
    "general",
];

#[derive(Debug, Error, PartialEq)]
pub enum ContractError {
    #[error("fail-closed: zero eligible arms satisfy capability, tool, and quarantine gates")]
    NoEligibleArms,
    #[error("fail-closed: critical default arm `{0}` is ineligible or quarantined")]
    IneligibleCriticalDefault(String),
    #[error("invalid probability distribution: {0}")]
    InvalidDistribution(String),
    #[error("invalid budget configuration for `{0}`")]
    InvalidBudget(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Criticality {
    Standard,
    Critical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeedbackState {
    Pending,
    Unknown,
    VerifiedSuccess,
    VerifiedFailure,
    Reconciled,
    Rejected,
    Expired,
}

impl FeedbackState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Unknown => "unknown",
            Self::VerifiedSuccess => "verified_success",
            Self::VerifiedFailure => "verified_failure",
            Self::Reconciled => "reconciled",
            Self::Rejected => "rejected",
            Self::Expired => "expired",
        }
    }

    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "pending" => Some(Self::Pending),
            "unknown" => Some(Self::Unknown),
            "verified_success" => Some(Self::VerifiedSuccess),
            "verified_failure" => Some(Self::VerifiedFailure),
            "reconciled" => Some(Self::Reconciled),
            "rejected" => Some(Self::Rejected),
            "expired" => Some(Self::Expired),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyStage {
    Draft,
    Shadow,
    Canary,
    Active,
    Quarantined,
    RolledBack,
}

impl PolicyStage {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Draft => "draft",
            Self::Shadow => "shadow",
            Self::Canary => "canary",
            Self::Active => "active",
            Self::Quarantined => "quarantined",
            Self::RolledBack => "rolled_back",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskSpec {
    pub task_id: String,
    pub objective: String,
    pub category: String,
    pub domain: String,
    pub criticality: Criticality,
    pub instructions: Vec<String>,
    pub constraints: Vec<String>,
    pub context: Vec<String>,
    pub has_output_schema: bool,
    pub has_acceptance: bool,
    pub required_tools: Vec<String>,
    pub required_capabilities: Vec<String>,
    pub difficulty_hint: Option<f64>,
}

impl TaskSpec {
    pub fn is_critical(&self) -> bool {
        if self.criticality == Criticality::Critical {
            return true;
        }
        if matches!(
            self.domain.as_str(),
            "scientific" | "mathematical" | "biomedical" | "security"
        ) {
            return true;
        }
        let combined = format!(
            "{} {} {}",
            self.objective,
            self.instructions.join(" "),
            self.constraints.join(" ")
        )
        .to_ascii_lowercase();
        const PROTECTED_TERMS: [&str; 15] = [
            "patient",
            "patients",
            "clinical",
            "diagnosis",
            "adverse event",
            "p-value",
            "confidence interval",
            "hypothesis test",
            "theorem",
            "proof",
            "vulnerability",
            "exploit",
            "credential",
            "credentials",
            "encryption key",
        ];
        PROTECTED_TERMS.iter().any(|term| combined.contains(term))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmSpec {
    pub arm_id: String,
    pub model_id: String,
    pub template: String,
    pub compression: String,
    pub max_output_tokens: u32,
    pub capabilities: BTreeSet<String>,
    pub allowed_tools: BTreeSet<String>,
    pub quarantined: bool,
}

pub fn filter_eligible_arms(task: &TaskSpec, arms: &[ArmSpec]) -> Result<Vec<String>, ContractError> {
    let mut eligible: Vec<String> = arms
        .iter()
        .filter(|arm| {
            !arm.quarantined
                && task
                    .required_capabilities
                    .iter()
                    .all(|cap| arm.capabilities.contains(cap))
                && task
                    .required_tools
                    .iter()
                    .all(|tool| arm.allowed_tools.contains(tool))
        })
        .map(|arm| arm.arm_id.clone())
        .collect();
    eligible.sort();
    eligible.dedup();
    if eligible.is_empty() {
        return Err(ContractError::NoEligibleArms);
    }
    Ok(eligible)
}

#[inline]
pub fn approx_tokens(text: &str) -> usize {
    let char_count = text.chars().count();
    (char_count + 3) / 4
}

pub fn featurize_f2(task: &TaskSpec, system_load: f64) -> [f64; DIMENSION] {
    let obj_tokens: usize = approx_tokens(&task.objective)
        + task.instructions.iter().map(|s| approx_tokens(s)).sum::<usize>();
    let ctx_tokens: usize = task.context.iter().map(|s| approx_tokens(s)).sum::<usize>();
    let diff = task.difficulty_hint.unwrap_or(0.5).clamp(0.0, 1.0);
    let load = system_load.clamp(0.0, 1.0);

    let mut out = [0.0f64; DIMENSION];
    out[0] = 1.0;
    for (idx, cat) in CATEGORIES.iter().enumerate() {
        out[1 + idx] = if task.category == *cat { 1.0 } else { 0.0 };
    }
    out[11] = ((1.0 + obj_tokens as f64).ln() / 8.0).min(1.0);
    out[12] = ((1.0 + ctx_tokens as f64).ln() / 10.0).min(1.0);
    out[13] = if task.has_output_schema { 1.0 } else { 0.0 };
    out[14] = ((task.constraints.len() as f64) / 8.0).min(1.0);
    out[15] = if !task.required_tools.is_empty() { 1.0 } else { 0.0 };
    out[16] = if task.has_acceptance { 1.0 } else { 0.0 };
    out[17] = diff;
    out[18] = load;
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionMetrics {
    pub tokens_in: u64,
    pub tokens_out: u64,
    pub latency_ms: f64,
    pub cost_usd: f64,
    pub tool_calls: u32,
    pub memory_mib_s: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjectiveSpec {
    pub weights: BTreeMap<String, f64>,
    pub budgets: BTreeMap<String, f64>,
}

impl Default for ObjectiveSpec {
    fn default() -> Self {
        let mut weights = BTreeMap::new();
        weights.insert("tokens".into(), 0.15);
        weights.insert("latency_ms".into(), 0.15);
        weights.insert("cost_usd".into(), 0.20);
        weights.insert("tool_calls".into(), 0.05);

        let mut budgets = BTreeMap::new();
        budgets.insert("tokens".into(), 3000.0);
        budgets.insert("latency_ms".into(), 8000.0);
        budgets.insert("cost_usd".into(), 0.008);
        budgets.insert("tool_calls".into(), 8.0);

        Self { weights, budgets }
    }
}

impl ObjectiveSpec {
    pub fn penalty(&self, m: &ExecutionMetrics) -> Result<f64, ContractError> {
        let mut total = 0.0;
        for (name, weight) in &self.weights {
            let budget = self
                .budgets
                .get(name)
                .copied()
                .ok_or_else(|| ContractError::InvalidBudget(name.clone()))?;
            if !budget.is_finite() || budget <= 0.0 {
                return Err(ContractError::InvalidBudget(name.clone()));
            }
            let obs = match name.as_str() {
                "tokens" => (m.tokens_in + m.tokens_out) as f64,
                "latency_ms" => m.latency_ms,
                "cost_usd" => m.cost_usd,
                "tool_calls" => m.tool_calls as f64,
                "memory_mib_s" => m.memory_mib_s.unwrap_or(0.0),
                other => return Err(ContractError::InvalidBudget(other.to_string())),
            };
            if !obs.is_finite() || obs < 0.0 {
                return Err(ContractError::InvalidBudget(name.clone()));
            }
            total += weight * (obs / budget).clamp(0.0, 1.0);
        }
        Ok(total)
    }

    pub fn reward(&self, quality: f64, m: &ExecutionMetrics) -> Result<f64, ContractError> {
        let q = quality.clamp(0.0, 1.0);
        let p = self.penalty(m)?;
        Ok((q * (1.0 - p)).clamp(0.0, 1.0))
    }
}

impl ArmSpec {
    /// Deterministic RFC-8785 SHA-256 strategy fingerprint (excludes runtime `quarantined` flag).
    pub fn strategy_sha256(&self) -> String {
        let capabilities: Vec<&String> = self.capabilities.iter().collect();
        let allowed_tools: Vec<&String> = self.allowed_tools.iter().collect();
        let val = json!({
            "arm_id": self.arm_id,
            "model_id": self.model_id,
            "template": self.template,
            "compression": self.compression,
            "max_output_tokens": self.max_output_tokens,
            "capabilities": capabilities,
            "allowed_tools": allowed_tools,
        });
        canonical_sha256(&val).expect("ArmSpec fields are finite canonical JSON")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryAttempt {
    pub arm_id: String,
    pub arm_sha256: String,
    pub passed: bool,
    pub quality: Option<f64>,
    pub weight: f64,
    pub error_class: Option<String>,
    pub metrics: ExecutionMetrics,
}
