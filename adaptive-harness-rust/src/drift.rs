use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PageHinkleyDetector {
    pub delta: f64,
    pub threshold: f64,
    pub min_observations: usize,
    pub count: usize,
    pub mean: f64,
    pub cum_diff: f64,
    pub max_cum_diff: f64,
    pub alarmed: bool,
}

impl PageHinkleyDetector {
    pub fn new(delta: f64, threshold: f64, min_observations: usize) -> Self {
        Self {
            delta,
            threshold,
            min_observations,
            count: 0,
            mean: 0.0,
            cum_diff: 0.0,
            max_cum_diff: 0.0,
            alarmed: false,
        }
    }

    pub fn observe_drop(&mut self, value: f64) -> (bool, f64) {
        self.count += 1;
        self.mean += (value - self.mean) / (self.count as f64);
        self.cum_diff += self.mean - value - self.delta;
        if self.cum_diff < 0.0 {
            self.cum_diff = 0.0;
        }
        if self.cum_diff > self.max_cum_diff {
            self.max_cum_diff = self.cum_diff;
        }
        if self.count >= self.min_observations && self.cum_diff >= self.threshold {
            self.alarmed = true;
        }
        (self.alarmed, self.cum_diff)
    }

    pub fn reset(&mut self) {
        self.count = 0;
        self.mean = 0.0;
        self.cum_diff = 0.0;
        self.max_cum_diff = 0.0;
        self.alarmed = false;
    }
}
