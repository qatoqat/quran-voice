/// Energy VAD. The noise floor is the minimum over ~10 s, capped by a slow estimate learned from
/// silent frames, so long unbroken recitation is not mistaken for a new floor.
pub struct Vad {
    history: Vec<f32>,
    pos: usize,
    filled: usize,
    hang: u32,
    noise: Option<f32>,
}

impl Default for Vad {
    fn default() -> Self {
        Self { history: vec![0.0; 250], pos: 0, filled: 0, hang: 0, noise: None }
    }
}

const MARGIN: f32 = 2.0;
const HANGOVER: u32 = 3;

impl Vad {
    pub fn push(&mut self, energy: f32) -> bool {
        self.history[self.pos] = energy;
        self.pos = (self.pos + 1) % self.history.len();
        self.filled = (self.filled + 1).min(self.history.len());
        let window_min = self.history[..self.filled].iter().cloned().fold(f32::INFINITY, f32::min);
        let noise = *self.noise.get_or_insert(energy);
        let floor = window_min.min(noise + 1.0);
        let voiced = energy > floor + MARGIN;
        let n = self.noise.as_mut().unwrap();
        if !voiced {
            *n += 0.05 * (energy - *n);
        } else {
            *n += 0.0002 * (energy - *n);
        }
        if voiced {
            self.hang = HANGOVER;
            true
        } else if self.hang > 0 {
            self.hang -= 1;
            true
        } else {
            false
        }
    }
}
