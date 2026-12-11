//! `Tracker::push` before the dense pass (with the `update_display`, `best` and `jumps` it calls) and
//! `Chain::slide_edges` before its self-pair skip, verbatim: the references the fast code must match
//! bit for bit.
use super::*;

impl Tracker {
    pub(crate) fn best_reference(&self) -> usize {
        self.alpha.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0)
    }

    /// Landing distribution for jumps, relative to the best word `m`, as sparse (position, mass).
    fn jumps_reference(&self, m: u32, mass: f32, searching: bool, out: &mut Vec<(usize, f32)>) {
        out.clear();
        let ch = &self.chain;
        // While searching, `visible_search` of the mass goes to the page the reader has open.
        let page = if searching && self.visible.is_some() { self.exp.visible_search } else { 0.0 };
        let k = 1.0 - page;
        let v = ch.verse[m as usize] as usize;
        let back_from = ch.verse_first_word[v.saturating_sub(3)];
        let fwd_to = ch.verse_first_word.get(v + 3).copied().unwrap_or(ch.words() as u32);
        let share = |range: std::ops::Range<u32>, w: &dyn Fn(u32) -> f32, s: f32, out: &mut Vec<(usize, f32)>| {
            let tot: f32 = range.clone().map(w).sum();
            if tot > 0.0 {
                for wi in range {
                    out.push((ch.word_start[wi as usize] as usize, mass * s * w(wi) / tot));
                }
            }
        };
        share(back_from..m + 1, &|wi| ch.entry[wi as usize] * (-((m - wi) as f32) / 25.0).exp(), 0.70 * k, out);
        share(m + 1..fwd_to, &|wi| ch.entry[wi as usize] * (-((wi - m) as f32) / 8.0).exp(), 0.12 * k, out);
        if let Some(vis) = &self.visible {
            share(vis.clone(), &|wi| ch.entry[wi as usize], 0.08 * k + page, out);
        }
        let (s, _, _) = ch.loc[m as usize];
        let surah_first = ch.verse_first_word[ch.verse[m as usize] as usize - (ch.loc[m as usize].1 as usize - 1)];
        let surah_end = (surah_first..ch.words() as u32).find(|&w| ch.loc[w as usize].0 != s).unwrap_or(ch.words() as u32);
        share(surah_first..surah_end, &|wi| ch.entry[wi as usize], 0.05 * k, out);
        if (s, ch.loc[m as usize].1) == (1, 1) {
            share(0..ch.words() as u32, &|wi| if ch.loc[wi as usize].1 == 1 && ch.loc[wi as usize].2 == 1 { 1.0 } else { 0.0 }, 0.3 * k, out);
        }
        // A reader who paused at an ayah's end may finish with ṣadaqa-llāhu-l-ʿaẓīm, and at a surah's end
        // go on with the basmala (only after a pause there: offered at every onset they cost the next
        // ayah's start some confidence).
        let next_verse = ch.verse_first_word.get(v + 1).copied();
        if !searching && s > 0 && self.end_pause == Some(m) && next_verse.is_none_or(|w| w == m + 1) {
            for &c in &self.closings {
                out.push((c, mass * 0.03 * k));
            }
            if next_verse.is_none_or(|w| ch.loc[w as usize].0 != s) {
                out.push((self.basmala_start, mass * 0.1 * k));
                if s >= 92 {
                    for &(f, _) in &self.takbirs {
                        out.push((f, mass * 0.05 * k));
                    }
                }
            }
        }
    }

    /// Feeds one 40 ms frame of log-posteriors and its log-mel energy.
    pub(crate) fn push_reference(&mut self, logp: &[f32], energy: f32) -> Option<Pointer> {
        let raw: Vec<f32> = logp.iter().take(C).map(|v| v.exp()).collect();
        let p: Vec<f32> = if self.opts.kappa == 1.0 {
            raw.clone()
        } else {
            let t: Vec<f32> = logp.iter().take(C).map(|v| (v * self.opts.kappa).exp()).collect();
            let z: f32 = t.iter().sum();
            t.iter().map(|v| v / z).collect()
        };
        // Non-blank posterior mass of this frame; evidence is judged on its sum over 0.6 s, not on
        // single sharp peaks, which a partly trained or uncertain model rarely produces.
        let peak = raw[1..].iter().cloned().fold(0.0, f32::max);
        self.peak_recent[(self.frame % EVIDENCE_FRAMES as u64) as usize] = peak;
        // Speech if the energy VAD says so, or the model is emitting phones: the energy floor alone
        // cannot tell when a recording starts mid-recitation.
        let n = EVIDENCE_FRAMES as u64;
        let phones = (0..8).any(|k| self.peak_recent[((self.frame + n - k) % n) as usize] > 0.3);
        let vad_voiced = self.vad.push(energy);
        let voiced = vad_voiced || (self.frame >= 8 && phones);
        // QV_X_END_WAIT: after a pause on an ayah's last word, sound with no phone in it is still the pause while the
        // filter is on that word.
        if peak > 0.3 {
            self.unheard = false;
        }
        self.held = self.unheard && self.paused_end == Some(self.chain.word[self.best_reference()]);
        self.vad_now = vad_voiced;
        // QV_X_ONSET_GAP: a breath, counted from the energy alone (a phone keeps `voiced` on for 8
        // frames, so a 0.4 s breath never made an onset), arms the onset jump; it fires on the first
        // confident phone after it, where the landing's emission says which word starts (the first
        // voiced frame is mostly blank).
        if self.exp.onset_gap > 0 {
            self.vad_silent = if vad_voiced { 0 } else { self.vad_silent + 1 };
            if self.vad_silent >= self.exp.onset_gap {
                self.armed = true;
            }
        }
        // The reader's speech level, from frames with a confident phone. Sound far below it with no phones
        // is a room, not a reader: nothing moves the pointer on it without evidence (the drift, the push,
        // the next ayah shown at an onset). The energy VAD alone, judged against the quietest moment of
        // the last 10 s, calls a slightly louder silence speech. QV_X_SPEECH_DROP: how far below, in
        // log-mel units (0 = off).
        if peak > 0.3 {
            self.speech_level = Some(self.speech_level.map_or(energy, |l| l + (energy - l) * 0.02));
        }
        let drop = self.exp.speech_drop;
        let speechy = phones || drop <= 0.0 || self.speech_level.is_none_or(|l| energy > l - drop);
        self.speechy = speechy;
        let onset = voiced && self.silent_frames >= 8;
        if self.armed && vad_voiced && peak > 0.3 {
            self.armed = false;
            self.fire = true;
        }
        self.silent_frames = if voiced { 0 } else { self.silent_frames + 1 };
        if peak > 0.15 {
            self.last_peak = self.frame;
        }
        let best_now = self.best_reference();
        let evidence = if self.exp.drift_gap == 0 {
            self.peak_recent.iter().any(|&x| x > 0.15)
        } else {
            // A held madd sounds on with no new peak for up to ~2 s (six counts), so near one the
            // long window stays; elsewhere voiced audio with no peak for `drift_gap` frames is speech
            // the model cannot read (noise, mumbling, an unfamiliar voice): the pointer drifts on.
            use qv_text::phonemize::{MADD_NONE, MADD_TABII};
            let ch = &self.chain;
            let near = best_now..(best_now + 3).min(ch.len());
            // Held sounds short of a long madd: a natural madd, the ghunnah nasal, a doubled m or n.
            let held = |k: usize| {
                let u = qv_text::units::name(ch.unit[k]);
                ch.madd[k] == MADD_TABII || u == "N" || (matches!(u, "m" | "n") && k + 1 < ch.len() && ch.unit[k + 1] == ch.unit[k])
            };
            let window = if near.clone().any(|k| !matches!(ch.madd[k], MADD_NONE | MADD_TABII)) {
                EVIDENCE_FRAMES as u64
            } else if near.into_iter().any(held) {
                (self.exp.drift_gap * 3 / 2).min(EVIDENCE_FRAMES as u64)
            } else {
                self.exp.drift_gap
            };
            self.frame.saturating_sub(self.last_peak) <= window
        };
        let q_peaks = if !voiced || evidence {
            self.q + (1.0 - self.q) * 0.5
        } else if speechy && !self.held {
            self.q * 0.95
        } else {
            self.q
        };
        // Fit gate: confident phones that the hypothesis cannot explain (a stretch the model
        // mishears) are no better than no phones. A poor fit for ~1 s lowers q, so the pointer
        // drifts at the reader's speed instead of sticking; a good fit restores it.
        // Vowels occur in nearly every word, so only consonant spikes can show which word the
        // audio is in.
        let (cons_unit, cons_peak) = raw.iter().enumerate().skip(1)
            .filter(|(u, _)| !matches!(qv_text::units::name(*u as u8), "a" | "i" | "u" | "A" | "I" | "U"))
            .fold((0usize, 0f32), |b, (u, &v)| if v > b.1 { (u, v) } else { b });
        let state_prev = self.shown.map(|s| s.state);
        if best_now.abs_diff(self.last_best) > 60 || onset || matches!(state_prev, Some(State::Searching) | None) {
            self.fit = 1.0;
        }
        self.last_best = best_now;
        if cons_peak > 0.5 {
            let _ = cons_unit;
            let ch = &self.chain;
            let n = self.alpha.len();
            let (lo, hi) = (best_now.saturating_sub(30), (best_now + 31).min(n));
            let (mut explain, mut mass) = (0.0, 0.0);
            for j in lo..hi {
                let a = self.alpha[j];
                let mut e = raw[ch.unit[j] as usize];
                if ch.alt[j] > 0 {
                    e = e.max(raw[ch.alt[j] as usize]);
                }
                for k in 1..=2 {
                    if j + k < n {
                        e = e.max(raw[ch.unit[j + k] as usize]);
                    }
                }
                explain += a * e;
                mass += a;
            }
            if mass > 1e-6 {
                self.fit += ((explain / mass / cons_peak).min(1.0) - self.fit) * 0.15;
            }
        }
        // Push strength: a poorly fitting top mode is carried forward at reading speed.
        let following = matches!(state_prev, Some(State::Locked | State::Drifting | State::Tentative));
        // So is speech with no readable phones at all at a place the tracker is sure of
        // (QV_X_DRIFT): the blank it emits would otherwise pay for staying put. A tentative
        // place is not carried (a cold start on a held "alif lam mim" would be pushed off it).
        let blind = self.exp.drift_gap > 0 && !evidence && speechy && !self.held && matches!(state_prev, Some(State::Locked | State::Drifting));
        // The push grows over a second window: a breath just past the first barely moves it, seconds
        // of noise do.
        let gap = self.frame.saturating_sub(self.last_peak) as f32;
        let ramp = ((gap - self.exp.drift_gap as f32) / self.exp.drift_gap.max(1) as f32).clamp(0.0, 1.0);
        let u = if voiced && self.silent_frames < 5 && following {
            if blind { ramp.max(((0.40 - self.fit) / 0.25).clamp(0.0, 1.0)) } else { ((0.40 - self.fit) / 0.25).clamp(0.0, 1.0) }
        } else {
            0.0
        };
        self.push += (u - self.push) * 0.2;
        let q_fit = if voiced { ((self.fit - 0.15) / 0.25).clamp(0.0, 1.0) } else { 1.0 };
        // The spike fit is tracked (see DESIGN §13, open item) but not yet used: feeding it into q
        // made re-acquisition worse on mismatched audio.
        let _ = (q_fit, QFIT_FLOOR);
        self.q = q_peaks;
        let q = self.q;
        let temper = |x: f32| q * x + (1.0 - q) / C as f32;

        // Stay/advance weights. With good evidence the CTC posteriors already say when to advance,
        // so both weigh 1 (as in CTC's own forward pass); a speed-based duration prior here would
        // make every correct advance cost ~4x against lingering. As evidence fades the weights
        // blend into the reader's speed, which is what drives drift. Silence stops advancing.
        let a_speed = (self.speed * FRAME_SECS).min(0.6);
        let (w_stay, a) = if self.silent_frames >= 5 {
            (1.0, 0.0)
        } else {
            (q + (1.0 - q) * (1.0 - a_speed), q + (1.0 - q) * a_speed)
        };
        let state_was = self.shown.map(|s| s.state);
        let searching_was = state_was == Some(State::Searching) || state_was.is_none();
        let at_onset = !searching_was && if self.exp.onset_gap > 0 { std::mem::take(&mut self.fire) } else { onset };
        let lt = if searching_was {
            if voiced { self.opts.jump_search } else { 0.0 }
        } else if at_onset {
            self.opts.jump_onset
        } else if voiced {
            self.opts.jump_speech
        } else {
            0.0
        };
        // Poor fit may also mean the reader moved (a restart): allow more jump mass.
        let lt = lt.max(0.01 * self.push);
        let pa_full = self.push * a_speed;
        let (w_lo, w_hi) = (best_now.saturating_sub(30), best_now + 90);

        let free_opt = self.exp.free_opt;
        let opt_skip = if free_opt { 1.0 } else { 0.3 };
        let twin_credit = self.exp.twin_credit;
        let ch = &self.chain;
        let basmala_split = !self.exp.old_basmala;
        let fat2 = self.after_basmala.0;
        let (w_fat, w_pref, pref, next_start) = if basmala_split { self.basmala_targets() } else { (1.0, 0.0, Vec::new(), None) };
        let extras = &self.extras;
        let ext0 = extras.first().copied().unwrap_or(usize::MAX);
        let (blank, eps) = (p[0], self.opts.eps_ins);
        let n = ch.len();
        let mut emit = vec![0f32; n];
        let mut prev_stay = 1.0f32;
        for j in 0..n {
            let mut m = p[ch.unit[j] as usize] + if ch.alt[j] > 0 { p[ch.alt[j] as usize] } else { 0.0 };
            if twin_credit > 0.0 {
                let tw = self.twins[ch.unit[j] as usize];
                let pt = tw.iter().filter(|&&t| t > 0).map(|&t| p[t as usize]).fold(0.0, f32::max);
                m += twin_credit * pt;
            }
            emit[j] = m;
            let stay = blank + m + eps * (1.0 - blank - m).max(0.0);
            // Nothing flows into a formula outside the mushaf (the isti'adha after 114:6, ...) from the
            // verse before it in the chain.
            let from = |k: usize| j >= k && (j < ext0 || !extras.iter().any(|&s0| j >= s0 && j - k < s0));
            // After the basmala the reader may start any surah, not only al-Fatiha's next ayah: each move from it
            // into 1:2 keeps w_fat of its flow, the skips over its optional ending and 1:2's hamzat al-wasl too.
            let fat = |k: usize, x: f32| if basmala_split && j >= fat2 && j < fat2 + k { w_fat * x } else { x };
            let adv_in = fat(1, if from(1) { a * self.alpha[j - 1] } else { 0.0 });
            // Skips: optional units are free-ish; a missed phone (deletion) costs 0.1, two 0.02.
            let s2 = fat(2, if from(2) { (if ch.opt[j - 1] { opt_skip } else { 0.1 }) * a * self.alpha[j - 2] } else { 0.0 });
            let s3 = fat(3, if from(3) { (if ch.opt[j - 1] && ch.opt[j - 2] { opt_skip } else { 0.02 }) * a * self.alpha[j - 3] } else { 0.0 });
            // Three optional units in a row (pause-form tail + hamzat-wasl prefix).
            let s4 = fat(4, if free_opt && from(4) && ch.opt[j - 1] && ch.opt[j - 2] && ch.opt[j - 3] { a * self.alpha[j - 4] } else { 0.0 });
            let s3 = s3 + s4;
            // Likelihood-neutral transport: pushed mass pays the stay emission of where it came from,
            // so only position moves, not the evidence balance between places (DESIGN §14.2).
            // Never across the end of an ayah: a reader stops there, and going on needs evidence.
            let same_verse = |a: usize, b: usize| ch.verse[ch.word[a] as usize] == ch.verse[ch.word[b] as usize];
            let pa = if j >= w_lo && j <= w_hi && j + 1 < n && same_verse(j, j + 1) { pa_full } else { 0.0 };
            let pa_in = if j > w_lo && j <= w_hi + 1 && same_verse(j - 1, j) { pa_full } else { 0.0 };
            let pushed = if pa_in > 0.0 && from(1) { temper(prev_stay) * pa_in * self.alpha[j - 1] } else { 0.0 };
            prev_stay = stay;
            self.next[j] = (temper(stay) * w_stay * (1.0 - pa) * self.alpha[j] + temper(m) * (adv_in + s2 + s3) + pushed) * (1.0 - lt);
        }
        // Only after a pause or while searching: during continuous speech the per-frame jump mass
        // would land on blanks everywhere and flicker the display.
        // What 1:2 does not keep goes to the starts the reader may go on with, each as if it followed the basmala.
        if basmala_split && fat2 >= 4 && self.alpha[fat2 - 4..fat2].iter().any(|&x| x > 0.0) {
            let w_next = next_start.map_or(0.0, |(_, w)| w);
            let w_all = (1.0 - w_fat - w_pref - w_next).max(0.0) / self.after_basmala.1.len().max(1) as f32;
            let w_page = w_pref / pref.len().max(1) as f32;
            let targets = next_start.into_iter().chain(pref.iter().map(|&p| (p, w_page))).chain(self.after_basmala.1.iter().map(|&p| (p, w_all)));
            for (p, w) in targets {
                let x = basmala_moves(ch, &self.alpha, fat2, p, a, opt_skip, free_opt);
                for (i, &x) in x.iter().enumerate() {
                    self.next[p + i] += temper(emit[p + i]) * w * x * (1.0 - lt);
                }
            }
        }
        // The isti'adha leads to the basmala or straight to an ayah on the page being read (with no
        // page known, to any surah's start).
        if let Some((_, ie)) = self.ist {
            let out = a * self.alpha[ie] * (1.0 - lt);
            if out > 1e-9 {
                let b0 = self.basmala_start;
                self.next[b0] += temper(emit[b0]) * 0.35 * out;
                let n_t = if self.page_starts.is_empty() { self.after_basmala.1.len() } else { self.page_starts.len() };
                for i in 0..n_t {
                    let t = if self.page_starts.is_empty() { self.after_basmala.1[i] } else { self.page_starts[i] };
                    self.next[t] += temper(emit[t]) * 0.65 * out / n_t as f32;
                }
            }
        }
        // From the end of a surah from al-Layl on, part of the flow goes into the takbir (said right after
        // the surah, without a pause; after one, the onset jump leads there); the takbir leads to the
        // basmala, or straight to the next surah.
        if !self.takbirs.is_empty() {
            let n_forms = self.takbirs.len() as f32;
            for &(end, next) in &self.takbir_after {
                let out = a * self.alpha[end] * (1.0 - lt);
                if out > 1e-12 {
                    if next < self.extras.first().copied().unwrap_or(n) {
                        self.next[next] -= temper(emit[next]) * TAKBIR_SPLIT * out;
                    }
                    for &(f, _) in &self.takbirs {
                        self.next[f] += temper(emit[f]) * TAKBIR_SPLIT * out / n_forms;
                    }
                }
            }
            let next_surah = self.last_read.and_then(|l| {
                let s = self.chain.loc[l as usize].0 as usize;
                (s < 114).then(|| self.chain.word_start[self.surah_first[s + 1] as usize] as usize)
            });
            for &(_, fe) in &self.takbirs {
                let out = a * self.alpha[fe] * (1.0 - lt);
                if out > 1e-12 {
                    let b0 = self.basmala_start;
                    let direct = if next_surah.is_some() { 0.2 } else { 0.0 };
                    self.next[b0] += temper(emit[b0]) * (1.0 - direct) * out;
                    if let Some(t) = next_surah {
                        self.next[t] += temper(emit[t]) * direct * out;
                    }
                }
            }
        }
        // Look-alike continuations: part of the flow leaving a shared run's last word may continue
        // with the twin ayah's next word instead (a reader sliding into the other ayah), not one off the page
        // being read from it.
        let slide = self.exp.slide;
        if slide > 0.0 {
            let page = self.slide_page();
            for i in 0..self.slides.len() {
                let (je, jt, share) = self.slides[i];
                let m = self.alpha[je as usize];
                if m > 1e-6 && page.as_ref().is_none_or(|p| !p.contains(&ch.word[je as usize]) || p.contains(&ch.word[jt as usize])) {
                    self.next[jt as usize] += temper(emit[jt as usize]) * slide * share * a * m * (1.0 - lt);
                }
            }
        }
        let land_blank = (onset || matches!(state_was, Some(State::Searching) | None)) && std::env::var("QV_X_LAND").is_ok();
        if lt > 0.0 {
            let m = ch.word[self.best_reference()];
            let mut js = Vec::new();
            self.jumps_reference(m, lt, matches!(state_was, Some(State::Searching) | None), &mut js);
            // Experiment (off: -1.1 pt ayah-correct in the scenario bench): land a jump in the blank
            // before the word's first unit instead of on the unit's own spike.
            let land = |pos: usize| if land_blank { temper(blank + emit[pos]) } else { temper(emit[pos]) };
            for (pos, w) in js {
                self.next[pos] += land(pos) * w;
            }
            for (wi, g) in self.global.iter().enumerate() {
                let pos = ch.word_start[wi] as usize;
                self.next[pos] += land(pos) * lt * 0.05 * g;
            }
        }
        if at_onset {
            self.end_pause = None;
        }
        let sum: f32 = self.next.iter().sum();

        if sum > 0.0 && sum.is_finite() {
            let inv = 1.0 / sum;
            for (a, x) in self.alpha.iter_mut().zip(&self.next) {
                let v = x * inv;
                *a = if v < 1e-30 { 0.0 } else { v };
            }
        }
        self.frame += 1;
        if voiced {
            self.voiced_secs += FRAME_SECS;
        }
        self.phone = (self.exp.end_wait && peak > 0.3).then(|| raw[1..].iter().position(|&v| v == peak).map_or(0, |i| i as u8 + 1));
        self.update_display_reference(voiced)
    }

    fn update_display_reference(&mut self, voiced: bool) -> Option<Pointer> {
        let j = self.best_reference();
        let lo = j.saturating_sub(30);
        let hi = (j + 31).min(self.alpha.len());
        let mut c: f32 = self.alpha[lo..hi].iter().sum();
        // Equivalence class: modes whose recent context is identical to the best one's. Their mass
        // together is the confidence in *what* is being recited; which copy it is stays open.
        let mut equivalents: Vec<usize> = Vec::new();
        if c < 0.6 {
            let h = self.ctx[j];
            let mut k = 0;
            while k < self.alpha.len() {
                if self.ctx[k] == h && self.alpha[k] > 1e-4 && k.abs_diff(j) > 30 {
                    equivalents.push(k);
                    k += 30;
                } else {
                    k += 1;
                }
            }
            let extra: f32 = equivalents.iter().map(|&e| self.alpha[e.saturating_sub(30)..(e + 31).min(self.alpha.len())].iter().sum::<f32>()).sum();
            if c + extra < 0.4 {
                equivalents.clear();
            } else {
                c += extra;
            }
        }
        self.low_q_frames = if voiced && self.q < 0.3 { self.low_q_frames + 1 } else if self.q > 0.7 { 0 } else { self.low_q_frames };
        self.push_frames = if self.push > 0.5 { self.push_frames + 1 } else { 0 };
        let pushed_out = self.push_frames > 200;
        if pushed_out {
            self.push = 0.0;
            self.push_frames = 0;
            self.fit = 1.0;
        }
        let ambiguous = !equivalents.is_empty();
        let mut state = if c < 0.35 || self.low_q_frames > 200 || pushed_out {
            State::Searching
        } else if c < 0.6 || ambiguous {
            State::Tentative
        } else if (!voiced && self.silent_frames >= 5) || self.held {
            State::Paused
        } else if self.q < 0.3 || self.push > 0.5 {
            State::Drifting
        } else {
            State::Locked
        };
        if self.low_q_frames > 200 {
            self.speed = 4.8;
        }
        if state == State::Locked && self.q > 0.7 && voiced && self.push < 0.2 {
            match self.speed_anchor {
                Some((f0, j0)) if self.frame - f0 >= 25 => {
                    let secs = (self.frame - f0) as f32 * FRAME_SECS;
                    if j >= j0 && j - j0 < 40 {
                        let v = ((j - j0) as f32 / secs).clamp(2.5, 14.0);
                        let k = secs / 8.0;
                        self.speed += (v - self.speed) * k.min(1.0);
                    }
                    self.speed_anchor = Some((self.frame, j));
                }
                None => self.speed_anchor = Some((self.frame, j)),
                _ => {}
            }
        } else if state != State::Locked {
            self.speed_anchor = None;
        }
        let mut j = j;
        let mut alts = [0u32; 6];
        let mut n_alts = 0u8;
        if ambiguous {
            let mut cands: Vec<usize> = vec![j];
            cands.extend(&equivalents);
            let wd = |p: usize| self.chain.word[p];
            let vis = self.visible.clone();
            let last = self.last_locked;
            cands.sort_by_key(|&p| {
                let w = wd(p);
                let in_vis = vis.as_ref().is_some_and(|r| r.contains(&w));
                let dist = last.map_or(u32::MAX, |l| l.abs_diff(w));
                (!in_vis, dist, p)
            });
            j = cands[0];
            for &p in cands[1..].iter().take(6) {
                alts[n_alts as usize] = wd(p);
                n_alts += 1;
            }
        }
        if state == State::Locked {
            let w = self.chain.word[j];
            self.last_locked = Some(w);
            let l = self.chain.loc[w as usize];
            if l.0 > 0 && (l.0, l.1) != (1, 1) {
                self.last_read = Some(w);
            }
        }
        // Whole phones only, rounded down: offline, even one phone of lead moves the shown word to the
        // next one early (exact-word 93.6% → 78.8% on held-out Ya-Sin), so only real latency is projected.
        let lead = if matches!(state, State::Locked) { (self.speed * self.opts.lead_secs).floor() as usize } else { 0 };
        // The lead stays inside the ayah: past its end the reader may be silent.
        let ch = &self.chain;
        let v = ch.verse[ch.word[j] as usize] as usize;
        let verse_end = ch.verse_first_word.get(v + 1).map_or(ch.len(), |&w| ch.word_start[w as usize] as usize).saturating_sub(1);
        let jd = (j + lead).min(verse_end.max(j)).min(self.alpha.len() - 1);
        let mut word = self.chain.word[jd];
        // Word-level decision: the word holding the most probability near the best position, not
        // the word of the single best position (split mass at a boundary made that a coin flip).
        if lead == 0 && std::env::var("QV_POSITION_ARGMAX").is_err() {
            let (a, b) = (j.saturating_sub(24), (j + 25).min(self.alpha.len()));
            let mut best_w = (word, 0f32);
            let mut k = a;
            while k < b {
                let w = self.chain.word[k];
                let mut m = 0f32;
                while k < b && self.chain.word[k] == w {
                    m += self.alpha[k];
                    k += 1;
                }
                if m > best_w.1 {
                    best_w = (w, m);
                }
            }
            word = best_w.0;
        }

        // Anticipation: a reader who pauses on an ayah's last word and speaks again is almost
        // always starting the next ayah; show it from the onset (display only, the filter decides).
        let wj = self.chain.word[j];
        let last_of_ayah = self.chain.verse.get(wj as usize + 1).is_none_or(|&v| v != self.chain.verse[wj as usize]);
        if state == State::Paused {
            self.paused_end = last_of_ayah.then_some(wj);
            self.end_pause = self.paused_end;
            // QV_X_END_WAIT: an ayah start shown on evidence stays through a pause.
            if !self.exp.end_wait {
                self.anticipate = None;
            }
            if !self.held {
                self.unheard = self.exp.end_wait && last_of_ayah;
            }
        } else if self.exp.end_wait && self.exp.anticipate_strict {
            // Only evidence shows the next ayah: a phone of its opening, or any other while the energy VAD hears voice;
            // one of the paused word's own keeps waiting, and so does any other heard without that voice.
            if let (Some(pw), Some(u)) = (self.paused_end, self.phone) {
                let ch = &self.chain;
                let has = |k: usize| ch.unit[k] == u || ch.alt[k] == u;
                let end = ch.word_start.get(pw as usize + 1).map_or(ch.len(), |&x| x as usize);
                let own = pw == wj && (self.best_reference()..end).any(has);
                let opening = (end..(end + 3).min(ch.len())).any(has);
                if !own && (opening || self.vad_now) {
                    self.paused_end = None;
                    let basmala = ch.loc[wj as usize].0 == 1 && ch.loc[wj as usize].1 == 1;
                    if pw == wj && !basmala && state == State::Locked && leads_on(ch, wj) {
                        self.anticipate = Some((wj + 1, 150));
                    }
                }
            }
        } else if voiced && self.speechy && self.exp.anticipate_strict {
            // Fires only if the filter is still on the word the reader paused on; a stale flag
            // would otherwise show the next ayah early at the following ayah's last word.
            if let Some(pw) = self.paused_end.take() {
                let basmala = self.chain.loc[wj as usize].0 == 1 && self.chain.loc[wj as usize].1 == 1;
                if pw == wj && !basmala && state == State::Locked && leads_on(&self.chain, wj) {
                    self.anticipate = Some((wj + 1, 150));
                }
            }
        } else if voiced && self.speechy && self.paused_end.is_some() && state == State::Locked && last_of_ayah {
            self.paused_end = None;
            if leads_on(&self.chain, wj) {
                self.anticipate = Some((wj + 1, 50));
            }
        }
        if let Some((w_next, left)) = self.anticipate {
            let kept = state == State::Locked || (self.exp.end_wait && state == State::Paused);
            if wj >= w_next || left == 0 || !kept {
                self.anticipate = None;
            } else if wj + 1 == w_next {
                word = w_next;
                self.anticipate = Some((w_next, left - u32::from(state == State::Locked)));
            } else {
                self.anticipate = None;
            }
        }

        if let Some(prev) = self.shown {
            let backwards = word < prev.word && prev.state != State::Searching;
            if backwards {
                // QV_X_BACK=<frames>: the count goes on while the reader moves through the restarted
                // phrase (the target within two words of where it landed), and needs fewer frames.
                let back = self.exp.back_frames;
                let held = match self.pending_back {
                    Some((w, n)) if w == word || (back > 0 && (w..=w + 2).contains(&word)) => n + 1,
                    _ => 1,
                };
                let anchor = if back > 0 { self.pending_back.map_or(word, |(w, _)| if (w..=w + 2).contains(&word) { w } else { word }) } else { word };
                self.pending_back = Some((anchor, held));
                if held < if back > 0 { back } else { 10 } || c < 0.6 {
                    word = prev.word;
                    if state == State::Locked {
                        state = State::Tentative;
                    }
                }
            } else {
                self.pending_back = None;
            }
        }
        let letter = if self.chain.word[jd] == word { self.chain.letter[jd] } else { self.shown.map_or(0, |s| s.letter) };
        // A jump from the end of a shared run to the word after its twin is a slide into the
        // look-alike ayah (a common memorisation mistake). It is reported once the pointer has
        // stayed Locked in the twin for a second and moved past its first word (brief wrong jumps
        // and drifting after the reader stops are not slides), then shown for ~3 s.
        if let Some(prev) = self.shown
            && !(prev.word..=prev.word + 3).contains(&word)
        {
            let ch = &self.chain;
            // Established in A: the last unique word shown is in A or the two ayahs before it
            // (the display may already have run a word or two past the shared run).
            let context = |f: u32| {
                self.last_unique.is_some_and(|u| {
                    let (vu, vf) = (ch.verse[u as usize], ch.verse[f as usize]);
                    u <= f + 2 && ch.loc[u as usize].0 == ch.loc[f as usize].0 && vu <= vf + 1 && vf.saturating_sub(vu) <= 2
                })
            };
            let near = |f: &&u32| f.abs_diff(prev.word) <= 4 && context(**f);
            // The display lags, so it may land a few words into the twin's continuation.
            let same_ayah = |t: u32| ch.verse[t as usize] == ch.verse[word as usize];
            let hit = (word.saturating_sub(8)..=word).find_map(|t| self.slide_from.get(&t).filter(|_| same_ayah(t))?.iter().find(near).map(|&f| (f, t)));
            if let Some((f, t)) = hit {
                self.slide_pending = Some((f, t, self.frame));
            }
        }
        if let Some((f, t, since)) = self.slide_pending {
            let in_twin = self.chain.verse[word as usize] == self.chain.verse[t as usize] && word >= t;
            if !in_twin || !matches!(state, State::Locked | State::Tentative) {
                self.slide_pending = None;
            } else if state == State::Locked && word > t && self.frame - since >= 25 {
                self.slid = Some((f, t, self.frame));
                self.slide_pending = None;
            }
        }
        if state == State::Locked && !self.shared[word as usize] {
            self.last_unique = Some(word);
        }
        let slid = self.slid.filter(|s| self.frame - s.2 < 75).map(|s| (s.0, s.1));
        // The chain follows the basmala as al-Fatiha's 1:1; where that is not on screen it is the
        // basmala before some other surah, reported as 0:2 (not on the page) until the surah starts.
        let mut loc = self.chain.loc[word as usize];
        if (loc.0, loc.1) == (1, 1) && !self.fatiha_shown {
            loc = (0, BASMALA, loc.2);
        }
        let ptr = Pointer { alts, n_alts, word, loc, letter, state, confidence: c, speed: self.speed, slid };
        let changed = self.shown.is_none_or(|s| s.word != ptr.word || s.state != ptr.state || s.letter != ptr.letter);
        self.shown = Some(ptr);
        changed.then_some(ptr)
    }
}

impl Chain {
    /// Look-alike continuations (mutashabihat): wherever a run of 3+ words (10+ required units) is
    /// recited identically in 2–12 places, an edge from the run's last word in one place to the word
    /// after the run in another. A reader who slides from one ayah into its twin takes one. Also
    /// returns which words lie inside such runs.
    pub(crate) fn slide_edges_reference(&self) -> (Vec<(u32, u32)>, Vec<bool>) {
        let n = self.words();
        let fnv = |h: u64, x: u64| (h ^ x).wrapping_mul(0x100000001b3);
        let span = |w: usize| self.word_start[w] as usize..self.word_start.get(w + 1).map_or(self.unit.len(), |&x| x as usize);
        // A word's sound: its required units (pause tails and hamzat al-wasl depend on context).
        // (The isti'adha is not mushaf text: its words never match anything.)
        let sound: Vec<u64> = (0..n).map(|w| if self.loc[w].0 == 0 { u64::MAX - w as u64 } else { span(w).filter(|&j| !self.opt[j]).fold(0xcbf29ce484222325, |h, j| fnv(h, self.unit[j] as u64)) }).collect();
        let units = |w: usize| span(w).filter(|&j| !self.opt[j]).count();
        let mut index: std::collections::HashMap<u64, Vec<usize>> = Default::default();
        for w in 0..n.saturating_sub(2) {
            index.entry(fnv(fnv(sound[w], sound[w + 1]), sound[w + 2])).or_default().push(w);
        }
        let mut edges = std::collections::BTreeSet::new();
        let mut shared = vec![false; n];
        for starts in index.values().filter(|s| (2..=12).contains(&s.len())) {
            for &p in starts {
                for &q in starts {
                    let mut k = 3;
                    while p + k < n && q + k < n && sound[p + k] == sound[q + k] {
                        k += 1;
                    }
                    if p == q || p.abs_diff(q) < k || q + k >= n || (0..k).map(|i| units(p + i)).sum::<usize>() < 10 {
                        continue;
                    }
                    edges.insert(((p + k - 1) as u32, (q + k) as u32));
                    shared[p..p + k].iter_mut().for_each(|x| *x = true);
                }
            }
        }
        (edges.into_iter().collect(), shared)
    }
}
