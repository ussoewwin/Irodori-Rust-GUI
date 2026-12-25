use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use candle_core::Result;
use unicode_normalization::UnicodeNormalization;

use crate::gguf_loader::GgufModel;

const UNKNOWN_PENALTY: f64 = 10.0;

#[derive(Clone, Copy)]
struct Merge {
    rank: i32,
    id: i32,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct Candidate {
    rank: i32,
    pos: usize,
    id: i32,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.pos.cmp(&self.pos))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Exact 1:1 port of `speech.cpp/src/families/irodori-tts/tokenizer.cpp`.
pub struct IrodoriTokenizer {
    bpe: bool,
    tokens: Vec<String>,
    ids: HashMap<String, i32>,
    scores: Vec<f64>,
    unknown_score: f64,
    bos_id: i32,
    longest: usize,
    added: [Vec<i32>; 256],
    bytes: [i32; 256],
    merges: HashMap<u64, Merge>,
}

impl IrodoriTokenizer {
    pub fn from_gguf(m: &GgufModel) -> Result<Self> {
        let model_kind = m.meta_str("irodori-tts.tokenizer.model")?;
        let bpe = match model_kind.as_str() {
            "unigram" => false,
            "bpe" => true,
            other => {
                return Err(candle_core::Error::Msg(format!(
                    "Unsupported tokenizer model: {other}"
                )));
            }
        };
        let tokens = m.meta_str_array("irodori-tts.tokenizer.tokens")?;
        let added_ids = m.meta_i32_array("irodori-tts.tokenizer.added_ids")?;
        let bos_id = m.meta_u32("irodori-tts.tokenizer.bos_id")? as i32;

        let mut ids = HashMap::with_capacity(tokens.len());
        let mut longest = 0usize;
        for (i, tok) in tokens.iter().enumerate() {
            ids.insert(tok.clone(), i as i32);
            longest = longest.max(tok.len());
        }

        let mut merges = HashMap::new();
        let mut scores = Vec::new();
        let mut unknown_score = -UNKNOWN_PENALTY;
        if bpe {
            let left = m.meta_i32_array("irodori-tts.tokenizer.merges_left")?;
            let right = m.meta_i32_array("irodori-tts.tokenizer.merges_right")?;
            if left.len() != right.len() {
                return Err(candle_core::Error::Msg(
                    "Tokenizer merges_left/merges_right length mismatch".to_string(),
                ));
            }
            for r in 0..left.len() {
                let merged = format!("{}{}", tokens[left[r] as usize], tokens[right[r] as usize]);
                let Some(&mid) = ids.get(&merged) else {
                    return Err(candle_core::Error::Msg(format!(
                        "Tokenizer merge piece missing: {merged}"
                    )));
                };
                let key = ((left[r] as u32 as u64) << 32) | (right[r] as u32 as u64);
                merges.insert(key, Merge { rank: r as i32, id: mid });
            }
        } else {
            scores = m.meta_f64_array("irodori-tts.tokenizer.scores")?;
            let mut lowest = 0.0_f64;
            for &s in &scores {
                if s < lowest {
                    lowest = s;
                }
            }
            unknown_score = lowest - UNKNOWN_PENALTY;
        }

        let mut added: [Vec<i32>; 256] = std::array::from_fn(|_| Vec::new());
        for id in added_ids {
            let t = &tokens[id as usize];
            if let Some(&b0) = t.as_bytes().first() {
                added[b0 as usize].push(id);
            }
        }

        let mut bytes = [0i32; 256];
        for b in 0..256usize {
            let name = format!("<0x{b:02X}>");
            bytes[b] = *ids.get(&name).ok_or_else(|| {
                candle_core::Error::Msg(format!("Missing byte fallback token {name}"))
            })?;
        }

        Ok(Self {
            bpe,
            tokens,
            ids,
            scores,
            unknown_score,
            bos_id,
            longest,
            added,
            bytes,
            merges,
        })
    }

    pub fn normalize_v5_text(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut prev_space = false;
        for ch in text.nfkc() {
            if ch.is_control() && ch != '\n' && ch != '\r' && ch != '\t' {
                continue;
            }
            if ch.is_whitespace() {
                if !prev_space {
                    out.push(' ');
                    prev_space = true;
                }
            } else {
                out.push(ch);
                prev_space = false;
            }
        }
        out.trim().to_string()
    }

    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }

    pub fn encode(&self, raw_text: &str, max_len: usize) -> Vec<u32> {
        let text = Self::normalize_v5_text(raw_text);
        let mut ids: Vec<i32> = vec![self.bos_id];
        let mut piece = String::new();
        let b = text.as_bytes();
        let mut i = 0usize;

        let flush = |piece: &mut String, ids: &mut Vec<i32>| {
            if piece.is_empty() {
                return;
            }
            if self.bpe {
                self.encode_bpe(piece, ids);
            } else {
                self.encode_unigram(piece, ids);
            }
            piece.clear();
        };

        while i < b.len() {
            let mut best_added: Option<i32> = None;
            let mut best_len = 0usize;
            for &id in &self.added[b[i] as usize] {
                let tok = &self.tokens[id as usize];
                if text[i..].starts_with(tok.as_str()) && tok.len() > best_len {
                    best_added = Some(id);
                    best_len = tok.len();
                }
            }
            if let Some(aid) = best_added {
                flush(&mut piece, &mut ids);
                ids.push(aid);
                i += best_len;
            } else if b[i] == b' ' {
                piece.push('\u{2581}');
                i += 1;
            } else {
                let ch_len = utf8_len(b[i]).min(b.len() - i);
                if let Ok(s) = std::str::from_utf8(&b[i..i + ch_len]) {
                    piece.push_str(s);
                }
                i += ch_len;
            }
        }
        flush(&mut piece, &mut ids);
        ids.truncate(max_len.max(1));
        ids.into_iter().map(|x| x.max(0) as u32).collect()
    }

    fn encode_unigram(&self, s: &str, out: &mut Vec<i32>) {
        let bytes = s.as_bytes();
        let n = bytes.len();
        #[derive(Clone, Copy)]
        struct PathEnd {
            id: i32,
            score: f64,
            start: i64,
        }
        let mut best = vec![
            PathEnd {
                id: -1,
                score: f64::NEG_INFINITY,
                start: -1,
            };
            n + 1
        ];
        best[0] = PathEnd {
            id: -1,
            score: 0.0,
            start: 0,
        };

        let mut start = 0usize;
        while start < n {
            let char_len = utf8_len(bytes[start]).min(n - start);
            if best[start].start < 0 {
                start += char_len;
                continue;
            }
            let till_here = best[start].score;
            let mut covered = false;
            let max_l = self.longest.min(n - start);
            for len in 1..=max_l {
                if !s.is_char_boundary(start + len) {
                    continue;
                }
                let sub = &s[start..start + len];
                if let Some(&tid) = self.ids.get(sub) {
                    if (tid as usize) < self.scores.len() {
                        let sc = till_here + self.scores[tid as usize];
                        let end = &mut best[start + len];
                        if end.start < 0 || sc > end.score {
                            *end = PathEnd {
                                id: tid,
                                score: sc,
                                start: start as i64,
                            };
                        }
                        if len == char_len {
                            covered = true;
                        }
                    }
                }
            }
            if !covered {
                let sc = till_here + self.unknown_score;
                let end = &mut best[start + char_len];
                if end.start < 0 || sc > end.score {
                    *end = PathEnd {
                        id: -1,
                        score: sc,
                        start: start as i64,
                    };
                }
            }
            start += char_len;
        }

        let mut spans: Vec<(usize, usize, i32)> = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let pe = best[cur];
            if pe.start < 0 {
                break;
            }
            let st = pe.start as usize;
            spans.push((st, cur, pe.id));
            cur = st;
        }
        spans.reverse();
        for (st, en, tid) in spans {
            if tid >= 0 {
                out.push(tid);
            } else {
                let sub = &s[st..en];
                if let Some(&known) = self.ids.get(sub) {
                    out.push(known);
                } else {
                    for &byte in sub.as_bytes() {
                        out.push(self.bytes[byte as usize]);
                    }
                }
            }
        }
    }

    fn encode_bpe(&self, s: &str, out: &mut Vec<i32>) {
        struct Symbol {
            id: i32,
            prev: isize,
            next: isize,
            merged: bool,
        }
        let b = s.as_bytes();
        let mut syms: Vec<Symbol> = Vec::new();
        let mut i = 0usize;
        while i < b.len() {
            let len = utf8_len(b[i]).min(b.len() - i);
            let sub = &s[i..i + len];
            if let Some(&tid) = self.ids.get(sub) {
                let idx = syms.len() as isize;
                syms.push(Symbol {
                    id: tid,
                    prev: idx - 1,
                    next: idx + 1,
                    merged: false,
                });
            } else {
                for &byte in sub.as_bytes() {
                    let idx = syms.len() as isize;
                    syms.push(Symbol {
                        id: self.bytes[byte as usize],
                        prev: idx - 1,
                        next: idx + 1,
                        merged: false,
                    });
                }
            }
            i += len;
        }
        if let Some(last) = syms.last_mut() {
            last.next = -1;
        } else {
            return;
        }

        let mut heap = BinaryHeap::new();
        let offer = |pos: usize, syms: &[Symbol], heap: &mut BinaryHeap<Candidate>| {
            let next = syms[pos].next;
            if next < 0 {
                return;
            }
            let key = ((syms[pos].id as u32 as u64) << 32) | (syms[next as usize].id as u32 as u64);
            if let Some(m) = self.merges.get(&key) {
                heap.push(Candidate {
                    rank: m.rank,
                    pos,
                    id: m.id,
                });
            }
        };
        for p in 0..syms.len().saturating_sub(1) {
            offer(p, &syms, &mut heap);
        }
        while let Some(c) = heap.pop() {
            if syms[c.pos].merged || syms[c.pos].next < 0 {
                continue;
            }
            let right_idx = syms[c.pos].next as usize;
            let key = ((syms[c.pos].id as u32 as u64) << 32) | (syms[right_idx].id as u32 as u64);
            let Some(m) = self.merges.get(&key) else {
                continue;
            };
            if m.id != c.id {
                continue;
            }
            syms[c.pos].id = c.id;
            syms[right_idx].merged = true;
            let next_after = syms[right_idx].next;
            syms[c.pos].next = next_after;
            if next_after >= 0 {
                syms[next_after as usize].prev = c.pos as isize;
            }
            let prev = syms[c.pos].prev;
            if prev >= 0 {
                offer(prev as usize, &syms, &mut heap);
            }
            offer(c.pos, &syms, &mut heap);
        }
        for sym in syms {
            if !sym.merged {
                out.push(sym.id);
            }
        }
    }
}

fn utf8_len(c: u8) -> usize {
    if c < 0x80 {
        1
    } else if (c >> 5) == 6 {
        2
    } else if (c >> 4) == 14 {
        3
    } else {
        4
    }
}
