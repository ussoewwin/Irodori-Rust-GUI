//! Python 3.13 `random` (MT19937) subset, exact port: `random.seed(str)` (version=2:
//! `int.from_bytes(s.encode() + sha512(s.encode()).digest())` -> `init_by_array`),
//! `random()`, `getrandbits(k)`, `_randbelow_with_getrandbits`, `randrange`, `randint`,
//! `choice`, `shuffle`, `uniform`.
//!
//! Used to reproduce the official dataset's per-read RNG
//! (`random.seed(f"{base_seed}:{epoch}:{sample_index}")`, plus `:{replica}` for a
//! repeated read): windows, reference selection, caption choice and tag dropout then
//! follow the same random stream as `irodori_tts/dataset.py`.

use sha2::{Digest, Sha512};

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;

pub struct PyRandom {
    mt: [u32; N],
    index: usize,
}

impl PyRandom {
    /// `random.Random(seed_str)` with Python's default version=2 seeding.
    pub fn from_seed_str(seed: &str) -> Self {
        let mut msg: Vec<u8> = seed.as_bytes().to_vec();
        let mut hasher = Sha512::new();
        hasher.update(&msg);
        msg.extend_from_slice(&hasher.finalize());
        // Python: `int.from_bytes(msg)` (default byteorder is "big" in Python 3.13),
        // then CPython seeds MT19937 from the integer's little-endian 32-bit words
        // (`_PyLong_AsByteArray(..., little_endian=1)`).
        let first_nonzero = msg.iter().position(|&b| b != 0);
        let mut key: Vec<u32> = Vec::new();
        if let Some(start) = first_nonzero {
            let len = msg.len();
            let bit_len = (len - start - 1) * 8 + (8 - msg[start].leading_zeros() as usize);
            let n_words = (bit_len + 31) / 32;
            for i in 0..n_words {
                let mut w: u32 = 0;
                for b in 0..4 {
                    let from_end = i * 4 + b;
                    if from_end < len {
                        w |= (msg[len - 1 - from_end] as u32) << (8 * b);
                    }
                }
                key.push(w);
            }
        }
        let mut r = Self {
            mt: [0u32; N],
            index: N,
        };
        r.init_by_array(&key);
        r
    }

    fn init_genrand(&mut self, s: u32) {
        self.mt[0] = s;
        for i in 1..N {
            let prev = self.mt[i - 1];
            self.mt[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        self.index = N;
    }

    fn init_by_array(&mut self, key: &[u32]) {
        self.init_genrand(19_650_218);
        let key_length = key.len();
        let mut i = 1usize;
        let mut j = 0usize;
        let mut k = if N > key_length { N } else { key_length };
        while k > 0 {
            let prev = self.mt[i - 1];
            let kv = if key_length > 0 { key[j] } else { 0 };
            self.mt[i] = (self.mt[i]
                ^ (prev ^ (prev >> 30)).wrapping_mul(1_664_525))
            .wrapping_add(kv)
            .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
            if j >= key_length {
                j = 0;
            }
            k -= 1;
        }
        let mut k = N - 1;
        while k > 0 {
            let prev = self.mt[i - 1];
            self.mt[i] = (self.mt[i]
                ^ (prev ^ (prev >> 30)).wrapping_mul(1_566_083_941))
            .wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                self.mt[0] = self.mt[N - 1];
                i = 1;
            }
            k -= 1;
        }
        self.mt[0] = 0x8000_0000;
    }

    fn genrand_uint32(&mut self) -> u32 {
        if self.index >= N {
            for kk in 0..(N - M) {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
                self.mt[kk] = self.mt[kk + M] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
            }
            for kk in (N - M)..(N - 1) {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
                self.mt[kk] =
                    self.mt[kk + M - N] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
            }
            let y = (self.mt[N - 1] & UPPER_MASK) | (self.mt[0] & LOWER_MASK);
            self.mt[N - 1] = self.mt[M - 1] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// `random()`: 53-bit float `(a * 2^26 + b) / 2^53`, a = 27 bits, b = 26 bits.
    pub fn random(&mut self) -> f64 {
        let a = (self.genrand_uint32() >> 5) as f64;
        let b = (self.genrand_uint32() >> 6) as f64;
        (a * 67_108_864.0 + b) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// `getrandbits(k)` for k >= 1 (CPython's word order, little-endian words).
    pub fn getrandbits(&mut self, k: u32) -> u64 {
        if k <= 32 {
            return (self.genrand_uint32() >> (32 - k)) as u64;
        }
        let words = (k as usize - 1) / 32 + 1;
        let mut value: u64 = 0;
        let mut shift = 0u32;
        for _ in 0..words {
            let w = self.genrand_uint32() as u64;
            value |= w << shift;
            shift += 32;
        }
        if k < 64 {
            value >>= (words as u32 * 32) - k;
        }
        value
    }

    /// `_randbelow_with_getrandbits(n)`: rejection sampling on `getrandbits(n.bit_length())`.
    pub fn randbelow(&mut self, n: u64) -> u64 {
        if n == 0 {
            return 0;
        }
        let k = 64 - n.leading_zeros();
        loop {
            let r = self.getrandbits(k);
            if r < n {
                return r;
            }
        }
    }

    /// `randrange(start, stop)`.
    pub fn randrange(&mut self, start: u64, stop: u64) -> u64 {
        start + self.randbelow(stop - start)
    }

    /// `randint(a, b)` inclusive.
    pub fn randint(&mut self, a: u64, b: u64) -> u64 {
        self.randrange(a, b + 1)
    }

    /// `uniform(a, b)`.
    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.random()
    }

    /// `random.choice(seq)` -> index (`_randbelow(len(seq))`; len must be >= 1).
    pub fn choice_index(&mut self, len: usize) -> usize {
        self.randbelow(len.max(1) as u64) as usize
    }

    /// `random.shuffle(x)`: Fisher-Yates from the end with `_randbelow(i+1)`.
    pub fn shuffle<T>(&mut self, x: &mut [T]) {
        for i in (1..x.len()).rev() {
            let j = self.randbelow((i + 1) as u64) as usize;
            x.swap(i, j);
        }
    }
}

/// PyTorch CPU `CPUGeneratorImpl` (`engine_`: C++ `std::mt19937` seeded with a single
/// 32-bit integer, `random()` = `engine_()` returning the raw 32-bit uint32).
pub struct TorchGen {
    mt: [u32; N],
    index: usize,
}

impl TorchGen {
    pub fn manual_seed(&mut self, seed: u64) {
        self.mt[0] = seed as u32;
        for i in 1..N {
            let prev = self.mt[i - 1];
            self.mt[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        self.index = N;
    }

    pub fn from_seed(seed: u64) -> Self {
        let mut g = Self {
            mt: [0u32; N],
            index: N,
        };
        g.manual_seed(seed);
        g
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.index >= N {
            for kk in 0..(N - M) {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
                self.mt[kk] = self.mt[kk + M] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
            }
            for kk in (N - M)..(N - 1) {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
                self.mt[kk] = self.mt[kk + M - N] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
            }
            let y = (self.mt[N - 1] & UPPER_MASK) | (self.mt[0] & LOWER_MASK);
            self.mt[N - 1] = self.mt[M - 1] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// Verbatim port of `randperm_cpu` (the `n < uint32_max / 20` branch used for every
    /// realistic dataset size):
    /// `r[i] = i; for i in 0..n-1 { z = generator->random() % (n - i); swap(r[i], r[z+i]); }`
    /// Advances `self`'s MT19937 state (callers share one generator like the official
    /// `LengthGroupedSampler.__iter__`).
    pub fn randperm(&mut self, n: usize) -> Vec<usize> {
        let mut r: Vec<usize> = (0..n).collect();
        if n < 2 {
            return r;
        }
        for i in 0..(n - 1) {
            let z = (self.next_u32() as usize) % (n - i);
            r.swap(i, z + i);
        }
        r
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpp_mt19937_and_torch_randperm_match_reference() {
        // C++ std::mt19937(5489) canonical first five outputs.
        let mut g = TorchGen::from_seed(5489);
        assert_eq!(
            (0..5).map(|_| g.next_u32()).collect::<Vec<u32>>(),
            vec![3499211612, 581869302, 3890346734, 3586334585, 545404204]
        );
        // randperm_cpu algorithm reference values computed with the same MT19937 stream.
        let cases = [
            (0u64, vec![4, 1, 7, 5, 3, 9, 0, 8, 6, 2]),
            (42u64, vec![2, 6, 1, 8, 4, 5, 0, 9, 3, 7]),
            (12345u64, vec![0, 7, 1, 6, 4, 2, 8, 9, 5, 3]),
        ];
        for (seed, want) in &cases {
            let mut g = TorchGen::from_seed(*seed);
            assert_eq!(g.randperm(10), *want);
        }
        // Shared generator advances across successive calls (sampler behavior).
        let mut shared = TorchGen::from_seed(7);
        let a = shared.randperm(10);
        let b = shared.randperm(10);
        let mut fresh = TorchGen::from_seed(7);
        assert_eq!(a, fresh.randperm(10));
        assert_ne!(b, a);
    }


    #[test]
    fn matches_python_313_vectors() {
        // Vectors generated with Python 3.13.15 `random.Random(key)`.
        struct V {
            key: &'static str,
            random: [f64; 4],
            bits5: [u64; 5],
            randrange_1_100: [u64; 5],
            shuffle20: [usize; 20],
            uniform_25_3000: [f64; 3],
        }
        let cases = [
            V {
                key: "0:0:5",
                random: [0.8555879815719517, 0.5397614062276932, 0.18627694183027066, 0.9126415241796828],
                bits5: [27, 31, 17, 19, 5],
                randrange_1_100: [70, 78, 24, 21, 7],
                shuffle20: [0, 2, 4, 14, 6, 11, 9, 7, 16, 12, 3, 15, 8, 13, 10, 19, 1, 18, 5, 17],
                uniform_25_3000: [2570.3742451766, 1630.7901835274, 579.1739019451],
            },
            V {
                key: "0:0:5:0",
                random: [0.7677781149462626, 0.6215435088001114, 0.7575125760643877, 0.10555713562729929],
                bits5: [24, 6, 19, 19, 24],
                randrange_1_100: [99, 26, 80, 78, 97],
                shuffle20: [12, 11, 2, 19, 8, 1, 14, 13, 5, 18, 4, 16, 9, 7, 15, 17, 0, 10, 3, 6],
                uniform_25_3000: [2309.1398919651, 1874.0919386803, 2278.5999137916],
            },
            V {
                key: "0:0:12:3",
                random: [0.8544705944625204, 0.5963221431125391, 0.6316624585824762, 0.7137773960747303],
                bits5: [27, 26, 19, 6, 20],
                randrange_1_100: [77, 27, 81, 7, 92],
                shuffle20: [13, 15, 16, 5, 11, 2, 7, 10, 0, 18, 8, 4, 14, 3, 9, 17, 12, 1, 6, 19],
                uniform_25_3000: [2567.050018526, 1799.0583757598, 1904.1958142829],
            },
            V {
                key: "42:2:10:0",
                random: [0.07395997377645425, 0.7267533088309378, 0.5612960352919201, 0.02423264979846174],
                bits5: [2, 20, 23, 29, 17],
                randrange_1_100: [10, 83, 94, 72, 76],
                shuffle20: [9, 4, 18, 16, 8, 19, 11, 5, 1, 3, 7, 15, 10, 12, 14, 13, 6, 0, 17, 2],
                uniform_25_3000: [245.030921985, 2187.091093772, 1694.8557049935],
            },
        ];
        for c in &cases {
            for (i, want) in c.random.iter().enumerate() {
                let mut r = PyRandom::from_seed_str(c.key);
                let mut v = 0.0;
                for _ in 0..=i {
                    v = r.random();
                }
                assert!((v - *want).abs() < 1e-15, "random[{}] seed {}: {} vs {}", i, c.key, v, want);
            }
            {
                let mut r = PyRandom::from_seed_str(c.key);
                for (i, want) in c.bits5.iter().enumerate() {
                    assert_eq!(r.getrandbits(5), *want, "getrandbits(5)[{}] {}", i, c.key);
                }
            }
            {
                let mut r = PyRandom::from_seed_str(c.key);
                for (i, want) in c.randrange_1_100.iter().enumerate() {
                    assert_eq!(r.randrange(1, 100), *want, "randrange({}) {}", i, c.key);
                }
            }
            {
                let mut r = PyRandom::from_seed_str(c.key);
                let mut v: Vec<usize> = (0..20).collect();
                r.shuffle(&mut v);
                assert_eq!(v, c.shuffle20.to_vec(), "shuffle seed {}", c.key);
            }
            {
                let mut r = PyRandom::from_seed_str(c.key);
                for (i, want) in c.uniform_25_3000.iter().enumerate() {
                    let v = r.uniform(25.0, 3000.0);
                    assert!((v - *want).abs() < 1e-8, "uniform[{}] {} got {}", i, c.key, v);
                }
            }
        }
    }
}
