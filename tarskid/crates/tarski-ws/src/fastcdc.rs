//! Deterministic Gear-hash FastCDC content-defined chunking (min 64 KiB, avg 256 KiB, max 1 MiB).

pub const MIN_CHUNK_SIZE: usize = 64 * 1024;
pub const AVG_CHUNK_SIZE: usize = 256 * 1024;
pub const MAX_CHUNK_SIZE: usize = 1024 * 1024;

// Mask for ~256 KiB average chunk size (18 bits set -> 1/262144 cut probability).
const MASK_NORMAL: u64 = 0x0000_0000_0003_FFFF;
// Slightly stricter mask before avg size, looser after avg size (FastCDC normalization).
const MASK_SMALL: u64 = 0x0000_0000_0007_FFFF;
const MASK_LARGE: u64 = 0x0000_0000_0001_FFFF;

const fn build_gear_table() -> [u64; 256] {
    let mut table = [0u64; 256];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut i = 0;
    while i < 256 {
        // SplitMix64 deterministic mixing for well-distributed Gear hash constants.
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        table[i] = z ^ (z >> 31);
        i += 1;
    }
    table
}

static GEAR_TABLE: [u64; 256] = build_gear_table();

/// Split `data` into content-defined slices. Empty input produces an empty `Vec`.
pub fn chunk_bytes(data: &[u8]) -> Vec<&[u8]> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    let len = data.len();

    while start < len {
        let remaining = len - start;
        if remaining <= MIN_CHUNK_SIZE {
            out.push(&data[start..len]);
            break;
        }

        let max_end = start + remaining.min(MAX_CHUNK_SIZE);
        let normal_end = start + remaining.min(AVG_CHUNK_SIZE);
        let mut pos = start + MIN_CHUNK_SIZE;
        let mut fp: u64 = 0;

        let mut cut = max_end;
        while pos < normal_end {
            fp = (fp << 1).wrapping_add(GEAR_TABLE[data[pos] as usize]);
            pos += 1;
            if (fp & MASK_SMALL) == 0 {
                cut = pos;
                break;
            }
        }
        if cut == max_end {
            while pos < max_end {
                fp = (fp << 1).wrapping_add(GEAR_TABLE[data[pos] as usize]);
                pos += 1;
                let mask = if pos - start < AVG_CHUNK_SIZE * 2 {
                    MASK_NORMAL
                } else {
                    MASK_LARGE
                };
                if (fp & mask) == 0 {
                    cut = pos;
                    break;
                }
            }
        }

        out.push(&data[start..cut]);
        start = cut;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use tarski_proto::Digest;

    #[test]
    fn fastcdc_preserves_data_and_deduplicates_after_insertion() {
        // 2 MiB deterministic buffer.
        let mut original = Vec::with_capacity(2 * 1024 * 1024);
        let mut x: u64 = 0x1234_5678_9ABC_DEF0;
        for _ in 0..(2 * 1024 * 1024 / 8) {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            original.extend_from_slice(&x.to_le_bytes());
        }

        let chunks_a = chunk_bytes(&original);
        assert!(chunks_a.len() >= 3);
        let reconstructed: Vec<u8> = chunks_a.iter().flat_map(|c| c.iter().copied()).collect();
        assert_eq!(reconstructed, original);

        // Insert 128 bytes near the start — FastCDC should preserve almost all downstream chunks!
        let mut edited = Vec::with_capacity(original.len() + 128);
        edited.extend_from_slice(&original[..1024]);
        edited.extend_from_slice(&[0xAA; 128]);
        edited.extend_from_slice(&original[1024..]);

        let hashes_a: HashSet<Digest> = chunks_a.iter().map(|c| Digest::hash(c)).collect();
        let chunks_b = chunk_bytes(&edited);
        let reused = chunks_b
            .iter()
            .filter(|c| hashes_a.contains(&Digest::hash(c)))
            .count();
        assert!(
            reused >= chunks_a.len() / 2,
            "expected FastCDC to reuse most downstream chunks after prefix insert (reused={reused}, total_a={})",
            chunks_a.len()
        );
    }
}
