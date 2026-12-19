use rayon::prelude::*;
use sha1::{Digest, Sha1};
use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const UNIQUE_KEY: &[u8] = b"tleet"; // Pick a word starting with a letter which is after 'p' alphabetically, or else the cache won't be active, due to pieces key having need to rehash
/// SHA-1 produces 20 bytes = 40 hex characters.
const MAX_PREFIX_LEN: usize = 40;

// ---------------------------------------------------------------------------
// Bencode value / decoder / encoder
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum BValue {
    Int(i64),
    Bytes(Vec<u8>),
    List(Vec<BValue>),
    Dict(BTreeMap<Vec<u8>, BValue>),
}

impl BValue {
    fn as_dict_mut(&mut self) -> Option<&mut BTreeMap<Vec<u8>, BValue>> {
        match self {
            BValue::Dict(d) => Some(d),
            _ => None,
        }
    }
}

struct Decoder<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    fn new(data: &'a [u8]) -> Self {
        Decoder { data, pos: 0 }
    }

    fn decode(&mut self) -> Result<BValue, String> {
        match self.data.get(self.pos) {
            Some(b'd') => self.decode_dict(),
            Some(b'l') => self.decode_list(),
            Some(b'i') => self.decode_int(),
            Some(b'0'..=b'9') => self.decode_bytes().map(BValue::Bytes),
            Some(&c) => Err(format!("unexpected byte 0x{c:02x} at offset {}", self.pos)),
            None => Err(format!("unexpected end of input at offset {}", self.pos)),
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), String> {
        if self.data.get(self.pos) == Some(&byte) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("expected '{}' at offset {}", byte as char, self.pos))
        }
    }

    fn decode_int(&mut self) -> Result<BValue, String> {
        self.expect(b'i')?;
        let start = self.pos;
        let end = self.data[start..]
            .iter()
            .position(|&b| b == b'e')
            .map(|i| start + i)
            .ok_or_else(|| format!("unterminated integer at offset {start}"))?;
        let text = std::str::from_utf8(&self.data[start..end])
            .map_err(|_| format!("non-UTF-8 integer at offset {start}"))?;
        let value: i64 = text
            .parse()
            .map_err(|_| format!("invalid integer {text:?} at offset {start}"))?;
        self.pos = end + 1;
        Ok(BValue::Int(value))
    }

    fn decode_bytes(&mut self) -> Result<Vec<u8>, String> {
        let start = self.pos;
        let colon = self.data[start..]
            .iter()
            .position(|&b| b == b':')
            .map(|i| start + i)
            .ok_or_else(|| format!("missing ':' for string at offset {start}"))?;
        let text = std::str::from_utf8(&self.data[start..colon])
            .map_err(|_| format!("non-UTF-8 length at offset {start}"))?;
        let len: usize = text
            .parse()
            .map_err(|_| format!("invalid length {text:?} at offset {start}"))?;
        let data_start = colon + 1;
        let data_end = data_start
            .checked_add(len)
            .filter(|&e| e <= self.data.len())
            .ok_or_else(|| format!("string at offset {start} overruns input"))?;
        self.pos = data_end;
        Ok(self.data[data_start..data_end].to_vec())
    }

    fn decode_list(&mut self) -> Result<BValue, String> {
        self.expect(b'l')?;
        let mut items = Vec::new();
        loop {
            match self.data.get(self.pos) {
                Some(b'e') => {
                    self.pos += 1;
                    return Ok(BValue::List(items));
                }
                Some(_) => items.push(self.decode()?),
                None => return Err("unterminated list".into()),
            }
        }
    }

    fn decode_dict(&mut self) -> Result<BValue, String> {
        self.expect(b'd')?;
        let mut map = BTreeMap::new();
        loop {
            match self.data.get(self.pos) {
                Some(b'e') => {
                    self.pos += 1;
                    return Ok(BValue::Dict(map));
                }
                Some(_) => {
                    let key = self.decode_bytes()?;
                    let value = self.decode()?;
                    map.insert(key, value);
                }
                None => return Err("unterminated dictionary".into()),
            }
        }
    }
}

fn bencode_encode(value: &BValue, out: &mut Vec<u8>) {
    match value {
        BValue::Int(i) => {
            out.push(b'i');
            out.extend_from_slice(i.to_string().as_bytes());
            out.push(b'e');
        }
        BValue::Bytes(bytes) => encode_bytes(bytes, out),
        BValue::List(items) => {
            out.push(b'l');
            for item in items {
                bencode_encode(item, out);
            }
            out.push(b'e');
        }
        BValue::Dict(map) => encode_dict(map, out),
    }
}

fn encode_dict(map: &BTreeMap<Vec<u8>, BValue>, out: &mut Vec<u8>) {
    out.push(b'd');
    for (key, value) in map {
        encode_bytes(key, out);
        bencode_encode(value, out);
    }
    out.push(b'e');
}

fn encode_bytes(bytes: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(bytes.len().to_string().as_bytes());
    out.push(b':');
    out.extend_from_slice(bytes);
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Write `n` as decimal digits into the tail of `buf` (no allocation).
/// A `u64` needs at most 20 digits, so `[u8; 20]` is exactly enough.
fn write_decimal(mut n: u64, buf: &mut [u8; 20]) -> &[u8] {
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    &buf[i..]
}

fn decimal_len(mut n: u64) -> usize {
    let mut len = 1;
    while n >= 10 {
        n /= 10;
        len += 1;
    }
    len
}

/// Equivalent of `substr(hash, 0, prefix_len) === target_prefix`.
fn hex_prefix_matches(digest: &[u8], prefix: &str) -> bool {
    let prefix = prefix.as_bytes();
    if prefix.len() > digest.len() * 2 {
        return false;
    }
    for (i, &want) in prefix.iter().enumerate() {
        let nibble = if i % 2 == 0 {
            digest[i / 2] >> 4
        } else {
            digest[i / 2] & 0x0f
        };
        let want = match want {
            b'0'..=b'9' => want - b'0',
            b'a'..=b'f' => want - b'a' + 10,
            b'A'..=b'F' => want - b'A' + 10,
            _ => return false,
        };
        if nibble != want {
            return false;
        }
    }
    true
}

/// Prompt on stderr and return the trimmed hex prefix typed on stdin.
fn read_hex_prefix() -> Result<String, Box<dyn Error>> {
    let stdin = io::stdin();
    loop {
        eprint!("Prefix (hex, 1–{MAX_PREFIX_LEN} chars): ");
        io::stderr().flush()?;

        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            return Err("stdin closed before a prefix was provided".into());
        }
        let line = line.trim();

        if line.is_empty() {
            eprintln!("  prefix must not be empty");
            continue;
        }
        if line.len() > MAX_PREFIX_LEN {
            eprintln!("  prefix too long ({} > {} chars)", line.len(), MAX_PREFIX_LEN);
            continue;
        }
        if !line.bytes().all(|b| b.is_ascii_hexdigit()) {
            eprintln!("  prefix must contain only hex digits (0-9, a-f, A-F)");
            continue;
        }
        return Ok(line.to_ascii_lowercase());
    }
}

/// Encode everything in `info` up to and including the `unique` length header
/// (`d…6:unique<N>:`). Requires `unique` to be present in `info`.
fn build_prefix(info: &BTreeMap<Vec<u8>, BValue>, value_len: usize) -> Vec<u8> {
    let mut prefix = vec![b'd'];
    for (key, value) in info {
        if key.as_slice() == UNIQUE_KEY {
            encode_bytes(key, &mut prefix);
            prefix.extend_from_slice(value_len.to_string().as_bytes());
            prefix.push(b':');
            return prefix;
        }
        encode_bytes(key, &mut prefix);
        bencode_encode(value, &mut prefix);
    }
    unreachable!("`unique` key missing from info dict")
}

/// Encode everything in `info` after the `unique` value, then close the dict.
fn build_suffix(info: &BTreeMap<Vec<u8>, BValue>) -> Vec<u8> {
    let mut suffix = Vec::new();
    let mut past_unique = false;
    for (key, value) in info {
        if past_unique {
            encode_bytes(key, &mut suffix);
            bencode_encode(value, &mut suffix);
        } else if key.as_slice() == UNIQUE_KEY {
            past_unique = true;
        }
    }
    suffix.push(b'e');
    suffix
}

// ---------------------------------------------------------------------------
// Parallel search
// ---------------------------------------------------------------------------

/// Search `[start, end)` for a counter whose decimal `unique` value makes
/// SHA-1(info) start with `target`.
///
/// The SHA-1 state *after* the (digit-band-constant) prefix is cached in
/// `base`, so the hot loop hashes only `(prefix_bytes % 64) + value + suffix`
/// bytes per iteration instead of the whole (potentially multi-MB) prefix.
fn search_range(
    start: u64,
    end: u64,
    info: &BTreeMap<Vec<u8>, BValue>,
    suffix: &[u8],
    target: &str,
    progress: &AtomicU64,
) -> Option<u64> {
    if start >= end {
        return None;
    }

    let mut i = start;
    let mut digits = decimal_len(i);
    let mut base = Sha1::new();
    base.update(build_prefix(info, digits));

    let mut local = 0u64;
    loop {
        let mut buf = [0u8; 20];
        let value = write_decimal(i, &mut buf);

        if value.len() != digits {
            // Digit count crossed a power of ten: rebuild the cached state.
            digits = value.len();
            base = Sha1::new();
            base.update(build_prefix(info, digits));
        }

        // Cheap (~90-byte) copy of the post-prefix hasher state.
        let mut h = base.clone();
        h.update(value);
        h.update(suffix);
        let digest = h.finalize();
        if hex_prefix_matches(&digest, target) {
            progress.fetch_add(local, Ordering::Relaxed);
            return Some(i);
        }

        i = match i.checked_add(1) {
            Some(next) if next < end => next,
            _ => break,
        };

        local += 1;
        if local & 0xFFFF == 0 {
            progress.fetch_add(0x1_0000, Ordering::Relaxed);
            local = 0;
        }
    }

    progress.fetch_add(local, Ordering::Relaxed);
    None
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() -> Result<(), Box<dyn Error>> {
    let path = match std::env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("\nUsage: tleet <file.torrent>\n\nby kovalensky");
            std::process::exit(1);
        }
    };

    let target_prefix = read_hex_prefix()?;
    let raw = fs::read(&path)?;

    // Friendly error if the file is obviously not bencoded.
    match raw.first() {
        Some(b'd') | Some(b'l') | Some(b'i') | Some(b'0'..=b'9') => {}
        Some(&b) => {
            return Err(format!(
                "{path:?} does not look like a bencoded torrent \
                 (first byte was 0x{b:02x} '{}'; expected 'd', 'l', 'i', or a digit)",
                b as char,
            )
            .into());
        }
        None => return Err(format!("{path:?} is empty").into()),
    }

    // Output path: <stem>_uniquified.torrent, next to the input file.
    let out_path = {
        let input = std::path::Path::new(&path);
        let stem = input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        let dir = input.parent().unwrap_or_else(|| std::path::Path::new("."));
        dir.join(format!("{stem}_uniquified.torrent"))
    };

    let mut decoder = Decoder::new(&raw);
    let mut torrent = decoder.decode()?;
    if decoder.pos != raw.len() {
        return Err(format!("trailing data after torrent at offset {}", decoder.pos).into());
    }

    let mut info = match torrent.as_dict_mut().and_then(|d| d.remove(&b"info"[..])) {
        Some(BValue::Dict(dict)) => dict,
        _ => return Err("torrent has no `info` dictionary".into()),
    };

    info.insert(UNIQUE_KEY.to_vec(), BValue::Bytes(Vec::new()));
    let suffix = build_suffix(&info);

    // ---- parallel search --------------------------------------------------
    const CHUNK_BITS: u32 = 20;
    const CHUNK_SIZE: u64 = 1 << CHUNK_BITS;
    const NUM_CHUNKS: u64 = (u64::MAX >> CHUNK_BITS) + 1;

    let progress = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let start_time = Instant::now();
    let expected = 16f64.powi(target_prefix.len() as i32);
    let prefix_len = target_prefix.len();

    let monitor = {
        let progress = Arc::clone(&progress);
        let stop = Arc::clone(&stop);
        thread::spawn(move || {
            let mut last_report = Instant::now();
            while !stop.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(100));
                if last_report.elapsed() < Duration::from_secs(1) {
                    continue;
                }
                last_report = Instant::now();
                let n = progress.load(Ordering::Relaxed);
                let secs = start_time.elapsed().as_secs_f64();
                let mh = n as f64 / secs / 1e6;
                let pct = 100.0 * n as f64 / expected;
                eprint!(
                    "\rCounter: {n}  |  {pct:.2}% of 16^{prefix_len}  |  {mh:.2} MH/s  |  {secs:.0}s   ",
                );
                io::stderr().flush().ok();
            }
        })
    };

    let found = (0..NUM_CHUNKS)
        .into_par_iter()
        .find_map_any(|chunk_idx| {
            let start = chunk_idx << CHUNK_BITS;
            let end = start.saturating_add(CHUNK_SIZE);
            search_range(start, end, &info, &suffix, &target_prefix, &progress)
        })
        .ok_or("counter overflow: 64-bit search space exhausted")?;

    stop.store(true, Ordering::Relaxed);
    monitor.join().ok();
    let total = start_time.elapsed().as_secs_f64();
    eprint!("\r{}\r", " ".repeat(90));

    // Real throughput = work done (progress), not counter value.
    let iters = progress.load(Ordering::Relaxed);
    println!(
        "Found! Counter: {found}  (after {total:.2}s, {iters} iters, avg {:.2} MH/s)",
        iters as f64 / total / 1e6,
    );

    // ---- output -----------------------------------------------------------
    info.insert(
        UNIQUE_KEY.to_vec(),
        BValue::Bytes(found.to_string().into_bytes()),
    );

    let mut encoded_info = Vec::new();
    encode_dict(&info, &mut encoded_info);
    let info_hash_hex: String = Sha1::digest(&encoded_info)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    println!("SHA-1 of info dict: {info_hash_hex}");

    // ---- write result -----------------------------------------------------
    torrent
        .as_dict_mut()
        .expect("root was a dict")
        .insert(b"info".to_vec(), BValue::Dict(info));

    let mut encoded = Vec::new();
    bencode_encode(&torrent, &mut encoded);
    fs::write(&out_path, &encoded)?;
    println!("Saved to: {}", out_path.display());

    Ok(())
}