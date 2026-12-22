//! Verified AOT admission for stack-free, register-only x64 exports.
use crate::{pe::{ExportTarget, OwnedExports, Pe, DIR_BASERELOC, DIR_EXCEPTION, DIR_TLS},
            westmere_code_cache::ExecutableBlock};
use std::{collections::BTreeMap, ffi::c_void, io::Read, path::Path, sync::{Arc, Mutex, OnceLock}, time::Instant};

const MAGIC: &[u8; 8] = b"WMAOT002";
const MAX_BLOCK: usize = 256;
const MAX_RECORDS: usize = 1024;
const MAX_CACHE_BYTES: u64 = 1024 * 1024;
const MAX_RX_PAGES: usize = 4096;

pub(crate) type Exports = BTreeMap<u32, Arc<ExecutableBlock>>;

#[derive(Clone, Copy)]
enum Edge {
    Next,
    Return,
    Jump { destination: i64, conditional: bool },
}

struct Insn {
    old: usize,
    bytes: Vec<u8>,
    edge: Edge,
}

fn volatile(reg: u8) -> bool {
    matches!(reg, 0..=2 | 8..=11)
}

fn reg_rm(opcode: u8, width: bool, reg: u8, rm: u8) -> Vec<u8> {
    let rex = 0x40 | (u8::from(width) << 3) | ((reg >> 3) << 2) | (rm >> 3);
    let mut result = Vec::with_capacity(3);
    if rex != 0x40 {
        result.push(rex);
    }
    result.extend([opcode, 0xc0 | ((reg & 7) << 3) | (rm & 7)]);
    result
}

fn andn(source: &[u8]) -> Option<Vec<u8>> {
    let &[0xc4, map, control, 0xf2, modrm, ..] = source else { return None; };
    if map & 31 != 2 || control & 7 != 0 || modrm < 0xc0 {
        return None;
    }
    let width = control & 128 != 0;
    let dest = ((modrm >> 3) & 7) | (((!map >> 7) & 1) << 3);
    let right = (modrm & 7) | (((!map >> 5) & 1) << 3);
    let left = (!control >> 3) & 15;
    if ![dest, left, right].into_iter().all(volatile) {
        return None;
    }
    if dest == right {
        // The self case can operate without a scratch register.
        return (dest == left).then(|| reg_rm(0x31, width, dest, dest));
    }
    let mut out = Vec::new();
    if dest != left {
        out.extend(reg_rm(0x89, width, left, dest));
    }
    out.extend(reg_rm(0xf7, width, 2, dest));
    out.extend(reg_rm(0x21, width, right, dest));
    Some(out)
}

fn branch(old: usize, size: usize, displacement: i32, opcode: u8) -> (usize, Vec<u8>, Edge) {
    let conditional = opcode != 0xe9;
    let mut out = if conditional { vec![0x0f, opcode] } else { vec![opcode] };
    out.extend([0; 4]);
    let destination = (old + size) as i64 + i64::from(displacement);
    (size, out, Edge::Jump { destination, conditional })
}

fn decode(source: &[u8], old: usize) -> Option<(usize, Vec<u8>, Edge)> {
    match source {
        [0xc4, ..] => return Some((5, andn(source)?, Edge::Next)),
        [0xc3, ..] => return Some((1, vec![0xc3], Edge::Return)),
        [0x90, ..] => return Some((1, vec![0x90], Edge::Next)),
        [op @ (0x74 | 0x75 | 0xeb), disp, ..] => {
            let opcode = match op { 0xeb => 0xe9, _ => op + 0x10 };
            return Some(branch(old, 2, i32::from(*disp as i8), opcode));
        }
        [0xe9, a, b, c, d, ..] => {
            return Some(branch(old, 5, i32::from_le_bytes([*a, *b, *c, *d]), 0xe9));
        }
        [0x0f, op @ (0x84 | 0x85), a, b, c, d, ..] => {
            return Some(branch(old, 6, i32::from_le_bytes([*a, *b, *c, *d]), *op));
        }
        _ => {}
    }
    let (rex, prefix) = if matches!(source.first(), Some(0x40..=0x4f)) {
        (source[0], 1)
    } else {
        (0x40, 0)
    };
    let [opcode @ (0x89 | 0x8b | 0x85 | 0x31 | 0x33), modrm, ..] = &source[prefix..] else {
        return None;
    };
    if *modrm < 0xc0 || !matches!(*opcode, 0x89 | 0x8b | 0x85 | 0x31 | 0x33) {
        return None;
    }
    let reg = ((modrm >> 3) & 7) | (((rex >> 2) & 1) << 3);
    let rm = (modrm & 7) | ((rex & 1) << 3);
    let len = prefix + 2;
    (volatile(reg) && volatile(rm)).then(|| (len, source[..len].to_vec(), Edge::Next))
}

pub(crate) fn lower(source: &[u8]) -> Option<Vec<u8>> {
    if source.is_empty() || source.len() > MAX_BLOCK {
        return None;
    }
    let mut decoded = Vec::new();
    let mut native_offset = BTreeMap::new();
    let mut original = 0;
    let mut emitted = 0;
    let mut has_andn = false;
    while original < source.len() {
        let (len, bytes, edge) = decode(&source[original..], original)?;
        has_andn |= source[original] == 0xc4;
        native_offset.insert(original, (decoded.len(), emitted));
        decoded.push(Insn { old: original, bytes, edge });
        original += len;
        emitted += decoded.last()?.bytes.len();
    }
    if !has_andn {
        return None;
    }

    let mut seen = vec![false; decoded.len()];
    let mut pending = vec![0];
    let mut returned = false;
    while let Some(index) = pending.pop() {
        let insn = decoded.get(index)?;
        if std::mem::replace(&mut seen[index], true) {
            continue;
        }
        match insn.edge {
            Edge::Next => pending.push(index + 1),
            Edge::Return => returned = true,
            Edge::Jump { destination, conditional } => {
                let (target, _) = native_offset.get(&usize::try_from(destination).ok()?)?;
                pending.push(*target);
                if conditional {
                    pending.push(index + 1);
                }
            }
        }
    }
    if !returned || seen.iter().any(|&visited| !visited) {
        return None;
    }

    let mut code = Vec::with_capacity(emitted);
    for mut insn in decoded {
        debug_assert_eq!(native_offset[&insn.old].1, code.len());
        if let Edge::Jump { destination, .. } = insn.edge {
            let target = native_offset[&(destination as usize)].1;
            let end = code.len() + insn.bytes.len();
            let displacement = i32::try_from(target as i64 - end as i64).ok()?;
            let at = insn.bytes.len() - 4;
            insn.bytes[at..].copy_from_slice(&displacement.to_le_bytes());
        }
        code.extend(insn.bytes);
    }
    Some(code)
}

#[link(name = "bcrypt")]
extern "system" {
    fn BCryptOpenAlgorithmProvider(handle: *mut *mut c_void, algorithm: *const u16, provider: *const u16, flags: u32) -> i32;
    fn BCryptHash(handle: *mut c_void, secret: *const u8, secret_len: u32, bytes: *const u8, len: u32, digest: *mut u8, digest_len: u32) -> i32;
    fn BCryptCloseAlgorithmProvider(handle: *mut c_void, flags: u32) -> i32;
}

pub(crate) fn sha256(bytes: &[u8]) -> Option<[u8; 32]> {
    let len = u32::try_from(bytes.len()).ok()?;
    let algorithm = [b'S' as u16, b'H' as u16, b'A' as u16, b'2' as u16, b'5' as u16, b'6' as u16, 0];
    let mut handle = std::ptr::null_mut();
    let mut digest = [0u8; 32];
    unsafe {
        if BCryptOpenAlgorithmProvider(&mut handle, algorithm.as_ptr(), std::ptr::null(), 0) < 0 {
            return None;
        }
        let status = BCryptHash(handle, std::ptr::null(), 0, bytes.as_ptr(), len, digest.as_mut_ptr(), 32);
        BCryptCloseAlgorithmProvider(handle, 0);
        (status >= 0).then_some(digest)
    }
}

fn at_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(offset..offset + 4)?.try_into().ok()?))
}

fn at_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(offset..offset + 2)?.try_into().ok()?))
}

fn raw_rva<'a>(pe: &Pe<'_>, file: &'a [u8], rva: u32, count: usize) -> Option<&'a [u8]> {
    let offset = pe.rva_to_offset(rva)?;
    let end = rva.checked_add(u32::try_from(count).ok()?.checked_sub(1)?)?;
    if pe.rva_to_offset(end)? != offset.checked_add(count - 1)? {
        return None;
    }
    file.get(offset..offset.checked_add(count)?)
}

fn leaf_ranges(pe: &Pe<'_>, file: &[u8]) -> Option<BTreeMap<u32, u32>> {
    let directory = pe.dir(DIR_EXCEPTION);
    if directory.size == 0 || directory.size % 12 != 0 {
        return None;
    }
    let table = raw_rva(pe, file, directory.rva, directory.size as usize)?;
    let mut ranges = BTreeMap::new();
    let mut last_end = 0;
    for entry in table.chunks_exact(12) {
        let begin = at_u32(entry, 0)?;
        let end = at_u32(entry, 4)?;
        if begin < last_end || end <= begin {
            return None;
        }
        last_end = end;
        let unwind_rva = at_u32(entry, 8)?;
        // Version 1, no flags, no prologue, no unwind codes, no frame register.
        if raw_rva(pe, file, unwind_rva, 4) == Some(&[1, 0, 0, 0]) {
            ranges.insert(begin, end);
        }
    }
    Some(ranges)
}

fn verify(pe: &Pe<'_>, file: &[u8], mapped: &[u8], exports: &OwnedExports, cache: &[u8]) -> Option<Vec<(u32, Vec<u8>)>> {
    if cache.get(..8)? != MAGIC || cache.get(8..40)? != sha256(file)? {
        return None;
    }
    let count = at_u32(cache, 40)? as usize;
    if count == 0 || count > MAX_RECORDS {
        return None;
    }
    let ranges = leaf_ranges(pe, file)?;
    // Current AOT entries must not depend on initializer behavior. Also
    // exclude loader writes that would target a verified instruction span.
    if pe.entry_rva != 0 || pe.dir(DIR_TLS).rva != 0 {
        return None;
    }
    let mut imports = pe.imports().ok()?;
    imports.extend(pe.delay_imports().ok()?);
    let relocs = if pe.dir(DIR_BASERELOC).size == 0 { Vec::new() } else { pe.relocations().ok()? };
    let mut offset = 44;
    let mut verified = Vec::with_capacity(count);
    let mut prior_end = 0;
    for _ in 0..count {
        let rva = at_u32(cache, offset)?;
        let guest_len = at_u16(cache, offset + 4)? as usize;
        let native_len = at_u16(cache, offset + 6)? as usize;
        offset += 8;
        let end = rva.checked_add(guest_len as u32)?;
        if rva < prior_end || ranges.get(&rva).copied() != Some(end)
            || !exports.by_ordinal.values().any(|target| *target == ExportTarget::Rva(rva))
            || !pe.sections.iter().any(|section| {
                section.characteristics & 0xe000_0000 == 0x6000_0000
                    && rva >= section.va && end <= section.va.saturating_add(section.raw_size)
                    && end <= section.va.saturating_add(section.mapped_size())
            })
            || relocs.iter().any(|reloc| reloc.rva < end && reloc.rva >= rva.saturating_sub(7))
            || imports.iter().any(|dll| {
                let overlaps = |write: u32| write != 0 && write < end && write >= rva.saturating_sub(7);
                overlaps(dll.module_handle_rva) || dll.entries.iter().any(|entry| overlaps(entry.iat_rva))
            })
        {
            return None;
        }
        let raw = raw_rva(pe, file, rva, guest_len)?;
        if mapped.get(rva as usize..end as usize)? != raw {
            return None;
        }
        let admitted = lower(raw)?;
        if cache.get(offset..offset.checked_add(native_len)?)? != admitted {
            return None;
        }
        offset += native_len;
        prior_end = end;
        verified.push((rva, admitted));
    }
    (offset == cache.len()).then_some(verified)
}

static PUBLISHED: OnceLock<Mutex<Vec<Arc<ExecutableBlock>>>> = OnceLock::new();

pub(crate) fn prepare(pe: &Pe<'_>, file: &[u8], mapped: &[u8], exports: &OwnedExports, name: &str) -> Exports {
    let Some(root) = std::env::var_os("XCL_WESTMERE_AOT_DIR") else { return Exports::new(); };
    if !pe.is_dll() || std::is_x86_feature_detected!("bmi1")
        || !name.ends_with(".dll") || !name.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
    {
        return Exports::new();
    }
    let path = Path::new(&root).join(format!("{name}.wma"));
    let Ok(handle) = std::fs::File::open(&path) else { return Exports::new(); };
    let start = Instant::now();
    let mut cache = Vec::new();
    if handle.take(MAX_CACHE_BYTES + 1).read_to_end(&mut cache).is_err() || cache.len() as u64 > MAX_CACHE_BYTES {
        crate::xlog_warn!("WESTMERE_AOT {name}: cache unreadable or oversized");
        return Exports::new();
    }
    let Some(verified) = verify(pe, file, mapped, exports, &cache) else {
        crate::xlog_warn!("WESTMERE_AOT {name}: cache rejected; using original exports");
        return Exports::new();
    };

    let mut pool = PUBLISHED.get_or_init(|| Mutex::new(Vec::new())).lock().unwrap_or_else(|p| p.into_inner());
    let mut translated = Exports::new();
    for (rva, code) in verified {
        if pool.len() >= MAX_RX_PAGES {
            break;
        }
        // The strict emitter only accepts stack-free register operations and
        // verified internal edges. Different exports retain distinct addresses,
        // even if their compiled bodies are identical.
        match unsafe { ExecutableBlock::publish(&code) } {
            Ok(block) => {
                let block = Arc::new(block);
                pool.push(block.clone());
                translated.insert(rva, block);
            }
            Err(error) => crate::xlog_warn!("WESTMERE_AOT {name}: RX publication failed: {error}"),
        }
    }
    crate::xlog_info!("WESTMERE_AOT {name}: {} exports, {:.2} ms for cache verification and RX publication",
        translated.len(), start.elapsed().as_secs_f64() * 1e3);
    translated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unmodeled_operands_and_edges() {
        assert!(lower(&[0xc4, 0xe2, 0xf0, 0xf2, 0xc2, 0xc3]).is_some());
        assert!(lower(&[0xc4, 0xe2, 0xf0, 0xf2, 0x02, 0xc3]).is_none());
        assert!(lower(&[0xc4, 0xe2, 0xf0, 0xf2, 0xc2, 0xeb, 0xfa, 0xc3]).is_none());
        assert!(lower(&[0xc4, 0xe2, 0xf0, 0xf2, 0xc2, 0xff, 0xe0]).is_none());
    }

    #[test]
    fn cng_sha_matches_known_vector() {
        let expected = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
            0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
        ];
        assert_eq!(sha256(b"abc"), Some(expected));
    }
}
