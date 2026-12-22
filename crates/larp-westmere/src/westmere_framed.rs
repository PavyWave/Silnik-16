//! Windows unwind registration for validated near-placement function bodies.
use crate::westmere_code_cache::ExecutableBlock;
use std::{io, mem::ManuallyDrop, ops::Range, ptr, rc::Rc};
use std::sync::{Arc, RwLock};
use windows_sys::Win32::System::Diagnostics::Debug::{
    RtlAddFunctionTable, RtlDeleteFunctionTable, IMAGE_RUNTIME_FUNCTION_ENTRY,
    IMAGE_RUNTIME_FUNCTION_ENTRY_0,
};

#[derive(Clone, Copy)]
pub struct Rel32 {
    pub offset: usize,
    pub next_ip: usize,
    pub original_target: usize,
    pub link_call: bool,
}

#[derive(Clone, Copy)]
pub struct GuestPc {
    pub native_offset: usize,
    pub native_len: usize,
    pub guest_address: usize,
    // Offset of an owned UD2 within the row, and original store width in bytes of code.
    pub guarded_store: Option<(usize, usize)>,
}

/// Owns the RX code and its Windows function-table entry. Async walkers and
/// guests must be excluded before the final owner is dropped.
pub struct NativeFunction {
    code: ManuallyDrop<ExecutableBlock>,
    table: ManuallyDrop<Box<IMAGE_RUNTIME_FUNCTION_ENTRY>>,
    callees: ManuallyDrop<Vec<Rc<NativeFunction>>>,
    map: Arc<[GuestPc]>,
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn validate_unwind(unwind: &[u8], code_len: usize) -> io::Result<()> {
    let &[1, prologue, count, frame, ..] = unwind else {
        return Err(invalid("expected plain Win64 unwind info"));
    };
    if usize::from(prologue) > code_len || unwind.len() != 4 + ((usize::from(count) + 1) & !1) * 2 {
        return Err(invalid("invalid unwind extent"));
    }
    let nonvolatile = |reg| matches!(reg, 3 | 5 | 6 | 7 | 12..=15);
    let frame_reg = frame & 15;
    if (frame_reg == 0 && frame != 0) || (frame_reg != 0 && !nonvolatile(frame_reg)) {
        return Err(invalid("invalid unwind frame"));
    }
    let mut slot = 0;
    let mut previous = prologue;
    while slot < usize::from(count) {
        let offset = unwind[4 + slot * 2];
        let encoded = unwind[5 + slot * 2];
        let (operation, info) = (encoded & 15, encoded >> 4);
        if offset > previous {
            return Err(invalid("invalid unwind instruction order"));
        }
        previous = offset;
        let rest = match operation {
            0 | 4 | 5 if nonvolatile(info) => match operation { 0 => 0, 4 => 1, _ => 2 },
            1 if info <= 1 => usize::from(info) + 1,
            2 => 0,
            3 if info == 0 && frame_reg != 0 => 0,
            8 | 9 if info >= 6 => usize::from(operation) - 7,
            _ => return Err(invalid("unsupported unwind operation")),
        };
        slot += rest + 1;
    }
    if slot != usize::from(count) {
        return Err(invalid("truncated unwind operands"));
    }
    Ok(())
}

/// Verify a native fixed frame before copying the original prologue unchanged.
pub(crate) fn fixed_stack_prologue(body: &[u8], unwind: &[u8]) -> io::Result<(usize, usize)> {
    validate_unwind(unwind, body.len())?;
    let len = usize::from(unwind[1]);
    if unwind[3] != 0 || len == 0 { return Err(invalid("expected fixed stack prologue")); }
    let code = &body[..len];
    let mut events = Vec::new();
    let mut depth = 0usize;
    let mut offset = 0;
    let mut saved = 0u16;
    while offset < len {
        let (width, register) = match &code[offset..] {
            [0x41, op @ 0x50..=0x57, ..] => (2, op - 0x50 + 8),
            [op @ 0x50..=0x57, ..] => (1, op - 0x50),
            rest => {
                let alloc = match rest {
                    [0x48, 0x83, 0xec, size] => usize::try_from(*size as i8).ok(),
                    [0x48, 0x81, 0xec, a, b, c, d] =>
                        usize::try_from(i32::from_le_bytes([*a, *b, *c, *d])).ok(),
                    _ => None,
                }.filter(|size| *size != 0 && size % 8 == 0)
                 .ok_or(invalid("unsupported fixed stack prologue bytes"))?;
                depth += alloc;
                events.push((len, true, alloc));
                break;
            }
        };
        if !matches!(register, 3 | 5 | 6 | 7 | 12..=15) || saved & (1 << register) != 0 {
            return Err(invalid("invalid fixed frame register push"));
        }
        saved |= 1 << register;
        depth += 8;
        offset += width;
        events.push((offset, false, usize::from(register)));
    }
    if depth % 16 != 8 { return Err(invalid("fixed frame does not align a Win64 call")); }
    let mut slot = 0;
    for event in events.into_iter().rev() {
        if slot >= usize::from(unwind[2]) { return Err(invalid("missing fixed frame unwind operation")); }
        let at = 4 + slot * 2;
        let op = unwind[at + 1];
        let (kind, info) = (op & 15, usize::from(op >> 4));
        let (allocation, value, extra) = match kind {
            0 => (false, info, 0),
            2 => (true, info * 8 + 8, 0),
            1 if info == 0 => (true, usize::from(u16::from_le_bytes(unwind[at + 2..at + 4].try_into().unwrap())) * 8, 1),
            1 => (true, u32::from_le_bytes(unwind[at + 2..at + 6].try_into().unwrap()) as usize, 2),
            _ => return Err(invalid("unexpected fixed stack unwind operation")),
        };
        if event != (usize::from(unwind[at]), allocation, value) {
            return Err(invalid("fixed stack prologue disagrees with unwind metadata"));
        }
        slot += 1 + extra;
    }
    if slot != usize::from(unwind[2]) { return Err(invalid("extra fixed stack unwind operations")); }
    Ok((len, depth - saved.count_ones() as usize * 8))
}

/// Relocate a fixed frame with aligned nonvolatile XMM saves after allocation.
/// Validate every save against its unwind row before emitting executable bytes.
pub(crate) fn relocate_fixed_stack_prologue(body: &[u8], unwind: &[u8])
    -> io::Result<(Vec<u8>, usize, Vec<u8>, Vec<GuestPc>)>
{
    if let Ok((len, locals)) = fixed_stack_prologue(body, unwind) {
        return Ok((body[..len].to_vec(), locals, unwind.to_vec(), Vec::new()));
    }
    validate_unwind(unwind, body.len())?;
    let invalid_save = || invalid("unsupported fixed frame XMM save");
    let len = usize::from(unwind[1]);
    let count = usize::from(unwind[2]);
    let mut slot = 0;
    let mut prior = len;
    let mut saves: Vec<(usize, usize, usize, Vec<u8>)> = Vec::new();
    let mut registers = 0u16;
    while slot < count && unwind[5 + slot * 2] & 15 == 8 {
        let at = 4 + slot * 2;
        let end = usize::from(unwind[at]);
        let register = unwind[at + 1] >> 4;
        let displacement = usize::from(u16::from_le_bytes([unwind[at + 2], unwind[at + 3]])) * 16;
        let (start, native) = [5, 6, 9].into_iter().find_map(|width| {
            let start = end.checked_sub(width)?;
            let bytes = body.get(start..end)?;
            let &[0xc5, vex @ (0x79 | 0xf9), 0x7f, modrm, 0x24, ref tail @ ..] = bytes else { return None; };
            let offset = match (modrm & 0xc7, tail) {
                (4, []) => 0,
                (0x44, [d]) => usize::try_from(*d as i8).ok()?,
                (0x84, [a, b, c, d]) => usize::try_from(i32::from_le_bytes([*a, *b, *c, *d])).ok()?,
                _ => return None,
            };
            if offset != displacement || (((modrm >> 3) & 7) | ((!vex & 0x80) >> 4)) != register {
                return None;
            }
            let mut native = vec![0x66];
            if register >= 8 { native.push(0x44); }
            native.extend_from_slice(&[0x0f, 0x7f]);
            native.extend_from_slice(&bytes[3..]);
            Some((start, native))
        }).ok_or_else(invalid_save)?;
        if end != prior || registers & (1 << register) != 0
            || saves.iter().any(|save| save.2 == displacement)
        {
            return Err(invalid_save());
        }
        registers |= 1 << register;
        saves.push((at, start, displacement, native));
        prior = start;
        slot += 2;
    }
    if saves.is_empty() { return Err(invalid_save()); }
    let mut fixed_unwind = unwind[..4].to_vec();
    fixed_unwind[1] = prior as u8;
    fixed_unwind[2] = (count - slot) as u8;
    fixed_unwind.extend_from_slice(&unwind[4 + slot * 2..]);
    let (_, locals) = fixed_stack_prologue(&body[..prior], &fixed_unwind)?;
    let mut code = body[..prior].to_vec();
    let mut relocated = unwind.to_vec();
    let mut map = Vec::new();
    for (at, start, displacement, native) in saves.into_iter().rev() {
        if displacement + 16 > locals { return Err(invalid_save()); }
        map.push(GuestPc {
            native_offset: code.len(), native_len: native.len(),
            guest_address: start, guarded_store: None,
        });
        code.extend_from_slice(&native);
        relocated[at] = u8::try_from(code.len()).map_err(|_| invalid_save())?;
    }
    relocated[1] = code.len() as u8;
    validate_unwind(&relocated, code.len())?;
    Ok((code, locals, relocated, map))
}
impl NativeFunction {
    /// Publish a position-dependent function near its original image.
    ///
    /// # Safety
    /// The input must come from a verified translation. The caller must
    /// prove calling convention, frame and control-flow consistency, and keep
    /// original referenced memory live. This does not virtualize fault contexts.
    pub unsafe fn publish(
        code: &[u8],
        unwind: &[u8],
        fixups: &[Rel32],
        map: Vec<GuestPc>,
        original: Range<usize>,
    ) -> io::Result<Self> {
        unsafe { Self::publish_linked(code, unwind, fixups, map, original, Vec::new()) }
    }

    /// Same requirements as `publish`. A relocation outside the original image
    /// may target only an owned callee entry, with a compatible guest ABI.
    pub(crate) unsafe fn publish_linked(
        code: &[u8],
        unwind: &[u8],
        fixups: &[Rel32],
        map: Vec<GuestPc>,
        original: Range<usize>,
        callees: Vec<Rc<NativeFunction>>,
    ) -> io::Result<Self> {
        if code.is_empty() || code.len() > 60 * 1024 || original.is_empty() {
            return Err(invalid("invalid function extent"));
        }
        validate_unwind(unwind, code.len())?;
        let mut last = 0;
        for row in &map {
            if row.native_offset < last || row.native_len == 0 || !original.contains(&row.guest_address) {
                return Err(invalid("invalid guest PC mapping"));
            }
            last = row.native_offset.checked_add(row.native_len).ok_or(invalid("guest PC overflow"))?;
            if last > code.len() {
                return Err(invalid("guest PC mapping outside code"));
            }
        }
        let mut prior = 0;
        for fix in fixups {
            let field_end = fix.offset.checked_add(4).ok_or(invalid("relative field overflow"))?;
            if fix.offset < prior || field_end > fix.next_ip || fix.next_ip > code.len()
                || !(original.contains(&fix.original_target)
                    || (fix.link_call && field_end == fix.next_ip && fix.offset.checked_sub(1).and_then(|at| code.get(at)) == Some(&0xe8)
                        && callees.iter().any(|callee| callee.entry() as usize == fix.original_target)))
            {
                return Err(invalid("invalid relative relocation"));
            }
            prior = field_end;
        }
        let unwind_rva = code.len().next_multiple_of(4);
        let mut image = code.to_vec();
        image.resize(unwind_rva, 0);
        image.extend_from_slice(unwind);
        let table = Box::new(IMAGE_RUNTIME_FUNCTION_ENTRY {
            BeginAddress: 0,
            EndAddress: code.len() as u32,
            Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 { UnwindData: unwind_rva as u32 },
        });
        let near = original.start & !0xffff;
        let mut last_error = invalid("no suitable nearby executable allocation");
        for index in 1..=1024usize {
            let distance = index << 20;
            for address in [near.checked_add(distance), near.checked_sub(distance)].into_iter().flatten() {
                if address < 0x10000 {
                    continue;
                }
                let attempt = unsafe {
                    ExecutableBlock::publish_at(&image, address, |native, bytes| {
                        for fix in fixups {
                            let delta = fix.original_target as i128 - (native as i128 + fix.next_ip as i128);
                            let displacement = i32::try_from(delta).map_err(|_| invalid("rel32 target out of reach"))?;
                            bytes[fix.offset..fix.offset + 4].copy_from_slice(&displacement.to_le_bytes());
                        }
                        Ok(())
                    })
                };
                match attempt {
                    Ok(block) => {
                        if !unsafe { RtlAddFunctionTable(&*table, 1, block.entry() as u64) } {
                            return Err(io::Error::other("Windows rejected translated unwind table"));
                        }
                        let map: Arc<[GuestPc]> = map.into();
                        register_code(&block, code.len(), &map);
                        return Ok(Self {
                            code: ManuallyDrop::new(block), table: ManuallyDrop::new(table),
                            callees: ManuallyDrop::new(callees), map,
                        });
                    }
                    Err(error) => last_error = error,
                }
            }
        }
        Err(last_error)
    }

    pub fn entry(&self) -> *const u8 {
        self.code.entry()
    }

    /// Map a native PC to a guest instruction for diagnostics.
    pub fn guest_pc(&self, pc: usize) -> Option<usize> {
        let offset = pc.checked_sub(self.entry() as usize)?;
        mapped_guest_pc(&self.map, offset)
    }
}

impl Drop for NativeFunction {
    fn drop(&mut self) {
        unregister_code(self.entry() as usize);
        unsafe {
            if RtlDeleteFunctionTable(&**self.table) {
                ManuallyDrop::drop(&mut self.table);
                ManuallyDrop::drop(&mut self.code);
                ManuallyDrop::drop(&mut self.callees);
            }
        }
    }
}

pub(crate) struct ArenaFunction<'a> {
    pub guest_entry: usize,
    pub code: &'a [u8],
    pub unwind: &'a [u8],
    pub fixups: &'a [Rel32],
    pub map: &'a [GuestPc],
}

/// One RX allocation and one Windows function table for a group of translations.
pub(crate) struct NativeArena {
    code: ManuallyDrop<ExecutableBlock>,
    table: ManuallyDrop<Box<[IMAGE_RUNTIME_FUNCTION_ENTRY]>>,
    entries: Vec<(usize, usize)>,
    map: Arc<[GuestPc]>,
}

struct RegisteredCode {
    native: Range<usize>,
    map: Arc<[GuestPc]>,
}

static REGISTERED_CODE: RwLock<Vec<RegisteredCode>> = RwLock::new(Vec::new());

fn register_code(code: &ExecutableBlock, size: usize, map: &Arc<[GuestPc]>) {
    let start = code.entry() as usize;
    REGISTERED_CODE.write().unwrap_or_else(|error| error.into_inner()).push(RegisteredCode {
        native: start..start + size, map: Arc::clone(map),
    });
}

fn unregister_code(start: usize) {
    REGISTERED_CODE.write().unwrap_or_else(|error| error.into_inner())
        .retain(|code| code.native.start != start);
}

fn mapped_guest_pc(map: &[GuestPc], offset: usize) -> Option<usize> {
    let index = map.partition_point(|row| row.native_offset <= offset).checked_sub(1)?;
    let row = map[index];
    (offset - row.native_offset < row.native_len).then_some(row.guest_address)
}

/// Diagnostic lookup only. Do not wait for a publisher when handling a fault.
pub(crate) fn registered_guest_pc(native: usize) -> Option<usize> {
    let entries = REGISTERED_CODE.try_read().ok()?;
    let code = entries.iter().find(|code| code.native.contains(&native))?;
    mapped_guest_pc(&code.map, native - code.native.start)
}

pub(crate) fn registered_guarded_store(native: usize) -> Option<(usize, usize)> {
    let entries = REGISTERED_CODE.try_read().ok()?;
    let code = entries.iter().find(|code| code.native.contains(&native))?;
    let offset = native - code.native.start;
    let index = code.map.partition_point(|row| row.native_offset <= offset).checked_sub(1)?;
    let row = code.map[index];
    let (trap, len) = row.guarded_store?;
    (offset - row.native_offset == trap && trap + 2 <= row.native_len && (4..=15).contains(&len))
        .then_some((row.guest_address, len))
}

struct ArenaLayout {
    bytes: Vec<u8>,
    table: Vec<IMAGE_RUNTIME_FUNCTION_ENTRY>,
    entries: Vec<(usize, usize)>,
    map: Vec<GuestPc>,
    relocations: Vec<(usize, usize, usize, Option<usize>)>,
}

impl NativeArena {
    fn layout(functions: &[ArenaFunction<'_>], original: &Range<usize>) -> io::Result<ArenaLayout> {
        if functions.is_empty() || functions.len() > 8192 || original.is_empty() {
            return Err(invalid("invalid executable arena extent"));
        }
        let mut bytes = Vec::new();
        let mut table = Vec::with_capacity(functions.len());
        let mut entries = Vec::with_capacity(functions.len());
        let mut map = Vec::new();
        for function in functions {
            if function.code.is_empty() || function.code.len() > 60 * 1024
                || !original.contains(&function.guest_entry)
                || entries.last().is_some_and(|&(entry, _)| entry >= function.guest_entry) {
                return Err(invalid("invalid or unordered executable arena function"));
            }
            validate_unwind(function.unwind, function.code.len())?;
            let offset = bytes.len().next_multiple_of(16);
            let end = offset + function.code.len();
            let unwind_rva = end.next_multiple_of(4);
            if unwind_rva + function.unwind.len() > 16 * 1024 * 1024 {
                return Err(invalid("executable arena exceeds size cap"));
            }
            bytes.resize(offset, 0xcc);
            bytes.extend_from_slice(function.code);
            bytes.resize(unwind_rva, 0);
            bytes.extend_from_slice(function.unwind);
            entries.push((function.guest_entry, offset));
            table.push(IMAGE_RUNTIME_FUNCTION_ENTRY {
                BeginAddress: offset as u32, EndAddress: end as u32,
                Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 { UnwindData: unwind_rva as u32 },
            });
            let mut previous = 0;
            for row in function.map {
                let last = row.native_offset.checked_add(row.native_len).ok_or(invalid("PC map overflow"))?;
                if row.native_offset < previous || row.native_len == 0 || last > function.code.len()
                    || !original.contains(&row.guest_address) {
                    return Err(invalid("invalid executable arena PC mapping"));
                }
                previous = last;
                map.push(GuestPc { native_offset: offset + row.native_offset, ..*row });
            }
        }

        let mut relocations = Vec::new();
        for (function, &(_, offset)) in functions.iter().zip(&entries) {
            let mut previous = 0;
            for fix in function.fixups {
                let field_end = fix.offset.checked_add(4).ok_or(invalid("relative field overflow"))?;
                if fix.offset < previous || field_end > fix.next_ip || fix.next_ip > function.code.len()
                    || !original.contains(&fix.original_target) {
                    return Err(invalid("invalid executable arena relocation"));
                }
                previous = field_end;
                let call = field_end == fix.next_ip && fix.offset.checked_sub(1)
                    .and_then(|i| function.code.get(i)) == Some(&0xe8);
                if fix.link_call && !call { return Err(invalid("invalid direct call relocation")); }
                let internal = entries.binary_search_by_key(&fix.original_target, |&(entry, _)| entry).ok()
                    .filter(|_| fix.link_call).map(|index| entries[index].1);
                relocations.push((offset + fix.offset, offset + fix.next_ip, fix.original_target, internal));
            }
        }

        Ok(ArenaLayout { bytes, table, entries, map, relocations })
    }

    /// Same safety contract as NativeFunction::publish. Internal calls link only
    /// to exact entries in this arena and share its code and unwind lifetime.
    pub(crate) unsafe fn publish(functions: &[ArenaFunction<'_>], original: Range<usize>) -> io::Result<Self> {
        let ArenaLayout { bytes, table, entries, map, relocations } = Self::layout(functions, &original)?;
        let table = table.into_boxed_slice();
        let mut last_error = invalid("no suitable nearby executable arena allocation");
        for address in arena_addresses(original, bytes.len()) {
            let attempt = unsafe { ExecutableBlock::publish_arena_at(&bytes, address, |base, target| {
                apply_arena_fixups(&relocations, base, target)
            }) };
            match attempt {
                Ok(code) => {
                    if !unsafe { RtlAddFunctionTable(table.as_ptr(), table.len() as u32, code.entry() as u64) } {
                        return Err(io::Error::other("Windows rejected executable arena unwind table"));
                    }
                    let map: Arc<[GuestPc]> = map.into();
                    register_code(&code, code.code_size(), &map);
                    return Ok(Self { code: ManuallyDrop::new(code), table: ManuallyDrop::new(table), entries, map });
                }
                Err(error) => last_error = error,
            }
        }
        Err(last_error)
    }

    /// Exercise the identical layout and relocation checks on non-executable bytes.
    pub(crate) fn verify_placement(functions: &[ArenaFunction<'_>], original: Range<usize>) -> io::Result<(usize, usize, usize, usize)> {
        let mut layout = Self::layout(functions, &original)?;
        let (mut low, mut high, mut count) = (usize::MAX, 0, 0);
        for address in arena_addresses(original, layout.bytes.len()) {
            low = low.min(address);
            high = high.max(address);
            count += 1;
        }
        if count == 0 { return Err(invalid("no nonoverlapping arena address")); }
        // Relative displacements are linear in the arena base. Both endpoints
        // fitting rel32 proves all intermediate candidates fit too.
        for base in [low, high] {
            for &(entry, offset) in &layout.entries {
                i32::try_from(base as i128 + offset as i128 - (entry as i128 + 5))
                    .map_err(|_| invalid("proposed entry jump out of reach"))?;
            }
            apply_arena_fixups(&layout.relocations, base, &mut layout.bytes)?;
        }
        Ok((layout.bytes.len(), layout.relocations.len(), layout.relocations.iter().filter(|fix| fix.3.is_some()).count(), count))
    }

    pub(crate) fn entry(&self, guest: usize) -> Option<*const u8> {
        let index = self.entries.binary_search_by_key(&guest, |&(entry, _)| entry).ok()?;
        Some(self.code.entry().wrapping_add(self.entries[index].1))
    }

    pub(crate) fn guest_pc(&self, native: usize) -> Option<usize> {
        let offset = native.checked_sub(self.code.entry() as usize)?;
        mapped_guest_pc(&self.map, offset)
    }
}

fn arena_addresses(image: Range<usize>, size: usize) -> impl Iterator<Item = usize> {
    let near = image.start & !0xffff;
    (1..=1024usize).flat_map(move |step| {
        let distance = step << 20;
        [near.checked_add(distance), near.checked_sub(distance)].into_iter().flatten()
    }).filter(move |&address| {
        address >= 0x10000 && address.checked_add(size).is_some_and(|end| {
            address >= image.end || end <= image.start
        })
    })
}

fn apply_arena_fixups(relocations: &[(usize, usize, usize, Option<usize>)], base: usize, target: &mut [u8]) -> io::Result<()> {
    for &(field, next, original_target, internal) in relocations {
        let destination = internal.map_or(original_target as i128, |offset| base as i128 + offset as i128);
        let disp = i32::try_from(destination - (base as i128 + next as i128))
            .map_err(|_| invalid("arena rel32 out of reach"))?;
        target[field..field + 4].copy_from_slice(&disp.to_le_bytes());
    }
    Ok(())
}

impl Drop for NativeArena {
    fn drop(&mut self) {
        unregister_code(self.code.entry() as usize);
        unsafe {
            if RtlDeleteFunctionTable(self.table.as_ptr()) {
                ManuallyDrop::drop(&mut self.table);
                ManuallyDrop::drop(&mut self.code);
            }
        }
    }
}

#[inline(never)]
extern "system" fn nested(input: u64) -> u64 {
    input.wrapping_mul(3)
}

static BIAS: u64 = 29;

/// Exercise a nonleaf frame, a direct rel32 call, a RIP-relative load and OS unwind.
pub fn self_test() -> io::Result<()> {
    use windows_sys::Win32::System::Diagnostics::Debug::{
        RtlLookupFunctionEntry, RtlVirtualUnwind, CONTEXT, UNW_FLAG_NHANDLER,
    };
    let code = [
        0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xcb,
        0xe8, 0, 0, 0, 0, 0x48, 0x01, 0xd8,
        0x48, 0x03, 0x05, 0, 0, 0, 0, 0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3,
    ];
    let jump = nested as *const () as usize;
    let bias = &BIAS as *const u64 as usize;
    let image = jump.min(bias)..jump.max(bias) + 8;
    let fixups = [Rel32 { offset: 9, next_ip: 13, original_target: jump, link_call: true },
                  Rel32 { offset: 19, next_ip: 23, original_target: bias, link_call: false }];
    let maps = vec![GuestPc { native_offset: 13, native_len: 3, guest_address: jump, guarded_store: None }];
    let function = unsafe {
        NativeFunction::publish(&code, &[1, 5, 2, 0, 5, 0x32, 1, 0x30], &fixups, maps, image)?
    };
    let entry: unsafe extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(function.entry()) };
    if unsafe { entry(7) } != 57 {
        return Err(io::Error::other("framed function result mismatch"));
    }

    let mut stack = [0u64; 8];
    stack[4] = 0x1122334455667788;
    stack[5] = jump as u64;
    let pc = function.entry() as u64 + 13;
    let mut image_base = 0;
    let runtime = unsafe { RtlLookupFunctionEntry(pc, &mut image_base, ptr::null_mut()) };
    if runtime.is_null() || image_base != function.entry() as u64 || function.guest_pc(pc as usize) != Some(jump) {
        return Err(io::Error::other("translated function lookup mismatch"));
    }
    let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
    ctx.Rip = pc;
    ctx.Rsp = stack.as_mut_ptr() as u64;
    ctx.Rbx = 7;
    let mut handler = ptr::null_mut();
    let mut frame = 0;
    unsafe {
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, pc, runtime, &mut ctx, &mut handler, &mut frame, ptr::null_mut());
    }
    if ctx.Rip != jump as u64 || ctx.Rbx != stack[4] || ctx.Rsp != stack.as_ptr() as u64 + 48 {
        return Err(io::Error::other("Windows did not restore the translated frame"));
    }
    let count = 3552;
    let mut leaf = [0xcc; 336];
    leaf[..6].copy_from_slice(&[0xb8, 42, 0, 0, 0, 0xc3]); // MOV EAX,42; RET
    let functions: Vec<_> = (0..count).map(|index| ArenaFunction {
        guest_entry: jump + index * 16, code: &leaf, unwind: &[1, 0, 0, 0], fixups: &[], map: &[],
    }).collect();
    let arena = unsafe { NativeArena::publish(&functions, jump..jump + count * 16)? };
    let start = arena.entry(jump).ok_or(invalid("arena has no first entry"))? as u64;
    for function in &functions {
        let address = arena.entry(function.guest_entry).ok_or(invalid("arena omitted an entry"))?;
        let runtime = unsafe { RtlLookupFunctionEntry(address as u64, &mut image_base, ptr::null_mut()) };
        if runtime.is_null() || image_base != start || unsafe { (*runtime).BeginAddress } as u64 + start != address as u64 {
            return Err(invalid("Windows did not resolve a packed arena entry"));
        }
    }
    for index in [0, count / 2, count - 1] {
        let address = arena.entry(functions[index].guest_entry).ok_or(invalid("arena sample missing"))?;
        let entry: unsafe extern "system" fn() -> u32 = unsafe { std::mem::transmute(address) };
        if unsafe { entry() } != 42 { return Err(invalid("arena leaf returned wrong value")); }
    }
    println!("Westmere arena registered {count} owned functions in one RX allocation");
    fault_probe::run(jump)?;
    Ok(())
}

mod fault_probe {
    use super::*;
    use std::{cell::Cell, ffi::c_void};
    use windows_sys::Win32::System::{
        Diagnostics::Debug::{AddVectoredExceptionHandler, RemoveVectoredExceptionHandler,
            EXCEPTION_POINTERS, RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER},
        Memory::{VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE},
    };

    const SAVED_RBX_TEST: u64 = 0x1234_5678_9abc_def0;
    const VALUE: u64 = 0x0123_4567_89ab_cdef;
    const FAULT_OFFSET: usize = 15;
    thread_local! {
        static ACTIVE: Cell<*const Probe<'static>> = const { Cell::new(ptr::null()) };
    }

    struct Probe<'a> {
        arena: &'a NativeArena,
        native_pc: usize,
        guest_pc: usize,
        page: *mut c_void,
        checked: Cell<bool>,
    }

    struct Page(*mut c_void);

    impl Drop for Page {
        fn drop(&mut self) { unsafe { VirtualFree(self.0, 0, MEM_RELEASE); } }
    }

    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        let Some(probe) = ACTIVE.try_with(Cell::get).ok().and_then(|active| active.as_ref()) else { return 0; };
        let Some(info) = info.as_ref() else { return 0; };
        let Some(exception) = info.ExceptionRecord.as_ref() else { return 0; };
        let Some(context) = info.ContextRecord.as_ref() else { return 0; };
        if exception.ExceptionCode as u32 != 0xc000_0005 || context.Rip as usize != probe.native_pc
            || exception.ExceptionAddress as usize != probe.native_pc || exception.NumberParameters < 2
            || exception.ExceptionInformation[0] != 0 || exception.ExceptionInformation[1] != probe.page as usize {
            return 0;
        }
        let mut stack_frame = ptr::read(context);
        let mut image = 0;
        let entry = RtlLookupFunctionEntry(context.Rip, &mut image, ptr::null_mut());
        let mut valid = !entry.is_null() && context.Rbx == SAVED_RBX_TEST
            && probe.arena.guest_pc(context.Rip as usize) == Some(probe.guest_pc)
            && registered_guest_pc(context.Rip as usize) == Some(probe.guest_pc);
        if valid {
            // The byte-verified frame pushes RBX and allocates 32 bytes.
            let saved_rbx = (context.Rsp as *const u64).add(4).read();
            let return_ip = (context.Rsp as *const u64).add(5).read();
            let mut handler = ptr::null_mut();
            let mut frame = 0;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, context.Rip, entry, &mut stack_frame,
                &mut handler, &mut frame, ptr::null_mut());
            valid = stack_frame.Rip == return_ip && stack_frame.Rbx == saved_rbx
                && stack_frame.Rsp == context.Rsp + 48;
        }
        probe.checked.set(valid);
        let mut previous = 0;
        // Repair only the test page and retry the original faulting instruction.
        // Leave the exception's CONTEXT intact.
        if VirtualProtect(probe.page, 4096, PAGE_READONLY, &mut previous) == 0 { return 0; }
        -1
    }

    pub(super) fn run(guest: usize) -> io::Result<()> {
        let page = unsafe { VirtualAlloc(ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if page.is_null() { return Err(io::Error::last_os_error()); }
        let page = Page(page);
        let mut previous = 0;
        unsafe { page.0.cast::<u64>().write(VALUE); }
        if unsafe { VirtualProtect(page.0, 4096, PAGE_NOACCESS, &mut previous) } == 0 {
            return Err(io::Error::last_os_error());
        }
        let mut code = vec![0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0xbb];
        code.extend_from_slice(&SAVED_RBX_TEST.to_le_bytes());
        code.extend_from_slice(&[0x48, 0x8b, 0x01, 0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3]);
        let map = [GuestPc { native_offset: FAULT_OFFSET, native_len: 3, guest_address: guest + 5, guarded_store: None }];
        let functions = [ArenaFunction { guest_entry: guest, code: &code,
            unwind: &[1, 5, 2, 0, 5, 0x32, 1, 0x30], fixups: &[], map: &map }];
        let arena = unsafe { NativeArena::publish(&functions, guest..guest + 32)? };
        let entry = arena.entry(guest).ok_or(invalid("fault fixture entry missing"))?;
        let probe = Probe { arena: &arena, native_pc: entry as usize + FAULT_OFFSET, guest_pc: guest + 5,
            page: page.0, checked: Cell::new(false) };
        // Only this thread can see the pointer, and it is cleared before
        // the synchronous call's stack and the arena go out of scope.
        let active = std::ptr::from_ref(&probe).cast::<Probe<'static>>();
        if ACTIVE.with(|slot| !slot.get().is_null()) {
            return Err(invalid("fault fixture is already active"));
        }
        let handler = unsafe { AddVectoredExceptionHandler(1, Some(on_fault)) };
        if handler.is_null() { return Err(io::Error::last_os_error()); }
        let call: unsafe extern "system" fn(*mut c_void) -> u64 = unsafe { std::mem::transmute(entry) };
        ACTIVE.with(|slot| slot.set(active));
        let value = unsafe { call(page.0) };
        ACTIVE.with(|slot| slot.set(ptr::null()));
        unsafe { RemoveVectoredExceptionHandler(handler); }
        if value != VALUE || !probe.checked.get() {
            return Err(invalid("real fault did not match mapped guest PC and unwind state"));
        }
        let native_pc = probe.native_pc;
        let expected = format!("translated PC {native_pc:#x}, guest PC {:#x}", probe.guest_pc);
        if !crate::eh::describe_fault_pc(native_pc).contains(&expected)
            || registered_guest_pc(native_pc + 3).is_some() {
            return Err(invalid("fault diagnostics omitted the mapped guest PC"));
        }
        drop(arena);
        if registered_guest_pc(native_pc).is_some() {
            return Err(invalid("fault diagnostics retained a freed code range"));
        }
        println!("Westmere arena mapped and unwound a real protection fault before retry");
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn relocates_fixed_xmm_save_and_updates_unwind() {
    let original = [
        0x48, 0x83, 0xec, 0x38,             // sub rsp, 56
        0xc5, 0x79, 0x7f, 0x4c, 0x24, 0x20, // vmovdqa [rsp+32], xmm9
    ];
    let mut unwind = [1, 10, 3, 0, 10, 0x98, 2, 0, 4, 0x62, 0, 0];
    let (code, locals, relocated, map) = relocate_fixed_stack_prologue(&original, &unwind).unwrap();
    assert_eq!(locals, 56);
    assert_eq!(&code[4..], &[0x66, 0x44, 0x0f, 0x7f, 0x4c, 0x24, 0x20]);
    assert_eq!(relocated, [1, 11, 3, 0, 11, 0x98, 2, 0, 4, 0x62, 0, 0]);
    assert_eq!((map[0].native_offset, map[0].native_len, map[0].guest_address), (4, 7, 4));
    unwind[6] = 3;
    assert!(relocate_fixed_stack_prologue(&original, &unwind).is_err());
}