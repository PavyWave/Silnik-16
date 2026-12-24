//! Direct guest-function redirection for an exact, owned Win64 PE fixture.
use crate::westmere_framed::{ArenaFunction, GuestPc, NativeArena, NativeFunction, Rel32};
use crate::eh::selective_avx::lower_bound_register;
use crate::pe::{Layout, Pe, DIR_EXCEPTION};
use std::collections::BTreeMap;
use std::{cell::OnceCell, path::Path, rc::Rc, time::Instant};
use std::sync::atomic::{AtomicUsize, Ordering};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, RemoveVectoredExceptionHandler, EXCEPTION_POINTERS,
};

const FIXTURE: &[u8] = include_bytes!("../tests/data/westmere_dispatch_fixture.bin");
const LEAF_RVA: usize = 0x1080;
const LEAF_FILE: usize = 0x280;
const LEAF_LEN: usize = 17;
const ENTRY_JUMP_LEN: usize = 5;

fn entry_jump(start: usize, destination: usize) -> Result<[u8; ENTRY_JUMP_LEN], String> {
    let (start, destination) = (
        crate::westmere_block::normalize_guest_addr(start),
        crate::westmere_block::normalize_guest_addr(destination),
    );
    if crate::westmere_block::entry_jump_forbidden(start) {
        return Err("entry jump is forbidden at this guest address".into());
    }
    let displacement = i32::try_from(destination as i128 - (start as i128 + ENTRY_JUMP_LEN as i128))
        .map_err(|_| "published translation is outside entry jump reach")?;
    let mut jump = [0xe9, 0, 0, 0, 0];
    jump[1..].copy_from_slice(&displacement.to_le_bytes());
    Ok(jump)
}
const CALLS: u64 = 1_000_000;
static HYBRID_IP: AtomicUsize = AtomicUsize::new(0);
static HYBRID_ENTRIES: AtomicUsize = AtomicUsize::new(0);
static LINKED_PROBE_PC: AtomicUsize = AtomicUsize::new(0);
static LINKED_PROBE_GUEST_PC: AtomicUsize = AtomicUsize::new(0);
static LINKED_PROBE_CALLER: AtomicUsize = AtomicUsize::new(0);
static LINKED_PROBE_COUNT: AtomicUsize = AtomicUsize::new(0);
static LINKED_PROBE_VALID: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn linked_fault_probe(info: *mut EXCEPTION_POINTERS) -> i32 {
    use windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits;
    let Some(info) = info.as_ref() else { return 0; };
    let Some(record) = info.ExceptionRecord.as_ref() else { return 0; };
    let Some(context) = info.ContextRecord.as_mut() else { return 0; };
    let pc = LINKED_PROBE_PC.load(Ordering::Acquire);
    if pc == 0 || record.ExceptionCode as u32 != 0xc000_001d
        || record.ExceptionAddress as usize != pc || context.Rip as usize != pc {
        return 0;
    }
    LINKED_PROBE_COUNT.fetch_add(1, Ordering::Relaxed);
    let mut low = 0;
    let mut high = 0;
    GetCurrentThreadStackLimits(&mut low, &mut high);
    let sp = context.Rsp as usize;
    let valid = crate::westmere_framed::registered_guest_pc(pc) == Some(LINKED_PROBE_GUEST_PC.load(Ordering::Relaxed))
        && sp >= low && sp % 8 == 0 && sp.checked_add(112).is_some_and(|end| end <= high)
        && context.Rdi == context.Rsp + 32 && {
            let stack = std::slice::from_raw_parts(sp as *const u64, 14);
            let mut unwound = std::ptr::read(context);
            unwind_registered_frame(&mut unwound).is_ok()
                && (unwound.Rip, unwound.Rsp, unwound.Rdi, unwound.Rsi, unwound.Rbx) ==
                    (LINKED_PROBE_CALLER.load(Ordering::Relaxed) as u64, context.Rsp + 64,
                     stack[4], stack[5], stack[6])
                && unwind_registered_frame(&mut unwound).is_ok()
                && (unwound.Rip, unwound.Rsp) == (stack[13], context.Rsp + 112)
        };
    LINKED_PROBE_VALID.store(usize::from(valid), Ordering::Release);
    context.Rip += 2; // Skip the injected UD2 only. The guest operation follows it.
    -1
}

unsafe extern "system" fn hybrid_exception(info: *mut EXCEPTION_POINTERS) -> i32 {
    let Some(info) = info.as_ref() else { return 0; };
    let Some(record) = info.ExceptionRecord.as_ref() else { return 0; };
    let Some(ctx) = info.ContextRecord.as_mut() else { return 0; };
    if record.ExceptionCode as u32 != 0xc000_001d || ctx.Rip as usize != HYBRID_IP.load(Ordering::Relaxed) {
        return 0;
    }
    HYBRID_ENTRIES.fetch_add(1, Ordering::Relaxed);
    crate::eh::emulate_console_only(ctx)
}

pub(crate) struct GuestRedirect<'a> {
    pub rva: usize,
    pub source: &'a [u8],
    native: &'a [u8],
    pc_map: &'a [GuestPc],
    unwind: &'a [u8],
    rel32_rvas: &'a [Rel32],
    published: OnceCell<(Rc<NativeFunction>, f64)>,
}

impl GuestRedirect<'_> {
    /// The loader invokes this while the private image is still RW and before
    /// publication or callbacks. No register or flag is consumed by the jump.
    pub(crate) fn patch(&self, image: &mut [u8], earlier: &[GuestRedirect<'_>]) -> Result<(), String> {
        let base = image.as_ptr() as usize;
        if crate::westmere_block::entry_jump_forbidden(base + self.rva) {
            return Err("guest redirect entry jump is forbidden at this address".into());
        }
        let entry = self.publish(image, earlier)?;
        let jump = entry_jump(base + self.rva, entry)?;
        image[self.rva..self.rva + ENTRY_JUMP_LEN].copy_from_slice(&jump);
        Ok(())
    }

    fn publish(&self, image: &[u8], earlier: &[GuestRedirect<'_>]) -> Result<usize, String> {
        let begin = Instant::now();
        let base = image.as_ptr() as usize;
        let mapped_end = base.checked_add(image.len()).ok_or("guest mapping overflow")?;
        let end = self.rva.checked_add(self.source.len()).ok_or("guest patch overflow")?;
        let region = image.get(self.rva..end).ok_or("guest patch outside image")?;
        if region.len() < ENTRY_JUMP_LEN || region != self.source {
            return Err("guest bytes do not match the admitted block".into());
        }
        let pc_map = self.pc_map.iter().map(|row| GuestPc {
            guest_address: crate::westmere_block::normalize_guest_addr(base + self.rva + row.guest_address),
            ..*row
        }).collect();
        let mut callees = Vec::new();
        let mut fixups = Vec::with_capacity(self.rel32_rvas.len());
        for fix in self.rel32_rvas {
            let mut target = crate::westmere_block::normalize_guest_addr(
                base.checked_add(fix.original_target).ok_or("guest relocation overflow")?
            );
            let is_call = fix.link_call && fix.offset.checked_add(4) == Some(fix.next_ip)
                && fix.offset.checked_sub(1).and_then(|at| self.native.get(at)) == Some(&0xe8);
            if is_call {
                if let Some((callee, _)) = earlier.iter().find(|entry| entry.rva == fix.original_target)
                    .and_then(|entry| entry.published.get()) {
                    target = callee.entry() as usize;
                    callees.push(Rc::clone(callee));
                }
            }
            fixups.push(Rel32 { original_target: target, ..*fix });
        }
        let function = unsafe {
            NativeFunction::publish_linked(self.native, self.unwind, &fixups, pc_map, base..mapped_end, callees)
        }.map_err(|e| e.to_string())?;
        let entry = function.entry() as usize;
        self.published.set((Rc::new(function), begin.elapsed().as_secs_f64() * 1e6))
            .map_err(|_| "guest function already published")?;
        Ok(entry)
    }
}

fn install_direct_calls(image: &mut [u8], callsites: &[(usize, usize)],
    destination: impl Fn(usize) -> Option<usize>) -> Result<(), String> {
    let base = image.as_ptr() as usize;
    let mut replacements = Vec::with_capacity(callsites.len());
    let mut previous_end = 0;
    for &(site, target) in callsites {
        if site < previous_end { return Err("unordered or overlapping direct calls".into()); }
        let resume = site.checked_add(5).ok_or("call extent overflow")?;
        let call = image.get(site..resume).ok_or("call outside guest image")?;
        let native = destination(target).ok_or("missing translated call target")?;
        replacements.push(direct_call_replacement(call, resume, target, base + resume, native)?);
        previous_end = resume;
    }
    for (&(site, _), replacement) in callsites.iter().zip(replacements) {
        image[site + 1..site + 5].copy_from_slice(&replacement);
    }
    Ok(())
}

fn direct_call_replacement(call: &[u8], resume: usize, target_rva: usize, native_resume: usize, native: usize) -> Result<[u8; 4], String> {
    let (resume, target_rva, native_resume, native) = (
        crate::westmere_block::normalize_guest_addr(resume),
        crate::westmere_block::normalize_guest_addr(target_rva),
        crate::westmere_block::normalize_guest_addr(native_resume),
        crate::westmere_block::normalize_guest_addr(native),
    );
    let displacement = i32::from_le_bytes(call[1..].try_into().unwrap());
    if call[0] != 0xe8 || resume.checked_add_signed(displacement as isize) != Some(target_rva) {
        return Err("original rel32 CALL does not match the admitted target".into());
    }
    let replacement = i32::try_from(native as i128 - native_resume as i128)
        .map_err(|_| "native call target is outside rel32 reach")?;
    Ok(replacement.to_le_bytes())
}

fn lower_leaf(source: &[u8]) -> Result<(Vec<u8>, Vec<GuestPc>), String> {
    let Some((&0xc3, body)) = source.split_last() else {
        return Err("expected Win64 leaf return".into());
    };
    if body.is_empty() || body.len() % 4 != 0 {
        return Err("incomplete VEX leaf body".into());
    }
    let mut output = vec![0x53]; // Push RBX for the registered Win64 frame.
    let mut map = Vec::new();
    for (index, instruction) in body.chunks_exact(4).enumerate() {
        if !matches!(instruction, [0xc5, 0xf9, 0xd4 | 0xef, 0xc1]) {
            return Err("instruction outside the fixture entry ABI".into());
        }
        let (len, lowered) = lower_bound_register(instruction).ok_or("unsupported vector instruction")?;
        if len != instruction.len() { return Err("invalid vector instruction size".into()); }
        map.push(GuestPc { native_offset: output.len(), native_len: lowered.len(), guest_address: index * 4, guarded_store: None });
        output.extend_from_slice(&lowered);
    }
    output.extend_from_slice(&[0x5b, 0xc3]);
    Ok((output, map))
}

const TLS_LEAF_UNWIND: &[u8] = &[1, 13, 5, 0x27, 13, 3, 8, 0x32, 3, 0x70, 2, 0x60, 1, 0x30, 0, 0];

fn lower_leaf_with_tls(source: &[u8], rva: usize, (index_ptr, bank_offset): (usize, i32))
    -> Result<(Vec<u8>, Vec<GuestPc>, Vec<Rel32>), String> {
    let Some((&0xc3, body)) = source.split_last() else { return Err("expected Win64 leaf return".into()); };
    lower_tls_prefix(body, rva, (index_ptr, bank_offset), false)
}

fn tls_relative_branch(code: &[u8]) -> Option<(usize, Option<u8>, isize)> {
    match code {
        [op @ (0x70..=0x7f), disp, ..] => Some((2, Some(op & 15), *disp as i8 as isize)),
        [0xeb, disp, ..] => Some((2, None, *disp as i8 as isize)),
        [0x0f, op @ (0x80..=0x8f), a, b, c, d, ..] =>
            Some((6, Some(op & 15), i32::from_le_bytes([*a, *b, *c, *d]) as isize)),
        [0xe9, a, b, c, d, ..] => Some((5, None, i32::from_le_bytes([*a, *b, *c, *d]) as isize)),
        _ => None,
    }
}

fn lower_tls_prefix(body: &[u8], rva: usize, (index_ptr, bank_offset): (usize, i32), resume_original: bool)
    -> Result<(Vec<u8>, Vec<GuestPc>, Vec<Rel32>), String> {
    lower_tls_prefix_with_exits(body, rva, (index_ptr, bank_offset), resume_original, &[])
}

fn lower_tls_prefix_with_exits(body: &[u8], rva: usize, (index_ptr, bank_offset): (usize, i32),
    resume_original: bool, allowed_exits: &[usize]) -> Result<(Vec<u8>, Vec<GuestPc>, Vec<Rel32>), String> {
    lower_tls_block(body, rva, (index_ptr, bank_offset), resume_original, allowed_exits, false, &[], &[], None)
}

struct CountedStackLoop {
    bounds: crate::eh::selective_avx::StackIndexBounds,
    init: usize,
    head: usize,
    increment: usize,
    compare: usize,
    branch: usize,
}

fn counted_stack_loop(body: &[u8], init: usize, locals: usize, step_at: Option<usize>) -> Option<CountedStackLoop> {
    use crate::eh::selective_avx::StackIndexBounds;
    let (extension, register, first) = match body.get(init..)? {
        [rex @ 0x48..=0x49, 0xc7, modrm @ 0xc0..=0xc7, a,b,c,d,..] =>
            (*rex & 1, (modrm & 7) + (*rex & 1) * 8, i64::from(i32::from_le_bytes([*a,*b,*c,*d]))),
        [rex @ 0x40..=0x41, op @ 0xb8..=0xbf, rest @ ..] => (*rex & 1, (*op & 7) + (*rex & 1) * 8, i64::from(u32::from_le_bytes(rest.get(..4)?.try_into().ok()?))),
        [op @ 0xb8..=0xbf, rest @ ..] => (0, *op & 7, i64::from(u32::from_le_bytes(rest.get(..4)?.try_into().ok()?))),
        _ => return None,
    };
    if matches!(register, 3 | 4 | 6 | 7) { return None; }
    let (branch, disp, condition) = [2usize, 6].into_iter().find_map(|size| {
        let offset = body.len().checked_sub(size)?;
        let (len, condition, disp) = tls_relative_branch(&body[offset..])?;
        let condition = condition?;
        (len == size && matches!(condition, 2 | 5) && disp < 0).then_some((offset, disp, condition))
    })?;
    let head = body.len().checked_add_signed(disp)?;
    let rex = 0x48 | extension;
    let modrm = 0xf8 | (register & 7);
    let (compare, stop) = [4usize, 7].into_iter().find_map(|size| {
        let offset = branch.checked_sub(size)?;
        let bytes = &body[offset..branch];
        let stop = match bytes {
            [r, 0x83, m, imm] if (*r, *m) == (rex, modrm) => u32::try_from(*imm as i8).ok()?,
            [r, 0x81, m, a, b, c, d] if (*r, *m) == (rex, modrm) =>
                u32::try_from(i32::from_le_bytes([*a, *b, *c, *d])).ok()?,
            _ => return None,
        };
        Some((offset, stop))
    })?;
    let stop = i64::from(stop);
    let inc = compare.checked_sub(3)?;
    let (increment, step) = if step_at.is_none() && body.get(inc..compare)? == [rex, 0xff, 0xc0 | (register & 7)] {
        (inc, 1)
    } else {
        let offset = step_at.unwrap_or(compare.checked_sub(4)?);
        let end = offset.checked_add(4)?;
        if end > compare { return None; }
        let [r, 0x83, m, imm] = body.get(offset..end)? else { return None; };
        if *r != rex || *m != 0xc0 | (register & 7) || !matches!(*imm, 1..=127) { return None; }
        (offset, i64::from(*imm))
    };
    if init >= head || head >= increment || first >= stop || first + step < 0
        || (condition == 5 && (stop - first) % step != 0) {
        return None;
    }
    let last = first + ((stop - first - 1) / step) * step;
    Some(CountedStackLoop { bounds: StackIndexBounds { register, first, last, locals },
        init, head, increment, compare, branch })
}

fn lower_tls_block(body: &[u8], rva: usize, (index_ptr, bank_offset): (usize, i32),
    resume_original: bool, allowed_exits: &[usize], called_from_guest_frame: bool, guarded_stores: &[usize],
    counted_loops: &[CountedStackLoop], epilogue_vzero: Option<usize>)
    -> Result<(Vec<u8>, Vec<GuestPc>, Vec<Rel32>), String> {
    use crate::eh::selective_avx::{counted_stack_instruction, lower_tls_register_checked, lower_tls_wide_store,
        tls_wide_rip_alignment, tls_wide_store_operands};
    if body.is_empty() { return Err("empty TLS leaf".into()); }
    let end_rva = rva.checked_add(body.len()).ok_or("TLS continuation overflow")?;
    let mut used = [false; 16];
    if !guarded_stores.is_empty() && !resume_original && !called_from_guest_frame {
        return Err("guarded store requires a jump back to original guest code".into());
    }
    let mut offset = 0;
    let mut guard_count = 0;
    let mut counter_writes = vec![0; counted_loops.len()];
    let mut boundaries = vec![(false, false, false); counted_loops.len()];
    let bounds_at = |offset| counted_loops.iter().find(|proof| (proof.head..proof.increment).contains(&offset))
        .map(|proof| proof.bounds);
    while offset < body.len() {
        let active = counted_loops.iter().position(|proof| (proof.init..=proof.branch).contains(&offset));
        if let Some(index) = active {
            boundaries[index].0 |= offset == counted_loops[index].head;
            boundaries[index].1 |= offset == counted_loops[index].compare;
            boundaries[index].2 |= offset == counted_loops[index].branch;
        }
        let (len, operands) = if guarded_stores.contains(&offset) {
            if offset < ENTRY_JUMP_LEN { return Err("guarded store overlaps entry stub".into()); }
            guard_count += 1;
            tls_wide_store_operands(&body[offset..]).ok_or("unsupported guarded store")?
        } else if let Some((len, _, _)) = tls_relative_branch(&body[offset..]) {
            if !counted_loops.is_empty() && !active.is_some_and(|index| counted_loops[index].branch == offset) {
                return Err("additional branch in counted stack span".into());
            }
            (len, [16; 3])
        } else {
            let (len, regs, destination) = counted_stack_instruction(&body[offset..], bounds_at(offset))
                .ok_or_else(|| format!("unsupported TLS leaf instruction at {:#x}", rva + offset))?;
            if let Some(index) = active {
                let proof = &counted_loops[index];
                if destination == Some(proof.bounds.register) {
                    if offset != proof.init && offset != proof.increment {
                        return Err("additional write to counted stack index".into());
                    }
                    counter_writes[index] += 1;
                }
            }
            (len, regs)
        };
        for reg in operands { if let Some(slot) = used.get_mut(reg) { *slot = true; } }
        offset += len;
    }
    if counter_writes.into_iter().zip(boundaries).any(|(writes, seen)| writes != 2 || seen != (true, true, true)) {
        return Err("counted stack boundaries were not decoded".into());
    }
    if guard_count != guarded_stores.len() { return Err("guarded store is not at an instruction boundary".into()); }
    let mut available = (0..6u8).rev().filter(|&reg| !used[usize::from(reg)]);
    let second = available.next().ok_or("no volatile TLS leaf scratch register")?;
    let first = available.next().ok_or("no second volatile TLS leaf scratch register")?;
    let scratch = [first, second];

    // Push RBX/RSI/RDI, reserve two XMM spills and establish the unwind frame.
    let mut output = vec![0x53, 0x56, 0x57, 0x48, 0x8d, 0x64, 0x24, 0xe0, 0x48, 0x8d, 0x7c, 0x24, 0x20];
    let spill = |output: &mut Vec<u8>, opcode| {
        for (i, reg) in scratch.into_iter().enumerate() {
            output.extend_from_slice(&[0xf3, 0x0f, opcode, 0x44 | (reg << 3), 0x24, (i * 16) as u8]);
        }
    };
    let emit_restore = |output: &mut Vec<u8>| {
        spill(output, 0x6f);
        output.extend_from_slice(&[0x48, 0x8d, 0x27, 0x5f, 0x5e, 0x5b]);
    };
    spill(&mut output, 0x7f);
    output.extend_from_slice(&[0x48, 0xbe]); // MOV RSI, address of XCL's TLS index.
    output.extend_from_slice(&(index_ptr as u64).to_le_bytes());
    output.extend_from_slice(&[0x8b, 0x36]); // MOV ESI, [RSI].
    output.extend_from_slice(&[0x65, 0x48, 0x8b, 0x1c, 0x25, 0x58, 0, 0, 0]); // MOV RBX, GS:[58h].
    output.extend_from_slice(&[0x48, 0x8b, 0x1c, 0xf3]); // MOV RBX, [RBX+RSI*8].
    output.extend_from_slice(&[0x48, 0x8d, 0x9b]); // LEA RBX, [RBX+bank_offset].
    output.extend_from_slice(&bank_offset.to_le_bytes());
    let mut map = Vec::new();
    let mut fixups = Vec::new();
    let mut branches = Vec::new();
    let mut offset = 0;
    while offset < body.len() {
        if let Some((len, condition, disp)) = tls_relative_branch(&body[offset..]) {
            let target = (rva + offset + len).checked_add_signed(disp)
                .ok_or("direct branch target overflow")?;
            if !(rva..=end_rva).contains(&target) && !allowed_exits.contains(&target) {
                return Err("direct branch leaves the admitted prefix and exit set".into());
            }
            let native_offset = output.len();
            if let Some(condition) = condition {
                output.extend_from_slice(&[0x0f, 0x80 | condition]);
            } else {
                output.push(0xe9);
            }
            let displacement = output.len();
            output.extend_from_slice(&[0; 4]);
            map.push(GuestPc { native_offset, native_len: output.len() - native_offset, guest_address: offset, guarded_store: None });
            branches.push((displacement, target));
            offset += len;
            continue;
        }
        // RDI points past the two XMM spills, leaving the three saved GPRs
        // between the frame anchor and the guest's original stack pointer.
        let frame_bias = if called_from_guest_frame { 4 * 8 } else { 3 * 8 };
        if guarded_stores.contains(&offset) {
            if called_from_guest_frame {
                // The real return address remains untouched. On a rare
                // crossing store, the owned marker runs the registry fallback
                // and the local branch skips the two fast stores.
                let slow = [0x0f, 0x0b, 0xe9, 0, 0, 0, 0];
                let (len, mut code, trap) = lower_tls_wide_store(&body[offset..], scratch, frame_bias, &slow)
                    .ok_or("could not lower framed guarded store")?;
                let next = trap + slow.len();
                let displacement = i32::try_from(code.len() - next).map_err(|_| "guarded store branch overflow")?;
                code[next - 4..next].copy_from_slice(&displacement.to_le_bytes());
                map.push(GuestPc { native_offset: output.len(), native_len: code.len(), guest_address: offset,
                    guarded_store: Some((trap, len)) });
                output.extend_from_slice(&code);
                offset += len;
                continue;
            }
            let mut slow = Vec::new();
            emit_restore(&mut slow);
            let displacement = slow.len() + 1;
            slow.extend_from_slice(&[0xe9, 0, 0, 0, 0]);
            let (len, code, slow_start) = lower_tls_wide_store(&body[offset..], scratch, frame_bias, &slow)
                .ok_or("could not lower guarded store")?;
            let fix = output.len() + slow_start + displacement;
            fixups.push(Rel32 { offset: fix, next_ip: fix + 4, original_target: rva + offset, link_call: false });
            map.push(GuestPc { native_offset: output.len(), native_len: code.len(), guest_address: offset, guarded_store: None });
            output.extend_from_slice(&code);
            offset += len;
            continue;
        }
        let (len, lowered, rip_disp) = lower_tls_register_checked(&body[offset..], scratch, frame_bias, bounds_at(offset))
            .ok_or("unsupported TLS leaf lowering")?;
        if let Some((disp, next_ip)) = rip_disp {
            let original_target = rva.checked_add(offset + len).and_then(|end| end.checked_add_signed(disp as isize))
                .ok_or("TLS RIP operand target overflow")?;
            if original_target % tls_wide_rip_alignment(&body[offset..]) != 0 {
                return Err("unaligned original wide RIP operand".into());
            }
            fixups.push(Rel32 { offset: output.len() + next_ip - 4, next_ip: output.len() + next_ip, original_target, link_call: false });
        }
        map.push(GuestPc { native_offset: output.len(), native_len: lowered.len(), guest_address: offset, guarded_store: None });
        output.extend_from_slice(&lowered);
        offset += len;
    }
    let emit_exit = |output: &mut Vec<u8>, fixups: &mut Vec<Rel32>, target: Option<usize>| {
        emit_restore(output);
        if let Some(original_target) = target {
            fixups.push(Rel32 { offset: output.len() + 1, next_ip: output.len() + 5, original_target, link_call: false });
            output.extend_from_slice(&[0xe9, 0, 0, 0, 0]);
        } else {
            output.push(0xc3);
        }
    };
    let mut exits = std::collections::BTreeMap::new();
    exits.insert(end_rva, output.len());
    if let Some(guest_address) = epilogue_vzero {
        let (_, lowered, _) = lower_tls_register_checked(&[0xc5, 0xf8, 0x77], scratch, 0, None)
            .ok_or("could not lower fixed-frame return VZEROUPPER")?;
        map.push(GuestPc { native_offset: output.len(), native_len: lowered.len(),
            guest_address, guarded_store: None });
        output.extend_from_slice(&lowered);
    }
    emit_exit(&mut output, &mut fixups, resume_original.then_some(end_rva));
    for (displacement, target) in branches {
        let native_target = if (rva..end_rva).contains(&target) {
            let index = map.binary_search_by_key(&(target - rva), |record| record.guest_address)
                .map_err(|_| "direct branch targets the interior of an instruction")?;
            map[index].native_offset
        } else {
            *exits.entry(target).or_insert_with(|| {
                let entry = output.len();
                emit_exit(&mut output, &mut fixups, Some(target));
                entry
            })
        };
        let relative = i32::try_from(native_target as i64 - (displacement + 4) as i64)
            .map_err(|_| "direct branch exceeds rel32 range")?;
        output[displacement..displacement + 4].copy_from_slice(&relative.to_le_bytes());
    }
    Ok((output, map, fixups))
}

#[cfg(test)]
#[test]
fn native_tls_prefix_resumes_original_code() {
    use crate::eh::selective_avx::{tls_bank_location, westmere_with_upper};
    use crate::westmere_code_cache::ExecutableBlock;
    // VBROADCASTSS xmm0,[rcx]; MOV EDX,0x12345678; then the original MOVD/XOR/RET.
    let source = [0xc4, 0xe2, 0x79, 0x18, 0x01, 0xba, 0x78, 0x56, 0x34, 0x12,
                  0x66, 0x0f, 0x7e, 0xc0, 0x31, 0xd0, 0xc3];
    let prefix = &source[..10];
    let (native, pc_map, fixups) = lower_tls_prefix(prefix, 0, tls_bank_location().unwrap(), true).unwrap();
    let redirect = GuestRedirect { rva: 0, source: prefix, native: &native, pc_map: &pc_map,
        unwind: TLS_LEAF_UNWIND, rel32_rvas: &fixups, published: OnceCell::new() };
    let original = unsafe { ExecutableBlock::publish_at(&source, 0, |_, mapped| {
        redirect.patch(mapped, &[]).map_err(std::io::Error::other)?;
        assert_eq!(&mapped[10..], &source[10..]);
        Ok(())
    }) }.unwrap();
    let run: unsafe extern "system" fn(*const u32, u32) -> u32 = unsafe { std::mem::transmute(original.entry()) };
    westmere_with_upper(|bank| bank[0] = [77; 2]).unwrap();
    assert_eq!(unsafe { run(&0x8000_0000, 0) }, 0x9234_5678);
    assert!(lower_tls_prefix(&[0x48, 0x89, 0xe0], 0, tls_bank_location().unwrap(), true).is_err());
    assert_eq!(westmere_with_upper(|bank| bank[0]), Some([0; 2]));
}

fn native_tls_loop_probe() -> Result<(), String> {
    use crate::eh::selective_avx::tls_bank_location;
    use crate::westmere_code_cache::ExecutableBlock;
    // A forward exit skips the loop when ECX is zero. The backward branch
    // consumes flags from the copied ADD. RET remains in the original image.
    let source = [
        0x89,0xc8, 0x85,0xc9, 0x74,0x11, 0x41,0xb8,0xff,0xff,0xff,0xff,
        0xc4,0xe3,0x7b,0xf0,0xc0,1, 0x44,0x01,0xc1, 0x75,0xf5, 0xc3,
    ];
    let location = tls_bank_location().ok_or("missing TLS bank for direct loop probe")?;
    let prefix = &source[..23];
    let (native, pc_map, fixups) = lower_tls_prefix(prefix, 0, location, true)?;
    for bad_target in [1, 0x12] {
        let mut invalid = source;
        invalid[5] = bad_target;
        if lower_tls_prefix(&invalid[..23], 0, location, true).is_ok() {
            return Err("direct loop admitted an invalid target".into());
        }
    }
    let redirect = GuestRedirect { rva: 0, source: prefix, native: &native, pc_map: &pc_map,
        unwind: TLS_LEAF_UNWIND, rel32_rvas: &fixups, published: OnceCell::new() };
    let original = unsafe { ExecutableBlock::publish_at(&source, 0, |_, mapped| {
        redirect.patch(mapped, &[]).map_err(std::io::Error::other)
    }) }.map_err(|error| error.to_string())?;
    let run: unsafe extern "system" fn(u32) -> u32 = unsafe { std::mem::transmute(original.entry()) };
    for input in [0u32, 1, 2, 17, 32, 255] {
        if unsafe { run(input) } != input.rotate_right(input) {
            return Err(format!("direct loop returned the wrong value for {input}"));
        }
    }
    let fork = [
        0xc4,0xe3,0x7b,0xf0,0xc1,1, 0x85,0xd2, 0x74,6,
        0x83,0xc0,2,0xc3,0x90,0x90, 0x83,0xc0,7,0xc3,
    ];
    let prefix = &fork[..10];
    if lower_tls_prefix(prefix, 0, location, true).is_ok() {
        return Err("external successor was accepted without admission".into());
    }
    let (native, pc_map, fixups) = lower_tls_prefix_with_exits(prefix, 0, location, true, &[16])?;
    if fixups.iter().map(|site| site.original_target).collect::<Vec<_>>() != [10, 16] {
        return Err("direct fork produced wrong original exits".into());
    }
    let redirect = GuestRedirect { rva: 0, source: prefix, native: &native, pc_map: &pc_map,
        unwind: TLS_LEAF_UNWIND, rel32_rvas: &fixups, published: OnceCell::new() };
    let original = unsafe { ExecutableBlock::publish_at(&fork, 0, |_, mapped| {
        redirect.patch(mapped, &[]).map_err(std::io::Error::other)
    }) }.map_err(|error| error.to_string())?;
    let fork: unsafe extern "system" fn(u32, u32) -> u32 = unsafe { std::mem::transmute(original.entry()) };
    if unsafe { (fork(2, 1), fork(2, 0)) } != (3, 8) {
        return Err("direct fork did not preserve the original exits".into());
    }
    println!("Direct BMI loop passed with forward exit, backward branch and original return");
    println!("Direct BMI fork passed with two original successors and default-deny external exit admission");
    native_framed_tls_probe(location)?;
    native_guarded_store_probe()
}

fn native_guarded_store_probe() -> Result<(), String> {
    use crate::eh::selective_avx::lower_tls_wide_store;
    use crate::westmere_code_cache::ExecutableBlock;
    use std::{cell::Cell, ptr};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree,
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
    const PAGE: usize = 4096;
    const GUEST_STORE: [u8; 4] = [0xc5, 0xfc, 0x11, 0x01];
    struct SlowProbe { pc: usize, address: usize, seen: Cell<bool> }
    thread_local! { static SLOW: Cell<*const SlowProbe> = const { Cell::new(ptr::null()) }; }
    unsafe extern "system" fn fallback(info: *mut EXCEPTION_POINTERS) -> i32 {
        let Some(probe) = SLOW.try_with(Cell::get).ok().and_then(|ptr| ptr.as_ref()) else { return 0; };
        let Some(info) = info.as_ref() else { return 0; };
        let Some(record) = info.ExceptionRecord.as_ref() else { return 0; };
        let Some(ctx) = info.ContextRecord.as_mut() else { return 0; };
        if ctx.Rip as usize != probe.pc || record.ExceptionCode as u32 != 0xc000_001d {
            return 0;
        }
        probe.seen.set(ctx.Rcx as usize == probe.address && ctx.EFlags & 1 == 1);
        // The owned destination ends on an uncommitted page. Decline the
        // write and continue at the fixture's result-reporting suffix.
        ctx.Rip += GUEST_STORE.len() as u64;
        -1
    }
    // Win64 arguments: output in RCX, low half at RDX, upper bank at R8.
    let mut body = vec![0x53, 0x56, 0x4c, 0x89, 0xc3, 0xf3, 0x0f, 0x6f, 0x02, 0xf9];
    // Restore the helper GPRs before branching to the original instruction.
    let slow = [0x5e, 0x5b, 0xe9, 0, 0, 0, 0];
    let (_, store, slow_start) = lower_tls_wide_store(&GUEST_STORE, [4, 5], 24, &slow)
        .ok_or("could not lower guarded wide store")?;
    let slow_jump = body.len() + slow_start + 3;
    body.extend(store);
    body.extend([0xb8, 0, 0, 0, 0, 0x83, 0xd0, 0, 0x5e, 0x5b, 0xc3]); // Fast returns 1 with carry.
    let original = body.len();
    let rel = i32::try_from(original - (slow_jump + 4)).map_err(|e| e.to_string())?;
    body[slow_jump..slow_jump + 4].copy_from_slice(&rel.to_le_bytes());
    let fault_supported = !std::is_x86_feature_detected!("avx");
    if fault_supported { body.extend(GUEST_STORE); }
    body.extend([0xb8, 2, 0, 0, 0, 0x83, 0xd0, 0, 0xc3]); // Report the slow exit and carry.
    let block = unsafe { ExecutableBlock::publish(&body) }.map_err(|e| e.to_string())?;
    let run: unsafe extern "system" fn(*mut u8, *const u8, *const u8) -> u32 =
        unsafe { std::mem::transmute(block.entry()) };
    let page = unsafe { VirtualAlloc(ptr::null(), PAGE * 2, MEM_RESERVE, PAGE_NOACCESS) };
    if page.is_null() { return Err("could not reserve guarded store test pages".into()); }
    let rw = unsafe { VirtualAlloc(page, PAGE, MEM_COMMIT, PAGE_READWRITE) };
    if rw != page {
        unsafe { VirtualFree(page, 0, MEM_RELEASE); }
        return Err("could not commit the first guarded store test page".into());
    }
    let (low, high) = ([0x12u8; 16], [0x34u8; 16]);
    let page = page.cast::<u8>();
    let probe = SlowProbe { pc: block.entry() as usize + original, address: page as usize + PAGE - 31, seen: Cell::new(false) };
    let handler = if fault_supported { unsafe { AddVectoredExceptionHandler(1, Some(fallback)) } } else { ptr::null_mut() };
    if fault_supported && handler.is_null() {
        unsafe { VirtualFree(page.cast(), 0, MEM_RELEASE); }
        return Err("could not register guarded store fallback probe".into());
    }
    SLOW.with(|slot| slot.set(&probe));
    let result = unsafe {
        let last_safe = page.add(PAGE - 32);
        let fast = run(last_safe, low.as_ptr(), high.as_ptr()) == 1
            && std::slice::from_raw_parts(last_safe, 16) == low
            && std::slice::from_raw_parts(last_safe.add(16), 16) == high;
        let split = last_safe.add(1);
        let slow = run(split, low.as_ptr(), high.as_ptr()) == 3
            && std::slice::from_raw_parts(last_safe, 16) == low
            && std::slice::from_raw_parts(last_safe.add(16), 16) == high;
        fast && slow
    };
    SLOW.with(|slot| slot.set(ptr::null()));
    unsafe {
        if !handler.is_null() { RemoveVectoredExceptionHandler(handler); }
        VirtualFree(page.cast(), 0, MEM_RELEASE);
    }
    if !result || (fault_supported && !probe.seen.get()) {
        return Err("guarded store failed to reach the owned slow exit with the original state".into());
    }
    println!("Direct wide store passed at the page boundary, original-store exception observed={}", probe.seen.get());
    Ok(())
}

fn native_framed_tls_probe(location: (usize, i32)) -> Result<(), String> {
    use crate::westmere_code_cache::ExecutableBlock;
    use std::{cell::Cell, ptr};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect,
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY};
    const PAGE: usize = 4096;
    const INPUT: u64 = 0x1234_5678_9abc_def0;
    struct Fault { native: usize, guest: usize, page: usize, caller: usize, observed: Cell<bool> }
    thread_local! { static FAULT: Cell<*const Fault> = const { Cell::new(ptr::null()) }; }
    unsafe extern "system" fn repair(info: *mut EXCEPTION_POINTERS) -> i32 {
        let Some(probe) = FAULT.try_with(Cell::get).ok().and_then(|p| p.as_ref()) else { return 0; };
        let Some(info) = info.as_ref() else { return 0; };
        let Some(record) = info.ExceptionRecord.as_ref() else { return 0; };
        let Some(ctx) = info.ContextRecord.as_ref() else { return 0; };
        if ctx.Rip as usize != probe.native || record.ExceptionCode as u32 != 0xc000_0005
            || record.NumberParameters < 2 || record.ExceptionInformation[0] != 0
            || record.ExceptionInformation[1] != probe.page { return 0; }
        let mut unwound = ptr::read(ctx);
        probe.observed.set(ctx.Rax == INPUT.rotate_right(17)
            && crate::westmere_framed::registered_guest_pc(probe.native) == Some(probe.guest)
            && unwind_registered_frame(&mut unwound).is_ok()
            && (unwound.Rip, unwound.Rsp) == (probe.caller as u64, ctx.Rsp + 64)
            && unwind_registered_frame(&mut unwound).is_ok()
            && unwound.Rsp == ctx.Rsp + 112);
        let mut old = 0;
        if VirtualProtect(probe.page as *mut _, PAGE, PAGE_READONLY, &mut old) != 0 { -1 } else { 0 }
    }
    let owned = unsafe { ExecutableBlock::publish(&[0xc3; 64]) }.map_err(|e| e.to_string())?;
    let start = owned.entry() as usize;
    let block_pc = start + 32;
    // PUSH RBX; SUB RSP,32; MOV [RSP+16],RCX; CALL block; ADD RSP,32; POP RBX; RET.
    let frame = [0x53, 0x48, 0x83, 0xec, 32, 0x48, 0x89, 0x4c, 0x24, 16, 0xe8, 0, 0, 0, 0,
        0x48, 0x83, 0xc4, 32, 0x5b, 0xc3];
    let frame_unwind = [1, 5, 2, 0, 5, 0x32, 1, 0x30];
    let call = [Rel32 { offset: 11, next_ip: 15, original_target: block_pc, link_call: true }];
    let rotate = [
        0xc4, 0xe3, 0xfb, 0xf0, 0x44, 0x24, 16, 17, // RORX RAX,[RSP+16],17
        0x48, 0x03, 0x1a,                           // ADD RBX,[RDX]
    ];
    let (code, mut map, fixes) = lower_tls_block(&rotate, block_pc, location, false, &[], true, &[], &[], None)?;
    for row in &mut map { row.guest_address += block_pc; }
    let rows = [
        ArenaFunction { guest_entry: start, code: &frame, unwind: &frame_unwind, fixups: &call, map: &[] },
        ArenaFunction { guest_entry: block_pc, code: &code, unwind: TLS_LEAF_UNWIND, fixups: &fixes, map: &map },
    ];
    let arena = unsafe { NativeArena::publish(&rows, start..start + 64) }.map_err(|e| e.to_string())?;
    let entry = arena.entry(start).ok_or("missing framed entry")?;
    let target = arena.entry(block_pc).ok_or("missing stack-reading block")?;
    let displacement = unsafe { entry.add(11).cast::<i32>().read_unaligned() };
    if (entry as usize + 15).wrapping_add_signed(displacement as isize) != target as usize
        || crate::westmere_framed::registered_guest_pc(target as usize + map[0].native_offset) != Some(block_pc) {
        return Err("framed block did not retain its direct link and guest PC".into());
    }
    let run: unsafe extern "system" fn(u64, *const u64) -> u64 = unsafe { std::mem::transmute(entry) };
    for value in [0u64, 1, u64::MAX, INPUT] {
        if unsafe { run(value, &0) } != value.rotate_right(17) {
            return Err("translated block did not address the original frame's local slot".into());
        }
    }
    let page = unsafe { VirtualAlloc(ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS) };
    if page.is_null() { return Err("could not allocate the framed fault test page".into()); }
    let fault = Fault { native: target as usize + map[1].native_offset, guest: block_pc + 8,
        page: page as usize, caller: entry as usize + 15, observed: Cell::new(false) };
    let handler = unsafe { AddVectoredExceptionHandler(1, Some(repair)) };
    if handler.is_null() {
        unsafe { VirtualFree(page, 0, MEM_RELEASE); }
        return Err("could not register the framed fault probe".into());
    }
    FAULT.with(|slot| slot.set(&fault));
    let result = unsafe { run(INPUT, page.cast()) };
    FAULT.with(|slot| slot.set(ptr::null()));
    unsafe {
        RemoveVectoredExceptionHandler(handler);
        VirtualFree(page, 0, MEM_RELEASE);
    }
    if result != INPUT.rotate_right(17) || !fault.observed.get() {
        return Err("framed BMI fault did not map, unwind and resume correctly".into());
    }
    println!("Direct framed BMI block passed with a guest stack local and a recoverable fault across two frames");
    Ok(())
}

#[cfg(test)]
#[test]
fn native_tls_prefix_keeps_locked_byte_update_native() {
    use crate::eh::selective_avx::tls_bank_location;
    use crate::westmere_code_cache::ExecutableBlock;
    let source = [
        0x89, 0xd0, 0x45, 0x89, 0xc2,             // EAX=EDX, R10D=R8D
        0xc4, 0x62, 0x29, 0xf7, 0xd0,            // SHLX R10D,EAX,R10D
        0x41, 0xf6, 0xd2,                         // NOT R10B
        0xf0, 0x44, 0x20, 0x11,                   // LOCK AND [RCX],R10B
        0x44, 0x89, 0xd0, 0xc3,                   // Return the mask in the original suffix.
    ];
    let prefix = &source[..17];
    let (native, pc_map, fixups) = lower_tls_prefix(prefix, 0, tls_bank_location().unwrap(), true).unwrap();
    let redirect = GuestRedirect {
        rva: 0, source: prefix, native: &native, pc_map: &pc_map, unwind: TLS_LEAF_UNWIND,
        rel32_rvas: &fixups, published: OnceCell::new(),
    };
    let original = unsafe { ExecutableBlock::publish_at(&source, 0, |_, mapped| {
        redirect.patch(mapped, &[]).map_err(std::io::Error::other)
    }) }.unwrap();
    let run: unsafe extern "system" fn(*mut u8, u32, u32) -> u32 =
        unsafe { std::mem::transmute(original.entry()) };
    let mut bytes = [0x5a, 0xff, 0xa5];
    for count in 0..8 {
        let result = unsafe { run(&mut bytes[1], 1, count + 32) };
        assert_eq!(result, 0xff ^ (1 << count));
    }
    assert_eq!(bytes, [0x5a, 0, 0xa5]);
}

#[cfg(test)]
#[test]
fn the_reserved_stub_space_starts_at_the_image_end() {
    // A PE32+ header: e_lfanew 0x80, ImageBase 0x1_4000_0000, SizeOfImage 0xb16_f000.
    let mut head = vec![0u8; 0x200];
    head[..2].copy_from_slice(b"MZ");
    head[0x3c] = 0x80;
    head[0x80..0x84].copy_from_slice(b"PE  ");
    let optional = 0x80 + 24;
    head[optional..optional + 2].copy_from_slice(&[0x0b, 0x02]);
    head[optional + 24..optional + 32].copy_from_slice(&0x1_4000_0000u64.to_le_bytes());
    head[optional + 56..optional + 60].copy_from_slice(&0xb16_f000u32.to_le_bytes());
    assert_eq!(image_span(&head), Some((0x1_4000_0000, 0x1_4b16_f000)));
    // PE32 (not PE32+), a missing signature, a cut header: none.
    let mut pe32 = head.clone();
    pe32[optional] = 0x0b;
    pe32[optional + 1] = 0x01;
    assert_eq!(image_span(&pe32), None);
    let mut unsigned = head.clone();
    unsigned[0x80] = 0;
    assert_eq!(image_span(&unsigned), None);
    assert_eq!(image_span(&head[..0x90]), None);
}

#[cfg(test)]
#[test]
fn a_leaf_starts_after_int3_or_where_the_entry_before_it_ends() {
    assert!(leaf_start_admitted(Some(0xcc), 0x4da94d0, 0x4da9000));
    assert!(leaf_start_admitted(Some(0xc3), 0x4da94d0, 0x4da94d0));
    // Neither: code before it in the same gap could run on into it.
    assert!(!leaf_start_admitted(Some(0xc3), 0x4da94d0, 0x4da9000));
    assert!(!leaf_start_admitted(None, 0, 0));
}

#[cfg(test)]
#[test]
fn a_single_row_is_one_vex_instruction_before_the_next_entry() {
    use crate::westmere_hot_region::Listed;
    let vex = [(Listed::Vex, 6)];
    assert!(single_row_admitted(&vex, 0x1000, 0x1006, 0x1006));
    assert!(single_row_admitted(&vex, 0x1000, 0x1006, usize::MAX));
    // An entry beginning inside it, a length that is not the region's, another kind, two items.
    assert!(!single_row_admitted(&vex, 0x1000, 0x1006, 0x1005));
    assert!(!single_row_admitted(&vex, 0x1000, 0x1007, 0x2000));
    assert!(!single_row_admitted(&[(Listed::Copy { rip: None }, 6)], 0x1000, 0x1006, 0x2000));
    assert!(!single_row_admitted(&[(Listed::Ret, 1)], 0x1000, 0x1001, 0x2000));
    assert!(!single_row_admitted(&[(Listed::Vex, 4), (Listed::Copy { rip: None }, 2)], 0x1000, 0x1006, 0x2000));
}

#[cfg(test)]
#[test]
fn the_kept_image_range_is_freed_only_for_that_image() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
    const SIZE: usize = 4 << 20;
    let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    assert_ne!(base, 0);
    *IMAGE_RESERVE.lock().unwrap() = Some((base, SIZE));
    // another image (other size, other base): the range stays kept and cannot be mapped
    release_image_space(base, SIZE / 2);
    release_image_space(base + 0x10000, SIZE);
    assert_eq!(*IMAGE_RESERVE.lock().unwrap(), Some((base, SIZE)));
    assert_eq!(unsafe { VirtualAlloc(base as *const _, SIZE, MEM_RESERVE, PAGE_READWRITE) } as usize, 0);
    // the image itself: freed, and the loader's mapping at its base succeeds
    release_image_space(base, SIZE);
    assert_eq!(*IMAGE_RESERVE.lock().unwrap(), None);
    let mapped = unsafe { VirtualAlloc(base as *const _, SIZE, MEM_RESERVE, PAGE_READWRITE) } as usize;
    assert_eq!(mapped, base);
    unsafe { VirtualFree(mapped as *mut _, 0, MEM_RELEASE) };
}

#[cfg(test)]
#[test]
fn stub_arenas_go_in_free_ranges_within_reach() {
    const M: usize = 1 << 20;
    let image = 0x1_4000_0000;
    let (from, limit) = (image + 190 * M, image + i32::MAX as usize - 64);
    // The first 1 GiB above the image taken, a 40 MiB hole, taken, then free to past the limit.
    let ranges = [
        (from, from + 1024 * M, false),
        (from + 1024 * M + 0x1234, from + 1064 * M, true),
        (from + 1064 * M, from + 1100 * M, false),
        (from + 1100 * M, limit + 4096 * M, true),
    ];
    let starts = arena_starts(&ranges, from, limit, 37 * M);
    // In the hole: 64 KiB aligned, as long as 37 MiB still fits (3 starts); then the open range.
    let hole = from + 1024 * M + 0x10000;
    assert_eq!(starts, [hole, hole + M, hole + 2 * M, from + 1100 * M, from + 1101 * M, from + 1102 * M, from + 1103 * M]);
    assert!(starts.iter().all(|&a| a % 0x10000 == 0 && a + 37 * M <= limit));
    assert!(starts[..3].iter().all(|&a| a >= from + 1024 * M && a + 37 * M <= from + 1064 * M));
    assert_eq!(starts[3], from + 1100 * M);
    assert_eq!(starts.len(), 7);
    // Nothing free in reach: no candidate; a range too small for the arena: none either.
    assert!(arena_starts(&ranges[..1], from, limit, 37 * M).is_empty());
    assert!(arena_starts(&[(from, from + 30 * M, true)], from, limit, 37 * M).is_empty());
}

#[cfg(test)]
#[test]
fn native_tls_prefix_hands_compare_flags_to_an_original_branch() {
    use crate::eh::selective_avx::tls_bank_location;
    use crate::westmere_code_cache::ExecutableBlock;
    // VMOVSS xmm0,[rcx]; VUCOMISS xmm0,[rcx+4]; JBE taken; MOV EAX,2; RET; taken: MOV EAX,1; RET.
    let source = [0xc5, 0xfa, 0x10, 0x01, 0xc5, 0xf8, 0x2e, 0x41, 4,
                  0x76, 6, 0xb8, 2, 0, 0, 0, 0xc3, 0xb8, 1, 0, 0, 0, 0xc3];
    let prefix = &source[..9];
    let (native, pc_map, fixups) = lower_tls_prefix(prefix, 0, tls_bank_location().unwrap(), true).unwrap();
    let redirect = GuestRedirect { rva: 0, source: prefix, native: &native, pc_map: &pc_map,
        unwind: TLS_LEAF_UNWIND, rel32_rvas: &fixups, published: OnceCell::new() };
    let original = unsafe { ExecutableBlock::publish_at(&source, 0, |_, mapped| {
        redirect.patch(mapped, &[]).map_err(std::io::Error::other)?;
        assert_eq!(&mapped[9..], &source[9..]);
        Ok(())
    }) }.unwrap();
    let run: unsafe extern "system" fn(*const f32) -> u32 = unsafe { std::mem::transmute(original.entry()) };
    for (operands, expected) in [([1.0, 2.0], 1), ([2.0, 2.0], 1), ([2.0, 1.0], 2)] {
        assert_eq!(unsafe { run(operands.as_ptr()) }, expected);
    }
}

#[cfg(test)]
#[test]
fn native_tls_broadcast_reads_and_preserves_upper_state() {
    use crate::eh::selective_avx::{tls_bank_location, westmere_with_upper};
    let tls = tls_bank_location().expect("XCL static TLS bank");
    let bits = 0x8000_0000u32;
    for vex in [0x79, 0x7d] {
        let source = [0xc4, 0xe2, vex, 0x18, 0x01, 0xc3]; // VBROADCASTSS [RCX], RET
        let (code, map, fixes) = lower_leaf_with_tls(&source, 0, tls).unwrap();
        assert!(fixes.is_empty());
        assert_eq!(map[0].guest_address, 0);
        let block = unsafe { crate::westmere_code_cache::ExecutableBlock::publish(&code) }.unwrap();
        westmere_with_upper(|bank| bank[0] = [77; 2]).unwrap();
        let run: unsafe extern "system" fn(*const u32) -> f32 = unsafe { std::mem::transmute(block.entry()) };
        assert_eq!(unsafe { run(&bits) }.to_bits(), bits);
        let expected = if vex == 0x7d { [0x8000_0000_8000_0000; 2] } else { [0; 2] };
        assert_eq!(westmere_with_upper(|bank| bank[0]), Some(expected));
    }
    let (leaf, _, _) = lower_leaf_with_tls(&[0xc4, 0xe2, 0x79, 0x18, 0x44, 0x24, 0x34, 0xc3], 0, tls).unwrap();
    let mut caller = vec![0x48, 0x83, 0xec, 0x58, 0x89, 0x4c, 0x24, 0x2c,
        0xe8, 5, 0, 0, 0, 0x48, 0x83, 0xc4, 0x58, 0xc3];
    caller.extend_from_slice(&leaf);
    let block = unsafe { crate::westmere_code_cache::ExecutableBlock::publish(&caller) }.unwrap();
    let run: unsafe extern "system" fn(u32) -> f32 = unsafe { std::mem::transmute(block.entry()) };
    assert_eq!(unsafe { run(bits) }.to_bits(), bits);
    assert_eq!(westmere_with_upper(|bank| bank[0]), Some([0; 2]));
    // Win64 home space belongs to the guest caller. The lowerer must load
    // from there even after its TLS frame has saved registers and spilled XMMs.
    for (vex, opcode) in [(0xf8, 0x28), (0xf9, 0x6f), (0xfa, 0x10), (0xfb, 0x10)] {
        let source = [0xc5, vex, opcode, 0x44, 0x24, 8, 0xc3];
        let (leaf, _, _) = lower_leaf_with_tls(&source, 0, tls).unwrap();
        let mut body = vec![0x48, 0x83, 0xec, 0x28, 0xf3, 0x0f, 0x6f, 0x09,
            0x66, 0x0f, 0x7f, 0x0c, 0x24, 0xe8, 5, 0, 0, 0, 0x48, 0x83, 0xc4, 0x28, 0xc3];
        body.extend_from_slice(&leaf);
        let block = unsafe { crate::westmere_code_cache::ExecutableBlock::publish(&body) }.unwrap();
        let input = [1u32, 2, 3, 4];
        let expected = match vex { 0xfa => [1, 0, 0, 0], 0xfb => [1, 2, 0, 0], _ => input };
        let result: std::arch::x86_64::__m128i;
        westmere_with_upper(|bank| bank[0] = [77; 2]).unwrap();
        unsafe {
            core::arch::asm!("sub rsp, 32", "call {entry}", "add rsp, 32", entry = in(reg) block.entry(),
                in("rcx") input.as_ptr(), lateout("xmm0") result, clobber_abi("win64"));
            assert_eq!(std::mem::transmute::<_, [u32; 4]>(result), expected);
        }
        assert_eq!(westmere_with_upper(|bank| bank[0]), Some([0; 2]));
    }
    assert!(lower_leaf_with_tls(&[0xc4, 0xe2, 0x79, 0x18, 0x44, 0x24, 0xff, 0xc3], 0, tls).is_err());
    let address = &bits as *const u32 as usize;
    let (code, _, fixes) = lower_leaf_with_tls(&[0xc4, 0xe2, 0x79, 0x18, 0x05, 0xf7, 0xff, 0xff, 0xff, 0xc3], address, tls).unwrap();
    assert_eq!(fixes[0].original_target, address);
    let function = unsafe { NativeFunction::publish(&code, TLS_LEAF_UNWIND, &fixes, vec![], address..address + 4) }.unwrap();
    let run: unsafe extern "system" fn() -> f32 = unsafe { std::mem::transmute(function.entry()) };
    assert_eq!(unsafe { run() }.to_bits(), bits);

    #[repr(align(32))]
    struct Aligned([u32; 8]);
    let values = Aligned([0x8000_0000, 0x7fc0_0001, 3, 4, 5, 6, 7, 8]);
    let address = values.0.as_ptr() as usize;
    for (vex, opcode) in [(0xfc, 0x10), (0xfd, 0x10), (0xfe, 0x6f),
                          (0xfc, 0x28), (0xfd, 0x28), (0xfd, 0x6f)] {
        let source = [0xc5, vex, opcode, 5, 0xf8, 0xff, 0xff, 0xff, 0xc3];
        let (code, _, fixes) = lower_leaf_with_tls(&source, address, tls).unwrap();
        let function = unsafe { NativeFunction::publish(&code, TLS_LEAF_UNWIND, &fixes, vec![], address..address + 32) }.unwrap();
        let result: std::arch::x86_64::__m128i;
        unsafe {
            core::arch::asm!("sub rsp, 32", "call {entry}", "add rsp, 32", entry = in(reg) function.entry(),
                lateout("xmm0") result, clobber_abi("win64"));
            assert_eq!(std::mem::transmute::<_, [u32; 4]>(result), values.0[..4]);
        }
        assert_eq!(westmere_with_upper(|bank| bank[0]), Some([5 | (6u64 << 32), 7 | (8u64 << 32)]));
    }
    let misaligned = [0xc5, 0xfc, 0x28, 5, 8, 0, 0, 0, 0xc3];
    assert!(lower_leaf_with_tls(&misaligned, address, tls).is_err());
    for (vex, opcode, offset) in [(0xf8, 0x28, 0), (0xf8, 0x10, 1), (0xf9, 0x6f, 0), (0xfa, 0x6f, 1)] {
        let source = [0xc5, vex, opcode, 0x01, 0xc3];
        let (code, _, _) = lower_leaf_with_tls(&source, 0, tls).unwrap();
        let block = unsafe { crate::westmere_code_cache::ExecutableBlock::publish(&code) }.unwrap();
        let run: unsafe extern "system" fn(*const u32) -> f32 = unsafe { std::mem::transmute(block.entry()) };
        westmere_with_upper(|bank| bank[0] = [77; 2]).unwrap();
        assert_eq!(unsafe { run(values.0.as_ptr().add(offset)) }.to_bits(), values.0[offset]);
        assert_eq!(westmere_with_upper(|bank| bank[0]), Some([0; 2]));
    }
    assert!(lower_leaf_with_tls(&[0xc5, 0xfc, 0x28, 0x01, 0xc3], 0, tls).is_err());
    for (vex, expected) in [(0xfa, [values.0[0], 0, 0, 0]), (0xfb, [values.0[0], values.0[1], 0, 0])] {
        let (code, _, _) = lower_leaf_with_tls(&[0xc5, vex, 0x10, 0x01, 0xc3], 0, tls).unwrap();
        let block = unsafe { crate::westmere_code_cache::ExecutableBlock::publish(&code) }.unwrap();
        westmere_with_upper(|bank| bank[0] = [77; 2]).unwrap();
        let result: std::arch::x86_64::__m128i;
        unsafe {
            core::arch::asm!("pcmpeqd xmm0, xmm0", "sub rsp, 32", "call {entry}", "add rsp, 32",
                entry = in(reg) block.entry(), in("rcx") values.0.as_ptr(), lateout("xmm0") result, clobber_abi("win64"));
            assert_eq!(std::mem::transmute::<_, [u32; 4]>(result), expected);
        }
        assert_eq!(westmere_with_upper(|bank| bank[0]), Some([0; 2]));
    }
    for (encoding, expected) in [([0xc5, 0xf2, 0x10, 0xc0], [1u32, 6, 7, 8]),
                                 ([0xc5, 0xfb, 0x11, 0xc8], [5u32, 6, 3, 4])] {
        let values = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let mut source = encoding.to_vec();
        source.push(0xc3);
        let (code, _, _) = lower_leaf_with_tls(&source, 0, tls).unwrap();
        let block = unsafe { crate::westmere_code_cache::ExecutableBlock::publish(&code) }.unwrap();
        westmere_with_upper(|bank| bank[0] = [77; 2]).unwrap();
        let result: std::arch::x86_64::__m128i;
        unsafe {
            core::arch::asm!("movdqu xmm0, [rcx]", "movdqu xmm1, [rcx+16]", "sub rsp, 32",
                "call {entry}", "add rsp, 32", entry = in(reg) block.entry(),
                in("rcx") values.as_ptr(), lateout("xmm0") result, clobber_abi("win64"));
            assert_eq!(std::mem::transmute::<_, [u32; 4]>(result), expected);
        }
        assert_eq!(westmere_with_upper(|bank| bank[0]), Some([0; 2]));
    }
}

#[cfg(test)]
#[test]
fn native_tls_bmi_fault_preserves_destination_and_flags() {
    use crate::eh::selective_avx::tls_bank_location;
    use std::{cell::Cell, ptr};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect,
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};

    const PAGE: usize = 4096;
    const SENTINEL: u64 = 0x1122_3344_5566_7788;
    struct Probe { native: usize, guest: usize, page: usize, checked: Cell<bool> }
    thread_local! { static ACTIVE: Cell<*const Probe> = const { Cell::new(ptr::null()) }; }
    unsafe extern "system" fn repair(info: *mut EXCEPTION_POINTERS) -> i32 {
        let Some(probe) = ACTIVE.try_with(Cell::get).ok().and_then(|p| p.as_ref()) else { return 0; };
        let Some(info) = info.as_ref() else { return 0; };
        let Some(record) = info.ExceptionRecord.as_ref() else { return 0; };
        let Some(ctx) = info.ContextRecord.as_ref() else { return 0; };
        if record.ExceptionCode as u32 != 0xc000_0005 || ctx.Rip as usize != probe.native
            || record.NumberParameters < 2 || record.ExceptionInformation[0] != 0
            || record.ExceptionInformation[1] != probe.page { return 0; }
        let mut unwound = ptr::read(ctx);
        probe.checked.set(ctx.Rax == SENTINEL && ctx.EFlags & 0x8c5 == 0x45
            && crate::westmere_framed::registered_guest_pc(probe.native) == Some(probe.guest)
            && unwind_registered_frame(&mut unwound).is_ok()
            && unwound.Rsp == ctx.Rsp + 64);
        let mut old = 0;
        if VirtualProtect(probe.page as *mut _, PAGE, PAGE_READWRITE, &mut old) == 0 { 0 } else { -1 }
    }
    let page = unsafe { VirtualAlloc(ptr::null(), PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    assert!(!page.is_null());
    let value = 0xfedc_ba98_7654_3210_u64;
    unsafe { page.cast::<u64>().write(value) };
    let guest = page as usize;
    let source = [0xc4, 0xe2, 0xea, 0xf7, 0x01, 0xc3]; // SARX RAX,[RCX],RDX
    let (code, mut map, fixes) = lower_leaf_with_tls(&source, guest, tls_bank_location().unwrap()).unwrap();
    for row in &mut map { row.guest_address += guest; }
    let load = map[0].native_offset;
    let function = unsafe { NativeFunction::publish(&code, TLS_LEAF_UNWIND, &fixes, map, guest..guest + PAGE) }.unwrap();
    let probe = Probe { native: function.entry() as usize + load, guest, page: guest, checked: Cell::new(false) };
    let handler = unsafe { AddVectoredExceptionHandler(1, Some(repair)) };
    assert!(!handler.is_null());
    ACTIVE.with(|slot| slot.set(&probe));
    let result: u64;
    unsafe {
        let mut old = 0;
        assert_ne!(VirtualProtect(page, PAGE, PAGE_NOACCESS, &mut old), 0);
        core::arch::asm!(
            "sub rsp, 32", "xor eax, eax", "mov rax, {sentinel}", "stc",
            "call {entry}", "add rsp, 32",
            sentinel = const SENTINEL, entry = in(reg) function.entry(),
            in("rcx") page, in("rdx") 11u64, out("rax") result, clobber_abi("win64"),
        );
        ACTIVE.with(|slot| slot.set(ptr::null()));
        RemoveVectoredExceptionHandler(handler);
        assert_ne!(VirtualFree(page, 0, MEM_RELEASE), 0);
    }
    assert!(probe.checked.get());
    assert_eq!(result, ((value as i64) >> 11) as u64);
}

#[cfg(test)]
#[test]
fn native_tls_wide_memory_fault_preserves_destination() {
    use crate::eh::selective_avx::{tls_bank_location, westmere_with_upper};
    use std::{cell::Cell, ptr};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect,
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE};

    const PAGE: usize = 4096;
    const UPPER: [u64; 2] = [0x1234, 0x5678];
    struct Region(*mut core::ffi::c_void);
    impl Drop for Region {
        fn drop(&mut self) { unsafe { VirtualFree(self.0, 0, MEM_RELEASE); } }
    }
    struct Probe { native: usize, guest: usize, protected: usize, observed: Cell<bool> }
    thread_local! { static ACTIVE: Cell<*const Probe> = const { Cell::new(ptr::null()) }; }
    unsafe extern "system" fn repair_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        let Some(probe) = ACTIVE.try_with(Cell::get).ok().and_then(|ptr| ptr.as_ref()) else { return 0; };
        let Some(info) = info.as_ref() else { return 0; };
        let Some(record) = info.ExceptionRecord.as_ref() else { return 0; };
        let Some(ctx) = info.ContextRecord.as_ref() else { return 0; };
        if record.ExceptionCode as u32 != 0xc000_0005 || ctx.Rip as usize != probe.native
            || record.NumberParameters < 2 || record.ExceptionInformation[0] != 0
            || record.ExceptionInformation[1] != probe.protected { return 0; }
        let low = ctx.Anonymous.FltSave.XmmRegisters[0];
        let good = !probe.observed.get() && low.Low == u64::MAX && low.High == -1
            && westmere_with_upper(|bank| bank[0]) == Some(UPPER)
            && crate::westmere_framed::registered_guest_pc(probe.native) == Some(probe.guest);
        probe.observed.set(good);
        let mut old = 0;
        if VirtualProtect(probe.protected as *mut _, PAGE, PAGE_READONLY, &mut old) == 0 { 0 } else { -1 }
    }

    let base = unsafe { VirtualAlloc(ptr::null(), PAGE * 2, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!base.is_null());
    let region = Region(base);
    let boundary = region.0 as usize + PAGE;
    let start = boundary - 16;
    let values = [1u64, 2, 3, 4];
    unsafe { ptr::copy_nonoverlapping(values.as_ptr(), start as *mut u64, values.len()); }
    for (vex, opcode, expected_low, expected_upper) in [
        (0xfc, 0x10, [1, 2], [3, 4]), // VMOVUPS
        (0xfd, 0xd4, [0, 1], [0x1237, 0x567c]), // VPADDQ
        (0xfd, 0xfb, [u64::MAX - 1, u64::MAX - 2], [0x1231, 0x5674]), // VPSUBQ
    ] {
        let mut old = 0;
        assert_ne!(unsafe { VirtualProtect(boundary as *mut _, PAGE, PAGE_NOACCESS, &mut old) }, 0);
        let source = [0xc5, vex, opcode, 5, 0xf8, 0xff, 0xff, 0xff, 0xc3];
        let (code, mut map, fixes) = lower_leaf_with_tls(&source, start, tls_bank_location().unwrap()).unwrap();
        for row in &mut map { row.guest_address += start; }
        let instruction = &map[0];
        let second = code.windows(5).position(|bytes| bytes.starts_with(&[0xf3, 0x0f, 0x6f])
            && bytes[3] & 0xc7 == 0x46 && bytes[4] == 16).unwrap();
        assert!((instruction.native_offset..instruction.native_offset + instruction.native_len).contains(&second));
        let function = unsafe { NativeFunction::publish(&code, TLS_LEAF_UNWIND, &fixes, map, start..start + 32) }.unwrap();
        let probe = Probe { native: function.entry() as usize + second, guest: start, protected: boundary, observed: Cell::new(false) };
        westmere_with_upper(|bank| bank[0] = UPPER).unwrap();
        let handler = unsafe { AddVectoredExceptionHandler(1, Some(repair_fault)) };
        assert!(!handler.is_null());
        ACTIVE.with(|slot| slot.set(&probe));
        let result: std::arch::x86_64::__m128i;
        unsafe {
            core::arch::asm!("pcmpeqd xmm0, xmm0", "sub rsp, 32", "call {entry}", "add rsp, 32",
                entry = in(reg) function.entry(), lateout("xmm0") result, clobber_abi("win64"));
            ACTIVE.with(|slot| slot.set(ptr::null()));
            RemoveVectoredExceptionHandler(handler);
            assert_eq!(std::mem::transmute::<_, [u64; 2]>(result), expected_low);
        }
        assert!(probe.observed.get());
        assert_eq!(westmere_with_upper(|bank| bank[0]), Some(expected_upper));
    }
}

#[cfg(test)]
#[test]
fn native_tls_scalar_comparisons_preserve_flags_and_vectors() {
    use crate::eh::selective_avx::{tls_bank_location, westmere_with_upper};
    let tls = tls_bank_location().unwrap();
    for (vex, lhs, rhs) in [(0xf8, u64::from(1.0f32.to_bits()), u64::from(2.0f32.to_bits())),
                            (0xf9, 1.0f64.to_bits(), 2.0f64.to_bits())] {
        let values = [lhs, 0xabcd, rhs, 0xdcba];
        for opcode in [0x2e, 0x2f] {
            for form in [&[0xc1, 0xc3][..], &[0x41, 0x10, 0xc3][..]] {
                let mut source = vec![0xc5, vex, opcode];
                source.extend_from_slice(form);
                let (code, _, _) = lower_leaf_with_tls(&source, 0, tls).unwrap();
                let block = unsafe { crate::westmere_code_cache::ExecutableBlock::publish(&code) }.unwrap();
                westmere_with_upper(|bank| bank[0] = [77; 2]).unwrap();
                let result: std::arch::x86_64::__m128i;
                let flags: u64;
                unsafe {
                    core::arch::asm!("movdqu xmm0, [rcx]", "movdqu xmm1, [rcx+16]", "sub rsp, 32",
                        "call {entry}", "pushfq", "pop rax", "add rsp, 32", entry = in(reg) block.entry(),
                        in("rcx") values.as_ptr(), lateout("xmm0") result, lateout("rax") flags, clobber_abi("win64"));
                    assert_eq!(std::mem::transmute::<_, [u64; 2]>(result), values[..2]);
                }
                assert_eq!(flags & 0x8d5, 1); // The less-than result sets CF alone.
                assert_eq!(westmere_with_upper(|bank| bank[0]), Some([77; 2]));
            }
        }
    }
}

/// vfmadd/vfmsub/vfnmadd/vfnmsub 132/213/231 sd lowered (`westmere_vex_lower::fma_sd`) and run
/// here: every vector of `westmere_fma_sd_vectors.txt` (exact results from fractions,
/// `tests/fma-sd/generate-vectors.py`) gives its bits and PE, keeps op1's upper qword, RFLAGS
/// and zeroes the upper YMM half; or, where the stub is to refuse, raises #UD at one of its
/// fault points with the guest's MXCSR and RCX and nothing written. Register and memory forms,
/// and MXCSR other than round-to-nearest with every exception masked (refused).
#[cfg(test)]
#[test]
fn native_fma_sd_rounds_once_or_hands_the_instruction_to_the_handler() {
    use crate::eh::selective_avx::westmere_with_upper;
    use std::{cell::Cell, ptr};
    struct Probe { start: usize, end: usize, ret: usize, hit: Cell<Option<(usize, u32, u64)>> }
    thread_local! { static ACTIVE: Cell<*const Probe> = const { Cell::new(ptr::null()) }; }
    unsafe extern "system" fn refused(info: *mut EXCEPTION_POINTERS) -> i32 {
        let Some(probe) = ACTIVE.try_with(Cell::get).ok().and_then(|p| p.as_ref()) else { return 0; };
        let Some(info) = info.as_ref() else { return 0; };
        let (Some(record), Some(ctx)) = (info.ExceptionRecord.as_ref(), info.ContextRecord.as_mut()) else { return 0; };
        let rip = ctx.Rip as usize;
        if record.ExceptionCode as u32 != 0xc000_001d || rip < probe.start || rip >= probe.end { return 0; }
        probe.hit.set(Some((rip - probe.start, ctx.MxCsr, ctx.Rcx)));
        ctx.Rip = probe.ret as u64;
        -1
    }
    let env = hot_region_vex_env().unwrap();
    let mut stubs = std::collections::HashMap::new();
    let handler = unsafe { AddVectoredExceptionHandler(1, Some(refused)) };
    assert!(!handler.is_null());
    let upper_o1 = 0x0123_4567_89ab_cdef_u64;
    let mut run = |op: u8, memory: bool, o: [u64; 3], mxcsr: u32| {
        let (block, faults, ret) = stubs.entry((op, memory)).or_insert_with(|| {
            let bytes = [0xc4, 0xe2, 0xf1, op, if memory { 0x01 } else { 0xc2 }];
            let v = crate::westmere_vex_lower::decode(&bytes).expect("an admitted form");
            let low = crate::westmere_vex_lower::lower(&v, &env, 0, 0x1000).unwrap();
            let mut code = low.code.clone();
            code.push(0xc3);
            let faults: Vec<usize> = low.faults.iter().map(|f| f.0).collect();
            // (the RET the code ends with: where a refused run returns)
            (unsafe { crate::westmere_code_cache::ExecutableBlock::publish(&code) }.unwrap(), faults, code.len() - 1)
        });
        let start = block.entry() as usize;
        let probe = Probe { start, end: start + *ret + 1, ret: start + *ret, hit: Cell::new(None) };
        westmere_with_upper(|bank| bank[0] = [77; 2]).unwrap();
        let mut regs = [o[0], upper_o1, o[1], 5, o[2], 6, 0, 0];
        let mut status = [mxcsr, 0u32];
        let third = o[2];
        let flags: u64;
        ACTIVE.with(|slot| slot.set(&probe));
        unsafe {
            core::arch::asm!(
                "ldmxcsr [r13]", "movdqu xmm0, [r12]", "movdqu xmm1, [r12+16]", "movdqu xmm2, [r12+32]",
                "sub rsp, 40", "xor eax, eax", "stc", "call {entry}", "pushfq", "pop rax", "add rsp, 40",
                "movdqu [r12+48], xmm0", "stmxcsr [r13+4]", "mov dword ptr [rsp-8], 0x1f80", "ldmxcsr [rsp-8]",
                entry = in(reg) start, in("r12") regs.as_mut_ptr(), in("r13") status.as_mut_ptr(), in("rcx") &third,
                out("rax") flags, out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _, out("xmm4") _,
                out("xmm5") _, out("xmm6") _, out("xmm7") _, out("xmm8") _, out("xmm9") _, out("xmm10") _,
                out("xmm11") _, out("xmm12") _, out("xmm13") _, out("xmm14") _, out("xmm15") _, clobber_abi("win64"),
            );
        }
        ACTIVE.with(|slot| slot.set(ptr::null()));
        let hit = probe.hit.get().map(|(at, guest_mxcsr, rcx)| {
            assert!(faults.contains(&at), "#UD at {at:#x}, not a fault point");
            assert_eq!((guest_mxcsr, rcx), (mxcsr, &third as *const u64 as u64), "the guest's MXCSR and RCX at the #UD");
        });
        assert_eq!(flags & 0x8d5, 0x45, "RFLAGS kept");
        let upper = westmere_with_upper(|bank| bank[0]).unwrap();
        (hit.is_some(), [regs[6], regs[7]], status[1], upper)
    };
    let mut checked = [0usize; 2];
    for line in include_str!("westmere_fma_sd_vectors.txt").lines() {
        let f: Vec<&str> = line.split(' ').collect();
        let op = u8::from_str_radix(f[0], 16).unwrap();
        let o = [1, 2, 3].map(|i| u64::from_str_radix(f[i], 16).unwrap());
        let memory = checked.iter().sum::<usize>() % 3 == 0;
        let (refused, xmm0, mxcsr, upper) = run(op, memory, o, 0x1f80);
        if f[4] == "UD" {
            assert!(refused, "{line}: should be refused");
            assert_eq!((xmm0, mxcsr, upper), ([o[0], upper_o1], 0x1f80, [77; 2]), "{line}: nothing written");
            checked[1] += 1;
        } else {
            assert!(!refused, "{line}: refused");
            let expected = u64::from_str_radix(&f[4][..16], 16).unwrap();
            let pe = if f[4].ends_with('P') { 0x20 } else { 0 };
            assert_eq!((xmm0, mxcsr, upper), ([expected, upper_o1], 0x1f80 | pe, [0; 2]), "{line} (memory form: {memory})");
            checked[0] += 1;
        }
    }
    // Other rounding modes, an unmasked exception, sticky flags already set.
    let ordinary = [1.5f64.to_bits(), 2.25f64.to_bits(), 3.0f64.to_bits()];
    for mxcsr in [0x3f80, 0x5f80, 0x7f80, 0x1f00, 0x1e80, 0x0f80] {
        let (refused, xmm0, after, _) = run(0xa9, false, ordinary, mxcsr);
        assert!(refused && xmm0 == [ordinary[0], upper_o1] && after == mxcsr, "MXCSR {mxcsr:#x} refused");
    }
    let (refused, xmm0, after, _) = run(0xa9, false, ordinary, 0x1f80 | 0x8040 | 0x3f);
    assert!(!refused && xmm0[0] == 6.375f64.to_bits() && after == 0x1f80 | 0x8040 | 0x3f, "FTZ, DAZ and set flags");
    unsafe { RemoveVectoredExceptionHandler(handler) };
    assert!(checked[0] > 6000 && checked[1] > 2000, "{checked:?}");
}

#[test]
fn native_packed_roots_and_approximations_match_the_hosts_own_instructions() {
    use crate::eh::selective_avx::westmere_with_upper;
    use core::arch::x86_64::*;
    let env = hot_region_vex_env().unwrap();
    let inputs: [[f32; 8]; 3] = [
        [1.0, 2.0, 3.0, 0.5, 1e-3, 1e30, 7.25, 0.1],
        [0.0, -0.0, f32::INFINITY, -4.0, f32::MIN_POSITIVE, 1.17e-39, 3.0e38, 65504.0],
        [16.0, 0.25, 9.0, 1e10, -1.0, f32::NAN, 2.0e-20, 123.456],
    ];
    // (pp, op): vsqrtps, vsqrtpd, vrsqrtps, vrcpps
    for (pp, op) in [(0u8, 0x51u8), (1, 0x51), (0, 0x52), (0, 0x53)] {
        let host = |x: [u64; 2]| -> [u64; 2] {
            let mut out = [0u64; 2];
            unsafe {
                let v = _mm_loadu_si128(x.as_ptr() as *const __m128i);
                let r = match (pp, op) {
                    (0, 0x51) => _mm_castps_si128(_mm_sqrt_ps(_mm_castsi128_ps(v))),
                    (1, 0x51) => _mm_castpd_si128(_mm_sqrt_pd(_mm_castsi128_pd(v))),
                    (0, 0x52) => _mm_castps_si128(_mm_rsqrt_ps(_mm_castsi128_ps(v))),
                    _ => _mm_castps_si128(_mm_rcp_ps(_mm_castsi128_ps(v))),
                };
                _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, r);
            }
            out
        };
        for l in [false, true] {
            for memory in [false, true] {
                // vXXX xmm0/ymm0, xmm2/ymm2 or [rcx]
                let bytes = [0xc5, 0xf8 | (l as u8) << 2 | pp, op, if memory { 0x01 } else { 0xc2 }];
                let v = crate::westmere_vex_lower::decode(&bytes).expect("an admitted form");
                let low = crate::westmere_vex_lower::lower(&v, &env, 0, 0x1000).unwrap();
                let mut code = low.code.clone();
                code.push(0xc3);
                let block = unsafe { crate::westmere_code_cache::ExecutableBlock::publish(&code) }.unwrap();
                for input in &inputs {
                    let q: Vec<u64> = input.chunks(2).map(|c| c[0].to_bits() as u64 | (c[1].to_bits() as u64) << 32).collect();
                    let (lo, hi) = ([q[0], q[1]], [q[2], q[3]]);
                    westmere_with_upper(|bank| { bank[0] = [77; 2]; bank[2] = hi; }).unwrap();
                    let mut regs = [0x1111u64, 0x2222, 0, 0, lo[0], lo[1], 0, 0];
                    let memory_operand = [lo[0], lo[1], hi[0], hi[1]];
                    let flags: u64;
                    unsafe {
                        core::arch::asm!(
                            "movdqu xmm0, [r12]", "movdqu xmm2, [r12+32]",
                            "sub rsp, 40", "xor eax, eax", "stc", "call {entry}", "pushfq", "pop rax", "add rsp, 40",
                            "movdqu [r12+48], xmm0",
                            entry = in(reg) block.entry() as usize, in("r12") regs.as_mut_ptr(), in("rcx") memory_operand.as_ptr(),
                            out("rax") flags, out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _, out("xmm4") _,
                            out("xmm5") _, out("xmm6") _, out("xmm7") _, out("xmm8") _, out("xmm9") _, out("xmm10") _,
                            out("xmm11") _, out("xmm12") _, out("xmm13") _, out("xmm14") _, out("xmm15") _, clobber_abi("win64"),
                        );
                    }
                    let upper = westmere_with_upper(|bank| bank[0]).unwrap();
                    let name = format!("{bytes:02x?} on {input:?}");
                    assert_eq!(flags & 0x8d5, 0x45, "{name}: RFLAGS kept");
                    assert_eq!([regs[6], regs[7]], host(lo), "{name}: low half");
                    assert_eq!(upper, if l { host(hi) } else { [0; 2] }, "{name}: upper half");
                }
            }
        }
    }
}

#[test]
fn native_variable_qword_shifts_sign_masks_and_extractps_match_their_definitions() {
    use crate::eh::selective_avx::westmere_with_upper;
    let env = hot_region_vex_env().unwrap();
    // Runs `bytes` with xmm0 = x0, xmm2 = x2, xmm3 = x3, the bank's upper halves u2/u3, RCX at
    // `memory`; returns (xmm0, bank[0], rax, rdx).
    let run = |bytes: &[u8], x0: [u64; 2], x2: [u64; 2], x3: [u64; 2], u2: [u64; 2], u3: [u64; 2], memory: &mut [u64; 4]| {
        let v = crate::westmere_vex_lower::decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?} admitted"));
        let low = crate::westmere_vex_lower::lower(&v, &env, 0, 0x1000).unwrap();
        let mut code = low.code.clone();
        code.push(0xc3);
        let block = unsafe { crate::westmere_code_cache::ExecutableBlock::publish(&code) }.unwrap();
        westmere_with_upper(|bank| { bank[0] = [77; 2]; bank[2] = u2; bank[3] = u3; }).unwrap();
        let mut regs = [x0[0], x0[1], x2[0], x2[1], x3[0], x3[1], 0, 0];
        let (rax, rdx, flags): (u64, u64, u64);
        unsafe {
            core::arch::asm!(
                "movdqu xmm0, [r12]", "movdqu xmm2, [r12+16]", "movdqu xmm3, [r12+32]",
                "mov rax, -1", "mov rdx, -1", "sub rsp, 40", "stc", "call {entry}", "pushfq", "pop r8", "add rsp, 40",
                "movdqu [r12+48], xmm0",
                entry = in(reg) block.entry() as usize, in("r12") regs.as_mut_ptr(), in("rcx") memory.as_mut_ptr(),
                out("rax") rax, out("rdx") rdx, out("r8") flags, out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _, out("xmm4") _,
                out("xmm5") _, out("xmm6") _, out("xmm7") _, out("xmm8") _, out("xmm9") _, out("xmm10") _,
                out("xmm11") _, out("xmm12") _, out("xmm13") _, out("xmm14") _, out("xmm15") _, clobber_abi("win64"),
            );
        }
        assert_eq!(flags & 1, 1, "{bytes:02x?}: CF kept");
        ([regs[6], regs[7]], westmere_with_upper(|bank| bank[0]).unwrap(), rax, rdx)
    };
    let values = [0x8000_0000_0000_0001u64, 0x0123_4567_89ab_cdef, u64::MAX, 0x7fff_ffff_8000_0000];
    // vpsllvq / vpsrlvq, VEX.128 and VEX.256, register and memory counts
    let counts = [[0u64, 1, 63, 64], [5, 1 << 40, 32, 7], [65, u64::MAX, 3, 0]];
    for (op, left) in [(0x47u8, true), (0x45, false)] {
        let shift = |x: u64, c: u64| if c > 63 { 0 } else if left { x << c } else { x >> c };
        for c in counts {
            for l in [false, true] {
                for memory in [false, true] {
                    let bytes = [0xc4, 0xe2, 0xe9 | (l as u8) << 2, op, if memory { 0x01 } else { 0xc3 }];
                    let (lo, hi) = ([values[0], values[1]], [values[2], values[3]]);
                    let (clo, chi) = ([c[0], c[1]], [c[2], c[3]]);
                    let mut mem = [c[0], c[1], c[2], c[3]];
                    let (x0, up, _, _) = run(&bytes, [9, 9], lo, if memory { [8, 8] } else { clo }, hi, if memory { [8, 8] } else { chi }, &mut mem);
                    assert_eq!(x0, [shift(lo[0], clo[0]), shift(lo[1], clo[1])], "{bytes:02x?} {c:?}: low");
                    let want_up = if l { [shift(hi[0], chi[0]), shift(hi[1], chi[1])] } else { [0, 0] };
                    assert_eq!(up, want_up, "{bytes:02x?} {c:?}: upper");
                }
            }
        }
    }
    // vmovmskps / vmovmskpd with ymm2 into eax (ModRM c2) and edx (d2)
    for (lo, hi) in [([0x8000_0000_0000_0000u64, 0x0000_0001_8000_0000], [0xffff_ffff_ffff_ffff, 0]), ([0, 0], [0x8000_0000_7fff_ffff, 0x7fff_ffff_ffff_ffff])] {
        let dwords: Vec<u32> = lo.iter().chain(&hi).flat_map(|q| [*q as u32, (*q >> 32) as u32]).collect();
        let ps = dwords.iter().enumerate().fold(0u64, |m, (i, d)| m | ((*d >> 31) as u64) << i);
        let pd = lo.iter().chain(&hi).enumerate().fold(0u64, |m, (i, q)| m | (*q >> 63) << i);
        for (pp, want) in [(0u8, ps), (1, pd)] {
            let (_, up, rax, _) = run(&[0xc5, 0xfc | pp, 0x50, 0xc2], [3, 3], lo, [0, 0], hi, [0, 0], &mut [0; 4]);
            assert_eq!((rax, up), (want, [77; 2]), "vmovmsk pp {pp} eax");
            let (_, _, rax, rdx) = run(&[0xc5, 0xfc | pp, 0x50, 0xd2], [3, 3], lo, [0, 0], hi, [0, 0], &mut [0; 4]);
            assert_eq!((rdx, rax), (want, u64::MAX), "vmovmsk pp {pp} edx");
        }
    }
    // vextractps edx, xmm2, imm (zero-extended) and vextractps [rcx], xmm2, imm
    let x2 = [0x2222_2222_1111_1111u64, 0x4444_4444_3333_3333];
    for imm in 0..4u8 {
        let d = (x2[imm as usize / 2] >> (32 * (imm % 2))) as u32 as u64;
        let (_, _, _, rdx) = run(&[0xc4, 0xe3, 0x79, 0x17, 0xd2, imm | 0x40], [0, 0], x2, [0, 0], [0, 0], [0, 0], &mut [0; 4]);
        assert_eq!(rdx, d, "vextractps edx imm {imm}");
        let mut mem = [u64::MAX; 4];
        let (_, _, _, _) = run(&[0xc4, 0xe3, 0x79, 0x17, 0x11, imm], [0, 0], x2, [0, 0], [0, 0], [0, 0], &mut mem);
        assert_eq!(mem[0], d | 0xffff_ffff_0000_0000, "vextractps m32 imm {imm}");
    }
}

#[test]
fn native_cross_lane_dword_permutes_and_half_conversions_match_their_definitions() {
    use crate::eh::selective_avx::westmere_with_upper;
    let env = hot_region_vex_env().unwrap();
    // Runs `bytes` (built once) with xmm2/xmm3 = x2/x3, bank upper halves u2/u3, RCX at
    // `memory`, MXCSR = `mxcsr`; returns (xmm0, bank[0], MXCSR after).
    let build = |bytes: &[u8]| {
        let v = crate::westmere_vex_lower::decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?} admitted"));
        let low = crate::westmere_vex_lower::lower(&v, &env, 0, 0x1000).unwrap_or_else(|| panic!("{bytes:02x?} lowered"));
        let mut code = low.code.clone();
        code.push(0xc3);
        unsafe { crate::westmere_code_cache::ExecutableBlock::publish(&code) }.unwrap()
    };
    let run = |entry: usize, x2: [u64; 2], x3: [u64; 2], u2: [u64; 2], u3: [u64; 2], memory: &[u64; 4], mxcsr: u32| {
        westmere_with_upper(|bank| { bank[0] = [77; 2]; bank[2] = u2; bank[3] = u3; }).unwrap();
        let mut regs = [9u64, 9, x2[0], x2[1], x3[0], x3[1], 0, 0];
        let mut csr = [mxcsr, 0u32];
        unsafe {
            core::arch::asm!(
                "movdqu xmm0, [r12]", "movdqu xmm2, [r12+16]", "movdqu xmm3, [r12+32]",
                "ldmxcsr [r13]", "sub rsp, 40", "call {entry}", "add rsp, 40", "stmxcsr [r13+4]",
                "mov dword ptr [rsp-8], 0x1f80", "ldmxcsr [rsp-8]",
                "movdqu [r12+48], xmm0",
                entry = in(reg) entry, in("r12") regs.as_mut_ptr(), in("r13") csr.as_mut_ptr(), in("rcx") memory.as_ptr(),
                out("rax") _, out("rdx") _, out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _, out("xmm4") _,
                out("xmm5") _, out("xmm6") _, out("xmm7") _, out("xmm8") _, out("xmm9") _, out("xmm10") _,
                out("xmm11") _, out("xmm12") _, out("xmm13") _, out("xmm14") _, out("xmm15") _, clobber_abi("win64"),
            );
        }
        ([regs[6], regs[7]], westmere_with_upper(|bank| bank[0]).unwrap(), csr[1])
    };
    let dwords = |q: [u64; 4]| -> [u32; 8] { core::array::from_fn(|i| (q[i / 2] >> (32 * (i % 2))) as u32) };
    let quads = |d: &[u32]| -> Vec<u64> { d.chunks(2).map(|p| p[0] as u64 | (p[1] as u64) << 32).collect() };
    // vpermps (16) / vpermd (36) ymm0, ymm2 (indices), ymm3 or [rcx] (table)
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    for op in [0x16u8, 0x36] {
        for memory in [false, true] {
            let stub = build(&[0xc4, 0xe2, 0x6d, op, if memory { 0x01 } else { 0xc3 }]);
            for _ in 0..64 {
                let table = [next(), next(), next(), next()];
                let index = [next(), next(), next(), next()];
                let (t, ix) = (dwords(table), dwords(index));
                let want = quads(&core::array::from_fn::<u32, 8, _>(|i| t[(ix[i] & 7) as usize]));
                let (x3, u3) = if memory { ([1, 1], [2, 2]) } else { ([table[0], table[1]], [table[2], table[3]]) };
                let (lo, up, _) = run(stub.entry() as usize, [index[0], index[1]], x3, [index[2], index[3]], u3, &table, 0x1f80);
                assert_eq!([lo[0], lo[1], up[0], up[1]], [want[0], want[1], want[2], want[3]], "op {op:#x} memory {memory}");
            }
        }
    }
    // vcvtph2ps: every half, from the definition (f64 arithmetic, exact), with MXCSR flags
    let reference = |h: u16| -> (u32, bool) {
        let (sign, e, m) = ((h as u32 >> 15) << 31, (h >> 10) & 31, h as u32 & 0x3ff);
        match e {
            31 if m == 0 => (sign | 0x7f80_0000, false),
            31 => (sign | 0x7fc0_0000 | m << 13, m & 0x200 == 0),
            0 => (sign | ((m as f64 * 2f64.powi(-24)) as f32).to_bits(), false),
            _ => (sign | (((1.0 + m as f64 / 1024.0) * 2f64.powi(e as i32 - 15)) as f32).to_bits(), false),
        }
    };
    let y_mem = build(&[0xc4, 0xe2, 0x7d, 0x13, 0x01]);
    for base in (0..=0xffffu32).step_by(8) {
        let halves: Vec<u16> = (0..8).map(|i| (base + i) as u16).collect();
        let packed = [0, 1].map(|q| (0..4).fold(0u64, |a, i| a | (halves[q * 4 + i] as u64) << (16 * i)));
        for mxcsr in [0x1f80u32, 0x9fc0] {
            let (lo, up, after) = run(y_mem.entry() as usize, [0, 0], [0, 0], [0, 0], [0, 0], &[packed[0], packed[1], !0, !0], mxcsr);
            let want: Vec<(u32, bool)> = halves.iter().map(|h| reference(*h)).collect();
            let got = dwords([lo[0], lo[1], up[0], up[1]]);
            for i in 0..8 {
                assert_eq!(got[i], want[i].0, "half {:#06x} mxcsr {mxcsr:#x}", halves[i]);
            }
            let invalid = want.iter().any(|w| w.1);
            assert_eq!(after & 0x3f, u32::from(invalid), "flags for {base:#06x}.. mxcsr {mxcsr:#x}");
        }
    }
    // VEX.128 register form: four halves from xmm3's low qword, upper bank entry cleared
    let x_reg = build(&[0xc4, 0xe2, 0x79, 0x13, 0xc3]);
    let packed = 0x7e00_fc00_8001_3c00u64; // 1.0, -2^-24, -inf, qNaN
    let (lo, up, _) = run(x_reg.entry() as usize, [0, 0], [packed, 0xdead_beef], [0, 0], [5, 5], &[0; 4], 0x1f80);
    assert_eq!(dwords([lo[0], lo[1], 0, 0])[..4], [0x3f80_0000, 0xb380_0000, 0xff80_0000, 0x7fc0_0000]);
    assert_eq!(up, [0, 0], "VEX.128 clears the upper half");
}

/// Execute the exact fixture through the ordinary XCL PE loader and guest thread.
pub fn run_fixture(path: &Path, translated: bool) -> Result<(), String> {
    run_fixture_mode(path, translated, false, CallerRoute::None)
}

pub fn run_cached_fixture(path: &Path) -> Result<(), String> {
    run_fixture_mode(path, false, true, CallerRoute::None)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LongFixtureMode {
    Baseline,
    Cached,
    Direct,
    Mixed,
}

pub fn run_long_fixture(path: &Path, mode: LongFixtureMode) -> Result<(), String> {
    let _ = path;
    Err("this fixture runs under XCL's loader only".into())
}

pub fn run_routed_fixture(path: &Path) -> Result<(), String> {
    run_fixture_mode(path, true, false, CallerRoute::Direct)
}

pub fn run_routed_fault_fixture(path: &Path) -> Result<(), String> {
    run_fixture_mode(path, true, false, CallerRoute::Fault)
}

pub fn run_fixed_frame_loader_fixture(path: &Path, counted: bool) -> Result<(), String> {
    let _ = path;
    Err("this fixture runs under XCL's loader only".into())
}

pub fn run_guarded_store_loader_fixture(path: &Path, multiple: bool, framed: bool) -> Result<(), String> {
    let _ = path;
    Err("this fixture runs under XCL's loader only".into())
}

pub fn run_routed_indirect_fixture(path: &Path) -> Result<(), String> {
    run_fixture_mode(path, true, false, CallerRoute::Indirect)
}

pub fn run_routed_cross_module_fixture(path: &Path, side: &Path) -> Result<(), String> {
    run_fixture_mode(path, true, false, CallerRoute::CrossModule(side))
}

// Archive structure checks alone cannot admit native code. Keep the executable
// payload paired with the exact owned PE that has been checked for entry safety.
const ARCHIVE_FALLBACK: &[u8] = include_bytes!("../tests/data/westmere_fallback_archive_fixture.iwa");
const ARCHIVE_FALLBACK_STORE: &[u8] = include_bytes!("../tests/data/westmere_store_archive_fixture.iwa");
const ARCHIVE_FIXTURES: [(&[u8], &[u8]); 4] = [
    (include_bytes!("../tests/data/westmere_archive_fixture.bin"),
     include_bytes!("../tests/data/westmere_archive_fixture.iwa")),
    (include_bytes!("../tests/data/westmere_linked_archive_fixture.bin"),
     include_bytes!("../tests/data/westmere_linked_archive_fixture.iwa")),
    (include_bytes!("../tests/data/westmere_fallback_archive_fixture.bin"), ARCHIVE_FALLBACK),
    (include_bytes!("../tests/data/westmere_store_archive_fixture.bin"), ARCHIVE_FALLBACK_STORE),
];

pub(crate) fn prepare_main_archive(pe: &Pe<'_>, mapped: &mut [u8], name: &str) -> Result<Option<NativeArena>, String> {
    let Some((_, archive)) = ARCHIVE_FIXTURES.iter().find(|(image, _)| *image == pe.data()) else {
        return Ok(None);
    };
    let records = archive_records(pe, archive).ok_or("invalid trusted main archive")?;
    let conflicts = archive_rewrite_conflicts(pe, &records, name, |section| {
        let start = section.va as usize;
        mapped.get(start..start + section.mapped_size() as usize)
    });
    if conflicts != [0; 3] {
        return Err(format!("archive overlaps loader rewrites (GS, CLZERO, bitcount): {conflicts:?}"));
    }
    let arena = patch_archive(mapped, &records)?;
    crate::xlog_info!("Westmere main archive published {} functions", records.len());
    Ok(Some(arena))
}

/// Exercise the main loader using an embedded, owned image and translation.
pub fn run_archive_fixture(path: &Path, archive_path: &Path) -> Result<(), String> {
    let _ = path;
    Err("this fixture runs under XCL's loader only".into())
}

struct ArchiveRecord<'a> {
    rva: usize,
    source: &'a [u8],
    native: &'a [u8],
    unwind: &'a [u8],
    pc_map: Vec<GuestPc>,
    rel32_rvas: Vec<Rel32>,
}

/// Check placement for a file-backed guest and archive using ordinary data bytes.
/// This command never maps the guest, publishes executable memory, or runs code.
pub fn verify_archive_placement(path: &Path, archive_path: &Path) -> Result<(), String> {
    let image = std::fs::read(path).map_err(|e| e.to_string())?;
    let archive = std::fs::read(archive_path).map_err(|e| e.to_string())?;
    let pe = Pe::parse(&image, Layout::File).map_err(|e| e.to_string())?;
    let records = archive_records(&pe, &archive).ok_or("archive or file-backed PE metadata failed validation")?;
    let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
    let conflicts = archive_rewrite_conflicts(&pe, &records, name, |section| {
        let offset = section.raw_ptr as usize;
        let len = section.raw_size.min(section.mapped_size()) as usize;
        image.get(offset..offset + len)
    });
    println!("Archive intersections with potential loader rewrites (GS, CLZERO, bitcount): {conflicts:?}");
    let base = usize::try_from(pe.image_base).map_err(|e| e.to_string())?;
    let end = base.checked_add(pe.size_of_image as usize).ok_or("image address overflow")?;
    let (size, fixups, linked, addresses) = with_arena_functions(&records, base, |functions| {
        NativeArena::verify_placement(functions, base..end)
    }).map_err(|e| e.to_string())?;
    println!("Archive placement verified without execution: {} functions, {size} packed bytes, {fixups} relocations, {linked} direct links", records.len());
    println!("All {addresses} geometrically eligible publisher addresses are in rel32 reach");
    Ok(())
}

fn archive_rewrite_conflicts<'a>(
    pe: &Pe<'_>,
    records: &[ArchiveRecord<'_>],
    name: &str,
    section_bytes: impl Fn(&crate::pe::Section) -> Option<&'a [u8]>,
) -> [usize; 3] {
    let overlaps = |start: usize, len: usize| {
        let index = records.partition_point(|r| r.rva + r.source.len() <= start);
        records.get(index).is_some_and(|r| r.rva < start.saturating_add(len))
    };
    rewrite_conflicts(pe, name, section_bytes, overlaps)
}

fn rewrite_conflicts<'a>(pe: &Pe<'_>, name: &str,
    section_bytes: impl Fn(&crate::pe::Section) -> Option<&'a [u8]>,
    overlaps: impl Fn(usize, usize) -> bool) -> [usize; 3] {
    let mut conflicts = [0; 3];
    for section in pe.sections.iter().filter(|s| s.characteristics & crate::pe::SCN_MEM_EXECUTE != 0) {
        let Some(bytes) = section_bytes(section) else { continue; };
        let rva = section.va as usize;
        if let Some(jump) = crate::eh::find_gs_check(bytes) {
            if let Some(field) = bytes.get(jump + 1..jump + 5) {
                let displacement = i32::from_le_bytes(field.try_into().unwrap());
                if let Some(target) = (rva + jump + 5).checked_add_signed(displacement as isize) {
                    conflicts[0] += usize::from(overlaps(target, 12));
                }
            }
        }
        conflicts[1] += crate::eh::clzero_loop_sites(bytes).filter(|(offset, _)| overlaps(rva + offset, 12)).count();
    }
    if name.eq_ignore_ascii_case("game_scarlett_master.exe") {
        conflicts[2] = crate::eh::bitcount_rewrite_ranges().filter(|range| overlaps(range.start, range.len())).count();
    }
    conflicts
}

/// Check the actual TLS emitter and publication geometry without mapping the guest.
pub fn verify_tls_prefix_placement(path: &Path, expected_hash: &str, review: &Path, publish_probe: bool, calls: Option<&Path>) -> Result<(), String> {
    let image = std::fs::read(path).map_err(|e| e.to_string())?;
    let pe = Pe::parse(&image, Layout::File).map_err(|e| e.to_string())?;
    let review = read_route_review(review)?;
    let calls = calls.map(read_route_review).transpose()?;
    process_tls_prefixes(&pe, path, expected_hash, &review, publish_probe, calls.as_ref(), None).map(|_| ())
}

fn read_route_review(path: &Path) -> Result<serde_json::Value, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|error| format!("{}: {error}", path.display()))
}

pub(crate) fn prepare_module_direct_calls(pe: &Pe<'_>, path: &Path, mapped: &mut [u8], is_main: bool) -> Result<Option<NativeArena>, String> {
    if let Some(review) = std::env::var_os("XCL_WESTMERE_PREFIX_REVIEW").filter(|_| is_main) {
        let calls = std::env::var_os("XCL_WESTMERE_CALL_REVIEW").ok_or("missing XCL_WESTMERE_CALL_REVIEW")?;
        let hash = std::env::var("XCL_WESTMERE_PREFIX_SHA256").map_err(|_| "missing XCL_WESTMERE_PREFIX_SHA256")?;
        let review = read_route_review(Path::new(&review))?;
        let calls = read_route_review(Path::new(&calls))?;
        return process_tls_prefixes(pe, path, &hash, &review, false, Some(&calls), Some(mapped));
    }
    let Some(dir) = std::env::var_os("XCL_WESTMERE_MODULE_REVIEWS") else { return Ok(None); };
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else { return Ok(None); };
    if !name.bytes().all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-')) {
        return Ok(None);
    }
    let review = Path::new(&dir).join(format!("{}.json", name.to_ascii_lowercase()));
    let bytes = match std::fs::read(&review) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("{}: {error}", review.display())),
    };
    let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    let hash = value["sha256"].as_str().ok_or("missing module review SHA-256")?;
    process_tls_prefixes(pe, path, hash, &value, false, Some(&value), Some(mapped))
}

fn process_tls_prefixes(pe: &Pe<'_>, path: &Path, expected_hash: &str, review: &serde_json::Value, publish_probe: bool,
    calls: Option<&serde_json::Value>, live_image: Option<&mut [u8]>) -> Result<Option<NativeArena>, String> {
    let image = pe.data();
    let hash = crate::westmere_aot::sha256(image).ok_or("could not hash prefix image")?;
    let actual_hash = hash.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
    if pe.machine != 0x8664 || !actual_hash.eq_ignore_ascii_case(expected_hash) {
        return Err("TLS prefix image hash or machine mismatch".into());
    }
    let tls_index_rva = pe.tls().map_err(|e| e.to_string())?
        .filter(|tls| tls.address_of_index != 0)
        .map(|tls| {
            let index = tls.address_of_index.checked_sub(pe.image_base).ok_or("invalid guest TLS index")?;
            usize::try_from(index).map_err(|_| "invalid guest TLS index")
        }).transpose()?;
    let rows = review["tls_prefix_review"]["candidates"].as_array().ok_or("missing TLS prefix review candidates")?;
    if rows.is_empty() || rows.len() > 8192 { return Err("invalid TLS prefix review count".into()); }
    let registry = if rows.iter().any(|row| row.get("register_fallback_encoding").is_some()
        || row.get("guarded_store_tail_rva").is_some() || row.get("guarded_store_rvas").is_some()) {
        if live_image.is_none() {
            crate::eh::westmere_initialize();
        }
        let registry = crate::eh::westmere_review_registry().ok_or("review requires the loaded Westmere fallback registry")?;
        let hash = crate::westmere_aot::sha256(registry.review_records()).ok_or("could not hash fallback registry")?;
        let digest = hash.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
        if !review["tls_prefix_review"]["fallback_registry_sha256"].as_str().is_some_and(|hash| hash.eq_ignore_ascii_case(&digest)) {
            return Err("Westmere fallback registry hash mismatch".into());
        }
        Some(registry)
    } else { None };
    let mut probe_image = if publish_probe {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(pe.size_of_image as usize).map_err(|e| e.to_string())?;
        bytes.resize(pe.size_of_image as usize, 0);
        if calls.is_some() {
            // Reproduce the loader's executable section layout in data memory.
            // Import and relocation writes remain modeled by the checks below.
            for section in pe.sections.iter().filter(|section| section.characteristics & crate::pe::SCN_MEM_EXECUTE != 0) {
                let len = section.raw_size.min(section.mapped_size()) as usize;
                let raw = section.raw_ptr as usize;
                let rva = section.va as usize;
                let source = image.get(raw..raw + len).ok_or("probe section exceeds file")?;
                let target = bytes.get_mut(rva..rva + len).ok_or("probe section exceeds image")?;
                target.copy_from_slice(source);
            }
        }
        Some(bytes)
    } else { None };
    let base = match (&live_image, &probe_image) {
        (Some(bytes), _) => bytes.as_ptr() as usize,
        (_, Some(bytes)) => bytes.as_ptr() as usize,
        _ => usize::try_from(pe.image_base).map_err(|e| e.to_string())?,
    };
    let end = base.checked_add(pe.size_of_image as usize).ok_or("TLS prefix image extent overflow")?;
    let tls = crate::eh::selective_avx::tls_bank_location().ok_or("upper-YMM bank is outside XCL's static TLS template")?;
    let mut ranges = Vec::with_capacity(rows.len());
    let mut translations = Vec::with_capacity(rows.len());
    let mut observed = Vec::new();
    let mut external_successors = Vec::new();
    // Prefixes whose mapped bytes a host layer changed (VODKA's detours): not routed this run.
    let mut host_changed = Vec::new();
    for row in rows {
        let rva = |key: &str| row[key].as_str().and_then(|value| value.strip_prefix("0x"))
            .and_then(|value| usize::from_str_radix(value, 16).ok()).ok_or("invalid TLS prefix RVA");
        let (start, resume) = (rva("entry_rva")?, rva("original_successor_rva")?);
        if let Some(mapped) = live_image.as_deref() {
            if start < resume && resume < mapped.len() {
                let len = route_span_len(mapped.len(), start, resume);
                if host_changed_bytes(mapped, start, file_span(pe, start, len, true)) {
                    host_changed.push(start);
                    continue;
                }
            }
        }
        let max_len = if row["fixed_frame"].as_bool() == Some(true) { 2048 } else { 64 };
        let len = resume.checked_sub(start).filter(|len| (ENTRY_JUMP_LEN..=max_len).contains(len)).ok_or("invalid TLS prefix extent")?;
        if resume >= pe.size_of_image as usize || ranges.last().is_some_and(|(_, prior)| start < *prior) {
            return Err("unordered or out-of-image TLS prefix".into());
        }
        let source = file_span(&pe, start, len, true).ok_or("TLS prefix is not executable file-backed data")?;
        file_span(&pe, resume, 1, true).ok_or("TLS prefix continuation is not executable file-backed data")?;
        if let Some(value) = row.get("register_fallback_encoding") {
            let hex = value.as_str().filter(|hex| (6..=30).contains(&hex.len()) && hex.len() % 2 == 0)
                .ok_or("invalid fallback encoding")?;
            let code = file_span(pe, resume, hex.len() / 2, true).ok_or("fallback encoding outside executable data")?;
            let actual = code.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
            if !actual.eq_ignore_ascii_case(hex) || !registry.is_some_and(|registry| registry.has_register_encoding(code)) {
                return Err(format!("unmatched fallback instruction at {resume:#x}"));
            }
        }
        let mut exits = Vec::new();
        if let Some(value) = row.get("external_successors") {
            let entries = value.as_array().filter(|entries| entries.len() <= 16)
                .ok_or("invalid external successor list")?;
            for entry in entries {
                let target = entry["rva"].as_str().and_then(|value| value.strip_prefix("0x"))
                    .and_then(|value| usize::from_str_radix(value, 16).ok()).ok_or("invalid external successor RVA")?;
                let hex = entry["bytes"].as_str().filter(|hex| (2..=30).contains(&hex.len()) && hex.len() % 2 == 0)
                    .ok_or("invalid external successor encoding")?;
                let bytes = file_span(pe, target, hex.len() / 2, true).ok_or("external successor is not executable file-backed data")?;
                let expected = bytes.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
                if (start..=resume).contains(&target) || exits.contains(&target) || !expected.eq_ignore_ascii_case(hex) {
                    return Err(format!("invalid or unmatched external successor at {target:#x}"));
                }
                exits.push(target);
                external_successors.push((target, bytes));
                observed.push(target..target + bytes.len());
            }
        }
        let mut guards = Vec::new();
        if let Some(list) = row.get("guarded_store_rvas") {
            if row.get("guarded_store_tail_rva").is_some() { return Err("duplicate guarded store review fields".into()); }
            for value in list.as_array().filter(|list| (1..=8).contains(&list.len()))
                .ok_or("invalid guarded store list")? {
                let target = value.as_str().and_then(|s| s.strip_prefix("0x"))
                    .and_then(|s| usize::from_str_radix(s, 16).ok()).ok_or("invalid guarded store RVA")?;
                guards.push(target);
            }
        }
        let tail = row.get("guarded_store_tail_rva").is_some();
        if tail { guards.push(rva("guarded_store_tail_rva")?); }
        if guards.windows(2).any(|pair| pair[0] >= pair[1]) { return Err("guarded stores must be unique and sorted".into()); }
        let mut offsets = Vec::with_capacity(guards.len());
        for &target in &guards {
            let offset = target.checked_sub(start).filter(|&at| at >= ENTRY_JUMP_LEN && at < len)
                .ok_or("guarded store outside the prefix")?;
            let (width, _) = crate::eh::selective_avx::tls_wide_store_operands(&source[offset..])
                .ok_or("unsupported guarded store")?;
            if (tail && offset + width != len)
                || !registry.is_some_and(|r| r.has_wide_store_encoding(&source[offset..offset + width])) {
                return Err("guarded store lacks matching fallback registry record or tail placement".into());
            }
            offsets.push(offset);
        }
        let framed = match row.get("fixed_frame") {
            Some(value) if value.as_bool() == Some(true) => {
                if !exits.is_empty() {
                    return Err("fixed frame currently requires one original continuation".into());
                }
                Some(reviewed_fixed_frame(pe, start, resume, source)?)
            }
            Some(_) => return Err("invalid fixed frame review field".into()),
            None => None,
        };
        let body_offset = framed.as_ref().map_or(0, |(guest_len, _, _, _, _, _)| *guest_len);
        let body_start = start + body_offset;
        let native_return = match row.get("fixed_frame_native_return") {
            Some(value) if value.as_bool() == Some(true) && framed.is_some() => {
                let (epilogue, guest_vzero) = reviewed_frame_return(pe, start, resume, &source[..body_offset])?;
                observed.push(resume..guest_vzero + 4);
                let original = file_span(pe, resume, guest_vzero + 4 - resume, true)
                    .ok_or("missing original epilogue bytes")?;
                external_successors.push((resume, original));
                Some((epilogue, guest_vzero - body_start))
            }
            Some(_) => return Err("native return requires a verified fixed frame".into()),
            None => None,
        };
        let mut counted = Vec::new();
        if let Some(loops) = row.get("counted_stack_loops") {
            let (_, locals, _, _, _, _) = framed.as_ref().ok_or("indexed stack loops require a verified fixed frame")?;
            let loops = loops.as_array().filter(|items| !items.is_empty() && items.len() <= 16)
                .ok_or("invalid counted stack loop list")?;
            if row.get("counted_stack_init_rva").is_some() {
                return Err("ambiguous counted stack loop review".into());
            }
            let mut prior_end = 0;
            for item in loops {
                let offset = |key: &str| item[key].as_str().and_then(|value| value.strip_prefix("0x"))
                    .and_then(|value| usize::from_str_radix(value, 16).ok())
                    .and_then(|value| value.checked_sub(body_start)).ok_or("invalid counted stack loop RVA");
                let init = offset("init_rva")?;
                let end = offset("end_rva")?;
                let span = source[body_offset..].get(..end)
                    .filter(|_| prior_end <= init && init < end).ok_or("overlapping or invalid counted stack loop")?;
                let step_at = item.get("step_rva").map(|_| offset("step_rva")).transpose()?;
                counted.push(counted_stack_loop(span, init, *locals, step_at).ok_or("unproved counted stack loop")?);
                prior_end = end;
            }
        } else if row.get("counted_stack_init_rva").is_some() {
            let (_, locals, _, _, _, _) = framed.as_ref().ok_or("indexed stack loop requires a verified fixed frame")?;
            let init = rva("counted_stack_init_rva")?.checked_sub(body_start).ok_or("stack loop initializer overlaps prologue")?;
            counted.push(counted_stack_loop(&source[body_offset..], init, *locals, None).ok_or("unproved counted stack loop")?);
        }
        let body_guards = offsets.iter().map(|offset| offset.checked_sub(body_offset).ok_or("guard overlaps the native prologue"))
            .collect::<Result<Vec<_>, _>>()?;
        enum FrameEdge {
            Fallthrough,
            Call(usize),
            Branch(Option<u8>, usize),
        }
        let mut cuts = BTreeMap::new();
        let calls_field = row.get("fixed_frame_calls");
        let branches_field = row.get("fixed_frame_branches");
        let splits_field = row.get("fixed_frame_splits");
        let mut frame_exits = Vec::new();
        if let Some(list) = row.get("fixed_frame_original_exits") {
            let end = framed.as_ref().ok_or("original side exits require a fixed frame")?.5;
            if native_return.is_some() || branches_field.is_none() {
                return Err("original side exits require reviewed branches and an original continuation".into());
            }
            for item in list.as_array().filter(|list| !list.is_empty() && list.len() <= 16)
                .ok_or("invalid fixed-frame original exit list")?
            {
                let target = item["rva"].as_str().and_then(|value| value.strip_prefix("0x"))
                    .and_then(|value| usize::from_str_radix(value, 16).ok())
                    .filter(|target| (resume + 1..end).contains(target))
                    .ok_or("fixed-frame original exit outside the retained frame")?;
                let expected = item["bytes"].as_str().filter(|value| {
                    (2..=30).contains(&value.len()) && value.len() % 2 == 0
                }).ok_or("invalid fixed-frame original exit bytes")?;
                let bytes = file_span(pe, target, expected.len() / 2, true)
                    .filter(|bytes| target + bytes.len() <= end)
                    .ok_or("missing fixed-frame original exit bytes")?;
                let actual = bytes.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
                if !actual.eq_ignore_ascii_case(expected) || frame_exits.contains(&target) {
                    return Err("unmatched or duplicate fixed-frame original exit".into());
                }
                frame_exits.push(target);
                external_successors.push((target, bytes));
                observed.push(target..target + bytes.len());
            }
        }
        let frame_locals = framed.as_ref().map(|(_, locals, _, _, _, _)| *locals);
        if calls_field.is_some() || branches_field.is_some() || splits_field.is_some() {
            if frame_locals.is_none_or(|locals| locals < 32) || !counted.is_empty() || !body_guards.is_empty() {
                return Err("fixed-frame edges require a verified call frame without guarded stores or counted loops".into());
            }
        }
        if native_return.is_some() && (branches_field.is_some() || splits_field.is_some()) {
            return Err("fixed-frame block splits require an original continuation".into());
        }
        let parse_site = |entry: &serde_json::Value| {
            entry.as_str().and_then(|value| value.strip_prefix("0x"))
                .and_then(|value| usize::from_str_radix(value, 16).ok())
                .filter(|&site| body_start < site && site < resume)
                .ok_or("invalid fixed-frame edge RVA")
        };
        if let Some(list) = calls_field {
            let mut previous = body_start;
            for entry in list.as_array().filter(|list| !list.is_empty() && list.len() <= 16)
                .ok_or("invalid fixed-frame call list")?
            {
                let site = parse_site(entry)?;
                if site <= previous { return Err("unordered fixed-frame calls".into()); }
                previous = site;
                let next = site + 5;
                let Some([0xe8, a, b, c, d]) = source.get(site - start..next - start) else {
                    return Err("fixed-frame call is not a direct rel32 CALL".into());
                };
                if next >= resume { return Err("invalid fixed-frame call RVA".into()); }
                let target = next.checked_add_signed(i32::from_le_bytes([*a, *b, *c, *d]) as isize)
                    .filter(|target| !(start..=resume).contains(target)).ok_or("invalid fixed-frame call target")?;
                let bytes = file_span(pe, target, 1, true).ok_or("fixed-frame call target is not executable")?;
                external_successors.push((target, bytes));
                observed.push(target..target + 1);
                if cuts.insert(site, (next, FrameEdge::Call(target))).is_some() {
                    return Err("duplicate fixed-frame edge".into());
                }
            }
        }
        if let Some(list) = branches_field {
            for entry in list.as_array().filter(|list| !list.is_empty() && list.len() <= 32)
                .ok_or("invalid fixed-frame branch list")?
            {
                let site = parse_site(entry)?;
                let (length, condition, displacement) = tls_relative_branch(&source[site - start..])
                    .ok_or("invalid fixed-frame branch encoding")?;
                let next = site + length;
                let target = next.checked_add_signed(displacement)
                    .filter(|target| (body_start..=resume).contains(target) || frame_exits.contains(target))
                    .ok_or("fixed-frame branch target outside admitted body")?;
                if cuts.insert(site, (next, FrameEdge::Branch(condition, target))).is_some() {
                    return Err("duplicate fixed-frame edge".into());
                }
            }
        }
        if let Some(list) = splits_field {
            for entry in list.as_array().filter(|list| !list.is_empty() && list.len() <= 32)
                .ok_or("invalid fixed-frame split list")?
            {
                let site = parse_site(entry)?;
                if cuts.insert(site, (site, FrameEdge::Fallthrough)).is_some() {
                    return Err("duplicate fixed-frame split".into());
                }
            }
        }
        let mut segments = Vec::new();
        let mut segment_start = body_start;
        for (site, (next, edge)) in cuts {
            if site <= segment_start || next > resume { return Err("empty or overlapping fixed-frame block".into()); }
            segments.push((segment_start, site, edge));
            segment_start = next;
        }
        if segment_start < resume {
            segments.push((segment_start, resume, FrameEdge::Fallthrough));
        }
        if segments.is_empty() { return Err("empty TLS prefix body".into()); }
        // Include up to one full x86 instruction at the original continuation.
        observed.push(start..resume.saturating_add(15));
        ranges.push((start, resume));
        let has_frame = framed.is_some();
        let wrapper_index = translations.len();
        let mut wrapper_steps = Vec::with_capacity(segments.len());
        for (segment_start, segment_end, edge) in segments {
            let return_vzero = native_return.as_ref()
                .filter(|_| segment_end == resume)
                .map(|(_, offset)| body_start + offset - segment_start);
            let (code, mut map, mut fixes) = lower_tls_block(
                &source[segment_start - start..segment_end - start], segment_start, tls,
                !has_frame, &exits, has_frame, &body_guards, &counted, return_vzero,
            ).map_err(|error| format!("TLS prefix at {segment_start:#x}: {error}"))?;
            let (slow_exits, remaining): (Vec<_>, Vec<_>) = fixes.into_iter().partition(|fix| {
                guards.contains(&fix.original_target)
                    && fix.offset.checked_sub(1).and_then(|at| code.get(at)) == Some(&0xe9)
            });
            let expected_slow = if framed.is_some() { &[][..] } else { guards.as_slice() };
            if slow_exits.iter().map(|fix| fix.original_target).ne(expected_slow.iter().copied()) {
                return Err("guarded store exits do not target their original instructions".into());
            }
            fixes = remaining;
            let data_count = fixes.len().checked_sub(exits.len() + usize::from(framed.is_none()))
                .ok_or("unused external successor")?;
            let published_exits = &fixes[data_count..];
            if published_exits.iter().any(|fix| {
                fix.offset.checked_sub(1).and_then(|at| code.get(at)) != Some(&0xe9)
            }) || published_exits.first().is_some_and(|fix| fix.original_target != resume)
                || !exits.iter().all(|target| published_exits.iter().any(|fix| fix.original_target == *target)) {
                return Err("external successors do not match the decoded direct branches".into());
            }
            for fix in &fixes[..data_count] {
                let target = fix.original_target;
                let lead = fix.offset.checked_sub(3).and_then(|start| code.get(start..fix.offset));
                // MOV reads from the live mapped address. A non-code mutable
                // global remains a valid source for that exact operand.
                let scalar_load = match lead {
                    Some([rex @ 0x40..=0x4f, 0x8b, modrm]) if modrm & 0xc7 == 5 =>
                        Some(if rex & 8 == 0 { 4 } else { 8 }),
                    _ => None,
                };
                // Wide loads materialize the RIP-relative address with LEA RSI.
                let width = scalar_load.unwrap_or(if lead == Some(&[0x48, 0x8d, 0x35]) { 32 } else { 16 });
                let limit = target.checked_add(width).ok_or("TLS data operand overflow")?;
                let admitted = pe.sections.iter().any(|section| {
                    let start = section.va as usize;
                    let flags = section.characteristics & 0xe000_0000;
                    let mapped = start + section.mapped_size() as usize;
                    let initialized = start + section.raw_size.min(section.mapped_size()) as usize;
                    target >= start && ((scalar_load.is_some() && flags == 0xc000_0000 && limit <= mapped)
                        || (flags == crate::pe::SCN_MEM_READ && limit <= initialized
                            && file_span(&pe, target, width, false).is_some()))
                });
                if !admitted {
                    return Err(format!("TLS prefix data at {target:#x} lacks an admitted mapped span"));
                }
                // A scalar read of the exact PE TLS index is translated as a
                // live memory access. Its loader-written value is intentional.
                if scalar_load != Some(4) || tls_index_rva != Some(target) {
                    observed.push(target..limit);
                }
            }
            fixes.extend(slow_exits);
            fixes.sort_unstable_by_key(|fix| fix.offset);
            for row in &mut map { row.guest_address += base + segment_start; }
            for fix in &mut fixes {
                if fix.original_target >= pe.size_of_image as usize { return Err("TLS prefix relocation outside image".into()); }
                fix.original_target += base;
            }

            translations.push((base + segment_start, code, map, fixes, TLS_LEAF_UNWIND.to_vec()));
            wrapper_steps.push((segment_start, segment_end, edge));
        }
        if let Some((_, _, mut outer, unwind, mut outer_map, _)) = framed {
            for row in &mut outer_map { row.guest_address += base + start; }
            let mut outer_fixes = Vec::new();
            let mut outer_labels = BTreeMap::new();
            let mut outer_branches = Vec::new();
            for (segment_start, transfer_site, edge) in wrapper_steps {
                let at = outer.len();
                outer_labels.insert(segment_start, at);
                outer.extend_from_slice(&[0xe8, 0, 0, 0, 0]);
                outer_fixes.push(Rel32 {
                    offset: at + 1, next_ip: at + 5, original_target: base + segment_start, link_call: true,
                });
                if !matches!(edge, FrameEdge::Fallthrough) {
                    let at = outer.len();
                    match edge {
                        FrameEdge::Call(target) => {
                            outer.extend_from_slice(&[0xe8, 0, 0, 0, 0]);
                            outer_fixes.push(Rel32 {
                                offset: at + 1, next_ip: at + 5, original_target: base + target, link_call: false,
                            });
                        }
                        FrameEdge::Branch(condition, target) => {
                            if let Some(condition) = condition {
                                outer.extend_from_slice(&[0x0f, 0x80 | condition]);
                            } else {
                                outer.push(0xe9);
                            }
                            if frame_exits.contains(&target) {
                                outer_fixes.push(Rel32 {
                                    offset: outer.len(), next_ip: outer.len() + 4,
                                    original_target: base + target, link_call: false,
                                });
                            } else {
                                outer_branches.push((outer.len(), target));
                            }
                            outer.extend_from_slice(&[0; 4]);
                        }
                        FrameEdge::Fallthrough => unreachable!(),
                    }
                    outer_map.push(GuestPc {
                        native_offset: at, native_len: outer.len() - at, guest_address: base + transfer_site,
                        guarded_store: None,
                    });
                }
            }
            outer_labels.insert(resume, outer.len());
            for (field, target) in outer_branches {
                let offset = *outer_labels.get(&target).ok_or("fixed-frame branch target is not a block entry")?;
                let displacement = i32::try_from(offset as i64 - (field + 4) as i64)
                    .map_err(|_| "fixed-frame branch exceeds rel32 range")?;
                outer[field..field + 4].copy_from_slice(&displacement.to_le_bytes());
            }
            if let Some((epilogue, _)) = native_return {
                outer.extend_from_slice(&epilogue);
            } else {
                let at = outer.len();
                outer.extend_from_slice(&[0xe9, 0, 0, 0, 0]);
                outer_fixes.push(Rel32 {
                    offset: at + 1, next_ip: at + 5, original_target: base + resume, link_call: false,
                });
            }
            translations.insert(wrapper_index, (base + start, outer, outer_map, outer_fixes, unwind));
        }
    }
    if !host_changed.is_empty() {
        crate::xlog_warn!("Westmere routes: {} TLS prefixes changed by the host layer are not routed: {}", host_changed.len(),
            host_changed.iter().map(|start| format!("{start:#x}")).collect::<Vec<_>>().join(","));
    }
    let mut callsites = Vec::new();
    if let Some(value) = calls {
        let rows = value["direct_call_review"]["callsites"].as_array().ok_or("missing direct-call candidates")?;
        if rows.is_empty() || rows.len() > 100_000 { return Err("invalid direct-call count".into()); }
        for row in rows {
            let rva = |key: &str| row[key].as_str().and_then(|value| value.strip_prefix("0x"))
                .and_then(|value| usize::from_str_radix(value, 16).ok()).ok_or("invalid direct-call RVA");
            let (site, target) = (rva("call_rva")?, rva("target_rva")?);
            let bytes = file_span(&pe, site, 5, true).ok_or("call site outside executable file-backed data")?;
            if host_changed.contains(&target)
                || live_image.as_deref().is_some_and(|mapped| mapped.get(site..site + 5) != Some(bytes)) {
                // its prefix is not routed, or a host layer changed the call itself
                continue;
            }
            if ranges.binary_search_by_key(&target, |&(start, _)| start).is_err()
                || callsites.last().is_some_and(|&(prior, _)| site < prior + 5)
                || ranges.iter().any(|&(start, resume)| site <= resume && site + 5 > start) {
                return Err(format!("overlapping or unbound direct call at {site:#x}"));
            }
            direct_call_replacement(bytes, site + 5, target, site + 5, target)?;
            callsites.push((site, target));
            observed.push(site..site + 5);
        }
    }
    for &(target, bytes) in &external_successors {
        if ranges.iter().any(|&(start, end)| start < target + bytes.len() && target < end)
            || callsites.iter().any(|&(site, _)| site < target + bytes.len() && target < site + 5) {
            return Err(format!("external successor at {target:#x} overlaps a reviewed rewrite"));
        }
    }
    let mut loader_writes = Vec::new();
    for reloc in pe.relocations().map_err(|e| e.to_string())? {
        let width = match reloc.kind {
            crate::pe::IMAGE_REL_BASED_DIR64 => 8,
            crate::pe::IMAGE_REL_BASED_HIGHLOW => 4,
            _ => continue,
        };
        loader_writes.push((reloc.rva as usize, width));
    }
    let mut imports = pe.imports().map_err(|e| e.to_string())?;
    imports.extend(pe.delay_imports().map_err(|e| e.to_string())?);
    for dll in imports {
        loader_writes.extend(dll.entries.iter().map(|entry| (entry.iat_rva as usize, 8)));
        if dll.delay && dll.module_handle_rva != 0 {
            loader_writes.push((dll.module_handle_rva as usize, 8));
        }
    }
    if let Some(index) = tls_index_rva {
        loader_writes.push((index, 4));
    }
    const HOT_STORES: &[(usize, &[u8], &[u8])] = &[
        (0x1d029f3, &[0xc5, 0xfa, 0x7f, 0x40, 0x24], &[0xf3, 0x0f, 0x7f, 0x40, 0x24]),
        (0x1d63edb, &[0xc5, 0xf8, 0x29, 0x8e, 0xa0, 0xd1, 0, 0],
                    &[0x40, 0x0f, 0x29, 0x8e, 0xa0, 0xd1, 0, 0]),
        (0x2221ed0, &[0xc5, 0xfa, 0x7f, 0x3c, 0x08], &[0xf3, 0x0f, 0x7f, 0x3c, 0x08]),
        (0x2272c51, &[0xc5, 0xf8, 0x11, 0x35, 0xc7, 0x2c, 0x1e, 0x05],
                    &[0x40, 0x0f, 0x11, 0x35, 0xc7, 0x2c, 0x1e, 0x05]),
        (0x264c441, &[0xc5, 0xf8, 0x11, 0x04, 0x08], &[0x40, 0x0f, 0x11, 0x04, 0x08]),
        (0x4fe9f9, &[0xc5, 0xfb, 0x11, 0x51, 0x44], &[0xf2, 0x0f, 0x11, 0x51, 0x44]),
        (0x4fea08, &[0xc5, 0xf8, 0x11, 0x49, 0x4c], &[0x40, 0x0f, 0x11, 0x49, 0x4c]),
        (0x4f1fb14, &[0xc5, 0xf8, 0x11, 0x01], &[0x40, 0x0f, 0x11, 0x01]),
        (0x5456220, &[0xc5, 0xf8, 0x29, 0x86, 0x80, 0, 0, 0], &[0x40, 0x0f, 0x29, 0x86, 0x80, 0, 0, 0]),
        (0x554bdcb, &[0xc5, 0xfa, 0x7f, 0x04, 0x08], &[0xf3, 0x0f, 0x7f, 0x04, 0x08]),
    ];
    let mut hot_stores = Vec::new();
    if std::env::var("XCL_WESTMERE_HOT_STORE").is_ok_and(|value| value == "1") {
        if actual_hash == "e95020b2fa4a721db3df59fdecf75621730ac559d8835252f6c3b658d5a08993" {
            hot_stores.extend(HOT_STORES.iter().map(|&(rva, source, native)| (rva, source, native.to_vec())));
        }
        if let Some(stores) = review["tls_prefix_review"].get("reviewed_store_rvas") {
            let stores = stores.as_array().filter(|stores| stores.len() <= 4096).ok_or("invalid reviewed stores")?;
            for row in stores {
                let start = row.as_str().and_then(|value| value.strip_prefix("0x"))
                    .and_then(|value| usize::from_str_radix(value, 16).ok()).ok_or("invalid reviewed store RVA")?;
                let (source, native) = lower_reviewed_store(pe, start).ok_or("unsupported reviewed store")?;
                hot_stores.push((start, source, native));
            }
        }
    }
    for (start, expected, replacement) in &hot_stores {
        let start = *start;
        let span = start..start + expected.len();
        if expected.len() != replacement.len() || file_span(pe, start, expected.len(), true) != Some(*expected)
            || observed.iter().any(|range| range.start < span.end && span.start < range.end) {
            return Err("hot store source mismatch or overlap".into());
        }
        observed.push(span);
    }
    loader_writes.sort_unstable();
    if live_image.is_some() {
        record_route_spans(path.file_name().and_then(|name| name.to_str()).unwrap_or_default(), &observed);
    }
    for range in observed {
        let first = loader_writes.partition_point(|&(start, _)| start < range.start.saturating_sub(7));
        if let Some(&(start, _)) = loader_writes[first..].iter().take_while(|&&(start, _)| start < range.end)
            .find(|&&(start, width)| start.saturating_add(width) > range.start) {
            return Err(format!("TLS prefix, successor or data at {:#x} intersects a loader write at {start:#x}", range.start));
        }
    }
    let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
    let overlaps = |start: usize, len: usize| {
        let i = ranges.partition_point(|&(_, end)| end <= start);
        let j = callsites.partition_point(|&(site, _)| site + 5 <= start);
        ranges.get(i).is_some_and(|&(entry, _)| entry < start.saturating_add(len))
            || callsites.get(j).is_some_and(|&(site, _)| site < start.saturating_add(len))
            || hot_stores.iter().any(|(site, bytes, _)| start < site + bytes.len() && *site < start.saturating_add(len))
    };
    let inspect_probe = publish_probe && calls.is_some();
    let conflicts = rewrite_conflicts(pe, name, |section| {
        if let Some(mapped) = live_image.as_deref().or_else(|| probe_image.as_deref().filter(|_| inspect_probe)) {
            let start = section.va as usize;
            return mapped.get(start..start + section.mapped_size() as usize);
        }
        let offset = section.raw_ptr as usize;
        image.get(offset..offset + section.raw_size.min(section.mapped_size()) as usize)
    }, overlaps);
    if conflicts != [0; 3] { return Err(format!("TLS prefix overlaps loader rewrites (GS, CLZERO, bitcount): {conflicts:?}")); }
    let functions: Vec<_> = translations.iter().map(|(entry, code, map, fixups, unwind)| ArenaFunction {
        guest_entry: *entry, code, unwind, fixups, map,
    }).collect();
    if let Some(mapped) = live_image.or_else(|| probe_image.as_deref_mut().filter(|_| inspect_probe)) {
        if mapped.len() != pe.size_of_image as usize || callsites.is_empty() {
            return Err("invalid mapped image or empty direct-call review".into());
        }
        for &(start, resume) in &ranges {
            let len = route_span_len(mapped.len(), start, resume);
            if file_span(pe, start, len, true).is_none_or(|expected| mapped.get(start..start + len) != Some(expected)) {
                // Under VODKA a detour or a moved global changed bytes a route was made of: the
                // arena is all-or-nothing (its functions call each other), so none of it is used
                // and the guest code runs as it is (its VEX instructions trap as without routes).
                crate::xlog_warn!("Westmere routes of {name}: mapped prefix or continuation differs at {start:#x} (changed by the host layer) - no TLS-prefix or direct-call routes this run");
                return Ok(None);
            }
        }
        for &(target, bytes) in &external_successors {
            if mapped.get(target..target + bytes.len()) != Some(bytes) {
                crate::xlog_warn!("Westmere routes of {name}: mapped external successor differs at {target:#x} (changed by the host layer) - no TLS-prefix or direct-call routes this run");
                return Ok(None);
            }
        }
        let arena = unsafe { NativeArena::publish(&functions, base..end) }.map_err(|e| e.to_string())?;
        if inspect_probe {
            verify_direct_call_rejection(&arena, mapped, &callsites)?;
        }
        // translations read these calls as the guest wrote them (their callee's translation, else
        // the route's entry: `westmere_block::record_routed_call`)
        let originals: Vec<(usize, [u8; 5])> = callsites.iter().filter_map(|&(site, _)| Some((site, mapped.get(site..site + 5)?.try_into().ok()?))).collect();
        install_direct_calls(mapped, &callsites, |target| arena.entry(base + target).map(|entry| entry as usize))?;
        for (&(_, target), (site, original)) in callsites.iter().zip(originals) {
            if let Some(entry) = arena.entry(base + target) {
                crate::westmere_block::record_routed_call(base + site, original, base + target, entry as usize);
            }
        }
        for (start, expected, replacement) in &hot_stores {
            let start = *start;
            let store = mapped.get_mut(start..start + expected.len()).ok_or("mapped hot store outside image")?;
            if &*store != *expected {
                return Err("mapped hot store differs from file".into());
            }
            // Both encodings leave flags and both halves of the source intact.
            store.copy_from_slice(replacement);
            crate::xlog_info!("Westmere lowered sampled allocator store at RVA {start:#x}");
        }
        let conflicts = rewrite_conflicts(pe, name, |section| {
            let start = section.va as usize;
            mapped.get(start..start + section.mapped_size() as usize)
        }, overlaps);
        if conflicts != [0; 3] {
            // The loader discards the unpublished guest mapping on error.
            return Err(format!("redirected calls overlap loader rewrites: {conflicts:?}"));
        }
        if inspect_probe {
            for &(start, resume) in &ranges {
                if file_span(pe, start, resume - start, true) != mapped.get(start..resume) {
                    return Err("direct-call batch changed original callee bytes".into());
                }
            }
            for &(site, target) in &callsites {
                let call = &mapped[site..site + 5];
                let displacement = i32::from_le_bytes(call[1..].try_into().unwrap());
                if call[0] != 0xe8 || (base + site + 5).checked_add_signed(displacement as isize)
                    != arena.entry(base + target).map(|entry| entry as usize) {
                    return Err("patched CALL did not resolve to its published entry".into());
                }
            }
            println!("Verified loader publication of {} prefixes and {} direct-call redirects in a non-executable image surrogate", functions.len(), callsites.len());
        }
        crate::xlog_info!("Westmere published {} prefixes and redirected {} direct calls", functions.len(), callsites.len());
        return Ok(Some(arena));
    }
    let (size, fixups, _, addresses) = NativeArena::verify_placement(&functions, base..end).map_err(|e| e.to_string())?;
    println!("TLS prefix placement verified without execution: {} prefixes, {size} packed bytes, {fixups} relocations, {addresses} candidate bases, zero intersections with loader rewrites or {} relocation/import/TLS writes", functions.len(), loader_writes.len());
    if let Some(mapped) = &mut probe_image {
        let mut sources = Vec::with_capacity(ranges.len());
        for &(start, resume) in &ranges {
            let source = file_span(&pe, start, resume - start, true).ok_or("missing checked prefix")?;
            mapped[start..resume].copy_from_slice(source);
            mapped[resume] = file_span(&pe, resume, 1, true).ok_or("missing checked successor")?[0];
            sources.push((start, source));
        }
        verify_tls_prefix_publication(&functions, mapped, &sources)?;
    }
    Ok(None)
}

fn lower_reviewed_store<'a>(pe: &Pe<'a>, start: usize) -> Option<(&'a [u8], Vec<u8>)> {
    let bytes = (4..=10).rev().find_map(|len| file_span(pe, start, len, true))?;
    let (len, native) = crate::eh::selective_avx::lower_reviewed_store_instruction(bytes)?;
    Some((&bytes[..len], native))
}

fn verify_direct_call_rejection(arena: &NativeArena, mapped: &mut [u8],
    callsites: &[(usize, usize)]) -> Result<(), String> {
    let base = mapped.as_ptr() as usize;
    let destination = |target| arena.entry(base + target).map(|entry| entry as usize);
    let &(last, _) = callsites.last().ok_or("missing call sites")?;
    let original_calls: Vec<_> = callsites.iter().map(|&(site, _)| <[u8; 5]>::try_from(&mapped[site..site + 5]).unwrap()).collect();
    mapped[last] ^= 1;
    let tampered = install_direct_calls(mapped, callsites, destination);
    mapped[last] ^= 1;
    if tampered.is_ok() || callsites.iter().zip(original_calls).any(|(&(site, _), original)| mapped[site..site + 5] != original) {
        return Err("changed call opcode was not rejected before patching".into());
    }
    Ok(())
}

fn verify_tls_prefix_publication(functions: &[ArenaFunction<'_>], mapped: &mut [u8], sources: &[(usize, &[u8])]) -> Result<(), String> {
    use windows_sys::Win32::System::{Diagnostics::Debug::RtlLookupFunctionEntry,
        Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ}};
    let successors: Vec<_> = sources.iter().map(|&(start, source)| mapped[start + source.len()]).collect();
    let (last, _) = sources.last().ok_or("missing probe source")?;
    mapped[*last] ^= 1;
    let rejected = install_arena_redirects(mapped, sources, functions);
    mapped[*last] ^= 1;
    if !matches!(rejected, Err(ref error) if error == "archive source does not match the mapped guest")
        || sources.iter().any(|&(start, source)| mapped.get(start..start + source.len()) != Some(source)) {
        return Err("changed mapped source was not rejected before patching".into());
    }
    let arena = install_arena_redirects(mapped, sources, functions)?;
    let mut entries = Vec::with_capacity(functions.len());
    let lookup = |pc| unsafe { RtlLookupFunctionEntry(pc as u64, &mut 0, std::ptr::null_mut()) };
    for ((function, &(start, source)), successor) in functions.iter().zip(sources).zip(successors) {
        let entry = arena.entry(function.guest_entry).ok_or("missing published prefix entry")?;
        let resume = start + source.len();
        if mapped[start..start + ENTRY_JUMP_LEN] != entry_jump(function.guest_entry, entry as usize)?
            || mapped[start + ENTRY_JUMP_LEN..resume] != source[ENTRY_JUMP_LEN..] || mapped[resume] != successor {
            return Err("published prefix redirect modified retained guest bytes".into());
        }
        entries.push(entry as usize);
        let mut memory: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(entry.cast(), &mut memory, std::mem::size_of_val(&memory)) } == 0
            || memory.Protect != PAGE_EXECUTE_READ || lookup(entry as usize).is_null() {
            return Err("published prefix is not RX with a registered unwind entry".into());
        }
        for row in function.map {
            let pc = entry as usize + row.native_offset;
            if arena.guest_pc(pc) != Some(row.guest_address) || crate::westmere_framed::registered_guest_pc(pc) != Some(row.guest_address) {
                return Err("published prefix PC mapping differs from plan".into());
            }
        }
        for fix in function.fixups {
            let field = unsafe { entry.add(fix.offset).cast::<i32>().read_unaligned() };
            if (entry as usize + fix.next_ip).checked_add_signed(field as isize) != Some(fix.original_target) {
                return Err("published prefix relocation differs from plan".into());
            }
        }
    }
    drop(arena);
    if entries.into_iter().any(|entry| !lookup(entry).is_null()) {
        return Err("prefix unwind registration survived arena removal".into());
    }
    println!("Installed and removed {} RX prefixes using a private non-executable surrogate, with verified relocations, Windows unwind registration and unchanged continuations. No guest code executed.", functions.len());
    Ok(())
}

fn patch_archive(mapped: &mut [u8], records: &[ArchiveRecord<'_>]) -> Result<NativeArena, String> {
    let sources: Vec<_> = records.iter().map(|record| (record.rva, record.source)).collect();
    let base = mapped.as_ptr() as usize;
    with_arena_functions(records, base, |functions| install_arena_redirects(mapped, &sources, functions))
}

fn install_arena_redirects(mapped: &mut [u8], sources: &[(usize, &[u8])], functions: &[ArenaFunction<'_>]) -> Result<NativeArena, String> {
    let base = mapped.as_ptr() as usize;
    let end = base.checked_add(mapped.len()).ok_or("archive image extent overflow")?;
    if sources.len() != functions.len() { return Err("archive entry count mismatch".into()); }
    for (&(rva, source), function) in sources.iter().zip(functions) {
        let limit = rva.checked_add(source.len()).ok_or("archive source extent overflow")?;
        if source.len() < ENTRY_JUMP_LEN || mapped.get(rva..limit) != Some(source) || function.guest_entry != base + rva {
            return Err("archive source does not match the mapped guest".into());
        }
    }
    let arena = unsafe { NativeArena::publish(functions, base..end) }.map_err(|e| e.to_string())?;
    let jumps = sources.iter().map(|&(rva, _)| {
        let start = base + rva;
        if crate::westmere_block::entry_jump_forbidden(start) {
            return Ok(None);
        }
        let target = arena.entry(start).ok_or("archive entry missing after publication")?;
        entry_jump(start, target as usize).map(Some)
    }).collect::<Result<Vec<_>, String>>()?;
    for (&(rva, _), jump) in sources.iter().zip(jumps) {
        if let Some(jump) = jump {
            mapped[rva..rva + ENTRY_JUMP_LEN].copy_from_slice(&jump);
        }
    }
    Ok(arena)
}

fn with_arena_functions<T>(records: &[ArchiveRecord<'_>], base: usize, use_functions: impl FnOnce(&[ArenaFunction<'_>]) -> T) -> T {
    let maps: Vec<Vec<_>> = records.iter().map(|record| record.pc_map.iter().map(|row| GuestPc {
        guest_address: base + record.rva + row.guest_address, ..*row
    }).collect()).collect();
    let fixups: Vec<Vec<_>> = records.iter().map(|record| record.rel32_rvas.iter().map(|fix| Rel32 {
        original_target: base + fix.original_target, ..*fix
    }).collect()).collect();
    let functions: Vec<_> = records.iter().zip(&maps).zip(&fixups).map(|((record, map), fixups)| ArenaFunction {
        guest_entry: base + record.rva, code: record.native, unwind: record.unwind, fixups, map,
    }).collect();
    use_functions(&functions)
}

/// Invert an already validated fixed-stack prologue and match the complete
/// original return sequence. VZEROUPPER runs in the TLS callee before its RET.
fn reviewed_frame_return(pe: &Pe<'_>, start: usize, resume: usize, prologue: &[u8])
    -> Result<(Vec<u8>, usize), String> {
    let mut pushes = Vec::new();
    let mut rest = prologue;
    loop {
        match rest {
            [0x41, reg @ 0x50..=0x57, suffix @ ..] => {
                pushes.push([0x41, reg + 8].to_vec());
                rest = suffix;
            }
            [reg @ 0x50..=0x57, suffix @ ..] => {
                pushes.push(vec![reg + 8]);
                rest = suffix;
            }
            _ => break,
        }
    }
    let mut epilogue = match rest {
        [] => Vec::new(),
        [0x48, 0x83, 0xec, _] | [0x48, 0x81, 0xec, _, _, _, _] => {
            let mut add = rest.to_vec();
            add[2] = 0xc4;
            add
        }
        _ => return Err("unsupported native return frame".into()),
    };
    epilogue.extend(pushes.into_iter().rev().flatten());
    let guest_vzero = resume.checked_add(epilogue.len()).ok_or("native return extent overflow")?;
    let mut original = epilogue.clone();
    original.extend_from_slice(&[0xc5, 0xf8, 0x77, 0xc3]);
    let end = guest_vzero.checked_add(4).ok_or("native return extent overflow")?;
    let dir = pe.dir(DIR_EXCEPTION);
    let table = file_span(pe, dir.rva as usize, dir.size as usize, false).ok_or("missing unwind table")?;
    if !table.chunks_exact(12).any(|mut row| word(&mut row) == Some(start) && word(&mut row) == Some(end))
        || file_span(pe, resume, original.len(), true) != Some(original.as_slice()) {
        return Err("native return does not match complete original epilogue".into());
    }
    epilogue.push(0xc3);
    Ok((epilogue, guest_vzero))
}

fn reviewed_fixed_frame(pe: &Pe<'_>, start: usize, resume: usize, source: &[u8])
    -> Result<(usize, usize, Vec<u8>, Vec<u8>, Vec<GuestPc>, usize), String>
{
    let dir = pe.dir(DIR_EXCEPTION);
    let functions = file_span(pe, dir.rva as usize, dir.size as usize, false)
        .filter(|bytes| bytes.len() % 12 == 0).ok_or("invalid fixed frame exception directory")?;
    let mut matching = functions.chunks_exact(12).filter_map(|mut row| {
        let (begin, end, unwind) = (word(&mut row)?, word(&mut row)?, word(&mut row)?);
        (begin == start).then_some((end, unwind))
    });
    let (end, unwind_rva) = matching.next().ok_or("fixed frame is missing an exception entry")?;
    if matching.next().is_some() || resume >= end { return Err("invalid fixed frame continuation extent".into()); }
    let header = file_span(pe, unwind_rva, 4, false).ok_or("missing fixed frame unwind header")?;
    let unwind = file_span(pe, unwind_rva, 4 + ((usize::from(header[2]) + 1) & !1) * 2, false)
        .ok_or("truncated fixed frame unwind info")?;
    let (code, locals, relocated, map) = crate::westmere_framed::relocate_fixed_stack_prologue(source, unwind)
        .map_err(|e| e.to_string())?;
    Ok((usize::from(header[1]), locals, code, relocated, map, end))
}

/// The guest bytes a TLS-prefix route depends on: its body and up to one full instruction at
/// its continuation, within the image.
fn route_span_len(image_len: usize, start: usize, resume: usize) -> usize {
    (image_len - resume).min(15) + resume - start
}

/// Whether the mapped bytes at `start` differ from the file's (`None`: not file-backed code, left
/// to the checks that refuse it).
fn host_changed_bytes(mapped: &[u8], start: usize, file: Option<&[u8]>) -> bool {
    file.is_some_and(|expected| mapped.get(start..start + expected.len()) != Some(expected))
}

#[cfg(test)]
mod host_changed_tests {
    use super::*;

    #[test]
    fn a_route_is_dropped_only_when_the_host_changed_its_bytes() {
        let file: Vec<u8> = (0..64u8).collect();
        let mut mapped = vec![0u8; 0x100];
        mapped[0x40..0x80].copy_from_slice(&file);
        // the span reaches one whole instruction past the continuation, clipped at the image end
        assert_eq!(route_span_len(0x100, 0x40, 0x60), 0x20 + 15);
        assert_eq!(route_span_len(0x100, 0x40, 0xf8), 0xb8 + 8);
        let len = route_span_len(0x100, 0x40, 0x60);
        assert!(!host_changed_bytes(&mapped, 0x40, Some(&file[..len])));
        // a detour's jump over the first bytes
        mapped[0x40] = 0xe9;
        assert!(host_changed_bytes(&mapped, 0x40, Some(&file[..len])));
        // a change inside the continuation instruction counts too
        mapped[0x40] = file[0];
        mapped[0x40 + len - 1] ^= 0xff;
        assert!(host_changed_bytes(&mapped, 0x40, Some(&file[..len])));
        // past the mapped image: changed (not the file's bytes)
        assert!(host_changed_bytes(&mapped, 0xf0, Some(&file[..len])));
        // not file-backed code: left to the checks that refuse it
        assert!(!host_changed_bytes(&mapped, 0x40, None));
    }
}

fn file_span<'a>(pe: &Pe<'a>, rva: usize, len: usize, executable: bool) -> Option<&'a [u8]> {
    let end = rva.checked_add(len)?;
    pe.sections.iter().find(|section| {
        let start = section.va as usize;
        rva >= start && end <= start + section.raw_size.min(section.mapped_size()) as usize
            && (!executable || section.characteristics & 0x20000000 != 0)
    })?;
    let offset = pe.rva_to_offset(u32::try_from(rva).ok()?)?;
    pe.data().get(offset..offset.checked_add(len)?)
}

fn archive_records<'a>(pe: &Pe<'a>, archive: &'a [u8]) -> Option<Vec<ArchiveRecord<'a>>> {
    if pe.machine != 0x8664 || archive.get(..8)? != b"IWMAOT01" || archive.get(8..40)? != crate::westmere_aot::sha256(pe.data())? {
        return None;
    }
    let mut remaining = archive.get(72..)?;
    let count = u32::from_le_bytes(remaining.get(..4)?.try_into().ok()?) as usize;
    remaining = remaining.get(4..)?;
    if count == 0 || count > 8192 || count > remaining.len() / 24 { return None; }
    let dir = pe.dir(DIR_EXCEPTION);
    let functions = file_span(pe, dir.rva as usize, dir.size as usize, false)?;
    if functions.len() % 12 != 0 { return None; }
    let unwind: BTreeMap<_, _> = functions.chunks_exact(12).map(|mut row| {
        Some(((word(&mut row)?, word(&mut row)?), word(&mut row)?))
    }).collect::<Option<_>>()?;
    let mut relocations: Vec<_> = pe.relocations().ok()?.into_iter().filter(|r| r.kind != 0).map(|r| r.rva as usize).collect();
    relocations.sort_unstable();
    let mut records = Vec::with_capacity(count);
    let mut previous_end = 0;
    for _ in 0..count {
        let record = read_archive_record(pe, &mut remaining)?;
        if record.rva < previous_end { return None; }
        previous_end = record.rva.checked_add(record.source.len())?;
        let unwind_rva = *unwind.get(&(record.rva, previous_end))?;
        if file_span(pe, unwind_rva, record.unwind.len(), false)? != record.unwind { return None; }
        let first = relocations.partition_point(|&rva| rva < record.rva.saturating_sub(7));
        if relocations.get(first).is_some_and(|&rva| rva < previous_end) { return None; }
        records.push(record);
    }
    remaining.is_empty().then_some(records)
}

fn word(bytes: &mut &[u8]) -> Option<usize> {
    let (head, rest) = bytes.split_at_checked(4)?;
    *bytes = rest;
    Some(u32::from_le_bytes(head.try_into().ok()?) as usize)
}

fn read_archive_record<'a>(pe: &Pe<'a>, record: &mut &'a [u8]) -> Option<ArchiveRecord<'a>> {
    let rva = word(record)?;
    let source_len = word(record)?.checked_sub(rva)?;
    let native_len = word(record)?;
    let unwind_len = word(record)?;
    let fixup_count = word(record)?;
    let pc_count = word(record)?;
    let (native, rest) = (*record).split_at_checked(native_len)?;
    let (unwind, rest) = rest.split_at_checked(unwind_len)?;
    let (relocations, rest) = rest.split_at_checked(fixup_count.checked_mul(16)?)?;
    let (pc_rows, rest) = rest.split_at_checked(pc_count.checked_mul(12)?)?;
    *record = rest;
    if source_len < ENTRY_JUMP_LEN { return None; }
    let source = file_span(pe, rva, source_len, true)?;
    let mut rel32_rvas = relocations.chunks_exact(16).map(|mut row| {
        let offset = word(&mut row)?;
        let next_ip = word(&mut row)?;
        let original_target = word(&mut row)?;
        let &[kind @ 0..=3, 0, 0, 0] = row else { return None; };
        if original_target >= pe.size_of_image as usize { return None; }
        if matches!(kind, 1 | 2) { file_span(pe, original_target, 1, true)?; }
        Some(Rel32 { offset, next_ip, original_target, link_call: kind == 1 })
    }).collect::<Option<Vec<_>>>()?;
    // The archive preserves planner order. The publisher requires native field
    // order so it can reject overlapping writes with a single pass.
    rel32_rvas.sort_unstable_by_key(|fix| fix.offset);
    let pc_map = pc_rows.chunks_exact(12).map(|mut row| {
        let native_offset = word(&mut row)?;
        let guest_address = word(&mut row)?.checked_sub(rva)?;
        let native_len = word(&mut row)?;
        (guest_address < source_len).then_some(GuestPc { native_offset, guest_address, native_len, guarded_store: None })
    }).collect::<Option<Vec<_>>>()?;
    Some(ArchiveRecord { rva, source, native, pc_map, unwind, rel32_rvas })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CallerRoute<'a> { None, Direct, Fault, Indirect, CrossModule(&'a Path) }

fn run_fixture_mode(path: &Path, translated: bool, hybrid: bool, route: CallerRoute<'_>) -> Result<(), String> {
    let _ = path;
    Err("this fixture runs under XCL's loader only".into())
}

fn change_fixture_pointer(address: usize, expected: u64, replacement: u64) -> Result<(), String> {
    use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_READONLY, PAGE_READWRITE};
    let slot = address as *mut u64;
    // The owned fixture's guest thread has joined. Its slot is in the fixed header page.
    unsafe {
        if slot.read() != expected { return Err("unexpected original fixture pointer".into()); }
        let mut old = 0;
        if VirtualProtect(slot.cast(), 8, PAGE_READWRITE, &mut old) == 0 {
            return Err("could not make fixture pointer writable".into());
        }
        if old == PAGE_READONLY { slot.write(replacement); }
        let mut ignored = 0;
        if VirtualProtect(slot.cast(), 8, old, &mut ignored) == 0 {
            return Err("could not restore fixture pointer protection".into());
        }
        if old != PAGE_READONLY { return Err("fixture pointer was not on a read-only data page".into()); }
    }
    Ok(())
}

fn verify_routed_tls_unwind(caller: &NativeFunction, callee: &NativeFunction, instruction: usize,
                            resume: usize, guest_base: usize, callee_guest: usize) -> Result<(), String> {
    use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
    let callee_pc = callee.entry() as usize + instruction;
    let caller_resume = caller.entry() as usize + resume;
    if callee.guest_pc(callee_pc) != Some(callee_guest)
        || caller.guest_pc(caller_resume) != Some(guest_base + 0x1000 + 35) {
        return Err("linked caller or callee PC was not mapped to the guest".into());
    }

    // Model the caller's 40-byte frame and the callee's three pushes and two spills.
    let mut stack = [0u64; 16];
    stack[4..7].copy_from_slice(&[0x1111, 0x2222, 0x3333]); // RDI, RSI, RBX
    stack[7] = caller_resume as u64;
    stack[13] = guest_base as u64;
    let sp = stack.as_ptr() as u64;
    let mut context: CONTEXT = unsafe { std::mem::zeroed() };
    context.Rip = callee_pc as u64;
    context.Rsp = sp;
    context.Rdi = sp + 32;
    unwind_registered_frame(&mut context)?;
    if (context.Rip, context.Rsp, context.Rdi, context.Rsi, context.Rbx) !=
        (caller_resume as u64, sp + 64, 0x1111, 0x2222, 0x3333) {
        return Err("Windows did not restore the TLS callee frame".into());
    }
    unwind_registered_frame(&mut context)?;
    if (context.Rip, context.Rsp) != (guest_base as u64, sp + 112) {
        return Err("Windows did not restore the linked caller frame".into());
    }
    Ok(())
}

fn unwind_registered_frame(ctx: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) -> Result<(), &'static str> {
    use std::ptr;
    use windows_sys::Win32::System::Diagnostics::Debug::{RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER};
    let mut image = 0;
    let mut handler = ptr::null_mut();
    let mut frame = 0;
    unsafe {
        let entry = RtlLookupFunctionEntry(ctx.Rip, &mut image, ptr::null_mut());
        if entry.is_null() { return Err("linked frame was missing from the Windows function table"); }
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, ctx.Rip, entry, ctx, &mut handler, &mut frame, ptr::null_mut());
    }
    Ok(())
}

fn verify_tls_prefix_epilogue(function: &NativeFunction, code_len: usize, return_pc: usize) -> Result<(), String> {
    use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
    // Native epilogue is LEA RSP,[RDI]; POP RDI; POP RSI; POP RBX; JMP rel32.
    let epilogue = function.entry() as usize + code_len - 11;
    let mut stack = [0u64; 16];
    let (rdi, rsi, rbx) = (0x1111, 0x2222, 0x3333);
    stack[4..8].copy_from_slice(&[rdi, rsi, rbx, return_pc as u64]);
    let sp = stack.as_ptr() as u64;
    for (offset, stack_words) in [(0, 0), (3, 4), (4, 5), (5, 6), (6, 7)] {
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Rip = (epilogue + offset) as u64;
        ctx.Rsp = sp + stack_words * 8;
        ctx.Rdi = if stack_words >= 5 { rdi } else { sp + 32 };
        ctx.Rsi = if stack_words >= 6 { rsi } else { 0 };
        ctx.Rbx = if stack_words >= 7 { rbx } else { 0 };
        unwind_registered_frame(&mut ctx)?;
        if (ctx.Rip, ctx.Rsp, ctx.Rdi, ctx.Rsi, ctx.Rbx) != (return_pc as u64, sp + 64, rdi, rsi, rbx) {
            return Err(format!("Windows did not unwind the TLS prefix epilogue at offset {offset}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hot_region_holding_a_whole_function_entry_gives_way() {
        let entries: std::collections::BTreeSet<u32> = [0x1000, 0x2010, 0x3000].into_iter().collect();
        let all = |_| true;
        assert!(yields_to_entry(&entries, 0x1000, 0x1010, all), "an entry at the start");
        assert!(yields_to_entry(&entries, 0x2000, 0x2011, all), "inside");
        assert!(!yields_to_entry(&entries, 0x2000, 0x2010, all), "at the end (exclusive)");
        assert!(yields_to_entry(&entries, 0x1001, 0x1100, all), "a region starting inside the entry's five bytes");
        assert!(yields_to_entry(&entries, 0x1004, 0x1100, all), "at +4");
        assert!(!yields_to_entry(&entries, 0x1005, 0x1100, all), "past the five bytes");
        assert!(!yields_to_entry(&Default::default(), 0x1000, 0x1010, all), "no list");
        assert!(!yields_to_entry(&entries, 0x3000, 0x3010, |rva| rva != 0x3000), "an entry preload would not patch");
        // the entries' bytes (S95): vxorps xmm0, xmm0, xmm0 then a VEX store at +4; vmovaps
        // xmm0, [rcx] first: not patchable; vxorps then vmovaps xmm1, xmm2 then ret: patchable;
        // a 5-byte first instruction: patchable
        use crate::westmere_block::entry_patchable_at_load as p;
        assert!(!p(&[0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xfc, 0x11, 0x81, 0x80, 0, 0, 0, 0xc3], 0x1000));
        assert!(!p(&[0xc5, 0xf8, 0x28, 0x01, 0xc5, 0xf8, 0x28, 0x49, 0x10, 0xc3], 0x1000));
        assert!(p(&[0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xf8, 0x28, 0xca, 0xc3], 0x1000));
        assert!(p(&[0xc5, 0xfa, 0x58, 0x44, 0x24, 0x08, 0xc3], 0x1000));
        // mov eax, ecx; movbe eax, [rcx] (traps here): not patchable; mov; ret within: not either
        assert!(!p(&[0x89, 0xc8, 0x0f, 0x38, 0xf0, 0x01, 0xc3], 0x1000));
        assert!(!p(&[0x89, 0xc8, 0xc3, 0xcc, 0xcc, 0xcc], 0x1000));
    }

    #[test]
    fn hot_regions_keep_out_of_recorded_route_spans() {
        record_route_spans("Route-Test.exe", &[0x1000..0x1020, 0x2000..0x2005]);
        // A route resuming at 0x101a inside a region: refused; a region just past it: allowed.
        assert!(route_spans_overlap("route-test.exe", 0x1010, 0x1040));
        assert!(route_spans_overlap("ROUTE-TEST.EXE", 0x1ff0, 0x2001));
        assert!(!route_spans_overlap("route-test.exe", 0x1020, 0x1080));
        assert!(!route_spans_overlap("other.exe", 0x1010, 0x1040));
    }

    #[test]
    fn jump_bytes_that_could_read_as_an_epilogue_are_flagged() {
        // RET, POPs then RET, REX-prefixed ADD RSP or JMP, a jump, REP RET.
        for tail in [&[0xc3][..], &[0x5d, 0x5b, 0xc3], &[0x41, 0x5f, 0xc3], &[0x48, 0x83, 0xc4], &[0xe9, 0x00], &[0xeb, 0x10, 0x00],
            &[0xff, 0x25, 0x00], &[0xf3, 0xc3], &[0x5e, 0x48]] {
            assert!(jump_tail_reads_as_epilogue(tail), "{tail:02x?}");
        }
        // POPs running into the INT3 fill, and ordinary bytes, are not epilogues.
        for tail in [&[0x5d][..], &[0x5b, 0x5d, 0x5e], &[0x41, 0x5d], &[0x16, 0x00], &[0x00, 0x8b, 0x10, 0x16], &[]] {
            assert!(!jump_tail_reads_as_epilogue(tail), "{tail:02x?}");
        }
    }

    #[test]
    fn leaf_lowering_rejects_256_bit_and_memory_operands() {
        assert!(lower_leaf(&[0xc5, 0xfd, 0xd4, 0xc1, 0xc3]).is_err());
        assert!(lower_leaf(&[0xc5, 0xf9, 0xd4, 0x01, 0xc3]).is_err());
        assert!(lower_leaf(&[0xc5, 0xf9, 0xd4, 0xc1, 0xc3]).is_ok());
    }
}

/// Replace the reviewed register-form BMI1/BMI2 sites of the main image (`XCL_WESTMERE_BMI_STUBS`
/// names the review, bound to the file's SHA-256) with jumps to `westmere_bmi_stub` stand-ins,
/// so these instructions no longer enter the illegal-instruction handler. Each site must match
/// the file, decode to the exact reviewed length, lie past the prologue of a version-1
/// unwind entry, and miss relocations and the loader's other rewrites; any failure leaves the
/// image untouched. Every stub region gets a function-table entry chained to the guest's, so
/// stack walks through a stub reach the guest's caller.
pub(crate) fn install_bmi_stubs(pe: &Pe<'_>, name: &str, mapped: &mut [u8]) -> Result<usize, String> {
    let Some(review) = std::env::var_os("XCL_WESTMERE_BMI_STUBS") else { return Ok(0) };
    install_bmi_review(pe, name, mapped, Path::new(&review))
}

fn install_bmi_review(pe: &Pe<'_>, name: &str, mapped: &mut [u8], review: &Path) -> Result<usize, String> {
    use crate::westmere_bmi_stub as stub;
    use windows_sys::Win32::System::Diagnostics::Debug::{RtlAddFunctionTable, IMAGE_RUNTIME_FUNCTION_ENTRY};
    let review = read_route_review(review)?;
    let hash = crate::westmere_aot::sha256(pe.data()).ok_or("could not hash BMI stub image")?;
    let digest = hash.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
    if pe.machine != 0x8664 || mapped.len() != pe.size_of_image as usize
        || !review["sha256"].as_str().is_some_and(|value| value.eq_ignore_ascii_case(&digest)) {
        return Err("BMI stub review does not match this image".into());
    }
    let rows = review["sites"].as_array().filter(|rows| !rows.is_empty() && rows.len() <= 100_000)
        .ok_or("invalid BMI stub site list")?;
    let exceptions = pe.dir(DIR_EXCEPTION);
    let table = mapped.get(exceptions.rva as usize..(exceptions.rva as usize).saturating_add(exceptions.size as usize))
        .ok_or("exception directory outside image")?;
    let functions: Vec<[u32; 3]> = table.chunks_exact(12).map(|row| {
        [0, 4, 8].map(|at| u32::from_le_bytes(row[at..at + 4].try_into().unwrap()))
    }).collect();
    if functions.windows(2).any(|pair| pair[0][1] > pair[1][0]) {
        return Err("unsorted exception directory".into());
    }
    let mut relocations: Vec<(usize, usize)> = pe.relocations().map_err(|e| e.to_string())?
        .iter().map(|reloc| (reloc.rva as usize, if reloc.kind == crate::pe::IMAGE_REL_BASED_DIR64 { 8 } else { 4 })).collect();
    relocations.sort_unstable();
    let mut sites = Vec::with_capacity(rows.len());
    let mut skipped = [0usize; 4];
    for row in rows {
        let rva = row["rva"].as_str().and_then(|value| value.strip_prefix("0x"))
            .and_then(|value| usize::from_str_radix(value, 16).ok()).ok_or("invalid BMI stub RVA")?;
        if crate::westmere_block::entry_jump_forbidden(mapped.as_ptr() as usize + rva) {
            skipped[0] += 1;
            continue;
        }
        let bytes = row["bytes"].as_str().filter(|value| value.len() % 2 == 0 && value.len() <= 30)
            .and_then(|value| (0..value.len()).step_by(2).map(|i| u8::from_str_radix(&value[i..i + 2], 16).ok()).collect::<Option<Vec<u8>>>())
            .ok_or("invalid BMI stub bytes")?;
        let Some(bmi) = stub::decode(&bytes).filter(|bmi| bmi.len == bytes.len()) else { skipped[0] += 1; continue };
        if file_span(pe, rva, bytes.len(), true) != Some(&bytes[..]) || mapped.get(rva..rva + bytes.len()) != Some(&bytes[..]) {
            skipped[1] += 1;
            continue;
        }
        let index = functions.partition_point(|entry| entry[0] as usize <= rva);
        let Some(&entry) = index.checked_sub(1).map(|i| &functions[i]).filter(|entry| rva + bytes.len() <= entry[1] as usize) else {
            skipped[2] += 1;
            continue;
        };
        let info = mapped.get(entry[2] as usize..entry[2] as usize + 4).ok_or("unwind info outside image")?;
        // Version 1 and past the prologue, where the guest's whole unwind applies. The stub
        // table shares the image base, so a chained guest entry stays valid.
        if info[0] & 7 != 1 || rva - (entry[0] as usize) < info[1] as usize {
            skipped[2] += 1;
            continue;
        }
        let first = relocations.partition_point(|&(start, _)| start + 8 <= rva);
        if relocations[first..].iter().take_while(|&&(start, _)| start < rva + bytes.len()).any(|&(start, width)| start + width > rva) {
            skipped[3] += 1;
            continue;
        }
        sites.push((rva, bmi, entry));
    }
    sites.sort_unstable_by_key(|site| site.0);
    if sites.windows(2).any(|pair| pair[0].0 + pair[0].1.len > pair[1].0) {
        return Err("overlapping BMI stub sites".into());
    }
    let overlaps = |start: usize, len: usize| {
        let i = sites.partition_point(|site| site.0 + site.1.len <= start);
        sites.get(i).is_some_and(|site| site.0 < start.saturating_add(len))
    };
    let conflicts = rewrite_conflicts(pe, name, |section| {
        let start = section.va as usize;
        mapped.get(start..start + section.mapped_size() as usize)
    }, overlaps);
    if conflicts != [0; 3] {
        return Err(format!("BMI stubs overlap loader rewrites (GS, CLZERO, bitcount): {conflicts:?}"));
    }
    if sites.is_empty() {
        return Err("no admissible BMI stub sites".into());
    }

    // Layout: stubs (16-aligned), then the function table, then unwind infos.
    let image = mapped.as_ptr() as usize;
    let mut offsets = Vec::with_capacity(sites.len());
    let mut code_end = 0usize;
    for (_, bmi, _) in &sites {
        let probe = stub::emit(bmi, 0, 0).ok_or("BMI stub emission failed")?;
        offsets.push((code_end, probe.code.len()));
        code_end = (code_end + probe.code.len()).next_multiple_of(16);
    }
    let regions = sites.len();
    let table_offset = code_end;
    let unwind_offset = table_offset + regions * 12;
    let unwind_bytes = regions * 16;
    let total = unwind_offset + unwind_bytes;
    let bytes = vec![0xccu8; total];
    // Above the image: the function table's base is the image base, so every stub RVA, the
    // chained guest entries and their own chains are positive offsets from one base.
    let mut last_error = String::from("no executable memory above the image");
    for preferred in arena_candidates(image, mapped.len(), total) {
        if preferred + total - image > i32::MAX as usize - 64 {
            break;
        }
        let mut count = 0u32;
        let published = unsafe { crate::westmere_code_cache::ExecutableBlock::publish_arena_at(&bytes, preferred, |base, target| {
            let invalid = |message: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, message.to_string());
            let relative = |address: usize| u32::try_from(address - image).map_err(|_| invalid("BMI stub RVA overflow"));
            let mut table = Vec::with_capacity(regions);
            let mut unwind_at = unwind_offset;
            for (&(rva, bmi, entry), &(offset, len)) in sites.iter().zip(&offsets) {
                let generated = stub::emit(&bmi, base + offset, image + rva + bmi.len).ok_or_else(|| invalid("BMI stub out of reach"))?;
                if generated.code.len() != len { return Err(invalid("BMI stub size changed")); }
                target[offset..offset + len].copy_from_slice(&generated.code);
                let info = stub::unwind_info(entry);
                target[unwind_at..unwind_at + info.len()].copy_from_slice(&info);
                table.push([relative(base + offset)?, relative(base + offset + len)?, relative(base + unwind_at)?]);
                unwind_at += info.len();
            }
            if table.len() != regions || unwind_at > total { return Err(invalid("BMI stub layout mismatch")); }
            for (i, row) in table.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    let at = table_offset + i * 12 + j * 4;
                    target[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
            count = table.len() as u32;
            Ok(())
        }) };
        match published {
            Ok(block) => {
                let base = block.entry() as usize;
                let entries = (base + table_offset) as *const IMAGE_RUNTIME_FUNCTION_ENTRY;
                if !unsafe { RtlAddFunctionTable(entries, count, image as u64) } {
                    return Err("Windows rejected the BMI stub function table".into());
                }
                let mut loads = Vec::new();
                for (&(rva, bmi, _), &(offset, _)) in sites.iter().zip(&offsets) {
                    if let Some(load) = stub::emit(&bmi, base + offset, image + rva + bmi.len).and_then(|generated| generated.load) {
                        loads.push((base + offset + load, image + rva));
                    }
                }
                if !loads.is_empty() {
                    loads.sort_unstable();
                    if BMI_LOADS.set(loads).is_err() {
                        return Err("BMI stub fault map installed twice".into());
                    }
                    unsafe { AddVectoredExceptionHandler(1, Some(remap_bmi_load_fault)) };
                }
                let mut forms = BTreeMap::<String, usize>::new();
                for (&(rva, bmi, _), &(offset, _)) in sites.iter().zip(&offsets) {
                    let jump = entry_jump(image + rva, base + offset)?;
                    crate::westmere_block::record_patched_original(image + rva, &mapped[rva..rva + bmi.len]);
                    let site = &mut mapped[rva..rva + bmi.len];
                    site.fill(0xcc);
                    site[..5].copy_from_slice(&jump);
                    let op = format!("{:?}", bmi.op);
                    let op = op.split('(').next().unwrap_or_default();
                    *forms.entry(format!("{op}{}{}", if bmi.wide { 64 } else { 32 }, if bmi.mem.is_some() { "m" } else { "" })).or_default() += 1;
                }
                // The stubs live as long as the process: the main image is never unloaded.
                std::mem::forget(block);
                crate::xlog_info!("Westmere BMI stubs: {} sites at {base:#x} ({total} bytes, {count} unwind entries); skipped decode/bytes/unwind/reloc {skipped:?}; forms {forms:?}", sites.len());
                return Ok(sites.len());
            }
            Err(error) => last_error = error.to_string(),
        }
    }
    Err(format!("{last_error}; above the image: {}", above_image(image, mapped.len())))
}

/// Native address of each memory-form stub's load, with its guest site.
static BMI_LOADS: std::sync::OnceLock<Vec<(usize, usize)>> = std::sync::OnceLock::new();

/// A fault at a memory-form stub's load is the guest instruction's fault: at that instruction
/// every register, RFLAGS and RSP still hold the guest's values, so moving RIP (and the
/// exception address) back to the patched site is the exact state the instruction itself would
/// have faulted with. Later handlers, and the frame-based ones after them, see that state;
/// execution continued there re-enters the stub.
unsafe extern "system" fn remap_bmi_load_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    if let Some(loads) = BMI_LOADS.get() {
        let context = &mut *(*info).ContextRecord;
        if let Ok(index) = loads.binary_search_by_key(&(context.Rip as usize), |&(load, _)| load) {
            context.Rip = loads[index].1 as u64;
            (*(*info).ExceptionRecord).ExceptionAddress = loads[index].1 as *mut core::ffi::c_void;
        }
    }
    0 // EXCEPTION_CONTINUE_SEARCH
}

/// Guest RVA ranges replaced by hot-region jumps in this process (set once by the loader).
static HOT_REGION_SPANS: std::sync::OnceLock<Vec<(usize, usize)>> = std::sync::OnceLock::new();

/// Whether `[rva, rva + len)` meets a region the loader replaced: later rewrites skip it.
pub(crate) fn hot_region_covers(rva: usize, len: usize) -> bool {
    HOT_REGION_SPANS.get().is_some_and(|spans| {
        let i = spans.partition_point(|&(_, end)| end <= rva);
        spans.get(i).is_some_and(|&(start, _)| start < rva + len)
    })
}

/// Replace the reviewed hot regions of the main image (`XCL_WESTMERE_HOT_REGIONS` names the
/// census, bound to the file's SHA-256) with jumps to native stand-ins (`westmere_hot_region`).
/// Each region must match the file, decode as its review lists it, lie inside one version-1
/// unwind entry past its prologue, and miss relocations and the GS/CLZERO rewrites; a region
/// that fails is skipped. Runs before the BMI stubs and the bitcount UD2 sites, which leave the
/// replaced ranges alone.
pub(crate) fn install_hot_regions(pe: &Pe<'_>, name: &str, mapped: &mut [u8]) -> Result<usize, String> {
    let Some(review) = std::env::var_os("XCL_WESTMERE_HOT_REGIONS") else { return Ok(0) };
    // XCL_WESTMERE_TITLE_HOT_REGIONS=0: none in the title (whole-function translation takes its
    // entries: a stub's jump keeps a function's entry from being patched, and stubs exit into the
    // guest mid-leaf); the variable above still reserves the space above the image.
    if std::env::var("XCL_WESTMERE_TITLE_HOT_REGIONS").is_ok_and(|v| v.trim() == "0") {
        crate::xlog_info!("Westmere hot regions: none in {name} (XCL_WESTMERE_TITLE_HOT_REGIONS=0)");
        return Ok(0);
    }
    let (count, spans, map) = install_hot_region_review(pe, name, mapped, Path::new(&review))?;
    crate::westmere_hot_region::install_fault_map(map)?;
    HOT_REGION_SPANS.set(spans).map_err(|_| "hot regions installed twice")?;
    Ok(count)
}

/// Hot regions of a game DLL: `XCL_WESTMERE_MODULE_HOT_REGIONS` lists census reviews (`;`
/// between paths), each bound to one file's SHA-256; the one matching this image is installed as
/// the title's are. A DLL that no review names, or whose review cannot be installed, keeps its
/// original code (every VEX instruction then traps, as before). Game DLLs XCL maps are imports
/// of the title and stay loaded, so their stubs are never freed.
pub(crate) fn install_module_hot_regions(pe: &Pe<'_>, name: &str, mapped: &mut [u8]) -> usize {
    let Some(list) = std::env::var_os("XCL_WESTMERE_MODULE_HOT_REGIONS") else { return 0 };
    let Some(hash) = crate::westmere_aot::sha256(pe.data()) else { return 0 };
    let digest = hash.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
    for review in std::env::split_paths(&list) {
        let matches = read_route_review(&review).ok()
            .is_some_and(|value| value["sha256"].as_str().is_some_and(|sha| sha.eq_ignore_ascii_case(&digest)));
        if !matches {
            continue;
        }
        let installed = install_hot_region_review(pe, name, mapped, &review)
            .and_then(|(count, _, map)| crate::westmere_hot_region::install_fault_map(map).map(|()| count).map_err(str::to_string));
        return match installed {
            Ok(count) => {
                crate::xlog_info!("Westmere hot regions: {count} regions in {name} from {}", review.display());
                count
            }
            Err(error) => {
                crate::xlog_error!("Westmere hot regions: {name} keeps its original code: {error}");
                0
            }
        };
    }
    0
}

/// In-place legacy rewrites of VEX.128 stores (`westmere_inplace`): `XCL_WESTMERE_INPLACE_STORES`
/// lists reviews (`;` between paths), each `{"sha256": <file>, "sites": ["0x…", …]}`. A site is
/// rewritten only when the bytes there still decode as an admitted store (a hot region's or BMI
/// stub's jump there does not), and no base relocation or recorded route span overlaps it. Run
/// after the hot regions and stubs of the image.
pub(crate) fn install_inplace_stores(pe: &Pe<'_>, name: &str, mapped: &mut [u8]) -> usize {
    let Some(list) = std::env::var_os("XCL_WESTMERE_INPLACE_STORES") else { return 0 };
    let Some(hash) = crate::westmere_aot::sha256(pe.data()) else { return 0 };
    let digest = hash.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
    for review in std::env::split_paths(&list) {
        let Ok(value) = read_route_review(&review) else { continue };
        if !value["sha256"].as_str().is_some_and(|sha| sha.eq_ignore_ascii_case(&digest)) {
            continue;
        }
        let Some(sites) = value["sites"].as_array() else { return 0 };
        let mut relocations: Vec<usize> = pe.relocations().map(|r| r.into_iter().filter(|r| r.kind != 0).map(|r| r.rva as usize).collect()).unwrap_or_default();
        relocations.sort_unstable();
        let (mut done, mut refused) = (0usize, 0usize);
        for site in sites.iter().filter_map(|s| s.as_str()).filter_map(|s| usize::from_str_radix(s.trim_start_matches("0x"), 16).ok()) {
            let Some(code) = mapped.get(site..site.saturating_add(16).min(mapped.len())) else { refused += 1; continue };
            let Some((len, bytes)) = crate::westmere_inplace::legacy_store(code) else { refused += 1; continue };
            let i = relocations.partition_point(|&r| r + 8 <= site);
            if relocations.get(i).is_some_and(|&r| r < site + len) || route_spans_overlap(name, site, site + len) {
                refused += 1;
                continue;
            }
            mapped[site..site + len].copy_from_slice(&bytes);
            done += 1;
        }
        crate::xlog_info!("Westmere in-place stores: {done} VEX.128 stores in {name} now legacy SSE ({refused} sites left as they were) from {}", review.display());
        return done;
    }
    0
}

/// Where lowered VEX forms in hot regions find the upper-YMM bank and their scratch area (both in
/// XCL's static TLS block).
pub(crate) fn hot_region_vex_env() -> Result<crate::westmere_vex_lower::Env, String> {
    static ENV: std::sync::OnceLock<Result<crate::westmere_vex_lower::Env, String>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        use crate::westmere_vex_lower::SCRATCH_SLOTS;
        let (index_ptr, bank) = crate::eh::selective_avx::tls_bank_location().ok_or("upper-YMM bank is outside XCL's static TLS template")?;
        let scratch = crate::westmere_hot_region::SCRATCH.try_with(|s| s.as_ptr() as usize).map_err(|e| e.to_string())?;
        let (scratch_index, scratch) = crate::tls::own_tls_location(scratch, 16 * SCRATCH_SLOTS).ok_or("VEX scratch area is outside XCL's static TLS template")?;
        if scratch_index != index_ptr {
            return Err("upper-YMM bank and VEX scratch area are in different TLS blocks".into());
        }
        let teb = crate::westmere_teb::init(index_ptr);
        Ok(crate::westmere_vex_lower::Env { tls_index_ptr: index_ptr, bank, scratch, teb })
    }).clone()
}

type HotRegionInstall = (usize, Vec<(usize, usize)>, crate::westmere_hot_region::FaultMap);

/// The caller frame Windows computes from `pc` with `function`, from a fixed synthetic stack
/// (RSP and the nonvolatile registers at known values, XMM registers zero): equal results mean
/// equal unwinds. Words 0..10: RIP, RSP and the nonvolatile GPRs; 10..30: XMM6..XMM15 (low, high).
fn hot_region_unwind(image_base: u64, pc: u64, function: *const windows_sys::Win32::System::Diagnostics::Debug::IMAGE_RUNTIME_FUNCTION_ENTRY) -> [u64; 30] {
    use windows_sys::Win32::System::Diagnostics::Debug::{RtlVirtualUnwind, CONTEXT, UNW_FLAG_NHANDLER};
    thread_local!(static STACK: Vec<u64> = (0..1u64 << 17).map(|i| 0x5a5a_0000_0000_0000 | i).collect());
    STACK.with(|stack| unsafe {
        let top = stack.as_ptr() as usize + (1 << 19);
        let mut context: CONTEXT = std::mem::zeroed();
        context.Rsp = (top - 4096) as u64;
        for register in [&mut context.Rbx, &mut context.Rbp, &mut context.Rsi, &mut context.Rdi,
            &mut context.R12, &mut context.R13, &mut context.R14, &mut context.R15] {
            *register = top as u64;
        }
        context.Rip = pc;
        let (mut data, mut frame) = (std::ptr::null_mut(), 0u64);
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, pc, function, &mut context, &mut data, &mut frame, std::ptr::null_mut());
        unwound_frame(&context)
    })
}

/// `hot_region_unwind`'s words from an unwound context.
fn unwound_frame(context: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) -> [u64; 30] {
    let mut words = [0u64; 30];
    words[..10].copy_from_slice(&[context.Rip, context.Rsp, context.Rbx, context.Rbp, context.Rsi, context.Rdi, context.R12, context.R13, context.R14, context.R15]);
    let xmm = unsafe { &context.Anonymous.FltSave.XmmRegisters };
    for k in 0..10 {
        words[10 + 2 * k] = xmm[6 + k].Low;
        words[11 + 2 * k] = xmm[6 + k].High as u64;
    }
    words
}

/// Where a stub arena of `size` bytes may go: 64 KiB-aligned starts in the free ranges above an
/// image (`image`, `len` bytes) whose end stays within rel32 reach of the image base, nearest
/// first, a few per free range (1 MiB apart). Found with VirtualQuery: the 1 GiB right above
/// the image can be taken (a run whose installs all failed there with ERROR_INVALID_ADDRESS).
pub(crate) fn arena_candidates(image: usize, len: usize, size: usize) -> Vec<usize> {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_FREE};
    let limit = image + i32::MAX as usize - 64;
    // First the space `reserve_arena_space` kept at the start.
    let reserved = take_reserved(size, image + len, limit);
    let mut ranges = Vec::new();
    let mut at = image + len;
    while at < limit {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(at as *const _, &mut info, std::mem::size_of_val(&info)) } == 0 {
            break;
        }
        let (base, end) = (info.BaseAddress as usize, info.BaseAddress as usize + info.RegionSize);
        if end <= at {
            break;
        }
        ranges.push((base, end, info.State == MEM_FREE));
        at = end;
    }
    reserved.into_iter().chain(arena_starts(&ranges, image + len, limit, size)).collect()
}

/// Address space kept free right above the main image for its stub arenas (hot regions, BMI
/// stubs: ~43 MiB for title review v27). Reserved before anything else of XCL runs: in a run
/// whose cached shader preparation ended in seconds, the whole 2 GiB within rel32 reach above
/// the image was taken by the time the image's stubs were made, and the title could not start.
static ARENA_RESERVE: std::sync::Mutex<Option<(usize, usize)>> = std::sync::Mutex::new(None);
/// 512 MiB (was 128): translated blocks and functions (`westmere_block`, 16 MiB chunks) take theirs from it
/// too; session 8 filled the 128 MiB with four chunks and found nothing else free within reach.
const ARENA_RESERVE_BYTES: usize = 512 << 20;
/// The image's own preferred range, kept with the stub space: in a run whose shader preparation
/// took minutes, something else held the image's preferred base by the time the loader mapped
/// it, the image was relocated below 4 GiB and its stubs had no room in reach. The loader frees
/// it right before mapping the image there (`release_image_space`).
static IMAGE_RESERVE: std::sync::Mutex<Option<(usize, usize)>> = std::sync::Mutex::new(None);

/// Free the image range `reserve_arena_space` kept, when it is exactly `[base, base + size)`
/// (the main image about to be mapped there); any other image leaves it as it is.
pub fn release_image_space(base: usize, size: usize) {
    use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
    let mut reserve = IMAGE_RESERVE.lock().unwrap();
    if *reserve == Some((base, size)) {
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
        *reserve = None;
    }
}

/// Whether a hot region `start..end` (RVAs) holds a whole-function entry that preload will
/// patch (`patchable`, from the entry's bytes): it gives way. (S95: regions at leaf entries
/// starting with a VEX memory access gave way, their entries stayed unpatched, and the leaves
/// trapped at every call: 31% of the frame thread.)
/// A region starting inside an entry's first five bytes counts too (S99: 475 listed entries
/// had a region's `jmp` at +1..+4, `sub rsp; vmovaps …` heads among them, and stayed unpatched).
fn yields_to_entry(entries: &std::collections::BTreeSet<u32>, start: usize, end: usize, patchable: impl Fn(usize) -> bool) -> bool {
    entries.range(start.saturating_sub(4) as u32..end as u32).any(|&rva| patchable(rva as usize))
}

/// With `XCL_WESTMERE_HOT_REGIONS` set: reserve `ARENA_RESERVE_BYTES` at the end of the image
/// `exe` names (its preferred base and size, from its PE header), for `arena_candidates`.
pub fn reserve_arena_space(exe: &Path) {
    use std::io::Read;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_RESERVE, PAGE_NOACCESS};
    if std::env::var_os("XCL_WESTMERE_HOT_REGIONS").is_none() {
        return;
    }
    let mut head = [0u8; 4096];
    let read = std::fs::File::open(exe).and_then(|mut file| file.read(&mut head));
    let Some((image, end)) = read.ok().and_then(|n| image_span(&head[..n])) else {
        crate::xlog_info!("Westmere stub space: no PE header in {} – nothing reserved", exe.display());
        return;
    };
    let kept = unsafe { VirtualAlloc(image as *const _, end - image, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    if kept == image {
        *IMAGE_RESERVE.lock().unwrap() = Some((image, end - image));
        crate::xlog_info!("Westmere image space: {image:#x}..{end:#x} reserved for the image");
    } else {
        crate::xlog_info!("Westmere image space: {image:#x} not free – nothing reserved");
    }
    let start = (end + 0xffff) & !0xffff;
    let at = unsafe { VirtualAlloc(start as *const _, ARENA_RESERVE_BYTES, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    if at == start {
        *ARENA_RESERVE.lock().unwrap() = Some((start, ARENA_RESERVE_BYTES));
        crate::xlog_info!("Westmere stub space: {} MiB reserved at {start:#x}", ARENA_RESERVE_BYTES >> 20);
    } else {
        crate::xlog_info!("Westmere stub space: {start:#x} not free – nothing reserved");
    }
}

/// Whether `addr` is in the stub space `reserve_arena_space` kept for the engine's own code.
pub(crate) fn in_stub_space(addr: usize) -> bool {
    ARENA_RESERVE.lock().ok().and_then(|r| *r).is_some_and(|(start, len)| (start..start + len).contains(&addr))
}

/// A PE32+ image's range at its preferred base (ImageBase, ImageBase + SizeOfImage), from its
/// headers.
fn image_span(head: &[u8]) -> Option<(usize, usize)> {
    let u32_at = |at: usize| head.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let pe = u32_at(0x3c)? as usize;
    if head.get(..2)? != b"MZ" || head.get(pe..pe + 4)? != b"PE\0\0" {
        return None;
    }
    let optional = pe + 24;
    if head.get(optional..optional + 2)? != [0x0b, 0x02] {
        return None;
    }
    let base = u64::from_le_bytes(head.get(optional + 24..optional + 32)?.try_into().ok()?);
    let size = u32_at(optional + 56)?;
    let end = usize::try_from(base.checked_add(u64::from(size))?).ok()?;
    Some((usize::try_from(base).ok()?, end))
}

/// The start of the reserved space for an arena of `size` bytes between `from` and `limit`,
/// released for it (the rest stays reserved for the next one), or None (left as it is: another
/// module's arena, out of its reach, never takes it).
fn take_reserved(size: usize, from: usize, limit: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS};
    let mut reserve = ARENA_RESERVE.lock().unwrap();
    let (start, len) = (*reserve)?;
    if size > len || start < from || start + size > limit {
        return None;
    }
    unsafe { VirtualFree(start as *mut _, 0, MEM_RELEASE) };
    let rest = (start + size + 0xffff) & !0xffff;
    *reserve = (rest < start + len)
        .then(|| unsafe { VirtualAlloc(rest as *const _, start + len - rest, MEM_RESERVE, PAGE_NOACCESS) } as usize)
        .filter(|&at| at == rest)
        .map(|at| (at, start + len - at));
    Some(start)
}

/// What holds the address space within rel32 reach above an image (for an arena that found no
/// room): the six largest allocations, by size, with their kind.
fn above_image(image: usize, len: usize) -> String {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_FREE};
    let limit = image + i32::MAX as usize - 64;
    let mut by_base = std::collections::BTreeMap::<usize, (usize, u32, u32)>::new();
    let (mut at, mut free) = (image + len, 0usize);
    while at < limit {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(at as *const _, &mut info, std::mem::size_of_val(&info)) } == 0 {
            break;
        }
        let end = info.BaseAddress as usize + info.RegionSize;
        if end <= at {
            break;
        }
        if info.State == MEM_FREE {
            free += end.min(limit) - at;
        } else {
            let entry = by_base.entry(info.AllocationBase as usize).or_insert((0, info.Type, info.State));
            entry.0 += end.min(limit) - at;
        }
        at = end;
    }
    let mut largest: Vec<_> = by_base.into_iter().collect();
    largest.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
    let shown: Vec<String> = largest.iter().take(6).map(|(base, (size, kind, state))| {
        format!("{base:#x} {} MiB {}{}", size >> 20, match *kind { 0x1000000 => "image", 0x40000 => "mapped", _ => "private" },
            if *state == 0x2000 { " reserved" } else { "" })
    }).collect();
    format!("{} allocations, {} MiB free; largest: {}", largest.len(), free >> 20, shown.join(", "))
}

/// `arena_candidates` on a list of (start, end, free) ranges.
fn arena_starts(ranges: &[(usize, usize, bool)], from: usize, limit: usize, size: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for &(start, end, free) in ranges {
        if !free {
            continue;
        }
        let mut at = (start.max(from) + 0xffff) & !0xffff;
        for _ in 0..4 {
            if at + size > end.min(limit) {
                break;
            }
            out.push(at);
            at += 1 << 20;
        }
        if out.len() >= 64 {
            break;
        }
    }
    out
}

/// A leaf's first byte (`begin`) follows INT3 padding or is the end of the function-table entry
/// before it (`previous`): code never runs on past a function's end, so either starts a function.
fn leaf_start_admitted(byte_before: Option<u8>, begin: usize, previous: usize) -> bool {
    byte_before == Some(0xcc) || (previous == begin && begin != 0)
}

/// A review row marked `single` outside every function-table entry: exactly one VEX item
/// spanning the region, and the next entry (`next`, its begin RVA) not inside it.
fn single_row_admitted(listed: &[(crate::westmere_hot_region::Listed, usize)], start: usize, end: usize, next: usize) -> bool {
    use crate::westmere_hot_region::Listed;
    matches!(listed, [(Listed::Vex, len)] if *len == end - start) && next >= end
}

fn install_hot_region_review(pe: &Pe<'_>, name: &str, mapped: &mut [u8], review: &Path) -> Result<HotRegionInstall, String> {
    use crate::westmere_hot_region::{self as region, Listed};
    use windows_sys::Win32::System::Diagnostics::Debug::{RtlAddFunctionTable, IMAGE_RUNTIME_FUNCTION_ENTRY, IMAGE_RUNTIME_FUNCTION_ENTRY_0};
    let review = read_route_review(review)?;
    let hash = crate::westmere_aot::sha256(pe.data()).ok_or("could not hash hot region image")?;
    let digest = hash.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
    if pe.machine != 0x8664 || mapped.len() != pe.size_of_image as usize
        || !review["sha256"].as_str().is_some_and(|value| value.eq_ignore_ascii_case(&digest)) {
        return Err("hot region review does not match this image".into());
    }
    let rows = review["regions"].as_array().filter(|rows| !rows.is_empty() && rows.len() <= 50_000)
        .ok_or("invalid hot region list")?;
    let exceptions = pe.dir(DIR_EXCEPTION);
    let table = mapped.get(exceptions.rva as usize..(exceptions.rva as usize).saturating_add(exceptions.size as usize))
        .ok_or("exception directory outside image")?;
    let functions: Vec<[u32; 3]> = table.chunks_exact(12).map(|row| {
        [0, 4, 8].map(|at| u32::from_le_bytes(row[at..at + 4].try_into().unwrap()))
    }).collect();
    if functions.windows(2).any(|pair| pair[0][1] > pair[1][0]) {
        return Err("unsorted exception directory".into());
    }
    let mut relocations: Vec<(usize, usize)> = pe.relocations().map_err(|e| e.to_string())?
        .iter().map(|reloc| (reloc.rva as usize, if reloc.kind == crate::pe::IMAGE_REL_BASED_DIR64 { 8 } else { 4 })).collect();
    relocations.sort_unstable();
    let rva_of = |value: &serde_json::Value| value.as_str().and_then(|value| value.strip_prefix("0x"))
        .and_then(|value| usize::from_str_radix(value, 16).ok());
    let image = mapped.as_ptr() as usize;
    // (start, end, items in guest addresses, guest function entry)
    let mut regions = Vec::new();
    let mut skipped = BTreeMap::<String, usize>::new();
    let mut bytes_logged = 0usize;
    // Whole-function translation's persisted entries in this image: a region holding one gives
    // way (its jump would keep the entry from being patched, and its stub would leave into the
    // guest mid-leaf where the translation runs the whole leaf).
    let entries = crate::westmere_block::listed_entries_of(image);
    for row in rows {
        let (Some(start), Some(end)) = (rva_of(&row["start"]), rva_of(&row["end"])) else { return Err("invalid hot region bounds".into()) };
        if end <= start + 4 || end - start > 4096 {
            return Err("invalid hot region bounds".into());
        }
        if crate::westmere_block::entry_jump_forbidden(image + start) {
            *skipped.entry("forbidden entry".to_string()).or_default() += 1;
            continue;
        }
        if yields_to_entry(&entries, start, end, |rva| {
            mapped.get(rva..rva + 16).is_some_and(|code| crate::westmere_block::entry_patchable_at_load(code, code.as_ptr() as usize))
        }) {
            *skipped.entry("a whole-function entry".to_string()).or_default() += 1;
            continue;
        }
        let listed = row["items"].as_array().ok_or("invalid hot region items")?.iter().map(|item| {
            // One instruction, or an epilogue (`add rsp`, up to eight pops, VZEROUPPER, RET).
            let most = if item["kind"].as_str() == Some("epilogue") { 7 + 16 + 4 } else { 15 };
            let len = item["len"].as_u64().filter(|&len| (1..=most).contains(&len)).ok_or("invalid item length")? as usize;
            let kind = match item["kind"].as_str() {
                Some("copy") => Listed::Copy { rip: item["rip"].as_u64().map(|k| k as usize) },
                Some("bitcount") => Listed::Bitcount,
                Some("bmi") => Listed::Bmi,
                Some("branch") => Listed::Branch,
                Some("vex") => Listed::Vex,
                Some("ret") => Listed::Ret,
                Some("wait") => Listed::Wait,
                Some("epilogue") => Listed::Epilogue,
                _ => return Err("invalid item kind"),
            };
            Ok((kind, len))
        }).collect::<Result<Vec<_>, &str>>()?;
        let mut skip = |why: &str| *skipped.entry(why.to_string()).or_default() += 1;
        let Some(original) = file_span(pe, start, end - start, true) else { skip("outside file"); continue };
        if mapped.get(start..end) != Some(original) {
            skip("bytes");
            // Which earlier patch changed the region (first differing byte), for the first few.
            bytes_logged += 1;
            if bytes_logged <= 12 {
                if let Some(now) = mapped.get(start..end) {
                    if let Some(k) = now.iter().zip(original).position(|(a, b)| a != b) {
                        crate::xlog_info!("Westmere hot regions: {name} region {start:#x}..{end:#x} skipped: byte at {:#x} is {:#04x}, the file's {:#04x}", start + k, now[k], original[k]);
                    }
                }
            }
            continue;
        }
        // Guest code a TLS-prefix or direct-call route runs from, resumes at or rewrote stays
        // as it is: a region there would leave the route continuing into the INT3 fill.
        if route_spans_overlap(name, start, end) {
            skip("route");
            continue;
        }
        let index = functions.partition_point(|entry| entry[0] as usize <= start);
        let entry = match index.checked_sub(1).map(|i| functions[i]).filter(|entry| start < entry[1] as usize) {
            Some(entry) if end <= entry[1] as usize => {
                let info = mapped.get(entry[2] as usize..entry[2] as usize + 4).ok_or("unwind info outside image")?;
                if info[0] & 7 != 1 {
                    skip("unwind");
                    continue;
                }
                Some(entry)
            }
            Some(_) => { skip("unwind"); continue }
            None if row["single"].as_bool() == Some(true) => {
                // One lowered VEX instruction (census `single_region`): a guest address with no
                // function-table entry unwinds as a leaf (return address at [rsp]), and so does
                // the stub, whose entry has no codes and which never moves RSP, whatever the
                // code around it is. Its interior bytes are inside the instruction, so no branch
                // reaches them; the region holds nothing else, and no entry begins inside it.
                let next = functions.get(index).map_or(usize::MAX, |entry| entry[0] as usize);
                if !single_row_admitted(&listed, start, end, next) {
                    skip("single");
                    continue;
                }
                None
            }
            None => {
                // A leaf function (census `leaf_span`): no unwind entry may touch it, it starts
                // after INT3 padding on a 16-byte boundary and its bytes are the file's.
                let leaf = (rva_of(&row["leaf"]["begin"]), rva_of(&row["leaf"]["end"]));
                let (Some(begin), Some(leaf_end)) = leaf else { skip("unwind"); continue };
                let next = functions.get(index).map_or(usize::MAX, |entry| entry[0] as usize);
                let previous = index.checked_sub(1).map_or(0, |i| functions[i][1] as usize);
                if begin % 16 != 0 || begin > start || end > leaf_end || leaf_end - begin > 4096
                    || previous > begin || next < leaf_end || !leaf_start_admitted(mapped.get(begin.wrapping_sub(1)).copied(), begin, previous)
                    || file_span(pe, begin, leaf_end - begin, true).is_none_or(|bytes| mapped.get(begin..leaf_end) != Some(bytes)) {
                    skip("leaf");
                    continue;
                }
                None
            }
        };
        let first = relocations.partition_point(|&(at, _)| at + 8 <= start);
        if relocations[first..].iter().take_while(|&&(at, _)| at < end).any(|&(at, width)| at + width > start) {
            skip("relocation");
            continue;
        }
        let items = match region::items(original, image + start, &listed) {
            Ok(items) => items,
            Err(_) => { skip("decode"); continue }
        };
        if entry.is_some() && items.iter().any(|item| item.kind == region::Kind::Ret) {
            skip("ret outside a leaf");
            continue;
        }
        // An epilogue item: Windows unwinds the stub's copied `add rsp`/pops/RET as an epilogue,
        // which is the guest function's own only when it has an unwind entry and no frame
        // register (its epilogues then start with `add rsp`).
        if items.iter().any(|item| matches!(item.kind, region::Kind::Epilogue { .. }))
            && entry.is_none_or(|entry| mapped.get(entry[2] as usize + 3).is_none_or(|&frame| frame & 0x0f != 0)) {
            skip("epilogue");
            continue;
        }
        // Interior instruction starts the census found reachable from outside: each gets a jmp
        // to the stub's point for that instruction, so its 5 bytes must fit between the
        // start's jmp, the other entries and the end.
        let entries = match row["entries"].as_array() {
            None if row["entries"].is_null() => Vec::new(),
            None => return Err("invalid hot region entries".into()),
            Some(list) => list.iter().map(|value| rva_of(value).ok_or("invalid hot region entry")).collect::<Result<Vec<_>, _>>()?,
        };
        let mut previous = start;
        if entries.iter().any(|&at| {
            let bad = at < previous + 5 || at + 5 > end || !items.iter().any(|item| item.guest == image + at);
            previous = at;
            bad
        }) {
            skip("entries");
            continue;
        }
        if entries.iter().any(|&at| crate::westmere_block::entry_jump_forbidden(image + at)) {
            skip("forbidden entry");
            continue;
        }
        // A region that starts inside the guest prologue, where only XMM saves remain
        // (`prolog_leaves_only_xmm_saves`): (the prologue's end, each item's stub point), for the
        // unwind checks after patching.
        let prolog = match entry.filter(|entry| start - (entry[0] as usize) < mapped[entry[2] as usize + 1] as usize) {
            None => None,
            Some([begin, _, unwind]) => {
                let (begin, unwind) = (begin as usize, unwind as usize);
                if !entries.is_empty() || items.iter().any(|item| matches!(item.kind, region::Kind::Epilogue { .. } | region::Kind::Ret)) {
                    skip("prologue: entries or exits");
                    continue;
                }
                let Some(guest) = mapped.get(unwind..unwind + 4 + 2 * mapped[unwind + 2] as usize) else { skip("prologue: unwind"); continue };
                let env = if items.iter().any(|item| matches!(item.kind, region::Kind::Vex(_))) { Some(hot_region_vex_env()?) } else { None };
                if !region::prolog_leaves_only_xmm_saves(guest, start - begin) {
                    skip("prologue: not only XMM saves");
                    continue;
                }
                let Some(probe) = region::emit(original, &items, image + start, image + end, env.as_ref()) else { skip("prologue: emit"); continue };
                let points = items.iter().map(|item| if item.guest == image + start { Some(0) } else {
                    probe.map.iter().find(|&&(_, guest)| guest == item.guest).map(|&(native, _)| native)
                }).collect::<Option<Vec<_>>>();
                let Some(points) = points.filter(|points| points.windows(2).all(|pair| pair[0] < pair[1])) else {
                    crate::xlog_info!("Westmere hot regions: prologue region {start:#x} has no increasing stub point per item");
                    skip("prologue: points");
                    continue
                };
                Some((begin + guest[1] as usize, points))
            }
        };
        regions.push((start, end, items, entry, entries, prolog));
    }
    regions.sort_unstable_by_key(|region| region.0);
    if regions.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err("overlapping hot regions".into());
    }
    let overlaps = |start: usize, len: usize| {
        let i = regions.partition_point(|region| region.1 <= start);
        regions.get(i).is_some_and(|region| region.0 < start.saturating_add(len))
    };
    let conflicts = rewrite_conflicts(pe, name, |section| {
        let start = section.va as usize;
        mapped.get(start..start + section.mapped_size() as usize)
    }, overlaps);
    // Bitcount UD2 sites inside a region are left alone by `patch_selective_bitcount`.
    if conflicts[..2] != [0; 2] {
        return Err(format!("hot regions overlap loader rewrites (GS, CLZERO): {conflicts:?}"));
    }
    if let Some(n) = skipped.get("a whole-function entry") {
        crate::xlog_info!("Westmere hot regions: {name}: {n} give way to whole-function entries ({} listed)", entries.len());
    }
    if regions.is_empty() {
        return Err(format!("no admissible hot regions (skipped {skipped:?})"));
    }
    let env = if regions.iter().any(|region| region.2.iter().any(|item| matches!(item.kind, region::Kind::Vex(_) | region::Kind::Epilogue { .. }))) {
        Some(hot_region_vex_env()?)
    } else {
        None
    };
    let env = env.as_ref();

    // Stub sizes and the offsets of their points do not depend on the address. Each jump into a
    // stub (the region's, an interior entry's) is listed with the guest instruction starts inside
    // its rel32 bytes (offsets 1..=4).
    struct Shape {
        len: usize,
        entries: Vec<(usize, usize)>,
        jumps: Vec<(usize, usize, Vec<usize>)>,
    }
    let mut shapes = Vec::with_capacity(regions.len());
    for (start, end, items, _, entries, _) in &regions {
        let probe = region::emit(&mapped[*start..*end], items, image + start, image + end, env)
            .ok_or_else(|| format!("hot region emission failed at {start:#x}"))?;
        let inside = |site: usize| -> Vec<usize> {
            items.iter().map(|item| item.guest.wrapping_sub(image + site)).filter(|k| (1..=4).contains(k)).collect()
        };
        let mut shape = Shape { len: probe.code.len(), entries: Vec::new(), jumps: vec![(*start, 0, inside(*start))] };
        for &at in entries {
            let point = probe.map.iter().find(|&&(_, guest)| guest == image + at).map(|&(native, _)| native)
                .ok_or_else(|| format!("hot region entry {at:#x} has no stub point"))?;
            shape.entries.push((at, point));
            shape.jumps.push((at, point, inside(at)));
        }
        shapes.push(shape);
    }
    // Layout at a block address: stubs (16-aligned), then the function table, then unwind infos.
    // Windows unwinds a guest frame from the bytes at its instruction; one starting inside a
    // jump's rel32 bytes must not read as the start of an epilogue (POPs, then RET, JMP, a REX
    // prefix for ADD/LEA RSP or JMP [mem], or REP), or the unwind check below puts the region
    // back. Such a stub moves along 16 bytes at a time (at most 128 KiB) until no start does.
    let layout = |base: usize| {
        let mut offsets = Vec::with_capacity(shapes.len());
        let mut entry_points = Vec::new();
        let mut code_end = 0usize;
        let mut moved = 0usize;
        for shape in &shapes {
            let safe = |offset: usize| shape.jumps.iter().all(|(site, point, starts)| {
                let rel = (base + offset + point).wrapping_sub(image + site + 5) as u32;
                let jump = [0xe9, rel as u8, (rel >> 8) as u8, (rel >> 16) as u8, (rel >> 24) as u8];
                starts.iter().all(|&k| !jump_tail_reads_as_epilogue(&jump[k..]))
            });
            if let Some(offset) = (0..8192).map(|n| code_end + 16 * n).find(|&offset| safe(offset)) {
                moved += usize::from(offset != code_end);
                code_end = offset;
            }
            for &(at, point) in &shape.entries {
                entry_points.push((at, code_end + point));
            }
            offsets.push((code_end, shape.len));
            code_end = (code_end + shape.len).next_multiple_of(16);
        }
        (offsets, entry_points, code_end, moved)
    };
    let count = regions.len();
    let mut last_error = String::from("no executable memory above the image");
    // The free ranges within rel32 reach above the image (the size estimated at its end: a few
    // stubs move by up to 128 KiB with the base, hence the margin).
    let estimate = layout(image + mapped.len()).2 + count * 28 + (1 << 20);
    for preferred in arena_candidates(image, mapped.len(), estimate) {
        let (offsets, entry_points, code_end, moved) = layout(preferred);
        let table_offset = code_end;
        let unwind_offset = table_offset + count * 12;
        let total = unwind_offset + count * 16;
        let bytes = vec![0xccu8; total];
        if preferred + total - image > i32::MAX as usize - 64 {
            break;
        }
        let mut map = region::FaultMap::default();
        let published = unsafe { crate::westmere_code_cache::ExecutableBlock::publish_arena_at(&bytes, preferred, |base, target| {
            let invalid = |message: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, message.to_string());
            let relative = |address: usize| u32::try_from(address - image).map_err(|_| invalid("hot region RVA overflow"));
            let mut unwind_at = unwind_offset;
            for (i, ((start, end, items, _, _, _), &(offset, len))) in regions.iter().zip(&offsets).enumerate() {
                let stub = region::emit(&mapped[*start..*end], items, base + offset, image + end, env).ok_or_else(|| invalid("hot region out of reach"))?;
                if stub.code.len() != len { return Err(invalid("hot region size changed")); }
                target[offset..offset + len].copy_from_slice(&stub.code);
                map.add(base + offset, &stub, image + start, image + end);
                map.keep_original(image + start, &mapped[*start..*end]);
                let frame = regions[i].3.and_then(|entry| mapped.get(entry[2] as usize + 3).copied()).unwrap_or(0);
                let info = region::unwind_info(regions[i].3, frame);
                target[unwind_at..unwind_at + 16].copy_from_slice(&info);
                let row = [relative(base + offset)?, relative(base + offset + len)?, relative(base + unwind_at)?];
                for (j, value) in row.iter().enumerate() {
                    let at = table_offset + i * 12 + j * 4;
                    target[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
                unwind_at += 16;
            }
            Ok(())
        }) };
        match published {
            Ok(block) => {
                let base = block.entry() as usize;
                let entries = (base + table_offset) as *const IMAGE_RUNTIME_FUNCTION_ENTRY;
                if !unsafe { RtlAddFunctionTable(entries, count as u32, image as u64) } {
                    return Err("Windows rejected the hot region function table".into());
                }
                map.finish();
                let mut kinds = BTreeMap::<&str, usize>::new();
                let mut spans = Vec::with_capacity(count);
                let saved: Vec<Vec<u8>> = regions.iter().map(|(start, end, ..)| mapped[*start..*end].to_vec()).collect();
                // A prologue region's guest instructions, unwound from the original bytes (XMM
                // restores included), to compare with the same after patching.
                let guest_function = |entry: [u32; 3]| IMAGE_RUNTIME_FUNCTION_ENTRY { BeginAddress: entry[0], EndAddress: entry[1], Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 { UnwindInfoAddress: entry[2] } };
                let before: Vec<Vec<[u64; 30]>> = regions.iter().map(|(_, _, items, guest_entry, _, prolog)| match (prolog, guest_entry) {
                    (Some(_), Some(entry)) => items.iter().map(|item| hot_region_unwind(image as u64, item.guest as u64, &guest_function(*entry))).collect(),
                    _ => Vec::new(),
                }).collect();
                for ((start, end, items, _, _, _), &(offset, _)) in regions.iter().zip(&offsets) {
                    let jump = entry_jump(image + start, base + offset)?;
                    let site = &mut mapped[*start..*end];
                    site.fill(0xcc);
                    site[..5].copy_from_slice(&jump);
                    spans.push((*start, *end));
                    for item in items {
                        *kinds.entry(match item.kind {
                            region::Kind::Copy { .. } => "copy",
                            region::Kind::Bitcount { .. } => "bitcount",
                            region::Kind::Bmi(_) => "bmi",
                            region::Kind::Branch { .. } => "branch",
                            region::Kind::Vex(_) => "vex",
                            region::Kind::Ret => "ret",
                            region::Kind::Wait { .. } => "wait",
                            region::Kind::Epilogue { .. } => "epilogue",
                        }).or_default() += 1;
                    }
                }
                // Interior entries: after the INT3 fill, a jmp to the stub's point.
                for &(at, point) in &entry_points {
                    let jump = entry_jump(image + at, base + point)?;
                    mapped[at..at + 5].copy_from_slice(&jump);
                }
                // A fault in a stub is reported at its guest instruction, and Windows unwinds the
                // guest frame from the bytes now there. A guest instruction start inside one of
                // the jmps (start + 1..5, an entry + 1..5) reads rel32 bytes, which depend on
                // where the stubs landed and could look like an epilogue. Every guest
                // instruction must unwind as the stub does; a region where one does not is put
                // back to its original bytes (its stub is then unreachable).
                let mut restored = 0usize;
                for (i, (start, end, items, guest_entry, _, prolog)) in regions.iter().enumerate() {
                    let Some([begin, finish, unwind]) = *guest_entry else { continue };
                    let function = IMAGE_RUNTIME_FUNCTION_ENTRY { BeginAddress: begin, EndAddress: finish, Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 { UnwindInfoAddress: unwind } };
                    let stub = |point: usize| hot_region_unwind(image as u64, (base + offsets[i].0 + point) as u64, unsafe { entries.add(i) });
                    let guest = |item: &region::Item| hot_region_unwind(image as u64, item.guest as u64, &function);
                    let differs = match prolog {
                        // Each guest instruction unwinds as before patching, XMM included; its stub
                        // point has its GPR frame, and past the prologue its whole frame (the
                        // chain restores XMM registers the stub may not have stored yet).
                        Some((prolog_end, points)) => items.iter().zip(points).zip(&before[i]).find(|&((item, &point), was)| {
                            let (now, at_stub) = (guest(item), stub(point));
                            now != *was || at_stub[..10] != now[..10] || (item.guest >= image + prolog_end && at_stub != now)
                        }).map(|((item, &point), _)| (item.guest, guest(item), stub(point))),
                        None => {
                            let expected = stub(0);
                            items.iter().find(|item| guest(item)[..10] != expected[..10]).map(|item| (item.guest, guest(item), expected))
                        }
                    };
                    if let Some((at, guest_frame, stub_frame)) = differs {
                        crate::xlog_info!("Westmere hot regions: region {start:#x} put back: guest unwind at {:#x} reaches {guest_frame:x?}, its stub point {stub_frame:x?}",
                            at - image);
                        mapped[*start..*end].copy_from_slice(&saved[i]);
                        spans.retain(|&(s, _)| s != *start);
                        *skipped.entry("guest unwind".into()).or_default() += 1;
                        restored += 1;
                    }
                }
                let count = count - restored;
                // The stubs live as long as the process: the main image is never unloaded.
                std::mem::forget(block);
                let prologues = regions.iter().filter(|region| region.5.is_some() && spans.contains(&(region.0, region.1))).count();
                crate::xlog_info!("Westmere hot regions: {count} regions at {base:#x} ({total} bytes, {} exact-state points, {} interior entries, {prologues} in prologues, {moved} moved off epilogue-like jump bytes); items {kinds:?}; skipped {skipped:?}", map.len(), entry_points.len());
                return Ok((count, spans, map));
            }
            Err(error) => last_error = error.to_string(),
        }
    }
    Err(format!("{last_error}; above the image: {}", above_image(image, mapped.len())))
}

/// Guest code (RVA spans) the installed TLS-prefix and direct-call routes of an image depend on:
/// prefix bodies with their first successor instruction, external successors, call sites, hot
/// stores. Hot regions keep out of them.
static ROUTE_SPANS: std::sync::Mutex<Vec<(String, std::ops::Range<usize>)>> = std::sync::Mutex::new(Vec::new());

fn record_route_spans(image: &str, spans: &[std::ops::Range<usize>]) {
    if let Ok(mut all) = ROUTE_SPANS.lock() {
        all.extend(spans.iter().map(|span| (image.to_ascii_lowercase(), span.clone())));
    }
}

fn route_spans_overlap(image: &str, start: usize, end: usize) -> bool {
    let image = image.to_ascii_lowercase();
    // A poisoned lock fails closed: no region is installed over any possible route.
    ROUTE_SPANS.lock().map_or(true, |all| all.iter().any(|(name, span)| *name == image && span.start < end && start < span.end))
}

/// Whether the bytes from a guest instruction start inside a hot-region jump to its end (the
/// region's INT3 fill follows) could read as an epilogue to Windows' unwinder: POPs, then RET,
/// JMP, REP or a REX prefix (ADD/LEA RSP, JMP [mem]). Conservative: it flags more than the
/// unwinder accepts.
fn jump_tail_reads_as_epilogue(tail: &[u8]) -> bool {
    let mut i = 0;
    loop {
        match tail.get(i..) {
            Some([0x58..=0x5f, ..]) => i += 1,
            Some([0x41, 0x58..=0x5f, ..]) => i += 2,
            _ => break,
        }
    }
    tail.get(i).is_some_and(|&b| matches!(b, 0x40..=0x4f | 0xc2 | 0xc3 | 0xe9 | 0xeb | 0xf2 | 0xf3 | 0xff))
}

/// Read-only preflight of `install_hot_regions` on the title file: the installer runs on a
/// non-executable copy of the mapped image (stubs published RX, never run; no handlers), then each
/// region is followed to its stub, the published bytes are compared with a regeneration at that
/// address, every copied instruction with the guest's, and Windows' unwinder is checked to reach
/// the same caller frame from every stub instruction as from the guest region.
pub fn verify_hot_region_placement(path: &Path, review: &Path) -> Result<(), String> {
    use crate::westmere_hot_region as region;
    use windows_sys::Win32::System::Diagnostics::Debug::{RtlLookupFunctionEntry, RtlVirtualUnwind, CONTEXT, IMAGE_RUNTIME_FUNCTION_ENTRY, UNW_FLAG_NHANDLER};
    let file = std::fs::read(path).map_err(|e| e.to_string())?;
    let pe = Pe::parse(&file, Layout::File).map_err(|e| e.to_string())?;
    let mut image = vec![0u8; pe.size_of_image as usize];
    let headers = (pe.size_of_headers as usize).min(file.len());
    image[..headers].copy_from_slice(&file[..headers]);
    for section in &pe.sections {
        let len = section.raw_size.min(section.mapped_size()) as usize;
        let (raw, rva) = (section.raw_ptr as usize, section.va as usize);
        let source = file.get(raw..raw + len).ok_or("section exceeds file")?;
        image.get_mut(rva..rva + len).ok_or("section exceeds image")?.copy_from_slice(source);
    }
    let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default().to_string();
    let (count, spans, map) = install_hot_region_review(&pe, &name, &mut image, review)?;
    let base = image.as_ptr() as usize;
    let exceptions = pe.dir(DIR_EXCEPTION);
    let functions = unsafe { std::slice::from_raw_parts((base + exceptions.rva as usize) as *const IMAGE_RUNTIME_FUNCTION_ENTRY, exceptions.size as usize / 12) };
    let mut stack: Vec<u64> = (0..8u64 << 20).map(|i| 0x5a5a_0000_0000_0000 | i).collect();
    let top = stack.as_mut_ptr() as usize + (4 << 20);
    let unwind = |image_base: u64, pc: u64, entry: *const IMAGE_RUNTIME_FUNCTION_ENTRY| unsafe {
        let mut context: CONTEXT = std::mem::zeroed();
        context.Rsp = (top - 4096) as u64;
        for register in [&mut context.Rbx, &mut context.Rbp, &mut context.Rsi, &mut context.Rdi,
            &mut context.R12, &mut context.R13, &mut context.R14, &mut context.R15] {
            *register = top as u64;
        }
        context.Rip = pc;
        let (mut data, mut frame) = (std::ptr::null_mut(), 0u64);
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, pc, entry, &mut context, &mut data, &mut frame, std::ptr::null_mut());
        unwound_frame(&context)
    };
    let gprs = |words: [u64; 30]| -> [u64; 10] { words[..10].try_into().unwrap() };
    let listed = read_route_review(review)?;
    let (mut regions, mut checks, mut copies, mut entry_checks, mut prologues) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for &(start, end) in &spans {
        let original = file_span(&pe, start, end - start, true).ok_or("region outside executable file data")?;
        let row = listed["regions"].as_array().and_then(|rows| rows.iter().find(|row| row["start"].as_str() == Some(&format!("{start:#x}"))))
            .ok_or_else(|| format!("region {start:#x} not in the review"))?;
        let entries: Vec<usize> = row["entries"].as_array().map(|list| list.iter()
            .filter_map(|value| value.as_str().and_then(|v| v.strip_prefix("0x")).and_then(|v| usize::from_str_radix(v, 16).ok())).collect())
            .unwrap_or_default();
        let jumped = |rva: usize| rva < start + 5 || entries.iter().any(|&at| at <= rva && rva < at + 5);
        if image[start] != 0xe9 || (start..end).any(|rva| !jumped(rva) && image[rva] != 0xcc)
            || entries.iter().any(|&at| image[at] != 0xe9) {
            return Err(format!("region {start:#x} is not jumps and INT3"));
        }
        let destination = |at: usize| (base + at + 5).wrapping_add_signed(i32::from_le_bytes(image[at + 1..at + 5].try_into().unwrap()) as isize);
        let target = destination(start);
        let items_listed: Vec<(region::Listed, usize)> = row["items"].as_array().ok_or("items")?.iter().map(|item| {
            let len = item["len"].as_u64().unwrap_or(0) as usize;
            (match item["kind"].as_str() {
                Some("bitcount") => region::Listed::Bitcount,
                Some("bmi") => region::Listed::Bmi,
                Some("branch") => region::Listed::Branch,
                Some("vex") => region::Listed::Vex,
                Some("ret") => region::Listed::Ret,
                Some("wait") => region::Listed::Wait,
                Some("epilogue") => region::Listed::Epilogue,
                _ => region::Listed::Copy { rip: item["rip"].as_u64().map(|k| k as usize) },
            }, len)
        }).collect();
        let items = region::items(original, base + start, &items_listed)?;
        let index = functions.partition_point(|entry| entry.BeginAddress as usize <= start).checked_sub(1);
        // A leaf region (no guest entry): Windows unwinds a leaf by popping the return address.
        let guest = index.map(|i| &functions[i]).filter(|entry| start < entry.EndAddress as usize)
            .map(|entry| entry as *const IMAGE_RUNTIME_FUNCTION_ENTRY);
        if guest.is_none() && row["leaf"].is_null() && row["single"].as_bool() != Some(true) {
            return Err(format!("region {start:#x} has no unwind entry and is not a reviewed leaf or single instruction"));
        }
        let guest_full = |pc: u64| guest.map(|entry| unwind(base as u64, pc, entry));
        let guest_unwind = |pc: u64| match guest {
            Some(entry) => gprs(unwind(base as u64, pc, entry)),
            None => {
                // Same start state as `unwind`: RSP at top-4096, nonvolatiles at top.
                let _ = pc;
                let rsp = (top - 4096) as u64;
                let mut frame = [top as u64; 10];
                frame[0] = unsafe { *(rsp as *const u64) };
                frame[1] = rsp + 8;
                frame
            }
        };
        let mut stub_base = 0u64;
        let entry = unsafe { RtlLookupFunctionEntry(target as u64, &mut stub_base, std::ptr::null_mut()) };
        if entry.is_null() {
            return Err(format!("stub {target:#x} for {start:#x} has no function entry"));
        }
        let (begin, finish) = unsafe { (stub_base as usize + (*entry).BeginAddress as usize, stub_base as usize + (*entry).EndAddress as usize) };
        let env = items.iter().any(|item| matches!(item.kind, region::Kind::Vex(_) | region::Kind::Epilogue { .. })).then(hot_region_vex_env).transpose()?;
        let generated = region::emit(original, &items, target, base + end, env.as_ref()).ok_or("stub regeneration failed")?;
        if begin != target || finish - begin != generated.code.len()
            || unsafe { std::slice::from_raw_parts(target as *const u8, finish - begin) } != &generated.code[..] {
            return Err(format!("published stub for {start:#x} differs from its generator"));
        }
        // Each interior entry jumps to the stub's first point for that guest instruction, and the
        // fault map shows that point as the same guest instruction.
        for &at in &entries {
            let point = generated.map.iter().find(|&&(_, guest)| guest == base + at).map(|&(native, _)| target + native);
            if point != Some(destination(at)) || map.guest(destination(at)) != Some(base + at) {
                return Err(format!("entry {at:#x} of region {start:#x} does not reach its stub point"));
            }
            entry_checks += 1;
        }
        for item in &items {
            if let region::Kind::Copy { rip: None } = item.kind {
                let native = map.native(item.guest).filter(|_| item.guest != base + start)
                    .or_else(|| (item.guest == base + start).then_some(target)).ok_or("copy without a map point")?;
                let guest_bytes = &original[item.guest - base - start..][..item.len];
                if unsafe { std::slice::from_raw_parts(native as *const u8, item.len) } != guest_bytes || map.guest(native) != Some(item.guest) {
                    return Err(format!("copy at {:#x} differs in the stub", item.guest - base));
                }
                copies += 1;
            }
        }
        // A region inside the guest prologue (chained, `prolog_leaves_only_xmm_saves`): every
        // guest instruction unwinds after patching as from the original bytes, XMM restores
        // included; every stub boundary has the GPR frame of the instruction whose stub code holds
        // it, and past the prologue its whole frame.
        let prolog_end = guest.and_then(|entry| unsafe {
            let size = image[(*entry).Anonymous.UnwindInfoAddress as usize + 1] as usize;
            (start - ((*entry).BeginAddress as usize) < size).then(|| (*entry).BeginAddress as usize + size)
        });
        if let Some(prolog_end) = prolog_end {
            let points = items.iter().map(|item| if item.guest == base + start { Some(0) } else {
                generated.map.iter().find(|&&(_, guest)| guest == item.guest).map(|&(native, _)| native)
            }).collect::<Option<Vec<_>>>().ok_or_else(|| format!("prologue region {start:#x}: an item has no stub point"))?;
            if points.windows(2).any(|pair| pair[0] >= pair[1]) {
                return Err(format!("prologue region {start:#x}: item points out of order"));
            }
            let patched = image[start..end].to_vec();
            image[start..end].copy_from_slice(original);
            let before: Vec<[u64; 30]> = items.iter().map(|item| guest_full(item.guest as u64).unwrap()).collect();
            image[start..end].copy_from_slice(&patched);
            for &offset in &generated.boundaries {
                let k = points.iter().rposition(|&point| point <= offset).unwrap_or(0);
                let (actual, wanted) = (unwind(stub_base, (target + offset) as u64, entry), before[k]);
                if actual[..10] != wanted[..10] || (items[k].guest >= base + prolog_end && actual != wanted) {
                    return Err(format!("unwind from stub {:#x} (prologue region {start:#x}) reaches {actual:x?}, expected {wanted:x?}", target + offset));
                }
                checks += 1;
            }
            for (item, was) in items.iter().zip(&before) {
                if guest_full(item.guest as u64) != Some(*was) {
                    return Err(format!("guest unwind at {:#x} changed by patching (prologue region {start:#x})", item.guest - base));
                }
            }
            prologues += 1;
            regions += 1;
            continue;
        }
        let expected = guest_unwind((base + start) as u64);
        // An epilogue's copied `add rsp`/pops/RET (the stub's last boundaries) unwind as the
        // instructions left to run say: from the synthetic RSP, `add rsp` (at the first only),
        // each remaining pop reads the next slot, RET the one after. At `add rsp` this must also
        // be the guest frame.
        let mut epilogue: Vec<(usize, [u64; 10])> = Vec::new();
        if let Some(item) = items.last().filter(|item| matches!(item.kind, region::Kind::Epilogue { .. })) {
            let region::Kind::Epilogue { zeroupper } = item.kind else { unreachable!() };
            let bytes = &original[item.guest - base - start..][..zeroupper];
            let (add, mut at) = match bytes[1] { 0x83 => (bytes[3] as u64, 4), _ => (u32::from_le_bytes(bytes[3..7].try_into().unwrap()) as u64, 7) };
            let mut pops = Vec::new();
            while at < bytes.len() {
                let (register, len) = if bytes[at] == 0x41 { (8 + (bytes[at + 1] & 7), 2) } else { (bytes[at] & 7, 1) };
                pops.push(register);
                at += len;
            }
            let slot = |rsp: u64| unsafe { *(rsp as *const u64) };
            let model = |skip_add: bool, from: usize| {
                let mut rsp = (top - 4096) as u64 + if skip_add { 0 } else { add };
                let mut frame = [top as u64; 10];
                for &register in &pops[from..] {
                    let index = match register { 3 => Some(2), 5 => Some(3), 6 => Some(4), 7 => Some(5), 12..=15 => Some(register as usize - 6), _ => None };
                    if let Some(index) = index {
                        frame[index] = slot(rsp);
                    }
                    rsp += 8;
                }
                frame[0] = slot(rsp);
                frame[1] = rsp + 8;
                frame
            };
            let tail = &generated.boundaries[generated.boundaries.len() - pops.len() - 2..];
            let add_model = model(false, 0);
            if add_model != expected {
                return Err(format!("epilogue of region {start:#x} does not undo the guest frame"));
            }
            epilogue.push((tail[0], add_model));
            for (k, &offset) in tail[1..].iter().enumerate() {
                epilogue.push((offset, model(true, k)));
            }
        }
        for &offset in &generated.boundaries {
            let at = target + offset;
            let actual = gprs(unwind(stub_base, at as u64, entry));
            let wanted = epilogue.iter().find(|&&(o, _)| o == offset).map_or(expected, |&(_, frame)| frame);
            if actual != wanted {
                return Err(format!("unwind from stub {at:#x} (region {start:#x}) reaches {actual:x?}, expected {wanted:x?}"));
            }
            checks += 1;
        }
        // The guest instructions of the region unwind alike, so one guest frame stands for all.
        for item in &items {
            if guest_unwind(item.guest as u64) != expected {
                return Err(format!("guest unwind differs inside region {start:#x} at {:#x}", item.guest - base));
            }
        }
        regions += 1;
    }
    for section in &pe.sections {
        let (start, len) = (section.va as usize, section.raw_size.min(section.mapped_size()) as usize);
        let original = &file[section.raw_ptr as usize..section.raw_ptr as usize + len];
        for (offset, (&now, &was)) in image[start..start + len].iter().zip(original).enumerate() {
            let rva = start + offset;
            if now != was && !spans.iter().any(|&(s, e)| s <= rva && rva < e) {
                return Err(format!("byte at {rva:#x} changed outside every hot region"));
            }
        }
    }
    if regions != count {
        return Err(format!("installer reported {count} regions, {regions} found patched"));
    }
    println!("hot region preflight: {regions} regions patched in a non-executable image surrogate, {copies} copies match the guest, {checks} stub unwind states match the guest frame, {} exact-state points, {entry_checks} interior entries reach their stub points, {prologues} prologue regions unwind as the original instruction by instruction", map.len());
    Ok(())
}

/// Read-only preflight of `install_bmi_stubs` on the title file: the real installer runs on a
/// non-executable copy of the mapped image (the stubs are published RX but never run), then
/// every patched site is followed to its stub and Windows' own unwinder is checked to reach the
/// same caller frame from each stub region as from the guest site itself.
pub fn verify_bmi_stub_placement(path: &Path, review: &Path) -> Result<(), String> {
    use windows_sys::Win32::System::Diagnostics::Debug::{RtlLookupFunctionEntry, RtlVirtualUnwind, CONTEXT, IMAGE_RUNTIME_FUNCTION_ENTRY, UNW_FLAG_NHANDLER};
    let file = std::fs::read(path).map_err(|e| e.to_string())?;
    let pe = Pe::parse(&file, Layout::File).map_err(|e| e.to_string())?;
    let mut image = vec![0u8; pe.size_of_image as usize];
    let headers = (pe.size_of_headers as usize).min(file.len());
    image[..headers].copy_from_slice(&file[..headers]);
    for section in &pe.sections {
        let len = section.raw_size.min(section.mapped_size()) as usize;
        let (raw, rva) = (section.raw_ptr as usize, section.va as usize);
        let source = file.get(raw..raw + len).ok_or("section exceeds file")?;
        image.get_mut(rva..rva + len).ok_or("section exceeds image")?.copy_from_slice(source);
    }
    let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default().to_string();
    let count = install_bmi_review(&pe, &name, &mut image, review)?;
    let base = image.as_ptr() as usize;
    let exceptions = pe.dir(DIR_EXCEPTION);
    let functions = unsafe { std::slice::from_raw_parts((base + exceptions.rva as usize) as *const IMAGE_RUNTIME_FUNCTION_ENTRY, exceptions.size as usize / 12) };
    // A fake stack: each slot holds a distinct value so a wrong frame shows as a wrong RIP/RSP.
    let mut stack: Vec<u64> = (0..8u64 << 20).map(|i| 0x5a5a_0000_0000_0000 | i).collect();
    let top = stack.as_mut_ptr() as usize + (4 << 20);
    let unwind = |image_base: u64, pc: u64, entry: *const IMAGE_RUNTIME_FUNCTION_ENTRY, rsp: u64| unsafe {
        let mut context: CONTEXT = std::mem::zeroed();
        context.Rsp = rsp;
        for register in [&mut context.Rbx, &mut context.Rbp, &mut context.Rsi, &mut context.Rdi,
            &mut context.R12, &mut context.R13, &mut context.R14, &mut context.R15] {
            *register = top as u64;
        }
        context.Rip = pc;
        let (mut data, mut frame) = (std::ptr::null_mut(), 0u64);
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, pc, entry, &mut context, &mut data, &mut frame, std::ptr::null_mut());
        [context.Rip, context.Rsp, context.Rbx, context.Rbp, context.Rsi, context.Rdi, context.R12, context.R13, context.R14, context.R15]
    };
    let (mut sites, mut checks) = (0usize, 0usize);
    let mut spans = Vec::new();
    let listed = read_route_review(review)?;
    for row in listed["sites"].as_array().ok_or("invalid BMI stub site list")? {
        let rva = row["rva"].as_str().and_then(|value| value.strip_prefix("0x"))
            .and_then(|value| usize::from_str_radix(value, 16).ok()).ok_or("invalid BMI stub RVA")?;
        {
            let original = file_span(&pe, rva, 5, true).ok_or("site outside executable file data")?;
            if image[rva] != 0xe9 || image[rva..rva + 5] == *original {
                continue; // not admitted by the installer
            }
            {
                let original = (6..=15).rev().find_map(|len| file_span(&pe, rva, len, true)).unwrap_or(original);
                let bmi = crate::westmere_bmi_stub::decode(original).ok_or_else(|| format!("patched site {rva:#x} is not a BMI form"))?;
                spans.push(rva..rva + bmi.len);
                if image[rva + 5..rva + bmi.len].iter().any(|&byte| byte != 0xcc) {
                    return Err(format!("site {rva:#x} tail is not INT3"));
                }
                let target = (base + rva + 5).wrapping_add_signed(i32::from_le_bytes(image[rva + 1..rva + 5].try_into().unwrap()) as isize);
                let resume = base + rva + bmi.len;
                let index = functions.partition_point(|entry| entry.BeginAddress as usize <= rva) - 1;
                let guest = &functions[index] as *const IMAGE_RUNTIME_FUNCTION_ENTRY;
                let mut stub_base = 0u64;
                let entry = unsafe { RtlLookupFunctionEntry(target as u64, &mut stub_base, std::ptr::null_mut()) };
                if entry.is_null() {
                    return Err(format!("stub {target:#x} for {rva:#x} has no function entry"));
                }
                let (begin, end) = unsafe { (stub_base as usize + (*entry).BeginAddress as usize, stub_base as usize + (*entry).EndAddress as usize) };
                if begin != target {
                    return Err(format!("stub entry for {rva:#x} does not start at {target:#x}"));
                }
                // Regenerate the stub at its address: the published bytes must be exactly it.
                let generated = crate::westmere_bmi_stub::emit(&bmi, target, resume).ok_or("stub regeneration failed")?;
                if end - begin != generated.code.len() || unsafe { std::slice::from_raw_parts(target as *const u8, end - begin) } != &generated.code[..] {
                    return Err(format!("published stub for {rva:#x} differs from its generator"));
                }
                let states: Vec<_> = generated.boundaries.iter().map(|&offset| (stub_base, target + offset, entry, 0usize)).collect();
                for (stub_base, at, entry, pushed) in states {
                    let rsp = (top - 4096) as u64;
                    let expected = unwind(base as u64, (base + rva) as u64, guest, rsp + pushed as u64);
                    let actual = unwind(stub_base, at as u64, entry, rsp);
                    if actual != expected {
                        return Err(format!("unwind from stub {at:#x} (site {rva:#x}, {pushed} bytes pushed) reaches {actual:x?}, the guest site {expected:x?}"));
                    }
                    checks += 1;
                }
                sites += 1;
            }
        }
    }
    // Nothing outside the patched sites changed.
    spans.sort_unstable_by_key(|span| span.start);
    for section in &pe.sections {
        let (start, len) = (section.va as usize, section.raw_size.min(section.mapped_size()) as usize);
        let original = &file[section.raw_ptr as usize..section.raw_ptr as usize + len];
        for (offset, (&now, &was)) in image[start..start + len].iter().zip(original).enumerate() {
            let rva = start + offset;
            let i = spans.partition_point(|span| span.end <= rva);
            if now != was && !spans.get(i).is_some_and(|span| span.start <= rva) {
                return Err(format!("byte at {rva:#x} changed outside every BMI site"));
            }
        }
    }
    if sites != count {
        return Err(format!("installer reported {count} sites, {sites} found patched"));
    }
    println!("BMI stub preflight: {sites} sites patched in a non-executable image surrogate, {checks} stub unwind states match the guest frame");
    Ok(())
}
