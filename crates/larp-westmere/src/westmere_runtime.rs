//! WMREG006 bounded memory and register dispatch.
use std::{collections::BTreeSet, os::windows::ffi::OsStrExt, path::Path};
use std::sync::atomic::{AtomicUsize, Ordering};
use windows_sys::Win32::System::{Diagnostics::Debug::CONTEXT,LibraryLoader::{LoadLibraryW,GetProcAddress}};
#[path = "westmere_fp_reference.rs"]
mod fp_reference;

type Run=unsafe extern "system" fn(*mut u64);
type Query=unsafe extern "system" fn()->u32;
const HEADER:usize=52;
const RECORD:usize=52;
const WORDS:usize=89;
pub type Upper=[[u64;2];16];
const CACHE_SLOTS: usize = 4096;
pub struct Registry {
    records: Vec<u8>,
    functions: Vec<Option<Run>>,
    memory: MemoryIndex,
    exact_cache: Box<[AtomicUsize]>,
}
fn le32(x:&[u8])->u32 {u32::from_le_bytes(x.try_into().expect("four bytes"))}
fn le64(x:&[u8])->u64 {u64::from_le_bytes(x.try_into().expect("eight bytes"))}
fn permutation(x:u64)->bool {let mut seen=0u32;for j in 0..16 {seen|=1u32<<((x>>(j*4))&15);}seen==0xffff}
fn slot(x:u64,j:usize)->usize {((x>>(j*4))&15) as usize}
impl Registry {
    /// Read files before guest startup. This is an explicitly opted-in local research build.
    pub fn load(dir:&Path)->Result<Self,String>{
        let data=std::fs::read(dir.join("registry.bin")).map_err(|e|e.to_string())?;
        if data.len()<HEADER || &data[..8]!=b"WMREG006" || le32(&data[8..12]) as usize!=RECORD {return Err("bad registry header".into());}
        let n=le32(&data[12..16]) as usize;let nt=le32(&data[16..20]) as usize;
        if n==0 || n>10_000_000 || nt==0 || nt>200_000 || n.checked_mul(RECORD).and_then(|v|v.checked_add(HEADER))!=Some(data.len()) {return Err("bad registry dimensions".into());}
        let mut ids=BTreeSet::new();let mut last:Option<&[u8]>=None;
        for r in data[HEADER..].chunks_exact(RECORD) {
            let len=r[16] as usize;let id=le32(&r[48..52]) as usize;
            if len==0||len>15||id>=nt||r[len..16].iter().any(|&x|x!=0)||r[17]&!7!=0 || !permutation(le64(&r[32..40])) || !permutation(le64(&r[40..48])) || last.is_some_and(|p|p>=&r[..16]) {return Err("malformed or unsorted registry".into());}
            last=Some(&r[..16]);ids.insert(id);
        }
        let path=dir.join("westmere_native.dll").canonicalize().map_err(|e|e.to_string())?;
        let wide:Vec<u16>=path.as_os_str().encode_wide().chain(Some(0)).collect();
        let mut functions=vec![None;nt];
        unsafe {
            let dll=LoadLibraryW(wide.as_ptr());if dll.is_null(){return Err("LoadLibraryW failed".into());}
            let ver:Query=std::mem::transmute(GetProcAddress(dll,b"wm_abi_version\0".as_ptr()).ok_or("missing ABI version")?);
            let words:Query=std::mem::transmute(GetProcAddress(dll,b"wm_state_words\0".as_ptr()).ok_or("missing state size")?);
            if ver()!=5||words()!=WORDS as u32{return Err("native ABI mismatch".into());}
            for id in ids {let name=format!("wm_{id:04}\0");let f:Run=std::mem::transmute(GetProcAddress(dll,name.as_ptr()).ok_or_else(||format!("missing export {id}"))?);functions[id]=Some(f);}
        }
        let mut memory=MemoryIndex::default();
        for off in (HEADER..data.len()).step_by(RECORD) { memory.add(&data[off..off+RECORD],off,&data); }
        let exact_cache = (0..CACHE_SLOTS).map(|_| AtomicUsize::new(0)).collect();
        Ok(Self { records: data, functions, memory, exact_cache })
    }
    pub fn len(&self)->usize {(self.records.len()-HEADER)/RECORD}
    pub(crate) fn review_records(&self) -> &[u8] {
        &self.records
    }

    pub(crate) fn has_register_encoding(&self, code: &[u8]) -> bool {
        matches!(code.first(), Some(0xc4 | 0xc5)) && self.lookup_exact(code).is_some_and(|row| row[17] == 0)
    }
    pub(crate) fn has_wide_store_encoding(&self, code: &[u8]) -> bool {
        let row = self.lookup_exact(code).or_else(|| self.memory.find(code, &self.records)
            .filter(|(_, _, len)| *len == code.len()).map(|(row, _, _)| row));
        row.is_some_and(|row| row[17] & 7 == 3 && row[18] == 32)
    }
    fn lookup_exact(&self,code:&[u8])->Option<&[u8]>{
        if code.is_empty()||code.len()>15{return None;}
        let mut key=[0u8;16];key[..code.len()].copy_from_slice(code);let(mut lo,mut hi)=(0,self.len());
        while lo<hi {let mid=lo+(hi-lo)/2;let r=&self.records[HEADER+mid*RECORD..HEADER+(mid+1)*RECORD];if r[..16]<key[..]{lo=mid+1;}else{hi=mid;}}
        if lo>=self.len(){return None;}let r=&self.records[HEADER+lo*RECORD..HEADER+(lo+1)*RECORD];
        if r[..16]==key[..] && r[16] as usize==code.len(){Some(r)}else{None}
    }
    // One complete encoding must match. Loop is bounded by the architectural instruction limit.
    fn lookup_prefix(&self,code:&[u8])->Option<&[u8]>{
        if code.len() < 4 {
            return self.lookup_exact(code);
        }
        let head: [u8; 4] = code.get(..4)?.try_into().ok()?;
        let hash = u32::from_le_bytes(head).wrapping_mul(0x9e37_79b1);
        let slot = &self.exact_cache[(hash >> 20) as usize];
        let cached = slot.load(Ordering::Relaxed);
        if cached != 0 {
            let row = &self.records[cached..cached + RECORD];
            if code.starts_with(&row[..row[16] as usize]) {
                return Some(row);
            }
        }
        // Cache only exact matches and recheck all instruction bytes on a hit.
        for n in 3..=code.len().min(15) {
            if let Some(row) = self.lookup_exact(&code[..n]) {
                let offset = row.as_ptr() as usize - self.records.as_ptr() as usize;
                slot.store(offset, Ordering::Relaxed);
                return Some(row);
            }
        }
        None
    }
    pub fn execute_register(&self,ctx:&mut CONTEXT,upper:&mut Upper,code:&[u8])->bool{
        self.execute(ctx,upper,code,false)
    }
    pub fn execute_live(&self,ctx:&mut CONTEXT,upper:&mut Upper,code:&[u8])->bool{
        self.execute(ctx,upper,code,true) || emulate_bmi2(ctx, code)
    }

    pub(crate) fn execute_store_batch(&self, ctx: &mut CONTEXT, upper: &mut Upper, code: &[u8]) -> usize {
        fn wide_store(code: &[u8]) -> Option<usize> {
            let ([map, _, control, opcode, _], address) = decode_vex_address(code)?;
            (map == 1 && matches!((control & 0x7f, opcode),
                (0x7c | 0x7d, 0x11) | (0x7e, 0x7f))).then_some(address.end)
        }

        if batch_blocked(ctx, code.len()) { return 0; }
        let Some(first_len) = wide_store(code) else { return 0; };
        if wide_store(&code[first_len..]).is_none() { return 0; }
        let mut rest = code;
        let mut count = 0;
        while count < 4 {
            let Some(len) = wide_store(rest) else { break; };
            let Some(next_ip) = ctx.Rip.checked_add(len as u64) else { break; };
            // Commit each store separately. A rejected instruction resumes at its
            // original guest IP with all earlier stores already visible.
            if !self.execute_live(ctx, upper, rest) { break; }
            count += 1;
            if ctx.Rip != next_ip { break; }
            rest = &rest[len..];
        }
        count
    }
    fn execute(&self,ctx:&mut CONTEXT,upper:&mut Upper,code:&[u8],allow_memory:bool)->bool{
        if ctx.EFlags & 0x100 != 0 || !matches!(code.first().copied(),Some(0xc4|0xc5)){return false;}
        // These no-operand operations affect the complete vector bank and
        // do not depend on whether the scanned corpus contains an encoding.
        if let [0xc5, control @ (0xf8 | 0xfc), 0x77, ..] = code {
            let Some(next) = ctx.Rip.checked_add(3) else { return false; };
            upper.fill([0; 2]);
            if *control == 0xfc {
                unsafe {
                    for register in &mut ctx.Anonymous.FltSave.XmmRegisters {
                        register.Low = 0;
                        register.High = 0;
                    }
                }
            }
            ctx.Rip = next;
            return true;
        }
        // The ABI 5 half conversions omit guest MXCSR semantics.
        if matches!(code, [0xc4, map, _, op, ..] if
            (map & 31 == 2 && *op == 0x13) || (map & 31 == 3 && *op == 0x1d)) {
            return f16c(ctx, upper, code, allow_memory);
        }
        if matches!(code, [0xc4, map, _, 0x96..=0x9f | 0xa6..=0xaf | 0xb6..=0xbf, ..] if map & 31 == 2) {
            return finite_fma(ctx, upper, code, allow_memory);
        }
        if matches!(code, [0xc4, map, _, 0x2c | 0x2d | 0x2e | 0x2f | 0x8c | 0x8e, ..] if map & 31 == 2) {
            return allow_memory && masked_memory(ctx, upper, code);
        }
        if matches!(code, [0xc5, _, 0xae, ..] | [0xc4, _, _, 0xae, ..]) {
            return allow_memory && mxcsr_memory(ctx, code);
        }
        if let Some(arithmetic) = Arithmetic::decode(code) {
            return arithmetic.execute(ctx, upper, allow_memory);
        }
        let (r,mem,len)=match self.lookup_prefix(code) {
            Some(r) if r[17]==0 => (r,None,r[16] as usize),
            Some(r) if allow_memory && r[17]&1!=0 && r[17]&4==0 => {
                let Some((_,a))=vex_memory(code) else{return false;};
                let len=r[16] as usize;
                if a.end>len || a.base!=r[19] || a.index!=r[20] || (a.index!=255 && a.scale!=r[21]) || a.disp!=le64(&r[24..32]) as i64{return false;}
                (r,Some(a),len)
            },
            None if allow_memory => {let Some((r,a,len))=self.memory.find(code,&self.records) else{return false;};(r,Some(a),len)},
            _=>return false,
        };
        let Some(next)=ctx.Rip.checked_add(len as u64) else{return false;};
        let Some(f)=self.functions[le32(&r[48..52]) as usize] else{return false;};
        let gp=le64(&r[32..40]);let vp=le64(&r[40..48]);let mut s=[0u64;WORDS];
        let mut g=[ctx.Rax,ctx.Rcx,ctx.Rdx,ctx.Rbx,ctx.Rsp,ctx.Rbp,ctx.Rsi,ctx.Rdi,ctx.R8,ctx.R9,ctx.R10,ctx.R11,ctx.R12,ctx.R13,ctx.R14,ctx.R15];
        unsafe {for j in 0..16 {s[j]=g[slot(gp,j)];let i=slot(vp,j);let x=&ctx.Anonymous.FltSave.XmmRegisters[i];s[16+4*j..20+4*j].copy_from_slice(&[x.Low,x.High as u64,upper[i][0],upper[i][1]]);}}
        s[80]=ctx.EFlags as u64;s[88]=next;
        let mut scratch=[0u8;32];let mut store=None;
        if let Some(a)=mem {
            let n=r[18] as usize;if !matches!(n,1|2|4|8|16|32){return false;}
            let Some(addr)=effective_address(a,&g,next) else{return false;};
            let Some(end)=addr.checked_add(n as u64) else{return false;};
            if r[17]&2!=0 {
                if addr < ctx.Rip.saturating_add(15) && end > ctx.Rip { return false; }
                store=Some((addr,n));
            } else if !read_guest(addr,&mut scratch[..n]) {return false;}
            s[81]=addr;s[82]=n as u64;s[83]=scratch.as_mut_ptr() as u64;s[88]=addr;
        }
        profile_phase(&PROFILE_SHIM_NS, || unsafe { f(s.as_mut_ptr()) });
        if s[84]!=0{return false;}
        if let Some((addr,n))=store {if !write_guest(addr,&scratch[..n]) {return false;}}
        for j in 0..16 {g[slot(gp,j)]=s[j];}
        ctx.Rax=g[0];ctx.Rcx=g[1];ctx.Rdx=g[2];ctx.Rbx=g[3];ctx.Rsp=g[4];ctx.Rbp=g[5];ctx.Rsi=g[6];ctx.Rdi=g[7];ctx.R8=g[8];ctx.R9=g[9];ctx.R10=g[10];ctx.R11=g[11];ctx.R12=g[12];ctx.R13=g[13];ctx.R14=g[14];ctx.R15=g[15];
        unsafe {for j in 0..16 {let i=slot(vp,j);let x=&mut ctx.Anonymous.FltSave.XmmRegisters[i];x.Low=s[16+4*j];x.High=s[17+4*j] as i64;upper[i]=[s[18+4*j],s[19+4*j]];}}
        ctx.EFlags=(ctx.EFlags&!0x8d5)|(s[80] as u32&0x8d5);ctx.Rip=next;true
    }
}

// Ordinary VEX memory operands; 64-bit addressing, no prefixes/segments, no masked memory.
// Match the opcode/explicit registers/immediate, independently of ModRM/SIB address encoding.
use std::collections::BTreeMap;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Address {base:u8,index:u8,scale:u8,disp:i64,end:usize}
fn vex_memory(code: &[u8]) -> Option<([u8; 5], Address)> {
    let (key, address) = decode_vex_address(code)?;
    if key[0] == 2 && matches!(key[3], 0x2c | 0x2d | 0x2e | 0x2f | 0x8c | 0x8e) {
        return None;
    }
    Some((key, address))
}
fn decode_vex_address(code:&[u8])->Option<([u8;5],Address)> {
    let (p,q,op,x,b,r,map)=match *code.first()? {
        0xc5=>{let q=*code.get(1)?; (3,q&0x7f,*code.get(2)?,0,0,(!q>>7)&1,1)},
        0xc4=>{let p=*code.get(1)?; (4,*code.get(2)?,*code.get(3)?,(!p>>6)&1,(!p>>5)&1,(!p>>7)&1,p&31)},
        _=>return None,
    };
    if !matches!(map,1|2|3) {return None;}
    let m = *code.get(p)?;
    let address = decode_memory_address(code, p, x, b)?;
    Some(([map,r,q,op,(m>>3)&7],address))
}

fn decode_memory_address(code: &[u8], p: usize, x: u8, b: u8) -> Option<Address> {
    let m = *code.get(p)?;
    let mode = m >> 6;
    let rm = m & 7;
    if mode == 3 { return None; }
    let mut end=p+1;let mut base=rm+8*b;let mut index=255;let mut scale=1;let mut dsize=match mode{1=>1,2=>4,_=>0};
    if rm==4 {let sib=*code.get(end)?;end+=1;let i=(sib>>3)&7;let v=sib&7;
        if i!=4 || x!=0 {index=i+8*x;scale=1u8<<(sib>>6);}
        base=v+8*b;if mode==0 && v==5 {base=255;dsize=4;}
    } else if mode==0 && rm==5 {base=16;dsize=4;}
    let disp=match dsize {0=>0,1=>*code.get(end)? as i8 as i64,4=>i32::from_le_bytes(code.get(end..end+4)?.try_into().ok()?) as i64,_=>return None};end+=dsize;
    Some(Address{base,index,scale,disp,end})
}

pub(crate) fn emulate_rorx(code: &[u8], registers: &mut [u64; 16], rip: u64,
    read: impl FnOnce(usize, usize) -> Option<[u8; 32]>) -> Option<usize> {
    let [0xc4, extension, control, 0xf0, modrm, ..] = code else { return None; };
    if extension & 31 != 3 || control & 0x7f != 0x7b { return None; }
    let wide = control & 0x80 != 0;
    let dst = usize::from(((modrm >> 3) & 7) | ((!extension & 0x80) >> 4));
    let (value, immediate) = if modrm >> 6 == 3 {
        let src = usize::from((modrm & 7) | ((!extension & 0x20) >> 2));
        (registers[src], 5)
    } else {
        let (_, address) = decode_vex_address(code)?;
        code.get(address.end)?;
        let next = rip.checked_add(address.end as u64 + 1)?;
        let start = usize::try_from(effective_address(address, registers, next)?).ok()?;
        let width = if wide { 8 } else { 4 };
        start.checked_add(width)?;
        let bytes = read(start, width)?;
        let mut value = [0u8; 8];
        value[..width].copy_from_slice(&bytes[..width]);
        (u64::from_le_bytes(value), address.end)
    };
    let count = u32::from(*code.get(immediate)?);
    registers[dst] = if wide { value.rotate_right(count) } else { (value as u32).rotate_right(count) as u64 };
    Some(immediate + 1)
}

#[path = "westmere_bmi.rs"]
pub(crate) mod bmi;

pub(crate) fn emulate_bmi2(ctx: &mut CONTEXT, code: &[u8]) -> bool {
    use bmi::Op;
    let Some(instruction) = bmi::decode(code) else { return false; };
    // One instruction: an execute breakpoint still fires at the next fetch (see data_breakpoints).
    if matches!(instruction.op, Op::Andn | Op::Rorx) || ctx.EFlags & 0x100 != 0 || data_breakpoints(ctx.Dr7) {
        return false;
    }
    let width = if instruction.wide { 64 } else { 32 };
    let word_mask = u64::MAX >> (64 - width);
    let registers = [&mut ctx.Rax, &mut ctx.Rcx, &mut ctx.Rdx, &mut ctx.Rbx, &mut ctx.Rsp, &mut ctx.Rbp,
        &mut ctx.Rsi, &mut ctx.Rdi, &mut ctx.R8, &mut ctx.R9, &mut ctx.R10, &mut ctx.R11,
        &mut ctx.R12, &mut ctx.R13, &mut ctx.R14, &mut ctx.R15];
    let reg = usize::from(instruction.dst);
    let v = usize::from(instruction.vex_src);
    let value = *registers[v] & word_mask;
    let mut length = 5;
    let operand = if let Some(src) = instruction.rm_register {
        *registers[usize::from(src)]
    } else {
        let Some((_, address)) = decode_vex_address(code) else { return false; };
        length = address.end;
        let Some(next) = ctx.Rip.checked_add(length as u64) else { return false; };
        let Some(addr) = effective_address(address, &registers.each_ref().map(|r| **r), next) else { return false; };
        let mut bytes = [0; 8];
        if !read_guest(addr, &mut bytes[..width / 8]) { return false; }
        u64::from_le_bytes(bytes)
    } & word_mask;
    let Some(next) = ctx.Rip.checked_add(length as u64) else { return false; };
    let count = (value as u32) & (width as u32 - 1);
    let result = match instruction.op {
        Op::Shlx => operand << count,
        Op::Sarx if width == 64 => ((operand as i64) >> count) as u64,
        Op::Sarx => ((operand as i32) >> count) as u32 as u64,
        Op::Shrx => operand >> count,
        Op::Mulx => {
            let product = u128::from(operand) * u128::from(*registers[2] & word_mask);
            *registers[v] = product as u64 & word_mask;
            (product >> width) as u64
        }
        Op::Bzhi => {
            let index = (value & 0xff) as usize;
            let carry = index >= width;
            let result = if carry { operand } else { operand & ((1u64 << index) - 1) };
            let sign = result >> (width - 1);
            ctx.EFlags = (ctx.EFlags & !0x8c1) | u32::from(carry)
                | (u32::from(result == 0) << 6) | ((sign as u32) << 7);
            result
        }
        Op::Pext | Op::Pdep => {
            let mut mask = operand;
            let mut result = 0;
            let mut packed_position = 0;
            while mask != 0 {
                let bit = mask.trailing_zeros();
                result |= if instruction.op == Op::Pext { ((value >> bit) & 1) << packed_position }
                    else { ((value >> packed_position) & 1) << bit };
                packed_position += 1;
                mask &= mask - 1;
            }
            result
        }
        _ => unreachable!(),
    };
    *registers[reg] = result & word_mask;
    ctx.Rip = next;
    true
}

pub(crate) fn emulate_movbe(ctx: &mut CONTEXT, code: &[u8]) -> bool {
    // Execution breakpoints fire at the original instruction boundary. A
    // data breakpoint could instead be missed by a kernel-mediated copy.
    let watches_data = (0..4).any(|slot| {
        (ctx.Dr7 >> (2 * slot)) & 3 != 0 && (ctx.Dr7 >> (16 + 4 * slot)) & 3 != 0
    });
    if ctx.EFlags & 0x100 != 0 || watches_data { return false; }
    let operand16 = code.first() == Some(&0x66);
    let mut opcode = usize::from(operand16);
    let rex = match code.get(opcode) {
        Some(prefix @ 0x40..=0x4f) => { opcode += 1; *prefix }
        _ => 0,
    };
    let Some([0x0f, 0x38, operation @ (0xf0 | 0xf1), modrm, ..]) = code.get(opcode..) else {
        return false;
    };
    let Some(address) = decode_memory_address(code, opcode + 3, (rex >> 1) & 1, rex & 1) else {
        return false;
    };
    let Some(next) = ctx.Rip.checked_add(address.end as u64) else { return false; };
    let width = if rex & 8 != 0 { 8 } else if operand16 { 2 } else { 4 };
    let mut gpr = [&mut ctx.Rax, &mut ctx.Rcx, &mut ctx.Rdx, &mut ctx.Rbx, &mut ctx.Rsp,
        &mut ctx.Rbp, &mut ctx.Rsi, &mut ctx.Rdi, &mut ctx.R8, &mut ctx.R9, &mut ctx.R10,
        &mut ctx.R11, &mut ctx.R12, &mut ctx.R13, &mut ctx.R14, &mut ctx.R15];
    let Some(addr) = effective_address(address, &gpr.each_ref().map(|reg| **reg), next) else { return false; };
    let Some(end) = addr.checked_add(width as u64) else { return false; };
    let reg = &mut gpr[usize::from(((modrm >> 3) & 7) | ((rex & 4) << 1))];
    if *operation == 0xf0 {
        let mut bytes = [0u8; 8];
        if !read_guest(addr, &mut bytes[8 - width..]) { return false; }
        let value = u64::from_be_bytes(bytes);
        **reg = if width == 2 { (**reg & !0xffff) | value } else { value };
    } else {
        if addr >> 12 != (end - 1) >> 12 || (addr < next && end > ctx.Rip) { return false; }
        if !write_guest(addr, &reg.to_be_bytes()[8 - width..]) { return false; }
    }
    ctx.Rip = next;
    true
}
fn mxcsr_memory(ctx: &mut CONTEXT, code: &[u8]) -> bool {
    let Some(([1, 0, 0x78, 0xae, operation @ (2 | 3)], address)) = decode_vex_address(code) else {
        return false;
    };
    let Some(next) = ctx.Rip.checked_add(address.end as u64) else { return false; };
    let gpr = [ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx, ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi,
        ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15];
    let Some(start) = effective_address(address, &gpr, next) else { return false; };
    if operation == 2 {
        let mut bytes = [0; 4];
        if !read_guest(start, &mut bytes) { return false; }
        let value = u32::from_le_bytes(bytes);
        if value & !0xffff != 0 { return false; }
        ctx.MxCsr = value;
        ctx.Anonymous.FltSave.MxCsr = value;
    } else {
        let Some(end) = start.checked_add(4) else { return false; };
        if start >> 12 != (end - 1) >> 12 || (start < next && end > ctx.Rip) { return false; }
        if !write_guest(start, &ctx.MxCsr.to_le_bytes()) { return false; }
    }
    ctx.Rip = next;
    true
}

pub(crate) fn emulate_memory_lzcnt(ctx: &mut CONTEXT, code: &[u8]) -> bool {
    emulate_memory_bitcount(ctx, code)
}

/// LZCNT/TZCNT r32/r64, m32/m64 (`F3 [REX] 0F BD|BC /r`). 16-bit forms are refused.
/// Whether DR7 enables a breakpoint on data (R/W field not 00: write, I/O or read/write).
pub(crate) fn data_breakpoints(dr7: u64) -> bool {
    (0..4).any(|i| (dr7 >> (2 * i)) & 3 != 0 && (dr7 >> (16 + 4 * i)) & 3 != 0)
}

/// Whether several instructions from `ctx.Rip` (within `len` bytes) must not be emulated at once:
/// single-stepping, a data breakpoint (an emulated access would not trigger it), or an enabled
/// execute breakpoint on a later byte of the window, which the batch would run past. An execute
/// breakpoint at `ctx.Rip` itself has fired already (it precedes the #UD there).
pub(crate) fn batch_blocked(ctx: &CONTEXT, len: usize) -> bool {
    if ctx.EFlags & 0x100 != 0 || data_breakpoints(ctx.Dr7) {
        return true;
    }
    let end = ctx.Rip.saturating_add(len as u64);
    [ctx.Dr0, ctx.Dr1, ctx.Dr2, ctx.Dr3].iter().enumerate().any(|(i, &at)| {
        (ctx.Dr7 >> (2 * i)) & 3 != 0 && at > ctx.Rip && at < end
    })
}

pub(crate) fn emulate_memory_bitcount(ctx: &mut CONTEXT, code: &[u8]) -> bool {
    let (rex, op, modrm_at) = match code {
        [0xf3, rex @ 0x40..=0x4f, 0x0f, op @ (0xbc | 0xbd), _, ..] => (*rex, *op, 4),
        [0xf3, 0x0f, op @ (0xbc | 0xbd), _, ..] => (0, *op, 3),
        _ => return false,
    };
    let modrm = code[modrm_at];
    let wide = rex & 8 != 0;
    // An emulated read would not trigger a data breakpoint, so one refuses it. An execute
    // breakpoint cannot be stepped over by one emulated instruction: it fires at the next fetch.
    if ctx.EFlags & 0x100 != 0 || data_breakpoints(ctx.Dr7) {
        crate::xlog_info!("WESTMERE_MEMORY_LZCNT rejected debug state: TF={}, enabled DR7={:#x}",
            ctx.EFlags & 0x100 != 0, ctx.Dr7 & 0xff);
        return false;
    }
    let Some(address) = decode_memory_address(code, modrm_at, (rex >> 1) & 1, rex & 1) else { return false; };
    let Some(next) = ctx.Rip.checked_add(address.end as u64) else { return false; };
    let registers = [&mut ctx.Rax, &mut ctx.Rcx, &mut ctx.Rdx, &mut ctx.Rbx, &mut ctx.Rsp,
        &mut ctx.Rbp, &mut ctx.Rsi, &mut ctx.Rdi, &mut ctx.R8, &mut ctx.R9, &mut ctx.R10,
        &mut ctx.R11, &mut ctx.R12, &mut ctx.R13, &mut ctx.R14, &mut ctx.R15];
    let Some(addr) = effective_address(address, &registers.each_ref().map(|reg| **reg), next) else { return false; };
    let mut bytes = [0; 8];
    let width = if wide { 8 } else { 4 };
    if !read_guest(addr, &mut bytes[..width]) {
        // Observe the rejected range without accessing guest data or changing protection.
        let mut region: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let queried = unsafe { VirtualQuery(addr as *const _, &mut region, std::mem::size_of_val(&region)) };
        crate::xlog_info!("WESTMERE_MEMORY_LZCNT rejected read: address={addr:#x} queried={} state={:#x} protection={:#x} type={:#x}",
            queried != 0, region.State, region.Protect, region.Type);
        return false;
    }
    let input = u64::from_le_bytes(bytes);
    let bits = if wide { 64 } else { 32 };
    let result = if op == 0xbc {
        input.trailing_zeros().min(bits)
    } else {
        input.leading_zeros() - (64 - bits)
    };
    *registers[usize::from(((modrm >> 3) & 7) | ((rex & 4) << 1))] = u64::from(result);
    ctx.EFlags = (ctx.EFlags & !0x41) | u32::from(input == 0) | (u32::from(result == 0) << 6);
    ctx.Rip = next;
    true
}

// Widening and normal-result narrowing, including quiet NaN payloads.
// Half subnormals are supported with underflow masked, away from the normal boundary.
fn round_half(truncated: u32, tail: u32, halfway: u32, negative: bool, rounding: u8) -> u32 {
    truncated + u32::from(match rounding {
        0 => tail > halfway || (tail == halfway && truncated & 1 != 0),
        1 => negative && tail != 0,
        2 => !negative && tail != 0,
        _ => false,
    })
}

fn f16c(ctx: &mut CONTEXT, upper: &mut Upper, code: &[u8], allow_memory: bool) -> bool {
    let done = f16c_convert(ctx, upper, code, allow_memory);
    if !done && allow_memory {
        // What a refused conversion saw, for the next case to support (the first 8).
        static LOGGED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
            let x = unsafe { &ctx.Anonymous.FltSave.XmmRegisters };
            let source: Vec<String> = x.iter().map(|r| format!("{:016x}{:016x}", r.High as u64, r.Low)).collect();
            let bytes: Vec<String> = code[..code.len().min(12)].iter().map(|b| format!("{b:02x}")).collect();
            crate::xlog_info!("Westmere F16C refused at {:#x}: {} MXCSR {:#06x}; XMM {}", ctx.Rip, bytes.join(" "),
                ctx.MxCsr, source.join(" "));
        }
    }
    done
}

fn f16c_convert(ctx: &mut CONTEXT, upper: &mut Upper, code: &[u8], allow_memory: bool) -> bool {
    let [0xc4, vex, control, op, modrm, ..] = code else { return false; };
    if control & 0xfb != 0x79 { return false; }
    let base = ((!vex >> 5) & 1) * 8;
    let reg = ((!vex >> 7) & 1) * 8;
    let rm = usize::from((modrm & 7) + base);
    let r = usize::from(((modrm >> 3) & 7) + reg);
    let wide = control & 4 != 0;
    let lanes = if wide { 8 } else { 4 };
    let address = if modrm >> 6 == 3 { None } else {
        if !allow_memory { return false; }
        let Some((_, address)) = decode_vex_address(code) else { return false; };
        Some(address)
    };
    let opcode_end = address.map_or(5, |address| address.end);
    let (len, source, dest, rounding) = match (vex & 31, *op) {
        (2, 0x13) => (opcode_end, rm, r, 0),
        (3, 0x1d) => {
            let Some(&imm) = code.get(opcode_end).filter(|&&imm| imm <= 7) else { return false; };
            let round = if imm & 4 != 0 { ((ctx.MxCsr >> 13) & 3) as u8 } else { imm & 3 };
            (opcode_end + 1, r, rm, round)
        }
        _ => return false,
    };
    let Some(next) = ctx.Rip.checked_add(len as u64).filter(|_| len <= 15) else { return false; };
    let memory = if let Some(address) = address {
        let gpr = [ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx, ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi,
            ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15];
        let Some(addr) = effective_address(address, &gpr, next) else { return false; };
        Some(addr)
    } else { None };
    let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
    let mut input = [xmm[source].Low, xmm[source].High as u64, upper[source][0], upper[source][1]];
    if let Some(addr) = memory.filter(|_| op == &0x13) {
        let mut bytes = [0; 16];
        if !read_guest(addr, &mut bytes[..2 * lanes]) { return false; }
        input = [le64(&bytes[..8]), le64(&bytes[8..]), 0, 0];
    }
    let mut output = [0u64; 4];
    // MXCSR status flags raised (IE 1, DE 2, OE 8, UE 0x10, PE 0x20).
    let mut flags = 0u32;
    if op == &0x13 {
        for i in 0..lanes {
            let half = ((input[i / 4] >> ((i % 4) * 16)) & 0xffff) as u32;
            let sign = (half & 0x8000) << 16;
            let exponent = (half >> 10) & 31;
            let fraction = half & 1023;
            let result = match (exponent, fraction) {
                (0, 0) => sign,
                (0, _) => {
                    let high = 31 - fraction.leading_zeros();
                    sign | ((high + 103) << 23) | ((fraction << (23 - high)) & 0x7f_ffff)
                }
                (31, 0) => sign | 0x7f80_0000,
                (31, 0x200..=0x3ff) => sign | 0x7f80_0000 | (fraction << 13),
                // A signalling NaN: quieted (payload kept), invalid.
                (31, _) => {
                    flags |= 1;
                    sign | 0x7fc0_0000 | (fraction << 13)
                }
                (1..=30, _) => sign | ((exponent + 112) << 23) | (fraction << 13),
                _ => return false,
            };
            output[i / 2] |= u64::from(result) << ((i % 2) * 32);
        }
    } else {
        for i in 0..lanes {
            let single = (input[i / 2] >> ((i % 2) * 32)) as u32;
            let sign = (single >> 16) & 0x8000;
            let exponent = (single >> 23) & 255;
            let fraction = single & 0x7f_ffff;
            let negative = sign != 0;
            // Too large for a half: infinity or the largest finite half, by the rounding.
            let overflow = |flags: &mut u32| {
                *flags |= 0x28;
                let to_infinity = match rounding { 0 => true, 1 => negative, 2 => !negative, _ => false };
                sign | if to_infinity { 0x7c00 } else { 0x7bff }
            };
            let result = match (exponent, fraction) {
                (0, 0) => sign,
                // DAZ: a denormal source is zero, with no flag.
                (0, _) if ctx.MxCsr & 0x40 != 0 => sign,
                (255, 0) => sign | 0x7c00,
                (255, 0x40_0000..=0x7f_ffff) => sign | 0x7c00 | (fraction >> 13),
                // A signalling NaN: quieted, invalid.
                (255, _) => {
                    flags |= 1;
                    sign | 0x7e00 | (fraction >> 13)
                }
                (0..=112, _) => {
                    // Below the smallest normal half: a half denormal, zero or the smallest
                    // denormal (VCVTPS2PH ignores FTZ for the half result). Value in units of
                    // the smallest half denormal (2^-24): significand >> shift.
                    // An unmasked underflow traps on any tiny result, exact or not.
                    if ctx.MxCsr & 0x800 == 0 { return false; }
                    if exponent == 0 {
                        flags |= 2;
                    }
                    let (significand, e) = if exponent == 0 { (fraction, 1) } else { (0x80_0000 | fraction, exponent) };
                    let shift = 126 - e;
                    let (magnitude, inexact) = if shift >= 25 {
                        // Below half the smallest denormal (significand < 2^24 <= 2^(shift-1)).
                        (round_half(0, 1, 2, negative, rounding), true)
                    } else {
                        let tail = significand & ((1 << shift) - 1);
                        (round_half(significand >> shift, tail, 1 << (shift - 1), negative, rounding), tail != 0)
                    };
                    // Rounded up to the smallest normal: tininess after rounding is not decided here.
                    if magnitude >= 0x400 { return false; }
                    if inexact {
                        flags |= 0x30;
                    }
                    sign | magnitude
                }
                (113..=142, fraction) => {
                    let truncated = ((exponent - 112) << 10) | (fraction >> 13);
                    let tail = fraction & 0x1fff;
                    let magnitude = round_half(truncated, tail, 0x1000, negative, rounding);
                    if magnitude >= 0x7c00 {
                        overflow(&mut flags)
                    } else {
                        if tail != 0 {
                            flags |= 0x20;
                        }
                        sign | magnitude
                    }
                }
                _ => overflow(&mut flags),
            };
            output[i / 4] |= u64::from(result) << ((i % 4) * 16);
        }
    }
    // An unmasked exception would trap on hardware: refused (the guest keeps its state).
    if (flags << 7) & !ctx.MxCsr & 0x1f80 != 0 { return false; }
    if let Some(start) = memory.filter(|_| op == &0x1d) {
        let bytes = 2 * lanes;
        let Some(end) = start.checked_add(bytes as u64) else { return false; };
        // A store over a page boundary is `write_guest`'s to make or refuse whole (run-c2e64d32:
        // `vcvtps2ph [rcx+rdx], ymm1, 3` at 0x...ff4 ended the title with #UD).
        if start < next && end > ctx.Rip { return false; }
        let mut data = [0; 16];
        data[..8].copy_from_slice(&output[0].to_le_bytes());
        data[8..].copy_from_slice(&output[1].to_le_bytes());
        if !write_guest(start, &data[..bytes]) { return false; }
    } else {
        xmm[dest].Low = output[0];
        xmm[dest].High = output[1] as i64;
        upper[dest] = [output[2], output[3]];
    }
    if flags != 0 {
        ctx.MxCsr |= flags;
        ctx.Anonymous.FltSave.MxCsr = ctx.MxCsr;
    }
    ctx.Rip = next;
    true
}

fn finite_fma(ctx: &mut CONTEXT, upper: &mut Upper, code: &[u8], allow_memory: bool) -> bool {
    let [0xc4, vex, control, opcode, modrm, ..] = code else { return false; };
    if vex & 31 != 2 || control & 3 != 1 {
        return false;
    }
    let wide = control & 4 != 0;
    let double = control & 0x80 != 0;
    let alternating = opcode & 0xf < 8;
    let scalar = !alternating && opcode & 1 != 0;
    if scalar && wide {
        return false;
    }
    let dst = usize::from(((modrm >> 3) & 7) + ((!vex >> 7) & 1) * 8);
    let left = usize::from((!control >> 3) & 15);
    let right = usize::from((modrm & 7) + ((!vex >> 5) & 1) * 8);
    let bytes_per_lane = if double { 8 } else { 4 };
    let lanes = if scalar { 1 } else { (if wide { 32 } else { 16 }) / bytes_per_lane };
    let (next, memory) = if modrm >> 6 == 3 {
        let Some(next) = ctx.Rip.checked_add(5) else { return false; };
        (next, None)
    } else {
        if !allow_memory { return false; }
        let Some((_, address)) = decode_vex_address(code) else { return false; };
        let Some(next) = ctx.Rip.checked_add(address.end as u64) else { return false; };
        let gpr = [ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx, ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi,
            ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15];
        let Some(addr) = effective_address(address, &gpr, next) else { return false; };
        let mut bytes = [0; 32];
        if !read_guest(addr, &mut bytes[..bytes_per_lane * lanes]) { return false; }
        (next, Some(std::array::from_fn(|i| le64(&bytes[8 * i..][..8]))))
    };
    let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
    let source = |i: usize| [xmm[i].Low, xmm[i].High as u64, upper[i][0], upper[i][1]];
    let (old, left, right) = (source(dst), source(left), memory.unwrap_or_else(|| source(right)));
    let mode = ((ctx.MxCsr >> 13) & 3) as u8;
    let (sign, min_normal, infinity) = if double {
        (1u64 << 63, 1u64 << 52, 0x7ff0_0000_0000_0000)
    } else {
        (1u64 << 31, 1u64 << 23, 0x7f80_0000)
    };
    let daz = ctx.MxCsr & 0x40 != 0;
    let ftz = ctx.MxCsr & 0x8000 != 0;
    let quiet_bit = min_normal >> 1;
    let is_nan = |bits: u64| bits & !sign > infinity;
    let is_denormal = |bits: u64| bits & !sign != 0 && bits & !sign < min_normal;
    let mut result = match (scalar, double) {
        (true, true) => [0, old[1], 0, 0],
        (true, false) => [old[0] & 0xffff_ffff_0000_0000, old[1], 0, 0],
        _ => [0; 4],
    };
    // MXCSR status bits raised by any lane: IE 0x01, DE 0x02, OE 0x08, UE 0x10, PE 0x20.
    let mut status = 0u32;
    for i in 0..lanes {
        let byte = i * bytes_per_lane;
        let lane = |words: [u64; 4]| (words[byte / 8] >> ((byte % 8) * 8)) & if double { u64::MAX } else { u32::MAX.into() };
        // src1 (the destination), src2 (VEX.vvvv), src3 (r/m), then in the order of the
        // operation: multiplicands, addend (132: src1*src3+src2, 213: src1*src2+src3, 231: src2*src3+src1).
        let [d, s, t] = [lane(old), lane(left), lane(right)];
        let sources = match opcode >> 4 {
            9 => [d, t, s],
            10 => [d, s, t],
            11 => [s, t, d],
            _ => return false,
        };
        let bits = if sources.into_iter().any(is_nan) {
            // The first NaN, quieted, in the order Intel SDE uses on every lane with two or
            // more NaNs (logs/bmi-calls/sde-fma-check.log): 132 src1, src3, src2;
            // 213 src2, src1, src3; 231 src2, src3, src1. Any signalling NaN is invalid.
            if sources.into_iter().any(|x| is_nan(x) && x & quiet_bit == 0) { status |= 0x01; }
            let order = if opcode >> 4 == 10 { [s, d, t] } else { sources };
            order.into_iter().find(|&x| is_nan(x)).unwrap() | quiet_bit
        } else {
            // Denormal operand (DE), unless the operation is invalid (IE takes precedence).
            let denormal = if !daz && sources.into_iter().any(is_denormal) { 0x02 } else { 0 };
            let flush = |x: u64| if daz && is_denormal(x) { x & sign } else { x };
            let [mut a, b, mut c] = sources.map(flush);
            if !alternating && opcode & 4 != 0 { a ^= sign; }
            let subtract = if alternating { i & 1 == usize::from(opcode & 1) } else { opcode & 2 != 0 };
            if subtract { c ^= sign; }
            let (am, bm, cm) = (a & !sign, b & !sign, c & !sign);
            let product_sign = (a ^ b) & sign;
            if am == infinity || bm == infinity || cm == infinity {
                let invalid_lane = (am == infinity && bm == 0) || (bm == infinity && am == 0)
                    || ((am == infinity || bm == infinity) && cm == infinity && (c & sign) != product_sign);
                if invalid_lane {
                    status |= 0x01;
                    sign | infinity | quiet_bit
                } else if am == infinity || bm == infinity {
                    status |= denormal;
                    product_sign | infinity
                } else {
                    status |= denormal;
                    c
                }
            } else {
                status |= denormal;
                let rounded = if double {
                    fp_reference::finite_fma64_with_exactness(a, b, c, mode)
                } else {
                    fp_reference::finite_fma_with_exactness(a as u32, b as u32, c as u32, mode)
                        .map(|(bits, exact)| (u64::from(bits), exact))
                };
                let Some((bits, exact)) = rounded else { return false; };
                let magnitude = bits & !sign;
                if !exact { status |= 0x20; }
                if magnitude == infinity {
                    // Infinity from finite operands is overflow (and inexact).
                    status |= 0x08;
                    bits
                } else if magnitude == infinity - 1 && !exact {
                    // Overflow clamped by directed rounding, or an ordinary rounding: not modelled.
                    return false;
                } else if magnitude == min_normal && !exact {
                    // Tininess before or after rounding is not modelled here.
                    return false;
                } else if magnitude < min_normal && magnitude != 0 || magnitude == 0 && !exact {
                    // Tiny result: underflow when inexact; FTZ flushes it to a signed zero.
                    if ctx.MxCsr & 0x800 == 0 { return false; }
                    if ftz { status |= 0x30; bits & sign } else { if !exact { status |= 0x10; } bits }
                } else {
                    bits
                }
            }
        };
        result[byte / 8] |= bits << ((byte % 8) * 8);
    }
    // An unmasked exception would trap: not modelled, so the original #UD stands.
    let masks = (ctx.MxCsr >> 7) & 0x3f;
    if status & !masks & 0x3b != 0 { return false; }
    xmm[dst].Low = result[0];
    xmm[dst].High = result[1] as i64;
    upper[dst] = [result[2], result[3]];
    if status != 0 {
        ctx.MxCsr |= status;
        ctx.Anonymous.FltSave.MxCsr = ctx.MxCsr;
    }
    ctx.Rip = next;
    true
}

// Read only active lanes and commit after every read succeeds.
fn masked_memory(ctx: &mut CONTEXT, upper: &mut Upper, code: &[u8]) -> bool {
    let Some(([2, r, vex, opcode, reg], address)) = decode_vex_address(code) else {
        return false;
    };
    if vex & 3 != 1 {
        return false;
    }
    let width = match (opcode, vex >> 7) {
        (0x2c | 0x2e | 0x8c | 0x8e, 0) => 4,
        (0x2d | 0x2f, 0) | (0x8c | 0x8e, 1) => 8,
        _ => return false,
    };
    let bytes = if vex & 4 == 0 { 16 } else { 32 };
    let Some(next) = ctx.Rip.checked_add(address.end as u64) else {
        return false;
    };
    let gpr = [ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx, ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi,
        ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15];
    let Some(base) = effective_address(address, &gpr, next) else {
        return false;
    };
    let mask = ((!vex >> 3) & 15) as usize;
    let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
    let mask_words = [xmm[mask].Low, xmm[mask].High as u64, upper[mask][0], upper[mask][1]];
    let active = |offset: usize| {
        let sign_bit = ((offset + width) * 8 - 1) % 64;
        mask_words[offset / 8] & (1 << sign_bit) != 0
    };
    let reg = (reg + 8 * r) as usize;
    if matches!(opcode, 0x2e | 0x2f | 0x8e) {
        let mut lanes = (0..bytes).step_by(width);
        let Some(first) = lanes.clone().find(|&offset| active(offset)) else {
            ctx.Rip = next;
            return true;
        };
        let last = lanes.rfind(|&offset| active(offset)).unwrap_or(first);
        let Some(start) = base.checked_add(first as u64) else { return false; };
        let Some(end) = base.checked_add((last + width) as u64) else { return false; };
        if start < next && end > ctx.Rip { return false; }
        // A single run is checked over its full span by write_guest.
        // Preflight sparse masks before the first of their separate writes.
        let sparse = (first..=last).step_by(width).any(|offset| !active(offset));
        if sparse && !ordinary_region(start, (end - start) as usize, true) { return false; }
        let words = [xmm[reg].Low, xmm[reg].High as u64, upper[reg][0], upper[reg][1]];
        let mut data = [0; 32];
        for (chunk, word) in data.chunks_exact_mut(8).zip(words) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        let mut lanes = (first..=last).step_by(width).peekable();
        while let Some(run_start) = lanes.find(|&offset| active(offset)) {
            let mut run_end = run_start + width;
            while lanes.next_if(|&offset| active(offset)).is_some() {
                run_end += width;
            }
            if !write_guest(base + run_start as u64, &data[run_start..run_end]) { return false; }
        }
        ctx.Rip = next;
        return true;
    }
    let mut result = [0u8; 32];
    let mut lanes = (0..bytes).step_by(width).peekable();
    while let Some(first) = lanes.find(|&offset| active(offset)) {
        let Some(addr) = base.checked_add(first as u64) else { return false; };
        let page = addr >> 12;
        let mut end = first + width;
        // Keep the working-set path available and leave inactive bytes unread.
        while lanes.next_if(|&offset| {
            active(offset) && base.checked_add((offset + width - 1) as u64)
                .is_some_and(|last| last >> 12 == page)
        }).is_some() {
            end += width;
        }
        if !read_guest(addr, &mut result[first..end]) { return false; }
    }
    let mut words = [0; 4];
    for (word, chunk) in words.iter_mut().zip(result.chunks_exact(8)) {
        *word = le64(chunk);
    }
    xmm[reg].Low = words[0];
    xmm[reg].High = words[1] as i64;
    upper[reg] = [words[2], words[3]];
    ctx.Rip = next;
    true
}

// Westmere SSE has the same element operations and MXCSR controls. Execute
// the two halves separately, accumulating the same sticky status, and commit
// only after the complete source has been read. Unmasked traps are deferred.
struct Arithmetic {
    form: u8,
    opcode: u8,
    immediate: Option<u8>,
    integer_width: usize,
    dest: usize,
    left: usize,
    right: usize,
    bytes: usize,
    len: usize,
    address: Option<Address>,
}
impl Arithmetic {
    fn decode(code: &[u8]) -> Option<Self> {
        let (r, b, vex, opcode, modrm) = match code {
            [0xc5, vex, opcode, modrm, ..] => ((!vex >> 7) & 1, 0, vex & 0x7f, *opcode, *modrm),
            [0xc4, map, vex, opcode, modrm, ..] if map & 31 == 1 && !matches!(opcode, 0x08..=0x0b | 0x40)
                || map & 31 == 3 && matches!(opcode, 0x08..=0x0b | 0x40) =>
                ((!map >> 7) & 1, (!map >> 5) & 1, *vex, *opcode, *modrm),
            _ => return None,
        };
        let compare = matches!(opcode, 0x2e | 0x2f);
        let rounding = matches!(opcode, 0x08..=0x0b);
        let dot = opcode == 0x40;
        if !rounding && !dot && !matches!(opcode, 0x2a | 0x2c..=0x2f | 0x51..=0x53 | 0x58..=0x5f | 0x7c | 0x7d | 0xc2 | 0xd0 | 0xe6) { return None; }
        if (rounding || dot) && (code[0] == 0xc5 || vex & 3 != 1) { return None; }
        let form = if rounding { opcode - 0x08 } else { vex & 3 };
        let horizontal = matches!(opcode, 0x7c | 0x7d | 0xd0);
        let integer = matches!(opcode, 0x2a | 0x2c | 0x2d);
        if compare && (form > 1 || vex & 0x7c != 0x78)
            || integer && form < 2
            || (opcode == 0x5a && form < 2 || opcode == 0xe6) && vex & 0x78 != 0x78
            || opcode == 0xe6 && form == 0
            || matches!(opcode, 0x2c | 0x2d) && vex & 0x78 != 0x78
            || matches!(opcode, 0x52 | 0x53) && !matches!(form, 0 | 2)
            || matches!(opcode, 0x51..=0x53) && form < 2 && vex & 0x78 != 0x78
            || rounding && form < 2 && vex & 0x78 != 0x78
            || opcode == 0x5b && (form == 3 || vex & 0x78 != 0x78)
            || horizontal && !matches!(form, 1 | 3)
            || !horizontal && !matches!(opcode, 0x5b | 0xe6) && form >= 2 && vex & 4 != 0 {
            return None;
        }
        let (address, mut len) = if modrm >> 6 == 3 {
            (None, if code[0] == 0xc5 { 4 } else { 5 })
        } else {
            let (_, address) = decode_vex_address(code)?;
            (Some(address), address.end)
        };
        let immediate = if rounding || dot || opcode == 0xc2 {
            let value = *code.get(len)?;
            let admitted = if dot { matches!(value, 0xf1 | 0xf2 | 0xf4) }
                else if rounding { value <= 15 }
                else { matches!(value, 0..=8 | 12 | 17 | 30) };
            if !admitted || len == 15 { return None; }
            len += 1;
            Some(value)
        } else { None };
        let reg = (((modrm >> 3) & 7) + r * 8) as usize;
        Some(Self {
            form, opcode, immediate, address, len,
            integer_width: if !integer { 0 } else if vex & 0x80 != 0 { 8 } else { 4 },
            dest: reg,
            left: if compare { reg } else { ((!vex >> 3) & 15) as usize },
            right: ((modrm & 7) + b * 8) as usize,
            bytes: if vex & 4 == 0 { 16 } else { 32 },
        })
    }

    fn execute(&self, ctx: &mut CONTEXT, upper: &mut Upper, allow_memory: bool) -> bool {
        let mut mxcsr = ctx.MxCsr;
        if mxcsr & 0xffff_1f80 != 0x1f80 { return false; }
        let Some(next) = ctx.Rip.checked_add(self.len as u64) else { return false; };
        let xmm = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
        let get = |i: usize| [xmm[i].Low, xmm[i].High as u64, upper[i][0], upper[i][1]];
        let mut left = get(self.left);
        let compare = matches!(self.opcode, 0x2e | 0x2f);
        let gpr = || [ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx, ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi,
            ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15];
        let widening = matches!((self.opcode, self.form), (0x5a, 0) | (0xe6, 2));
        let narrowing = matches!((self.opcode, self.form), (0x5a, 1) | (0xe6, 1 | 3));
        let mut right = if let Some(address) = self.address {
            if !allow_memory { return false; }
            let Some(addr) = effective_address(address, &gpr(), next) else { return false; };
            let mut buf = [0; 32];
            let bytes = match (self.opcode, self.form) {
                (0x2a, _) => self.integer_width,
                (0x2e | 0x2f, 0) => 4,
                (0x2e | 0x2f, 1) => 8,
                (0x0a, _) => 4,
                (0x0b, _) => 8,
                (0x2c | 0x2d | 0x51..=0x53 | 0x58..=0x5a | 0x5c..=0x5f | 0xc2, 2) => 4,
                (0x2c | 0x2d | 0x51 | 0x58..=0x5a | 0x5c..=0x5f | 0xc2, 3) => 8,
                _ if widening => self.bytes / 2,
                _ => self.bytes,
            };
            if !read_guest(addr, &mut buf[..bytes]) { return false; }
            std::array::from_fn(|i| le64(&buf[i * 8..i * 8 + 8]))
        } else if self.opcode == 0x2a { [gpr()[self.right], 0, 0, 0] } else { get(self.right) };
        if widening { right = [right[0], 0, right[1], 0]; }

        if matches!(self.opcode, 0x2c | 0x2d) {
            let mut saved = 0u32;
            let result: u64;
            macro_rules! convert {
                ($instruction:literal, $integer:literal) => {
                    unsafe {
                        core::arch::asm!(
                            "stmxcsr [{saved}]", "ldmxcsr [{guest}]", "movq xmm0, [{right}]",
                            concat!($instruction, " ", $integer, ", xmm0"),
                            "stmxcsr [{guest}]", "ldmxcsr [{saved}]",
                            saved = in(reg) &mut saved, guest = in(reg) &mut mxcsr,
                            right = in(reg) right.as_ptr(), out("rax") result,
                            out("xmm0") _, options(nostack, preserves_flags),
                        );
                    }
                };
            }
            match (self.opcode, self.form, self.integer_width) {
                (0x2c, 2, 4) => convert!("cvttss2si", "eax"), (0x2c, 2, 8) => convert!("cvttss2si", "rax"),
                (0x2c, 3, 4) => convert!("cvttsd2si", "eax"), (0x2c, 3, 8) => convert!("cvttsd2si", "rax"),
                (0x2d, 2, 4) => convert!("cvtss2si", "eax"), (0x2d, 2, 8) => convert!("cvtss2si", "rax"),
                (0x2d, 3, 4) => convert!("cvtsd2si", "eax"), (0x2d, 3, 8) => convert!("cvtsd2si", "rax"),
                _ => unreachable!(),
            }
            let registers = [&mut ctx.Rax, &mut ctx.Rcx, &mut ctx.Rdx, &mut ctx.Rbx,
                &mut ctx.Rsp, &mut ctx.Rbp, &mut ctx.Rsi, &mut ctx.Rdi, &mut ctx.R8, &mut ctx.R9,
                &mut ctx.R10, &mut ctx.R11, &mut ctx.R12, &mut ctx.R13, &mut ctx.R14, &mut ctx.R15];
            *registers[self.dest] = result;
            ctx.MxCsr = mxcsr;
            ctx.Anonymous.FltSave.MxCsr = mxcsr;
            ctx.Rip = next;
            return true;
        }

        if compare {
            let flags: u32;
            let mut saved = 0u32;
            macro_rules! compare_sse {
                ($instruction:literal) => {
                    unsafe {
                        core::arch::asm!(
                            "stmxcsr [{saved}]", "ldmxcsr [{guest}]",
                            "movq xmm0, qword ptr [{left}]", "movq xmm1, qword ptr [{right}]",
                            concat!($instruction, " xmm0, xmm1"), "lahf",
                            "stmxcsr [{guest}]", "ldmxcsr [{saved}]",
                            saved = in(reg) &mut saved, guest = in(reg) &mut mxcsr,
                            left = in(reg) left.as_ptr(), right = in(reg) right.as_ptr(),
                            out("eax") flags, out("xmm0") _, out("xmm1") _, options(nostack),
                        );
                    }
                };
            }
            match (self.opcode, self.form) {
                (0x2e, 0) => compare_sse!("ucomiss"), (0x2f, 0) => compare_sse!("comiss"),
                (0x2e, 1) => compare_sse!("ucomisd"), (0x2f, 1) => compare_sse!("comisd"),
                _ => unreachable!(),
            }
            ctx.EFlags = (ctx.EFlags & !0x8d5) | ((flags >> 8) & 0x45);
            ctx.MxCsr = mxcsr;
            ctx.Anonymous.FltSave.MxCsr = mxcsr;
            ctx.Rip = next;
            return true;
        }

        if self.integer_width != 0 {
            let mut saved = 0u32;
            macro_rules! convert {
                ($instruction:literal, $integer:literal) => {
                    unsafe {
                        core::arch::asm!(
                            "stmxcsr [{saved}]", "ldmxcsr [{guest}]", "movups xmm0, [{left}]",
                            concat!($instruction, " xmm0, ", $integer),
                            "movups [{left}], xmm0", "stmxcsr [{guest}]", "ldmxcsr [{saved}]",
                            saved = in(reg) &mut saved, guest = in(reg) &mut mxcsr,
                            left = in(reg) left.as_mut_ptr(), in("rax") right[0],
                            out("xmm0") _, options(nostack, preserves_flags),
                        );
                    }
                };
            }
            match (self.form, self.integer_width) {
                (2, 4) => convert!("cvtsi2ss", "eax"), (2, 8) => convert!("cvtsi2ss", "rax"),
                (3, 4) => convert!("cvtsi2sd", "eax"), (3, 8) => convert!("cvtsi2sd", "rax"),
                _ => unreachable!(),
            }
        } else { for i in (0..self.bytes / 8).step_by(2) {
            let mut predicate = self.immediate;
            let mut replace = [0u64; 2];
            let mut set = [0u64; 2];
            let mut lane_input = [right[i], right[i + 1]];
            if self.opcode == 0xc2 && matches!(predicate, Some(8 | 12 | 17 | 30)) {
                let mode = predicate.unwrap();
                let double = self.form & 1 != 0;
                let bits = if double { 64 } else { 32 };
                let lane_mask = if double { u64::MAX } else { u64::from(u32::MAX) };
                let (sign, infinity, quiet) = if double {
                    (1 << 63, 0x7ff0_0000_0000_0000, 1 << 51)
                } else { (1 << 31, 0x7f80_0000, 1 << 22) };
                let lanes = if self.form >= 2 { 1 } else { 128 / bits };
                for lane in 0..lanes {
                    let word = lane * bits / 64;
                    let shift = lane * bits % 64;
                    let a = (left[i + word] >> shift) & lane_mask;
                    let b = (lane_input[word] >> shift) & lane_mask;
                    let unordered = (a & !sign) > infinity || (b & !sign) > infinity;
                    if unordered {
                        let denormal = |x| x & !sign != 0 && x & !sign < quiet * 2;
                        if mxcsr & 0x40 == 0 && (denormal(a) || denormal(b)) { return false; }
                        if [a, b].into_iter().any(|x| x & !sign > infinity && x & quiet == 0) { mxcsr |= 1; }
                        replace[word] |= lane_mask << shift;
                        if mode == 8 { set[word] |= lane_mask << shift; }
                        left[i + word] &= !(lane_mask << shift);
                        lane_input[word] &= !(lane_mask << shift);
                    } else if mode == 30 {
                        left[i + word] = (left[i + word] & !(lane_mask << shift)) | (b << shift);
                        lane_input[word] = (lane_input[word] & !(lane_mask << shift)) | (a << shift);
                    }
                }
                predicate = Some(match mode { 8 => 0, 12 => 4, _ => 1 });
            }
            // Force the legacy SSE encodings and keep the entire MXCSR
            // save/restore interval inside one assembly block.
            macro_rules! run {
                ($instruction:literal $(, $predicate:literal)?) => {{
                    let mut saved = 0u32;
                    unsafe {
                        core::arch::asm!(
                            "stmxcsr [{saved}]",
                            "ldmxcsr [{guest}]",
                            "movups xmm0, [{left}]",
                            "movups xmm1, [{right}]",
                            concat!($instruction, " xmm0, xmm1" $(, ", ", stringify!($predicate))?),
                            "movups [{left}], xmm0",
                            "stmxcsr [{guest}]",
                            "ldmxcsr [{saved}]",
                            saved = in(reg) &mut saved,
                            guest = in(reg) &mut mxcsr,
                            left = in(reg) left[i..].as_mut_ptr(),
                            right = in(reg) lane_input.as_ptr(),
                            out("xmm0") _, out("xmm1") _,
                            options(nostack, preserves_flags),
                        );
                    }
                }};
            }
            macro_rules! compare_mask {
                ($instruction:literal) => {
                    match predicate {
                        Some(0) => run!($instruction, 0), Some(1) => run!($instruction, 1),
                        Some(2) => run!($instruction, 2), Some(3) => run!($instruction, 3),
                        Some(4) => run!($instruction, 4), Some(5) => run!($instruction, 5),
                        Some(6) => run!($instruction, 6), Some(7) => run!($instruction, 7),
                        _ => unreachable!(),
                    }
                };
            }
            macro_rules! rounding {
                ($instruction:literal) => {
                    match self.immediate {
                        Some(0) => run!($instruction, 0), Some(1) => run!($instruction, 1),
                        Some(2) => run!($instruction, 2), Some(3) => run!($instruction, 3),
                        Some(4..=7) => run!($instruction, 4),
                        Some(8) => run!($instruction, 8), Some(9) => run!($instruction, 9),
                        Some(10) => run!($instruction, 10), Some(11) => run!($instruction, 11),
                        Some(12..=15) => run!($instruction, 12),
                        _ => unreachable!(),
                    }
                };
            }
            match (self.opcode, self.form) {
                (0xc2, 0) => compare_mask!("cmpps"), (0xc2, 1) => compare_mask!("cmppd"),
                (0xc2, 2) => compare_mask!("cmpss"), (0xc2, 3) => compare_mask!("cmpsd"),
                (0x08, 0) => rounding!("roundps"), (0x09, 1) => rounding!("roundpd"),
                (0x0a, 2) => rounding!("roundss"), (0x0b, 3) => rounding!("roundsd"),
                (0x40, 1) => match self.immediate {
                    Some(0xf1) => run!("dpps", 241), Some(0xf2) => run!("dpps", 242), Some(0xf4) => run!("dpps", 244),
                    _ => unreachable!(),
                },
                (0x51, 0) => run!("sqrtps"), (0x51, 1) => run!("sqrtpd"),
                (0x51, 2) => run!("sqrtss"), (0x51, 3) => run!("sqrtsd"),
                (0x52, 0) => run!("rsqrtps"), (0x52, 2) => run!("rsqrtss"),
                (0x53, 0) => run!("rcpps"), (0x53, 2) => run!("rcpss"),
                (0x58, 0) => run!("addps"), (0x58, 1) => run!("addpd"),
                (0x58, 2) => run!("addss"), (0x58, 3) => run!("addsd"),
                (0x59, 0) => run!("mulps"), (0x59, 1) => run!("mulpd"),
                (0x59, 2) => run!("mulss"), (0x59, 3) => run!("mulsd"),
                (0x5a, 0) => run!("cvtps2pd"), (0x5a, 1) => run!("cvtpd2ps"),
                (0x5a, 2) => run!("cvtss2sd"), (0x5a, 3) => run!("cvtsd2ss"),
                (0xe6, 1) => run!("cvttpd2dq"), (0xe6, 2) => run!("cvtdq2pd"), (0xe6, 3) => run!("cvtpd2dq"),
                (0x5b, 0) => run!("cvtdq2ps"), (0x5b, 1) => run!("cvtps2dq"), (0x5b, 2) => run!("cvttps2dq"),
                (0x5c, 0) => run!("subps"), (0x5c, 1) => run!("subpd"),
                (0x5c, 2) => run!("subss"), (0x5c, 3) => run!("subsd"),
                (0x5d, 0) => run!("minps"), (0x5d, 1) => run!("minpd"),
                (0x5d, 2) => run!("minss"), (0x5d, 3) => run!("minsd"),
                (0x5e, 0) => run!("divps"), (0x5e, 1) => run!("divpd"),
                (0x5e, 2) => run!("divss"), (0x5e, 3) => run!("divsd"),
                (0x5f, 0) => run!("maxps"), (0x5f, 1) => run!("maxpd"),
                (0x5f, 2) => run!("maxss"), (0x5f, 3) => run!("maxsd"),
                (0x7c, 1) => run!("haddpd"), (0x7c, 3) => run!("haddps"),
                (0x7d, 1) => run!("hsubpd"), (0x7d, 3) => run!("hsubps"),
                (0xd0, 1) => run!("addsubpd"), (0xd0, 3) => run!("addsubps"),
                _ => unreachable!(),
            }
            for word in 0..2 {
                left[i + word] = (left[i + word] & !replace[word]) | set[word];
            }
        } }
        xmm[self.dest].Low = left[0];
        xmm[self.dest].High = if narrowing { if self.bytes == 32 { left[2] as i64 } else { 0 } } else { left[1] as i64 };
        upper[self.dest] = if self.bytes == 32 && !narrowing { [left[2], left[3]] } else { [0; 2] };
        ctx.MxCsr = mxcsr;
        ctx.Anonymous.FltSave.MxCsr = mxcsr;
        ctx.Rip = next;
        true
    }
}

// Only observed, unambiguous templates. The immediate is not normalized away.
#[derive(Default)]
struct MemoryIndex {rows:BTreeMap<[u8;7],Option<usize>>}
impl MemoryIndex {
    fn add(&mut self, r:&[u8], off:usize, records:&[u8]) {
        if r[17]&1==0 || r[17]&4!=0 {return;}
        let len=r[16] as usize;let Some((k,a))=vex_memory(&r[..len]) else{return;};
        if a.end>len || len-a.end>1 || a.base!=r[19] || a.index!=r[20] || (a.index!=255 && a.scale!=r[21]) || a.disp!=le64(&r[24..32]) as i64{return;}
        let mut key=[0u8;7];key[..5].copy_from_slice(&k);key[5]=(len-a.end) as u8;if a.end<len{key[6]=r[a.end];}
        match self.rows.entry(key) {
            std::collections::btree_map::Entry::Vacant(e)=>{e.insert(Some(off));},
            std::collections::btree_map::Entry::Occupied(mut e)=>{if let Some(old)=*e.get(){let prior=&records[old..old+RECORD];if prior[17..19]!=r[17..19] || prior[32..52]!=r[32..52] {*e.get_mut()=None;}}},
        }
    }
    fn find<'a>(&self,code:&[u8],records:&'a [u8])->Option<(&'a [u8],Address,usize)> {
        let (k,a)=vex_memory(code)?;let mut found=None;
        for tail in 0..=1 {let len=a.end+tail;if len>code.len()||len>15{continue;}
            let mut key=[0u8;7];key[..5].copy_from_slice(&k);key[5]=tail as u8;if tail==1{key[6]=code[a.end];}
            if let Some(Some(off))=self.rows.get(&key){if found.is_some(){return None;}found=Some((&records[*off..*off+RECORD],a,len));}
        }found
    }
}
fn effective_address(a:Address,g:&[u64;16],next:u64)->Option<u64>{
    let base=match a.base{0..=15=>g[a.base as usize],16=>next,255=>0,_=>return None};
    let index=match a.index{0..=15=>g[a.index as usize].wrapping_mul(a.scale as u64),255=>0,_=>return None};
    Some(base.wrapping_add(index).wrapping_add(a.disp as u64))
}
use windows_sys::Win32::System::{Memory::{VirtualQuery,MEMORY_BASIC_INFORMATION,MEM_COMMIT},Threading::GetCurrentProcess,Diagnostics::Debug::{ReadProcessMemory,WriteProcessMemory}};
// Stores require a single committed region. Never probe guard/no-access pages, executable stores,
// masked memory, MMIO-like or nonstandard protections. Kernel-mediated copy avoids direct
// pointer dereferences in the exception handler, but does not eliminate all mapping races.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
static PROFILE_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static PROFILE_WORKING_SET_NS: AtomicU64 = AtomicU64::new(0);
static PROFILE_VIRTUAL_QUERY_NS: AtomicU64 = AtomicU64::new(0);
static PROFILE_WORKING_SET_CALLS: AtomicU64 = AtomicU64::new(0);
static PROFILE_VIRTUAL_QUERY_CALLS: AtomicU64 = AtomicU64::new(0);

fn profile_enabled() -> bool {
    *PROFILE_ENABLED.get_or_init(|| std::env::var("XCL_WESTMERE_PROFILE").is_ok_and(|value| value == "1"))
}

pub(crate) fn memory_query_counts() -> [u64; 2] {
    [PROFILE_WORKING_SET_CALLS.load(Relaxed), PROFILE_VIRTUAL_QUERY_CALLS.load(Relaxed)]
}

static PROFILE_READ_NS: AtomicU64 = AtomicU64::new(0);
static PROFILE_WRITE_NS: AtomicU64 = AtomicU64::new(0);
static PROFILE_SHIM_NS: AtomicU64 = AtomicU64::new(0);
static WORKING_SET_WRITES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static WORKING_SET_READS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn query_resident_pages<const N: usize>(addresses: [u64; N], count_profile: bool) -> Option<[(u32, bool); N]> {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    let mut pages: [PSAPI_WORKING_SET_EX_INFORMATION; N] = unsafe { std::mem::zeroed() };
    for (page, addr) in pages.iter_mut().zip(addresses) { page.VirtualAddress = addr as *mut _; }
    if count_profile && profile_enabled() { PROFILE_WORKING_SET_CALLS.fetch_add(1, Relaxed); }
    let ok = unsafe {
        K32QueryWorkingSetEx(GetCurrentProcess(), pages.as_mut_ptr().cast(), std::mem::size_of_val(&pages) as u32)
    };
    if ok == 0 { return None; }
    let mut protections = [(0, false); N];
    for (result, page) in protections.iter_mut().zip(pages) {
        let flags = unsafe { page.VirtualAttributes.Flags };
        if flags & 1 == 0 { return None; }
        *result = (((flags >> 4) & 0x7ff) as u32, flags & (1 << 15) != 0);
    }
    Some(protections)
}

fn resident_page(addr: u64, last: u64) -> Option<(u32, bool)> {
    if addr == 0 || last < addr || addr >> 12 != last >> 12 { return None; }
    query_resident_pages([addr], true).map(|[page]| page)
}

pub(crate) fn resident_private_writable(addr: u64, last: u64) -> bool {
    // Valid, unshared, and exactly PAGE_READWRITE with no modifiers.
    resident_page(addr, last) == Some((0x04, false))
}

pub(crate) fn resident_ordinary_readable(addr: u64, last: u64) -> bool {
    if addr == 0 || last < addr { return false; }
    let first_page = addr >> 12;
    let last_page = last >> 12;
    let readable = |(protection, _)| matches!(protection, 0x02 | 0x04);
    if first_page == last_page {
        resident_page(addr, last).is_some_and(readable)
    } else {
        last_page == first_page + 1
            && query_resident_pages([addr, last], true).is_some_and(|pages| pages.into_iter().all(readable))
    }
}

pub(crate) fn memory_profile_ns() -> [u64; 5] {
    [PROFILE_WORKING_SET_NS.load(Relaxed), PROFILE_VIRTUAL_QUERY_NS.load(Relaxed),
        PROFILE_READ_NS.load(Relaxed), PROFILE_WRITE_NS.load(Relaxed), PROFILE_SHIM_NS.load(Relaxed)]
}

fn profile_phase<T>(counter: &AtomicU64, run: impl FnOnce() -> T) -> T {
    let timed = profile_enabled();
    let start = timed.then(std::time::Instant::now);
    let result = run();
    if let Some(start) = start { counter.fetch_add(start.elapsed().as_nanos() as u64, Relaxed); }
    result
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RegionAccess {
    Ordinary,
    ReadWrite,
}

fn ordinary_region(addr: u64, n: usize, write: bool) -> bool {
    checked_region(addr, n, write).is_some()
}

fn checked_region(addr: u64, n: usize, write: bool) -> Option<RegionAccess> {
    let Some(end)=addr.checked_add(n as u64) else{return None;};if addr==0||n==0||n>32{return None;}
    if write && *WORKING_SET_WRITES.get_or_init(|| std::env::var("XCL_WESTMERE_WORKING_SET_WRITES").is_ok_and(|v| v == "1"))
        && profile_phase(&PROFILE_WORKING_SET_NS, || resident_private_writable(addr, end - 1)) {
        return Some(RegionAccess::ReadWrite);
    }
    if !write && *WORKING_SET_READS.get_or_init(|| std::env::var("XCL_WESTMERE_WORKING_SET_READS").is_ok_and(|v| v == "1"))
        && profile_phase(&PROFILE_WORKING_SET_NS, || resident_ordinary_readable(addr, end - 1)) {
        return Some(RegionAccess::Ordinary);
    }
    let mut cursor = addr;
    while cursor < end {
        let mut region: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if profile_enabled() { PROFILE_VIRTUAL_QUERY_CALLS.fetch_add(1, Relaxed); }
        let start = profile_enabled().then(std::time::Instant::now);
        let got = unsafe {
            VirtualQuery(cursor as *const _, &mut region, std::mem::size_of_val(&region))
        };
        if let Some(start) = start {
            let elapsed = start.elapsed();
            PROFILE_VIRTUAL_QUERY_NS.fetch_add(elapsed.as_nanos() as u64, Relaxed);
            if elapsed >= std::time::Duration::from_millis(50) {
                static SLOW_QUERIES: AtomicU64 = AtomicU64::new(0);
                if SLOW_QUERIES.fetch_add(1, Relaxed) < 32 {
                    crate::xlog_info!("WESTMERE_SLOW_QUERY ms={:.3} access={} address={cursor:#x} bytes={n} queried={} state={:#x} protection={:#x}",
                        elapsed.as_secs_f64() * 1000.0, if write { "write" } else { "read" },
                        got != 0, region.State, region.Protect);
                }
                // Keep this diagnostic outside the admission result and counters.
                // A new pair of residency observations cannot prove both pages share a region.
                if write && addr >> 12 != (end - 1) >> 12 {
                    static SLOW_SPANS: AtomicU64 = AtomicU64::new(0);
                    if SLOW_SPANS.fetch_add(1, Relaxed) < 16 {
                        use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
                        let last_error = unsafe { GetLastError() };
                        let pages = query_resident_pages([addr, end - 1], false);
                        crate::xlog_info!("WESTMERE_SLOW_WRITE_SPAN address={addr:#x} bytes={n} region_type={:#x} resident_protection_shared={pages:?}",
                            region.Type);
                        unsafe { SetLastError(last_error) };
                    }
                }
            }
        }
        if got == 0 || region.State != MEM_COMMIT || region.Protect & !0xff != 0 { return None; }
        let base = region.BaseAddress as u64;
        let Some(region_end) = base.checked_add(region.RegionSize as u64) else { return None; };
        if cursor < base || region_end <= cursor { return None; }
        if write {
            if end > region_end { return None; }
            return match region.Protect {
                0x04 => Some(RegionAccess::ReadWrite),
                0x08 => Some(RegionAccess::Ordinary),
                _ => None,
            };
        }
        if !matches!(region.Protect, 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80) { return None; }
        cursor = region_end;
    }
    Some(RegionAccess::Ordinary)
}
// `XCL_WESTMERE_DIRECT_ACCESS=1`: an emulated access is made by the faulting thread itself, in
// user mode, like the native instruction's, instead of a working-set query and a kernel copy
// (about 3 us an access; 46% of the handler's time in run-ac7df3c6). Nothing is admitted by a
// query: the hardware decides. A fault in the copy (access violation, guard page, in-page error)
// is caught by `guest_access_fault`, which resumes the copy at its failure exit and keeps the
// fault for this thread; the emulation then stops with no state of the faulting instruction
// committed, no other access is made in this dispatch, and `eh` delivers the fault to the title
// at the guest instruction (as the BMI stubs do with theirs). A guard page is so consumed once
// and reported, as by the native access; a kernel copy would fail on it (and
// NtWriteVirtualMemory consumed it without a fault, tests/writewatch/kernel-copy-faults.py).
// A store that crosses a page touches the second page first (`lock or byte [p], 0`, which
// keeps its value), so a fault there leaves the first page unwritten, as a native store does.
// Unlike the checked path it does not refuse what the native access would do anyway: stores to
// writable-executable or shared pages, and accesses to write-combined or uncached pages.
std::arch::global_asm!(
    ".pushsection .text$xclwm,\"xr\"",
    ".p2align 4",
    ".globl xcl_westmere_guest_copy",
    "xcl_westmere_guest_copy:", // rcx destination, rdx source, r8 bytes; leaf, no stack
    "2:",
    "    cmp r8, 8",
    "    jb 3f",
    "    mov rax, qword ptr [rdx]",
    "    mov qword ptr [rcx], rax",
    "    add rdx, 8",
    "    add rcx, 8",
    "    sub r8, 8",
    "    jmp 2b",
    "3:",
    "    test r8, r8",
    "    jz 4f",
    "    mov al, byte ptr [rdx]",
    "    mov byte ptr [rcx], al",
    "    inc rdx",
    "    inc rcx",
    "    dec r8",
    "    jmp 3b",
    "4:",
    "    xor eax, eax",
    "    ret",
    ".globl xcl_westmere_guest_touch",
    "xcl_westmere_guest_touch:", // rcx: a byte to touch for writing, value kept
    "    lock or byte ptr [rcx], 0",
    "    xor eax, eax",
    "    ret",
    ".globl xcl_westmere_guest_fault",
    "xcl_westmere_guest_fault:",
    "    mov eax, 1",
    "    ret",
    ".popsection",
);
extern "C" {
    fn xcl_westmere_guest_copy(destination: *mut u8, source: *const u8, bytes: usize) -> u32;
    fn xcl_westmere_guest_touch(byte: *mut u8) -> u32;
    fn xcl_westmere_guest_fault() -> u32;
}

/// A fault an emulated access took, to be delivered to the title at the guest instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GuestFault {
    pub code: u32,
    pub parameters: u32,
    pub information: [usize; 3],
}

thread_local! {
    static GUEST_FAULT: std::cell::Cell<Option<GuestFault>> = const { std::cell::Cell::new(None) };
    static IN_DISPATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The fault the last emulated access of this thread took (cleared).
pub(crate) fn take_guest_fault() -> Option<GuestFault> {
    GUEST_FAULT.with(|fault| fault.take())
}

pub(crate) fn guest_fault_pending() -> bool {
    GUEST_FAULT.with(|fault| fault.get()).is_some()
}

fn clear_guest_fault() {
    GUEST_FAULT.with(|fault| fault.set(None));
}

/// A #UD dispatch begins: no fault of an earlier one is kept, and once an access of this one
/// faults no other access is made until `end_dispatch` (outside a dispatch each access starts
/// afresh).
pub(crate) fn begin_dispatch() {
    clear_guest_fault();
    IN_DISPATCH.with(|on| on.set(true));
}

/// The dispatch is over: the fault one of its accesses took, to be delivered.
pub(crate) fn end_dispatch() -> Option<GuestFault> {
    IN_DISPATCH.with(|on| on.set(false));
    take_guest_fault()
}

unsafe extern "system" fn guest_access_fault(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    let Some(info) = info.as_ref() else { return 0; };
    let (Some(record), Some(context)) = (info.ExceptionRecord.as_ref(), info.ContextRecord.as_mut()) else { return 0; };
    let (start, exit) = (xcl_westmere_guest_copy as *const () as usize, xcl_westmere_guest_fault as *const () as usize);
    if !(start..exit).contains(&(context.Rip as usize)) { return 0; }
    if !matches!(record.ExceptionCode as u32, 0xc000_0005 | 0x8000_0001 | 0xc000_0006) { return 0; }
    let parameters = (record.NumberParameters as usize).min(3);
    let mut information = [0; 3];
    information[..parameters].copy_from_slice(&record.ExceptionInformation[..parameters]);
    let fault = GuestFault { code: record.ExceptionCode as u32, parameters: parameters as u32, information };
    GUEST_FAULT.with(|slot| slot.set(Some(fault)));
    context.Rip = exit as u64;
    -1 // EXCEPTION_CONTINUE_EXECUTION, at the copy's failure exit
}

/// Who registers `guest_access_fault` first in line in place of Windows (`eh::add_front_handler`,
/// set by XCL's host before the title runs; this file is also built without it).
pub static FRONT_REGISTRAR: std::sync::OnceLock<fn(unsafe extern "system" fn(*mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32) -> bool> = std::sync::OnceLock::new();

pub(crate) fn direct_access() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XCL_WESTMERE_DIRECT_ACCESS").is_ok_and(|v| v == "1") && match FRONT_REGISTRAR.get() {
            Some(add) => add(guest_access_fault),
            None => unsafe { !windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(1, Some(guest_access_fault)).is_null() },
        }
    })
}

/// One emulated access of `len` bytes at `addr`, made by `copy` (true: done). A store crossing
/// a page touches the second page first.
fn direct_guest_access(addr: u64, len: usize, write: bool, mut copy: impl FnMut() -> bool) -> bool {
    let Some(end) = addr.checked_add(len as u64) else { return false; };
    if addr == 0 || len == 0 || len > 32 { return false; }
    // after a fault no other access of this dispatch is made: it is delivered as it was
    if guest_fault_pending() {
        if IN_DISPATCH.with(|on| on.get()) { return false; }
        clear_guest_fault();
    }
    let last = end - 1;
    let mut attempt = || {
        (!write || last >> 12 == addr >> 12 || unsafe { xcl_westmere_guest_touch((last & !0xfff) as *mut u8) } == 0) && copy()
    };
    let counter = if write { &PROFILE_WRITE_NS } else { &PROFILE_READ_NS };
    if profile_phase(counter, &mut attempt) { return true; }
    // a lazily mapped page is committed by its first native access too (`hle::kernelx::lazy`)
    if GUEST_FAULT.with(|fault| fault.get()).is_some_and(|fault| fault.code == 0xc000_0005)
        && crate::hle::kernelx::lazy::commit_touched(addr as usize, len) {
        clear_guest_fault();
        return profile_phase(counter, attempt);
    }
    false
}

/// A guest page XCL maps lazily (`hle::kernelx::lazy`) is reserved until its first native
/// access faults and commits it. An emulated access commits it the same way, then checks again.
fn commit_lazy_then(addr: u64, len: usize, check: impl Fn() -> bool) -> bool {
    check() || (crate::hle::kernelx::lazy::commit_touched(addr as usize, len) && check())
}
pub(crate) fn read_guest(addr:u64,buf:&mut [u8])->bool {
    if direct_access() {
        // read whole into a buffer of its own: a fault leaves the caller's untouched
        let (mut read, len) = ([0u8; 32], buf.len());
        let target = read.as_mut_ptr();
        if !direct_guest_access(addr, len, false, || unsafe { xcl_westmere_guest_copy(target, addr as *const u8, len) == 0 }) {
            return false;
        }
        buf.copy_from_slice(&read[..len]);
        return true;
    }
    if !commit_lazy_then(addr, buf.len(), || ordinary_region(addr,buf.len(),false)){return false;}let mut n=0usize;
    profile_phase(&PROFILE_READ_NS, || unsafe{ReadProcessMemory(GetCurrentProcess(),addr as *const _,buf.as_mut_ptr().cast(),buf.len(),&mut n)!=0 && n==buf.len()})
}
pub(crate) fn write_guest(addr: u64, buf: &[u8]) -> bool {
    if direct_access() {
        return direct_guest_access(addr, buf.len(), true, || unsafe { xcl_westmere_guest_copy(addr as *mut u8, buf.as_ptr(), buf.len()) == 0 });
    }
    static PRIVATE_WRITES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let private = *PRIVATE_WRITES.get_or_init(|| {
        std::env::var("XCL_WESTMERE_PRIVATE_WRITES").is_ok_and(|v| v == "1")
    });
    // For a short crossing write, prove that both complete pages are
    // resident, unshared and plainly writable. Use a single kernel copy;
    // never replace the guest write with sequential narrow stores.
    let paired = private && addr != 0 && (1..=32).contains(&buf.len())
        && addr.checked_add(buf.len() as u64 - 1).is_some_and(|last| {
            last >> 12 == (addr >> 12) + 1
                && *WORKING_SET_WRITES.get_or_init(|| {
                    std::env::var("XCL_WESTMERE_WORKING_SET_WRITES").is_ok_and(|v| v == "1")
                })
                && profile_phase(&PROFILE_WORKING_SET_NS, || {
                    query_resident_pages([addr, last], true) == Some([(0x04, false); 2])
                })
        });
    let access = if paired {
        RegionAccess::ReadWrite
    } else {
        let mut access = checked_region(addr, buf.len(), true);
        if access.is_none() && crate::hle::kernelx::lazy::commit_touched(addr as usize, buf.len()) {
            access = checked_region(addr, buf.len(), true);
        }
        let Some(access) = access else { return false; };
        access
    };
    let mut n = 0;
    if private && access == RegionAccess::ReadWrite {
        #[link(name = "ntdll")]
        extern "system" {
            fn NtWriteVirtualMemory(process: windows_sys::Win32::Foundation::HANDLE, destination: *mut core::ffi::c_void,
                source: *const core::ffi::c_void, size: usize, written: *mut usize) -> i32;
        }
        // Same-process kernel copy, with no protection changes. Do not retry a
        // failed copy because a partial result may already be guest-visible.
        return profile_phase(&PROFILE_WRITE_NS, || unsafe {
            NtWriteVirtualMemory(GetCurrentProcess(), addr as *mut _, buf.as_ptr().cast(), buf.len(), &mut n) == 0 && n == buf.len()
        });
    }
    profile_phase(&PROFILE_WRITE_NS, || unsafe{WriteProcessMemory(GetCurrentProcess(),addr as *const _,buf.as_ptr().cast(),buf.len(),&mut n)!=0 && n==buf.len()})
}

#[cfg(test)]
mod debug_register_tests {
    use super::data_breakpoints;

    #[test]
    fn only_enabled_data_breakpoints_refuse_single_instruction_emulation() {
        assert!(!data_breakpoints(0));
        // DR1..DR3 local-enabled as execute breakpoints (R/W 00), as XCL_PROBE arms them
        assert!(!data_breakpoints(0b0101_0100));
        // DR0 enabled, write (R/W 01) and read/write (R/W 11)
        assert!(data_breakpoints(1 | (0b01 << 16)));
        assert!(data_breakpoints(1 | (0b11 << 16)));
        // global enable counts too; a data type without an enable bit does not
        assert!(data_breakpoints((1 << 7) | (0b01 << 28)));
        assert!(!data_breakpoints(0b01 << 28));
        // XCL's own watchpoint setup: DR0 write, 8 bytes
        assert!(data_breakpoints(1 | (0b01 << 16) | (0b10 << 18)));
    }

    #[test]
    fn batches_stop_only_for_breakpoints_they_could_run_past() {
        use super::{batch_blocked, CONTEXT};
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Rip = 0x1000;
        assert!(!batch_blocked(&ctx, 96));
        // execute breakpoints (DR1, DR2) outside the window, or at its first instruction
        ctx.Dr1 = 0x5000;
        ctx.Dr2 = 0x1000;
        ctx.Dr7 = 0b0001_0100;
        assert!(!batch_blocked(&ctx, 96));
        // one on a later byte of the window
        ctx.Dr3 = 0x1010;
        ctx.Dr7 |= 0b0100_0000;
        assert!(batch_blocked(&ctx, 96));
        assert!(!batch_blocked(&ctx, 0x10));
        // a disabled slot does not count
        ctx.Dr7 &= !0b1100_0000;
        assert!(!batch_blocked(&ctx, 96));
        // a data breakpoint anywhere does; so does single-stepping
        ctx.Dr7 |= 1 | (0b01 << 16);
        assert!(batch_blocked(&ctx, 96));
        ctx.Dr7 = 0;
        ctx.EFlags = 0x100;
        assert!(batch_blocked(&ctx, 96));
    }
}

#[cfg(test)]
mod direct_access_tests {
    use super::*;
    use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, RemoveVectoredExceptionHandler};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE};

    #[test]
    fn the_copy_takes_the_native_fault_and_returns_at_its_failure_exit() {
        let handler = unsafe { AddVectoredExceptionHandler(1, Some(guest_access_fault)) };
        assert!(!handler.is_null());
        let page = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, 0x04) }.cast::<u8>();
        assert!(!page.is_null());
        unsafe { page.write_bytes(0x5a, 4096) };
        let mut buffer = [0u8; 32];
        let mut old = 0;
        for (protection, code, write, after) in [(0x104u32, 0x8000_0001u32, false, 0x04u32), (0x01, 0xc000_0005, false, 0x01),
                (0x02, 0xc000_0005, true, 0x02), (0x104, 0x8000_0001, true, 0x04)] {
            assert_ne!(unsafe { VirtualProtect(page.cast(), 4096, protection, &mut old) }, 0);
            clear_guest_fault();
            let failed = unsafe {
                if write { xcl_westmere_guest_copy(page.add(8), buffer.as_ptr(), 24) } else { xcl_westmere_guest_copy(buffer.as_mut_ptr(), page.add(8), 24) }
            };
            assert_eq!(failed, 1);
            assert_eq!(take_guest_fault(), Some(GuestFault { code, parameters: 2, information: [usize::from(write), page as usize + 8, 0] }));
            let mut region: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            unsafe { VirtualQuery(page.cast(), &mut region, std::mem::size_of_val(&region)) };
            assert_eq!(region.Protect, after, "a guard is consumed once, as by a native access; nothing else changes");
        }
        assert_ne!(unsafe { VirtualProtect(page.cast(), 4096, 0x04, &mut old) }, 0);
        assert!(unsafe { std::slice::from_raw_parts(page, 4096) }.iter().all(|&b| b == 0x5a), "no faulting copy wrote");
        assert_eq!(unsafe { xcl_westmere_guest_copy(buffer.as_mut_ptr(), page.add(8), 24) }, 0);
        assert_eq!(&buffer[..24], &[0x5a; 24]);
        assert_eq!(take_guest_fault(), None);
        unsafe { RemoveVectoredExceptionHandler(handler); VirtualFree(page.cast(), 0, MEM_RELEASE); }
    }
}

#[cfg(test)]
mod lazy_page_tests {
    use super::{read_guest, write_guest};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};

}

#[cfg(test)]
mod f16c_tests {
    use super::*;

    /// vcvtps2ph xmm3, xmm3, imm on four singles with `mxcsr`: the four halves and the MXCSR
    /// after, or None when refused (the context is then unchanged).
    fn convert(singles: [u32; 4], mxcsr: u32, imm: u8) -> Option<([u16; 4], u32)> {
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Rip = 0x1000;
        ctx.MxCsr = mxcsr;
        let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
        x[3].Low = u64::from(singles[0]) | u64::from(singles[1]) << 32;
        x[3].High = (u64::from(singles[2]) | u64::from(singles[3]) << 32) as i64;
        let before = (x[3].Low, x[3].High, ctx.MxCsr);
        let mut upper: Upper = [[0; 2]; 16];
        let code = [0xc4, 0xe3, 0x79, 0x1d, 0xdb, imm];
        if !f16c(&mut ctx, &mut upper, &code, false) {
            let x = unsafe { &ctx.Anonymous.FltSave.XmmRegisters };
            assert_eq!((x[3].Low, x[3].High, ctx.MxCsr, ctx.Rip), (before.0, before.1, before.2, 0x1000), "refusal changed state");
            return None;
        }
        assert_eq!(ctx.Rip, 0x1006);
        let low = unsafe { ctx.Anonymous.FltSave.XmmRegisters[3].Low };
        Some(([low as u16, (low >> 16) as u16, (low >> 32) as u16, (low >> 48) as u16], ctx.MxCsr))
    }

    const DEFAULT: u32 = 0x1f80;
    const ONE: u32 = 0x3f80_0000;

    fn one_lane(single: u32, mxcsr: u32, imm: u8) -> Option<(u16, u32)> {
        convert([single, ONE, ONE, ONE], mxcsr, imm).map(|(h, m)| {
            assert_eq!(&h[1..], &[0x3c00; 3]);
            (h[0], m)
        })
    }

    /// `vcvtps2ph [rcx+rdx], ymm1, 3` (the title's 0x55c84c3) storing 16 bytes over a page
    /// boundary: all of them when both pages are writable; none, and no state changed, when the
    /// second is not.
    #[test]
    fn a_store_over_a_page_boundary_is_made_whole_or_refused_whole() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE};
        let page = unsafe { VirtualAlloc(std::ptr::null(), 0x2000, MEM_COMMIT | MEM_RESERVE, 0x04) }.cast::<u8>();
        assert!(!page.is_null());
        let code = [0xc4, 0xe3, 0x7d, 0x1d, 0x0c, 0x11, 0x03];
        let run = |ctx: &mut CONTEXT, upper: &mut Upper| f16c(ctx, upper, &code, true);
        let setup = || {
            let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
            ctx.Rip = 0x1000;
            ctx.MxCsr = 0x9fbf; // as at the title's refusal
            ctx.Rcx = page as u64 + 0xfb4;
            ctx.Rdx = 0x40; // 0xff4: 12 bytes on the first page, 4 on the second
            let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            x[1].Low = 0xbfc0_0000_3f80_0000; // 1.0, -1.5
            x[1].High = 0x4000_0000_c000_0000u64 as i64; // -2.0, 2.0
            let mut upper: Upper = [[0; 2]; 16];
            upper[1] = [0x3f00_0000_4040_0000, 0x0000_0000_8000_0000]; // 3.0, 0.5, -0.0, 0.0
            (ctx, upper)
        };
        let halves: [u16; 8] = [0x3c00, 0xbe00, 0xc000, 0x4000, 0x4200, 0x3800, 0x8000, 0x0000];
        let expected: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
        unsafe { page.write_bytes(0x5a, 0x2000) };
        let (mut ctx, mut upper) = setup();
        assert!(run(&mut ctx, &mut upper));
        assert_eq!(ctx.Rip, 0x1007);
        assert_eq!(ctx.MxCsr, 0x9fbf);
        let memory = unsafe { std::slice::from_raw_parts(page, 0x2000) };
        assert_eq!(&memory[0xff4..0x1004], &expected[..]);
        assert!(memory[..0xff4].iter().chain(&memory[0x1004..]).all(|&b| b == 0x5a), "nothing else written");
        // The second page read-only: refused whole.
        unsafe { page.write_bytes(0x5a, 0x2000) };
        let mut old = 0;
        assert_ne!(unsafe { VirtualProtect(page.add(0x1000).cast(), 0x1000, 0x02, &mut old) }, 0);
        let (mut ctx, mut upper) = setup();
        let before = (ctx.Rip, ctx.MxCsr, upper);
        assert!(!run(&mut ctx, &mut upper));
        assert_eq!((ctx.Rip, ctx.MxCsr, upper), before);
        let memory = unsafe { std::slice::from_raw_parts(page, 0x2000) };
        assert!(memory.iter().all(|&b| b == 0x5a), "a refused store wrote nothing");
        let _ = take_guest_fault();
        unsafe { VirtualFree(page.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn in_range_values_convert_exactly() {
        assert_eq!(one_lane(ONE, DEFAULT, 0), Some((0x3c00, DEFAULT)));
        assert_eq!(one_lane(0x477f_e000, DEFAULT, 0), Some((0x7bff, DEFAULT))); // 65504
        assert_eq!(one_lane(0x3880_0000, DEFAULT, 0), Some((0x0400, DEFAULT))); // 2^-14
        assert_eq!(one_lane(0x3380_0000, DEFAULT, 0), Some((0x0001, DEFAULT))); // 2^-24, exact
    }

    #[test]
    fn overflow_follows_the_rounding_mode() {
        let big = 0x4974_2400; // 1e6
        let flags = DEFAULT | 0x28;
        assert_eq!(one_lane(big, DEFAULT, 0), Some((0x7c00, flags)));
        assert_eq!(one_lane(big, DEFAULT, 3), Some((0x7bff, flags)));
        assert_eq!(one_lane(big, DEFAULT, 1), Some((0x7bff, flags)));
        assert_eq!(one_lane(big, DEFAULT, 2), Some((0x7c00, flags)));
        assert_eq!(one_lane(big | 0x8000_0000, DEFAULT, 1), Some((0xfc00, flags)));
        assert_eq!(one_lane(big | 0x8000_0000, DEFAULT, 2), Some((0xfbff, flags)));
        // 65520 rounds to nearest past the largest half; truncated it is the largest half,
        // inexact but no overflow (the rounded result is finite).
        assert_eq!(one_lane(0x477f_f000, DEFAULT, 0), Some((0x7c00, flags)));
        assert_eq!(one_lane(0x477f_f000, DEFAULT, 3), Some((0x7bff, DEFAULT | 0x20)));
        // imm bit 2: MXCSR.RC (here toward zero).
        assert_eq!(one_lane(big, DEFAULT | 0x6000, 4), Some((0x7bff, flags | 0x6000)));
        // the largest finite single
        assert_eq!(one_lane(0x7f7f_ffff, DEFAULT, 0), Some((0x7c00, flags)));
    }

    #[test]
    fn values_below_the_smallest_half_round_to_zero_or_the_smallest_denormal() {
        let tiny = 0x3080_0000; // 2^-30
        let flags = DEFAULT | 0x30;
        assert_eq!(one_lane(tiny, DEFAULT, 0), Some((0x0000, flags)));
        assert_eq!(one_lane(tiny, DEFAULT, 3), Some((0x0000, flags)));
        assert_eq!(one_lane(tiny, DEFAULT, 2), Some((0x0001, flags)));
        assert_eq!(one_lane(tiny, DEFAULT, 1), Some((0x0000, flags)));
        assert_eq!(one_lane(tiny | 0x8000_0000, DEFAULT, 1), Some((0x8001, flags)));
        assert_eq!(one_lane(tiny | 0x8000_0000, DEFAULT, 0), Some((0x8000, flags)));
        // 2^-25: halfway between zero and 2^-24, ties to even
        assert_eq!(one_lane(0x3300_0000, DEFAULT, 0), Some((0x0000, flags)));
        // 1.5 × 2^-25: above halfway
        assert_eq!(one_lane(0x3340_0000, DEFAULT, 0), Some((0x0001, flags)));
    }

    #[test]
    fn denormal_singles_and_nans() {
        // A single denormal: denormal, underflow and precision; with DAZ it is zero.
        assert_eq!(one_lane(0x0000_0001, DEFAULT, 0), Some((0x0000, DEFAULT | 0x32)));
        assert_eq!(one_lane(0x8000_0001, DEFAULT | 0x40, 0), Some((0x8000, DEFAULT | 0x40)));
        // NaNs: quiet kept, signalling quieted with invalid; infinities kept.
        assert_eq!(one_lane(0x7fc0_0000, DEFAULT, 0), Some((0x7e00, DEFAULT)));
        assert_eq!(one_lane(0x7f80_0001, DEFAULT, 0), Some((0x7e00, DEFAULT | 1)));
        assert_eq!(one_lane(0xff80_0000, DEFAULT, 0), Some((0xfc00, DEFAULT)));
    }

    /// vcvtph2ps xmm3, xmm3 on four halves: the singles and the MXCSR after, or None.
    fn widen(halves: [u16; 4], mxcsr: u32) -> Option<([u32; 4], u32)> {
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Rip = 0x1000;
        ctx.MxCsr = mxcsr;
        let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
        x[3].Low = halves.iter().enumerate().fold(0u64, |a, (i, &h)| a | u64::from(h) << (16 * i));
        let mut upper: Upper = [[0; 2]; 16];
        if !f16c(&mut ctx, &mut upper, &[0xc4, 0xe2, 0x79, 0x13, 0xdb], false) {
            return None;
        }
        let x = unsafe { &ctx.Anonymous.FltSave.XmmRegisters };
        let (lo, hi) = (x[3].Low, x[3].High as u64);
        Some(([lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32], ctx.MxCsr))
    }

    #[test]
    fn halves_widen_exactly_and_signalling_nans_are_quieted() {
        // 1.0, -2.0, the smallest denormal (2^-24), 65504
        assert_eq!(widen([0x3c00, 0xc000, 0x0001, 0x7bff], DEFAULT), Some(([0x3f80_0000, 0xc000_0000, 0x3380_0000, 0x477f_e000], DEFAULT)));
        // infinity, a quiet NaN (payload kept), a signalling NaN (quieted, IE), its negative
        assert_eq!(widen([0x7c00, 0x7e01, 0x7c01, 0xfd00], DEFAULT),
            Some(([0x7f80_0000, 0x7fc0_2000, 0x7fc0_2000, 0xffe0_0000], DEFAULT | 1)));
        // invalid unmasked: refused
        assert_eq!(widen([0x7c01, 0x3c00, 0x3c00, 0x3c00], DEFAULT & !0x80), None);
    }

    #[test]
    fn unmasked_exceptions_and_undecided_tininess_are_refused() {
        assert_eq!(one_lane(0x4974_2400, DEFAULT & !0x400, 0), None); // overflow, OM unmasked
        assert_eq!(one_lane(0x3380_0000, DEFAULT & !0x800, 0), None); // tiny exact, UM unmasked
        assert_eq!(one_lane(0x3f80_0001, DEFAULT & !0x1000, 0), None); // inexact, PM unmasked
        assert_eq!(one_lane(0x7f80_0001, DEFAULT & !0x80, 0), None); // SNaN, IM unmasked
        assert_eq!(one_lane(0x0000_0001, DEFAULT & !0x100, 0), None); // denormal, DM unmasked
        // just below 2^-14, rounding up to the smallest normal half
        assert_eq!(one_lane(0x387f_f000, DEFAULT, 0), None);
        // one refused lane refuses all four
        assert_eq!(convert([ONE, 0x4974_2400, ONE, ONE], DEFAULT & !0x400, 0), None);
    }
}
