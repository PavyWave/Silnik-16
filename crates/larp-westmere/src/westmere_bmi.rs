//! Decode BMI instruction forms shared by the context and direct backends.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Op {
    Rorx,
    Andn,
    Bzhi,
    Pext,
    Pdep,
    Mulx,
    Shlx,
    Sarx,
    Shrx,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Instruction {
    pub(crate) op: Op,
    pub(crate) wide: bool,
    pub(crate) dst: u8,
    pub(crate) vex_src: u8,
    /// Register source, or None when ModRM describes a memory operand.
    pub(crate) rm_register: Option<u8>,
}

pub(crate) fn decode(code: &[u8]) -> Option<Instruction> {
    let [0xc4, extension, control, opcode, modrm, ..] = code else { return None; };
    let form = control & 0x7f;
    if form & 4 != 0 { return None; }
    let op = match (extension & 31, opcode, form & 3) {
        (3, 0xf0, 3) if form == 0x7b => Op::Rorx,
        (2, 0xf2, 0) => Op::Andn,
        (2, 0xf5, 0) => Op::Bzhi,
        (2, 0xf5, 2) => Op::Pext,
        (2, 0xf5, 3) => Op::Pdep,
        (2, 0xf6, 3) => Op::Mulx,
        (2, 0xf7, 1) => Op::Shlx,
        (2, 0xf7, 2) => Op::Sarx,
        (2, 0xf7, 3) => Op::Shrx,
        _ => return None,
    };
    Some(Instruction {
        op,
        wide: control & 0x80 != 0,
        dst: ((modrm >> 3) & 7) | ((!extension & 0x80) >> 4),
        vex_src: (!control >> 3) & 15,
        rm_register: (modrm >> 6 == 3).then_some((modrm & 7) | ((!extension & 0x20) >> 2)),
    })
}
