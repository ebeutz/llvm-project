//===- AArch64InstrRewriter.cpp - Rewrite restricted instructions ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The rewrite rules. Each rule looks at one instruction and, if it applies,
// produces one candidate replacement sequence. The search tries the rules in
// order and recursively rewrites any instruction of a candidate that is still
// not allowed, up to a depth and a total budget.
//
// Rules must produce sequences with exactly the semantics of the original
// instruction, with these allowances:
//  * scratch registers handed out by the Context may be clobbered,
//  * condition flags not in Context::NeededFlags may be clobbered, if the
//    original instruction neither reads nor writes them,
//  * a store may be made a store-release, a load a load-acquire (a stronger
//    memory ordering), a barrier a stronger barrier, and a prefetch or a
//    wait/yield hint may be removed (these are only hints).
//
//===----------------------------------------------------------------------===//

#include "AArch64InstrRewriter.h"
#include "AArch64ExpandImm.h"
#include "AArch64InstrRestrictions.h"
#include "MCTargetDesc/AArch64AddressingModes.h"
#include "MCTargetDesc/AArch64MCAsmInfo.h"
#include "MCTargetDesc/AArch64MCTargetDesc.h"
#include "Utils/AArch64BaseInfo.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCInstBuilder.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include <map>
#include <optional>

using namespace llvm;

#define DEBUG_TYPE "aarch64-instr-rewriter"

using Item = AArch64InstrRewriter::Item;
using Sequence = AArch64InstrRewriter::Sequence;
using Context = AArch64InstrRewriter::Context;

AArch64InstrRewriter::Context::~Context() = default;

AArch64InstrRewriter::AArch64InstrRewriter(const AArch64InstrRestrictions &R,
                                           const MCInstrInfo &MII,
                                           const MCRegisterInfo &MRI,
                                           const MCSubtargetInfo &STI)
    : R(R), MII(MII), MRI(MRI), STI(STI) {}

bool AArch64InstrRewriter::isAllowed(const MCInst &Inst) const {
  return !MII.get(Inst.getOpcode()).isPseudo() && R.check(Inst, &STI);
}

namespace {

constexpr unsigned MaxDepth = 6;
constexpr unsigned InitialBudget = 20000;

//===----------------------------------------------------------------------===//
// Register and instruction helpers
//===----------------------------------------------------------------------===//

struct Regs {
  const MCRegisterInfo &MRI;

  bool inClass(unsigned RCID, MCRegister R) const {
    return R && MRI.getRegClass(RCID).contains(R);
  }
  bool isX(MCRegister R) const {
    return inClass(AArch64::GPR64allRegClassID, R);
  }
  bool isW(MCRegister R) const {
    return inClass(AArch64::GPR32allRegClassID, R);
  }
  bool isGPR(MCRegister R) const { return isX(R) || isW(R); }
  bool isZR(MCRegister R) const {
    return R == AArch64::XZR || R == AArch64::WZR;
  }
  bool isSP(MCRegister R) const {
    return R == AArch64::SP || R == AArch64::WSP;
  }
  MCRegister w(MCRegister R) const {
    if (isW(R))
      return R;
    if (R == AArch64::XZR)
      return AArch64::WZR;
    if (R == AArch64::SP)
      return AArch64::WSP;
    return MRI.getSubReg(R, AArch64::sub_32);
  }
  MCRegister x(MCRegister R) const {
    if (isX(R))
      return R;
    if (R == AArch64::WZR)
      return AArch64::XZR;
    if (R == AArch64::WSP)
      return AArch64::SP;
    return MRI.getMatchingSuperReg(
        R, AArch64::sub_32, &MRI.getRegClass(AArch64::GPR64allRegClassID));
  }
  MCRegister zr(bool Is64) const { return Is64 ? AArch64::XZR : AArch64::WZR; }
  MCRegister q(MCRegister R) const {
    if (inClass(AArch64::FPR128RegClassID, R))
      return R;
    for (unsigned Sub :
         {AArch64::dsub, AArch64::ssub, AArch64::hsub, AArch64::bsub})
      if (MCRegister Q = MRI.getMatchingSuperReg(
              R, Sub, &MRI.getRegClass(AArch64::FPR128RegClassID)))
        return Q;
    return MCRegister();
  }
  MCRegister d(MCRegister R) const {
    MCRegister Q = q(R);
    return Q ? MRI.getSubReg(Q, AArch64::dsub) : MCRegister();
  }
  MCRegister s(MCRegister R) const {
    MCRegister Q = q(R);
    return Q ? MRI.getSubReg(Q, AArch64::ssub) : MCRegister();
  }
};

static MCInst makeInst(unsigned Opc, std::initializer_list<MCOperand> Ops) {
  MCInst I;
  I.setOpcode(Opc);
  for (const MCOperand &Op : Ops)
    I.addOperand(Op);
  return I;
}
static MCOperand reg(MCRegister R) { return MCOperand::createReg(R); }
static MCOperand imm(int64_t V) { return MCOperand::createImm(V); }

static bool isImm(const MCInst &I, unsigned Idx) {
  return Idx < I.getNumOperands() && I.getOperand(Idx).isImm();
}
static bool isReg(const MCInst &I, unsigned Idx) {
  return Idx < I.getNumOperands() && I.getOperand(Idx).isReg();
}
static MCRegister regOp(const MCInst &I, unsigned Idx) {
  return isReg(I, Idx) ? I.getOperand(Idx).getReg() : MCRegister();
}

static unsigned lsl(unsigned Amt) {
  return AArch64_AM::getShifterImm(AArch64_AM::LSL, Amt);
}

/// rd = rm <shift> #amt, as "orr rd, zr, rm, <shift> #amt".
static MCInst shiftInst(const Regs &RG, bool Is64, MCRegister D, MCRegister M,
                        AArch64_AM::ShiftExtendType T, unsigned Amt) {
  return makeInst(Is64 ? AArch64::ORRXrs : AArch64::ORRWrs,
                  {reg(D), reg(RG.zr(Is64)), reg(M),
                   imm(AArch64_AM::getShifterImm(T, Amt))});
}

/// A register to register copy of a GPR.
static MCInst copyGPR(const Regs &RG, MCRegister D, MCRegister S) {
  bool Is64 = RG.isX(D);
  if (RG.isSP(D) || RG.isSP(S))
    return makeInst(Is64 ? AArch64::ADDXri : AArch64::ADDWri,
                    {reg(D), reg(S), imm(0), imm(0)});
  return makeInst(Is64 ? AArch64::ORRXrs : AArch64::ORRWrs,
                  {reg(D), reg(RG.zr(Is64)), reg(S), imm(lsl(0))});
}

static void materialize(const Regs &RG, MCRegister Reg, uint64_t Value,
                        Sequence &Out);

/// T = M + K for a small K. In the immediate forms of add/sub, register 31
/// is SP, so a zero register M needs the constant materialized instead.
static void addImmediate(const Regs &RG, MCRegister T, MCRegister M, int64_t K,
                         Sequence &Out) {
  bool Is64 = RG.isX(T);
  if (RG.isZR(M)) {
    materialize(RG, T, static_cast<uint64_t>(K), Out);
    return;
  }
  Out.push_back(
      Item::inst(makeInst(K >= 0 ? (Is64 ? AArch64::ADDXri : AArch64::ADDWri)
                                 : (Is64 ? AArch64::SUBXri : AArch64::SUBWri),
                          {reg(T), reg(M), imm(K >= 0 ? K : -K), imm(0)})));
}

/// Instructions that set Reg (a W or X register) to Value.
static void materialize(const Regs &RG, MCRegister Reg, uint64_t Value,
                        Sequence &Out) {
  bool Is64 = RG.isX(Reg);
  unsigned BitSize = Is64 ? 64 : 32;
  if (!Is64)
    Value &= 0xffffffffULL;
  SmallVector<AArch64_IMM::ImmInsnModel, 4> Insn;
  AArch64_IMM::expandMOVImm(Value, BitSize, Insn);
  for (const AArch64_IMM::ImmInsnModel &M : Insn) {
    switch (M.Opcode) {
    case AArch64::ORRWri:
    case AArch64::ORRXri:
    case AArch64::ANDXri:
    case AArch64::EORXri:
      Out.push_back(Item::inst(
          makeInst(M.Opcode, {reg(Reg), reg(*M.Op1 == 0 ? RG.zr(Is64) : Reg),
                              imm(*M.Op2)})));
      break;
    case AArch64::EONXrs:
    case AArch64::EORXrs:
    case AArch64::ORRWrs:
    case AArch64::ORRXrs:
      Out.push_back(Item::inst(
          makeInst(M.Opcode, {reg(Reg), reg(Reg), reg(Reg), imm(*M.Op2)})));
      break;
    case AArch64::MOVNWi:
    case AArch64::MOVNXi:
    case AArch64::MOVZWi:
    case AArch64::MOVZXi:
      Out.push_back(
          Item::inst(makeInst(M.Opcode, {reg(Reg), imm(*M.Op1), imm(*M.Op2)})));
      break;
    case AArch64::MOVKWi:
    case AArch64::MOVKXi:
      Out.push_back(Item::inst(
          makeInst(M.Opcode, {reg(Reg), reg(Reg), imm(*M.Op1), imm(*M.Op2)})));
      break;
    default:
      llvm_unreachable("unexpected materialization opcode");
    }
  }
}

static bool sameOperand(const MCOperand &A, const MCOperand &B) {
  if (A.isReg() && B.isReg())
    return A.getReg() == B.getReg();
  if (A.isImm() && B.isImm())
    return A.getImm() == B.getImm();
  if (A.isExpr() && B.isExpr())
    return A.getExpr() == B.getExpr();
  return false;
}

/// The system register NZCV (op0=3, op1=3, CRn=4, CRm=2, op2=0) for MRS/MSR.
constexpr unsigned NZCVSysReg = 0xda10;

static bool isSaveFlags(const MCInst &I) {
  return I.getOpcode() == AArch64::MRS && isImm(I, 1) &&
         I.getOperand(1).getImm() == NZCVSysReg;
}
static bool isRestoreFlags(const MCInst &I) {
  return I.getOpcode() == AArch64::MSR && isImm(I, 0) &&
         I.getOperand(0).getImm() == NZCVSysReg;
}

static bool readsFlags(const MCInstrDesc &D) {
  return D.hasImplicitUseOfPhysReg(AArch64::NZCV);
}
static bool writesFlags(const MCInstrDesc &D) {
  return D.hasImplicitDefOfPhysReg(AArch64::NZCV);
}

//===----------------------------------------------------------------------===//
// Search
//===----------------------------------------------------------------------===//

struct Search {
  const AArch64InstrRewriter &RW;
  Context &C;
  Regs RG;
  const MCInstrInfo &MII;
  /// Registers that scratch registers must not overlap: the registers of the
  /// original instruction and every scratch register handed out so far.
  SmallVector<MCRegister, 16> InUse;
  unsigned Budget = InitialBudget;
  /// Instructions (with the needed flags) known not to be rewritable with a
  /// number of remaining levels (and so with fewer either).
  std::map<std::pair<std::string, unsigned>, unsigned> FailedWith;

  Search(const AArch64InstrRewriter &RW, Context &C)
      : RW(RW), C(C), RG{RW.getRegisterInfo()}, MII(RW.getInstrInfo()) {}

  const MCInstrDesc &desc(const MCInst &I) const {
    return MII.get(I.getOpcode());
  }

  MCRegister scratch(unsigned RCID) {
    MCRegister R = C.getScratch(RCID, InUse);
    if (R)
      InUse.push_back(R);
    return R;
  }
  MCRegister scratchX() { return scratch(AArch64::GPR64RegClassID); }
  /// A W or X scratch register.
  MCRegister scratchGPR(bool Is64) {
    MCRegister X = scratchX();
    return X && !Is64 ? RG.w(X) : X;
  }
  MCRegister scratchQ() { return scratch(AArch64::FPR128RegClassID); }

  MCSymbol *label() { return C.createLabel(); }
  const MCExpr *labelRef(MCSymbol *S) {
    return MCSymbolRefExpr::create(S, *C.Ctx);
  }

  /// Rewrite I with at most Remaining levels of nested rewrites.
  bool run(const MCInst &I, unsigned Needed, unsigned Remaining, Sequence &Out);
  bool tryCandidate(const MCInst &Orig, const Sequence &Cand, unsigned Needed,
                    unsigned Remaining, Sequence &Out);
};

using RuleFn = bool (*)(Search &S, const MCInst &I, unsigned Needed,
                        Sequence &Out);

//===----------------------------------------------------------------------===//
// Rules: registers
//===----------------------------------------------------------------------===//

/// Copy between two registers of the same kind.
static bool copyReg(const Regs &RG, MCRegister D, MCRegister S, Sequence &Out) {
  if (RG.isGPR(D) && RG.isGPR(S)) {
    Out.push_back(Item::inst(copyGPR(RG, D, S)));
    return true;
  }
  if (RG.inClass(AArch64::FPR128RegClassID, D)) {
    Out.push_back(
        Item::inst(makeInst(AArch64::ORRv16i8, {reg(D), reg(S), reg(S)})));
    return true;
  }
  if (RG.inClass(AArch64::FPR64RegClassID, D)) {
    Out.push_back(Item::inst(makeInst(AArch64::FMOVDr, {reg(D), reg(S)})));
    return true;
  }
  if (RG.inClass(AArch64::FPR32RegClassID, D) ||
      RG.inClass(AArch64::FPR16RegClassID, D) ||
      RG.inClass(AArch64::FPR8RegClassID, D)) {
    // Copying the whole S register gives the same result: writing a B, H or
    // S register zeroes the rest of the vector register.
    Out.push_back(
        Item::inst(makeInst(AArch64::FMOVSr, {reg(RG.s(D)), reg(RG.s(S))})));
    return true;
  }
  return false;
}

/// Replace each forbidden register by a scratch register, copying it in
/// before and out after the instruction.
static bool ruleForbiddenRegister(Search &S, const MCInst &I, unsigned,
                                  Sequence &Out) {
  const MCInstrDesc &D = S.desc(I);
  SmallVector<AArch64InstrRestrictions::Violation, 4> Vs;
  S.RW.getRestrictions().check(I, &S.RW.getSubtargetInfo(), &Vs);
  SmallVector<MCRegister, 2> Bad;
  for (const auto &V : Vs)
    if (V.Kind == AArch64InstrRestrictions::Violation::ForbiddenRegister &&
        !is_contained(Bad, V.R))
      Bad.push_back(V.R);
  if (Bad.empty())
    return false;

  MCInst New = I;
  Sequence Before, After;
  for (MCRegister B : Bad) {
    SmallVector<unsigned, 2> Idxs;
    bool Reads = false, Writes = false;
    for (unsigned Idx = 0, E = I.getNumOperands(); Idx != E; ++Idx) {
      if (regOp(I, Idx) != B)
        continue;
      if (Idx >= D.getNumOperands())
        return false;
      Idxs.push_back(Idx);
      if (Idx < D.getNumDefs()) {
        Writes = true;
      } else {
        Reads = true;
      }
    }
    if (Writes && (D.isTerminator() || D.isCall() || D.isBranch()))
      return false;
    int16_t RC = D.operands()[Idxs.front()].RegClass;
    if (RC < 0)
      return false;
    // Scratch registers of the size of B.
    MCRegister Scratch;
    if (S.RG.isGPR(B)) {
      Scratch = S.scratchGPR(S.RG.isX(B));
    } else if (S.RG.q(B)) {
      MCRegister Q = S.scratchQ();
      if (!Q)
        return false;
      for (unsigned Sub : {0u, unsigned(AArch64::dsub), unsigned(AArch64::ssub),
                           unsigned(AArch64::hsub), unsigned(AArch64::bsub)}) {
        MCRegister Cand = Sub ? S.RG.MRI.getSubReg(Q, Sub) : Q;
        if (S.RG.MRI.getRegClass(RC).contains(Cand)) {
          Scratch = Cand;
          break;
        }
      }
    }
    if (!Scratch)
      return false;
    for (unsigned Idx : Idxs) {
      int16_t OpRC = D.operands()[Idx].RegClass;
      if (OpRC < 0 || !S.RG.MRI.getRegClass(OpRC).contains(Scratch))
        return false;
      New.getOperand(Idx).setReg(Scratch);
    }
    if (Reads && !copyReg(S.RG, Scratch, B, Before))
      return false;
    if (Writes && !S.RG.isZR(B) && !copyReg(S.RG, B, Scratch, After))
      return false;
  }
  Out.append(Before.begin(), Before.end());
  Out.push_back(Item::inst(New));
  Out.append(After.begin(), After.end());
  return true;
}

/// A result written to the zero register (e.g. "cmp" = "subs xzr, ...") can
/// be written to a scratch register instead.
static bool ruleZeroDestination(Search &S, const MCInst &I, unsigned,
                                Sequence &Out) {
  const MCInstrDesc &D = S.desc(I);
  if (D.getNumDefs() < 1 || !S.RG.isZR(regOp(I, 0)) || D.mayStore())
    return false;
  int16_t RC = D.operands()[0].RegClass;
  MCRegister Scratch = S.scratchGPR(regOp(I, 0) == AArch64::XZR);
  if (RC < 0 || !Scratch || !S.RG.MRI.getRegClass(RC).contains(Scratch))
    return false;
  MCInst New = I;
  New.getOperand(0).setReg(Scratch);
  Out.push_back(Item::inst(New));
  return true;
}

//===----------------------------------------------------------------------===//
// Rules: add/subtract
//===----------------------------------------------------------------------===//

struct AddSubInfo {
  unsigned Ri, Rs, Rx, Rx64;
  bool Is64, IsSub, SetsFlags;
};

static const AddSubInfo *getAddSubInfo(unsigned Opc) {
  static const AddSubInfo Table[] = {
      {AArch64::ADDWri, AArch64::ADDWrs, AArch64::ADDWrx, 0, false, false,
       false},
      {AArch64::ADDXri, AArch64::ADDXrs, AArch64::ADDXrx, AArch64::ADDXrx64,
       true, false, false},
      {AArch64::SUBWri, AArch64::SUBWrs, AArch64::SUBWrx, 0, false, true,
       false},
      {AArch64::SUBXri, AArch64::SUBXrs, AArch64::SUBXrx, AArch64::SUBXrx64,
       true, true, false},
      {AArch64::ADDSWri, AArch64::ADDSWrs, AArch64::ADDSWrx, 0, false, false,
       true},
      {AArch64::ADDSXri, AArch64::ADDSXrs, AArch64::ADDSXrx, AArch64::ADDSXrx64,
       true, false, true},
      {AArch64::SUBSWri, AArch64::SUBSWrs, AArch64::SUBSWrx, 0, false, true,
       true},
      {AArch64::SUBSXri, AArch64::SUBSXrs, AArch64::SUBSXrx, AArch64::SUBSXrx64,
       true, true, true},
  };
  for (const AddSubInfo &A : Table)
    if (Opc == A.Ri || Opc == A.Rs || Opc == A.Rx || (A.Rx64 && Opc == A.Rx64))
      return &A;
  return nullptr;
}

static const AddSubInfo *findAddSub(bool Is64, bool IsSub, bool SetsFlags) {
  for (unsigned Opc : {AArch64::ADDWri, AArch64::ADDXri, AArch64::SUBWri,
                       AArch64::SUBXri, AArch64::ADDSWri, AArch64::ADDSXri,
                       AArch64::SUBSWri, AArch64::SUBSXri}) {
    const AddSubInfo *A = getAddSubInfo(Opc);
    if (A->Is64 == Is64 && A->IsSub == IsSub && A->SetsFlags == SetsFlags)
      return A;
  }
  return nullptr;
}

/// d = n op T, using the shifted register form, or the extended register form
/// if n or d is SP.
static MCInst addSubReg(const Regs &RG, const AddSubInfo &A, MCRegister D,
                        MCRegister N, MCRegister T) {
  if (RG.isSP(D) || RG.isSP(N)) {
    if (A.Is64)
      return makeInst(
          A.Rx64, {reg(D), reg(N), reg(RG.x(T)),
                   imm(AArch64_AM::getArithExtendImm(AArch64_AM::UXTX, 0))});
    return makeInst(A.Rx,
                    {reg(D), reg(N), reg(RG.w(T)),
                     imm(AArch64_AM::getArithExtendImm(AArch64_AM::UXTW, 0))});
  }
  return makeInst(A.Rs, {reg(D), reg(N), reg(T), imm(lsl(0))});
}

/// add/sub (immediate): materialize the immediate (or its negation, swapping
/// add and sub) and use a register form.
template <bool Negate>
static bool ruleAddSubImmToReg(Search &S, const MCInst &I, unsigned,
                               Sequence &Out) {
  const AddSubInfo *A = getAddSubInfo(I.getOpcode());
  if (!A || I.getOpcode() != A->Ri || !isImm(I, 2) || !isImm(I, 3))
    return false;
  uint64_t V = static_cast<uint64_t>(I.getOperand(2).getImm())
               << AArch64_AM::getShiftValue(I.getOperand(3).getImm());
  // For the flag setting forms, "x - k" and "x + -k" set the same flags
  // unless k is 0.
  if (Negate && (A->SetsFlags && V == 0))
    return false;
  const AddSubInfo *Target =
      Negate ? findAddSub(A->Is64, !A->IsSub, A->SetsFlags) : A;
  MCRegister D = regOp(I, 0), N = regOp(I, 1);
  // The destination can hold the immediate if it is not also the source.
  MCRegister T;
  if (!S.RG.isZR(D) && !S.RG.isSP(D) && D != N)
    T = D;
  else
    T = S.scratchGPR(A->Is64);
  if (!T)
    return false;
  materialize(S.RG, T, Negate ? -V : V, Out);
  Out.push_back(Item::inst(addSubReg(S.RG, *Target, D, N, T)));
  return true;
}

/// add/sub (shifted register) variants.
static bool ruleAddSubShifted(Search &S, const MCInst &I, unsigned Needed,
                              Sequence &Out) {
  const AddSubInfo *A = getAddSubInfo(I.getOpcode());
  if (!A || I.getOpcode() != A->Rs || !isImm(I, 3))
    return false;
  MCRegister D = regOp(I, 0), N = regOp(I, 1), M = regOp(I, 2);
  unsigned Shift = I.getOperand(3).getImm();
  if (AArch64_AM::getShiftValue(Shift) != 0) {
    // Shift separately.
    MCRegister T = S.scratchGPR(A->Is64);
    if (!T)
      return false;
    Out.push_back(Item::inst(shiftInst(S.RG, A->Is64, T, M,
                                       AArch64_AM::getShiftType(Shift),
                                       AArch64_AM::getShiftValue(Shift))));
    Out.push_back(
        Item::inst(makeInst(A->Rs, {reg(D), reg(N), reg(T), imm(lsl(0))})));
    return true;
  }
  // Extended register form (n and d must not be the zero register, which
  // that form cannot express).
  if (!S.RG.isZR(N) && !(S.RG.isZR(D) && !A->SetsFlags)) {
    if (A->Is64)
      Out.push_back(Item::inst(makeInst(
          A->Rx64, {reg(D), reg(N), reg(M),
                    imm(AArch64_AM::getArithExtendImm(AArch64_AM::UXTX, 0))})));
    else
      Out.push_back(Item::inst(makeInst(
          A->Rx, {reg(D), reg(N), reg(M),
                  imm(AArch64_AM::getArithExtendImm(AArch64_AM::UXTW, 0))})));
    return true;
  }
  return false;
}

/// add <-> sub of the negation (not for the flag setting forms).
static bool ruleAddSubNegate(Search &S, const MCInst &I, unsigned,
                             Sequence &Out) {
  const AddSubInfo *A = getAddSubInfo(I.getOpcode());
  if (!A || A->SetsFlags || I.getOpcode() != A->Rs || !isImm(I, 3))
    return false;
  MCRegister D = regOp(I, 0), N = regOp(I, 1), M = regOp(I, 2);
  MCRegister T = S.scratchGPR(A->Is64);
  if (!T)
    return false;
  // T = -(m << shift)
  Out.push_back(Item::inst(makeInst(
      A->Is64 ? AArch64::SUBXrs : AArch64::SUBWrs,
      {reg(T), reg(S.RG.zr(A->Is64)), reg(M), imm(I.getOperand(3).getImm())})));
  const AddSubInfo *Other = findAddSub(A->Is64, !A->IsSub, false);
  Out.push_back(
      Item::inst(makeInst(Other->Rs, {reg(D), reg(N), reg(T), imm(lsl(0))})));
  return true;
}

/// sub (shifted register) as n + ~m + 1.
static bool ruleSubViaNot(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  const AddSubInfo *A = getAddSubInfo(I.getOpcode());
  if (!A || A->SetsFlags || !A->IsSub || I.getOpcode() != A->Rs || !isImm(I, 3))
    return false;
  MCRegister D = regOp(I, 0), N = regOp(I, 1), M = regOp(I, 2);
  if (S.RG.isZR(D))
    return true;
  MCRegister T = S.scratchGPR(A->Is64);
  if (!T)
    return false;
  bool Is64 = A->Is64;
  Out.push_back(Item::inst(makeInst(
      Is64 ? AArch64::ORNXrs : AArch64::ORNWrs,
      {reg(T), reg(S.RG.zr(Is64)), reg(M), imm(I.getOperand(3).getImm())})));
  Out.push_back(Item::inst(makeInst(Is64 ? AArch64::ADDXrs : AArch64::ADDWrs,
                                    {reg(D), reg(N), reg(T), imm(0)})));
  addImmediate(S.RG, D, D, 1, Out);
  return true;
}

/// add/sub via multiply-add: n + m*1, n - m*1.
static bool ruleAddSubMadd(Search &S, const MCInst &I, unsigned,
                           Sequence &Out) {
  const AddSubInfo *A = getAddSubInfo(I.getOpcode());
  if (!A || A->SetsFlags || I.getOpcode() != A->Rs || !isImm(I, 3) ||
      I.getOperand(3).getImm() != 0)
    return false;
  MCRegister D = regOp(I, 0), N = regOp(I, 1), M = regOp(I, 2);
  if (S.RG.isZR(D))
    return false;
  MCRegister T = S.scratchGPR(A->Is64);
  if (!T)
    return false;
  materialize(S.RG, T, 1, Out);
  unsigned Opc = A->IsSub ? (A->Is64 ? AArch64::MSUBXrrr : AArch64::MSUBWrrr)
                          : (A->Is64 ? AArch64::MADDXrrr : AArch64::MADDWrrr);
  Out.push_back(Item::inst(makeInst(Opc, {reg(D), reg(M), reg(T), reg(N)})));
  return true;
}

/// add/sub (extended register): extend separately.
static bool ruleAddSubExtended(Search &S, const MCInst &I, unsigned,
                               Sequence &Out) {
  const AddSubInfo *A = getAddSubInfo(I.getOpcode());
  if (!A || (I.getOpcode() != A->Rx && I.getOpcode() != A->Rx64) ||
      !isImm(I, 3))
    return false;
  MCRegister D = regOp(I, 0), N = regOp(I, 1), M = regOp(I, 2);
  unsigned Ext = I.getOperand(3).getImm();
  AArch64_AM::ShiftExtendType ET = AArch64_AM::getArithExtendType(Ext);
  unsigned Amt = AArch64_AM::getArithShiftValue(Ext);
  unsigned Width = 64;
  bool Signed = false;
  switch (ET) {
  case AArch64_AM::UXTB:
    Width = 8;
    break;
  case AArch64_AM::UXTH:
    Width = 16;
    break;
  case AArch64_AM::UXTW:
    Width = 32;
    break;
  case AArch64_AM::UXTX:
    Width = 64;
    break;
  case AArch64_AM::SXTB:
    Width = 8;
    Signed = true;
    break;
  case AArch64_AM::SXTH:
    Width = 16;
    Signed = true;
    break;
  case AArch64_AM::SXTW:
    Width = 32;
    Signed = true;
    break;
  case AArch64_AM::SXTX:
    Width = 64;
    Signed = true;
    break;
  default:
    return false;
  }
  unsigned Size = A->Is64 ? 64 : 32;
  Width = std::min(Width, Size);
  MCRegister T = S.scratchGPR(A->Is64);
  if (!T)
    return false;
  MCRegister MSized = A->Is64 ? S.RG.x(M) : S.RG.w(M);
  if (Width == Size) {
    Out.push_back(
        Item::inst(shiftInst(S.RG, A->Is64, T, MSized, AArch64_AM::LSL, Amt)));
  } else {
    // [su]bfiz T, M, #Amt, #Width
    unsigned Opc = Signed ? (A->Is64 ? AArch64::SBFMXri : AArch64::SBFMWri)
                          : (A->Is64 ? AArch64::UBFMXri : AArch64::UBFMWri);
    Out.push_back(Item::inst(makeInst(
        Opc, {reg(T), reg(MSized), imm((Size - Amt) % Size), imm(Width - 1)})));
  }
  Out.push_back(Item::inst(addSubReg(S.RG, *A, D, N, T)));
  return true;
}

/// Flag setting forms whose flags are not needed: use the plain form (or
/// nothing at all if the result is discarded too). Plain forms whose flags
/// may be clobbered: use the flag setting form.
static bool ruleFlagSettingSwap(Search &S, const MCInst &I, unsigned Needed,
                                Sequence &Out) {
  static const std::pair<unsigned, unsigned> Pairs[] = {
      {AArch64::ADDSWri, AArch64::ADDWri},
      {AArch64::ADDSXri, AArch64::ADDXri},
      {AArch64::ADDSWrs, AArch64::ADDWrs},
      {AArch64::ADDSXrs, AArch64::ADDXrs},
      {AArch64::ADDSWrx, AArch64::ADDWrx},
      {AArch64::ADDSXrx, AArch64::ADDXrx},
      {AArch64::ADDSXrx64, AArch64::ADDXrx64},
      {AArch64::SUBSWri, AArch64::SUBWri},
      {AArch64::SUBSXri, AArch64::SUBXri},
      {AArch64::SUBSWrs, AArch64::SUBWrs},
      {AArch64::SUBSXrs, AArch64::SUBXrs},
      {AArch64::SUBSWrx, AArch64::SUBWrx},
      {AArch64::SUBSXrx, AArch64::SUBXrx},
      {AArch64::SUBSXrx64, AArch64::SUBXrx64},
      {AArch64::ANDSWri, AArch64::ANDWri},
      {AArch64::ANDSXri, AArch64::ANDXri},
      {AArch64::ANDSWrs, AArch64::ANDWrs},
      {AArch64::ANDSXrs, AArch64::ANDXrs},
      {AArch64::BICSWrs, AArch64::BICWrs},
      {AArch64::BICSXrs, AArch64::BICXrs},
  };
  if (Needed != 0)
    return false;
  MCRegister D = regOp(I, 0);
  for (auto [SetsFlags, Plain] : Pairs) {
    if (I.getOpcode() == SetsFlags) {
      if (S.RG.isZR(D))
        return true; // Only flags, and nobody needs them: nothing to do.
      // In the plain immediate add/sub forms, register 31 is SP, not ZR, and
      // the destination of the plain logical immediate forms can be SP.
      MCInst New = I;
      New.setOpcode(Plain);
      Out.push_back(Item::inst(New));
      return true;
    }
    if (I.getOpcode() == Plain) {
      // The flag setting forms cannot write SP (register 31 is ZR there).
      if (S.RG.isSP(D) || readsFlags(S.desc(I)))
        return false;
      MCInst New = I;
      New.setOpcode(SetsFlags);
      Out.push_back(Item::inst(New));
      return true;
    }
  }
  return false;
}

/// Flag setting add/sub/and with only N and Z needed (or all flags for "and"):
/// compute the result, then set the flags from it with "adds zr, r, #0",
/// which sets N and Z from r and clears C and V (as "ands" does).
static bool ruleFlagsFromResult(Search &S, const MCInst &I, unsigned Needed,
                                Sequence &Out) {
  static const std::pair<unsigned, unsigned> Pairs[] = {
      {AArch64::ADDSWri, AArch64::ADDWri}, {AArch64::ADDSXri, AArch64::ADDXri},
      {AArch64::ADDSWrs, AArch64::ADDWrs}, {AArch64::ADDSXrs, AArch64::ADDXrs},
      {AArch64::SUBSWri, AArch64::SUBWri}, {AArch64::SUBSXri, AArch64::SUBXri},
      {AArch64::SUBSWrs, AArch64::SUBWrs}, {AArch64::SUBSXrs, AArch64::SUBXrs},
      {AArch64::ANDSWri, AArch64::ANDWri}, {AArch64::ANDSXri, AArch64::ANDXri},
      {AArch64::ANDSWrs, AArch64::ANDWrs}, {AArch64::ANDSXrs, AArch64::ANDXrs},
      {AArch64::BICSWrs, AArch64::BICWrs}, {AArch64::BICSXrs, AArch64::BICXrs},
  };
  unsigned Plain = 0;
  for (auto [SetsFlags, P] : Pairs)
    if (I.getOpcode() == SetsFlags)
      Plain = P;
  if (!Plain)
    return false;
  bool Logical =
      I.getOpcode() == AArch64::ANDSWri || I.getOpcode() == AArch64::ANDSXri ||
      I.getOpcode() == AArch64::ANDSWrs || I.getOpcode() == AArch64::ANDSXrs ||
      I.getOpcode() == AArch64::BICSWrs || I.getOpcode() == AArch64::BICSXrs;
  if (!Logical &&
      (Needed & (AArch64InstrRewriter::FlagC | AArch64InstrRewriter::FlagV)))
    return false;
  bool Is64 = S.RG.isX(regOp(I, 0));
  MCRegister D = regOp(I, 0);
  MCRegister T = S.RG.isZR(D) ? S.scratchGPR(Is64) : D;
  if (!T)
    return false;
  MCInst New = I;
  New.setOpcode(Plain);
  New.getOperand(0).setReg(T);
  Out.push_back(Item::inst(New));
  Out.push_back(
      Item::inst(makeInst(Is64 ? AArch64::ADDSXri : AArch64::ADDSWri,
                          {reg(S.RG.zr(Is64)), reg(T), imm(0), imm(0)})));
  return true;
}

/// adc/sbc: read the carry flag with cset first.
static bool ruleCarry(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  unsigned Opc = I.getOpcode();
  bool Is64, IsSub;
  switch (Opc) {
  case AArch64::ADCWr:
    Is64 = false;
    IsSub = false;
    break;
  case AArch64::ADCXr:
    Is64 = true;
    IsSub = false;
    break;
  case AArch64::SBCWr:
    Is64 = false;
    IsSub = true;
    break;
  case AArch64::SBCXr:
    Is64 = true;
    IsSub = true;
    break;
  default:
    return false;
  }
  MCRegister D = regOp(I, 0), N = regOp(I, 1), M = regOp(I, 2);
  MCRegister T = S.scratchGPR(Is64);
  if (!T || S.RG.isZR(D))
    return false;
  MCRegister ZR = S.RG.zr(Is64);
  // adc: T = C (cset hs); sbc: T = !C (cset lo).
  Out.push_back(Item::inst(makeInst(
      Is64 ? AArch64::CSINCXr : AArch64::CSINCWr,
      {reg(T), reg(ZR), reg(ZR), imm(IsSub ? AArch64CC::HS : AArch64CC::LO)})));
  unsigned Rs = IsSub ? (Is64 ? AArch64::SUBXrs : AArch64::SUBWrs)
                      : (Is64 ? AArch64::ADDXrs : AArch64::ADDWrs);
  Out.push_back(Item::inst(makeInst(Rs, {reg(D), reg(N), reg(M), imm(0)})));
  Out.push_back(Item::inst(makeInst(Rs, {reg(D), reg(D), reg(T), imm(0)})));
  return true;
}

//===----------------------------------------------------------------------===//
// Rules: logical operations
//===----------------------------------------------------------------------===//

struct LogicalInfo {
  unsigned Rs, Ri; // Ri is 0 if there is no immediate form.
  bool Is64;
  enum OpKind { And, Orr, Eor, Bic, Orn, Eon } Op;
  bool SetsFlags;
};

static const LogicalInfo *getLogicalInfo(unsigned Opc) {
  static const LogicalInfo Table[] = {
      {AArch64::ANDWrs, AArch64::ANDWri, false, LogicalInfo::And, false},
      {AArch64::ANDXrs, AArch64::ANDXri, true, LogicalInfo::And, false},
      {AArch64::ORRWrs, AArch64::ORRWri, false, LogicalInfo::Orr, false},
      {AArch64::ORRXrs, AArch64::ORRXri, true, LogicalInfo::Orr, false},
      {AArch64::EORWrs, AArch64::EORWri, false, LogicalInfo::Eor, false},
      {AArch64::EORXrs, AArch64::EORXri, true, LogicalInfo::Eor, false},
      {AArch64::BICWrs, 0, false, LogicalInfo::Bic, false},
      {AArch64::BICXrs, 0, true, LogicalInfo::Bic, false},
      {AArch64::ORNWrs, 0, false, LogicalInfo::Orn, false},
      {AArch64::ORNXrs, 0, true, LogicalInfo::Orn, false},
      {AArch64::EONWrs, 0, false, LogicalInfo::Eon, false},
      {AArch64::EONXrs, 0, true, LogicalInfo::Eon, false},
      {AArch64::ANDSWrs, AArch64::ANDSWri, false, LogicalInfo::And, true},
      {AArch64::ANDSXrs, AArch64::ANDSXri, true, LogicalInfo::And, true},
      {AArch64::BICSWrs, 0, false, LogicalInfo::Bic, true},
      {AArch64::BICSXrs, 0, true, LogicalInfo::Bic, true},
  };
  for (const LogicalInfo &L : Table)
    if (Opc == L.Rs || (L.Ri && Opc == L.Ri))
      return &L;
  return nullptr;
}

static unsigned logicalOpc(LogicalInfo::OpKind K, bool Is64) {
  for (unsigned Opc :
       {AArch64::ANDWrs, AArch64::ANDXrs, AArch64::ORRWrs, AArch64::ORRXrs,
        AArch64::EORWrs, AArch64::EORXrs, AArch64::BICWrs, AArch64::BICXrs,
        AArch64::ORNWrs, AArch64::ORNXrs, AArch64::EONWrs, AArch64::EONXrs}) {
    const LogicalInfo *L = getLogicalInfo(Opc);
    if (L->Op == K && L->Is64 == Is64)
      return Opc;
  }
  llvm_unreachable("no such logical operation");
}

static MCInst logical(LogicalInfo::OpKind K, bool Is64, MCRegister D,
                      MCRegister N, MCRegister M) {
  return makeInst(logicalOpc(K, Is64), {reg(D), reg(N), reg(M), imm(lsl(0))});
}

/// Logical (immediate): materialize the bitmask and use the register form.
static bool ruleLogicalImmToReg(Search &S, const MCInst &I, unsigned,
                                Sequence &Out) {
  const LogicalInfo *L = getLogicalInfo(I.getOpcode());
  if (!L || I.getOpcode() != L->Ri || !isImm(I, 2))
    return false;
  unsigned Size = L->Is64 ? 64 : 32;
  uint64_t V =
      AArch64_AM::decodeLogicalImmediate(I.getOperand(2).getImm(), Size);
  MCRegister D = regOp(I, 0), N = regOp(I, 1);
  // "orr d, zr, #imm" is "mov d, #imm".
  if (L->Op == LogicalInfo::Orr && S.RG.isZR(N) && !S.RG.isSP(D)) {
    materialize(S.RG, D, V, Out);
    // The plain materialization may be the same instruction.
    if (Out.size() == 1 && Out[0].Inst.getOpcode() == I.getOpcode())
      return false;
    return true;
  }
  bool DIsSP = S.RG.isSP(D);
  MCRegister T =
      (!DIsSP && D != N && !S.RG.isZR(D)) ? D : S.scratchGPR(L->Is64);
  if (!T)
    return false;
  materialize(S.RG, T, V, Out);
  MCInst New =
      makeInst(L->Rs, {reg(DIsSP ? T : D), reg(N), reg(T), imm(lsl(0))});
  Out.push_back(Item::inst(New));
  if (DIsSP)
    Out.push_back(Item::inst(copyGPR(S.RG, D, T)));
  return true;
}

/// Logical (shifted register): shift separately; De Morgan equivalents.
template <unsigned Variant>
static bool ruleLogicalReg(Search &S, const MCInst &I, unsigned,
                           Sequence &Out) {
  const LogicalInfo *L = getLogicalInfo(I.getOpcode());
  if (!L || L->SetsFlags || I.getOpcode() != L->Rs || !isImm(I, 3))
    return false;
  bool Is64 = L->Is64;
  MCRegister D = regOp(I, 0), N = regOp(I, 1), M = regOp(I, 2);
  MCRegister ZR = S.RG.zr(Is64);
  unsigned Shift = I.getOperand(3).getImm();
  if (AArch64_AM::getShiftValue(Shift) != 0) {
    if (Variant != 0)
      return false;
    MCRegister T = S.scratchGPR(Is64);
    if (!T)
      return false;
    Out.push_back(
        Item::inst(shiftInst(S.RG, Is64, T, M, AArch64_AM::getShiftType(Shift),
                             AArch64_AM::getShiftValue(Shift))));
    Out.push_back(Item::inst(logical(L->Op, Is64, D, N, T)));
    return true;
  }
  if (S.RG.isZR(D))
    return false;

  // Register moves: "orr d, zr, m".
  if (L->Op == LogicalInfo::Orr && N == ZR) {
    switch (Variant) {
    case 0: // add d, m, #0  (only an alias of "mov" when SP is involved)
      if (S.RG.isZR(M))
        return false;
      Out.push_back(
          Item::inst(makeInst(Is64 ? AArch64::ADDXri : AArch64::ADDWri,
                              {reg(D), reg(M), imm(0), imm(0)})));
      return true;
    case 1: // and d, m, m
      Out.push_back(Item::inst(logical(LogicalInfo::And, Is64, D, M, M)));
      return true;
    case 2: // eor d, m, zr
      Out.push_back(Item::inst(logical(LogicalInfo::Eor, Is64, D, M, ZR)));
      return true;
    case 3: // add d, zr, m
      Out.push_back(
          Item::inst(makeInst(Is64 ? AArch64::ADDXrs : AArch64::ADDWrs,
                              {reg(D), reg(ZR), reg(M), imm(0)})));
      return true;
    default:
      return false;
    }
  }
  // "orn d, zr, m" is "mvn d, m".
  if (L->Op == LogicalInfo::Orn && N == ZR) {
    switch (Variant) {
    case 0: // eon d, m, zr
      Out.push_back(Item::inst(logical(LogicalInfo::Eon, Is64, D, M, ZR)));
      return true;
    case 1: { // d = -1 - m
      MCRegister T = S.scratchGPR(Is64);
      if (!T)
        return false;
      materialize(S.RG, T, ~0ULL, Out);
      Out.push_back(
          Item::inst(makeInst(Is64 ? AArch64::SUBXrs : AArch64::SUBWrs,
                              {reg(D), reg(T), reg(M), imm(0)})));
      return true;
    }
    default:
      return false;
    }
  }

  MCRegister T1 = S.scratchGPR(Is64);
  if (!T1)
    return false;
  auto Mvn = [&](MCRegister Dst, MCRegister Src) {
    Out.push_back(Item::inst(logical(LogicalInfo::Orn, Is64, Dst, ZR, Src)));
  };
  switch (L->Op) {
  case LogicalInfo::And:
    if (Variant != 0)
      return false;
    Mvn(T1, M); // n & m = n & ~(~m)
    Out.push_back(Item::inst(logical(LogicalInfo::Bic, Is64, D, N, T1)));
    return true;
  case LogicalInfo::Bic:
    if (Variant != 0)
      return false;
    Mvn(T1, M);
    Out.push_back(Item::inst(logical(LogicalInfo::And, Is64, D, N, T1)));
    return true;
  case LogicalInfo::Orn:
    if (Variant != 0)
      return false;
    Mvn(T1, M);
    Out.push_back(Item::inst(logical(LogicalInfo::Orr, Is64, D, N, T1)));
    return true;
  case LogicalInfo::Eon:
    if (Variant != 0)
      return false;
    Mvn(T1, M);
    Out.push_back(Item::inst(logical(LogicalInfo::Eor, Is64, D, N, T1)));
    return true;
  case LogicalInfo::Orr:
    if (Variant == 0) { // n | m = n | ~(~m)
      Mvn(T1, M);
      Out.push_back(Item::inst(logical(LogicalInfo::Orn, Is64, D, N, T1)));
      return true;
    }
    if (Variant == 1) { // n | m = (n ^ m) ^ (n & m)
      MCRegister T2 = S.scratchGPR(Is64);
      if (!T2)
        return false;
      Out.push_back(Item::inst(logical(LogicalInfo::Eor, Is64, T1, N, M)));
      Out.push_back(Item::inst(logical(LogicalInfo::And, Is64, T2, N, M)));
      Out.push_back(Item::inst(logical(LogicalInfo::Eor, Is64, D, T1, T2)));
      return true;
    }
    return false;
  case LogicalInfo::Eor:
    if (Variant == 0) { // n ^ m = n ^~ (~m)
      Mvn(T1, M);
      Out.push_back(Item::inst(logical(LogicalInfo::Eon, Is64, D, N, T1)));
      return true;
    }
    if (Variant == 1) { // n ^ m = (n | m) & ~(n & m)
      MCRegister T2 = S.scratchGPR(Is64);
      if (!T2)
        return false;
      Out.push_back(Item::inst(logical(LogicalInfo::Orr, Is64, T1, N, M)));
      Out.push_back(Item::inst(logical(LogicalInfo::And, Is64, T2, N, M)));
      Out.push_back(Item::inst(logical(LogicalInfo::Bic, Is64, D, T1, T2)));
      return true;
    }
    return false;
  }
  return false;
}

/// A pure shift ("orr d, zr, m, <shift> #k", or the same with add/eor) in
/// another form: ubfm/sbfm (lsl, lsr, asr), extr (ror), or another of the
/// zero register idioms.
template <unsigned Variant>
static bool ruleShiftIdiom(Search &S, const MCInst &I, unsigned,
                           Sequence &Out) {
  unsigned Opc = I.getOpcode();
  bool Is64;
  switch (Opc) {
  case AArch64::ORRXrs:
  case AArch64::ADDXrs:
  case AArch64::EORXrs:
    Is64 = true;
    break;
  case AArch64::ORRWrs:
  case AArch64::ADDWrs:
  case AArch64::EORWrs:
    Is64 = false;
    break;
  default:
    return false;
  }
  if (!S.RG.isZR(regOp(I, 1)) || !isImm(I, 3))
    return false;
  unsigned Shift = I.getOperand(3).getImm();
  unsigned Amt = AArch64_AM::getShiftValue(Shift);
  AArch64_AM::ShiftExtendType T = AArch64_AM::getShiftType(Shift);
  if (Amt == 0)
    return false;
  unsigned Size = Is64 ? 64 : 32;
  MCRegister D = regOp(I, 0), M = regOp(I, 2);
  switch (Variant) {
  case 0: // bitfield move / extract
    switch (T) {
    case AArch64_AM::LSL:
      Out.push_back(Item::inst(makeInst(
          Is64 ? AArch64::UBFMXri : AArch64::UBFMWri,
          {reg(D), reg(M), imm((Size - Amt) % Size), imm(Size - 1 - Amt)})));
      return true;
    case AArch64_AM::LSR:
      Out.push_back(
          Item::inst(makeInst(Is64 ? AArch64::UBFMXri : AArch64::UBFMWri,
                              {reg(D), reg(M), imm(Amt), imm(Size - 1)})));
      return true;
    case AArch64_AM::ASR:
      Out.push_back(
          Item::inst(makeInst(Is64 ? AArch64::SBFMXri : AArch64::SBFMWri,
                              {reg(D), reg(M), imm(Amt), imm(Size - 1)})));
      return true;
    case AArch64_AM::ROR:
      Out.push_back(
          Item::inst(makeInst(Is64 ? AArch64::EXTRXrri : AArch64::EXTRWrri,
                              {reg(D), reg(M), reg(M), imm(Amt)})));
      return true;
    default:
      return false;
    }
  case 1:
  case 2: {
    // The other zero register idioms (add has no ror).
    unsigned Alt[2];
    if (Opc == AArch64::ORRXrs || Opc == AArch64::ORRWrs) {
      Alt[0] = Is64 ? AArch64::ADDXrs : AArch64::ADDWrs;
      Alt[1] = Is64 ? AArch64::EORXrs : AArch64::EORWrs;
    } else if (Opc == AArch64::ADDXrs || Opc == AArch64::ADDWrs) {
      Alt[0] = Is64 ? AArch64::ORRXrs : AArch64::ORRWrs;
      Alt[1] = Is64 ? AArch64::EORXrs : AArch64::EORWrs;
    } else {
      Alt[0] = Is64 ? AArch64::ORRXrs : AArch64::ORRWrs;
      Alt[1] = Is64 ? AArch64::ADDXrs : AArch64::ADDWrs;
    }
    unsigned NewOpc = Alt[Variant - 1];
    if (T == AArch64_AM::ROR &&
        (NewOpc == AArch64::ADDXrs || NewOpc == AArch64::ADDWrs))
      return false;
    MCInst New = I;
    New.setOpcode(NewOpc);
    Out.push_back(Item::inst(New));
    return true;
  }
  case 3: { // lsl by multiplying with 2^k
    if (T != AArch64_AM::LSL || S.RG.isZR(D))
      return false;
    MCRegister K = S.scratchGPR(Is64);
    if (!K)
      return false;
    materialize(S.RG, K, 1ULL << Amt, Out);
    Out.push_back(
        Item::inst(makeInst(Is64 ? AArch64::MADDXrrr : AArch64::MADDWrrr,
                            {reg(D), reg(M), reg(K), reg(S.RG.zr(Is64))})));
    return true;
  }
  }
  return false;
}

/// orr and eor with arithmetic: n | m = n + m - (n & m),
/// n ^ m = n + m - 2 * (n & m).
static bool ruleLogicalArith(Search &S, const MCInst &I, unsigned,
                             Sequence &Out) {
  const LogicalInfo *L = getLogicalInfo(I.getOpcode());
  if (!L || L->SetsFlags || I.getOpcode() != L->Rs || !isImm(I, 3) ||
      I.getOperand(3).getImm() != 0 ||
      (L->Op != LogicalInfo::Orr && L->Op != LogicalInfo::Eor))
    return false;
  bool Is64 = L->Is64;
  MCRegister D = regOp(I, 0), N = regOp(I, 1), M = regOp(I, 2);
  if (S.RG.isZR(D) || S.RG.isZR(N))
    return false;
  MCRegister T = S.scratchGPR(Is64);
  if (!T)
    return false;
  Out.push_back(Item::inst(logical(LogicalInfo::And, Is64, T, N, M)));
  Out.push_back(Item::inst(makeInst(Is64 ? AArch64::ADDXrs : AArch64::ADDWrs,
                                    {reg(D), reg(N), reg(M), imm(0)})));
  Out.push_back(Item::inst(makeInst(
      Is64 ? AArch64::SUBXrs : AArch64::SUBWrs,
      {reg(D), reg(D), reg(T), imm(lsl(L->Op == LogicalInfo::Eor ? 1 : 0))})));
  return true;
}

/// umov (mov w, v.s[i]) through fmov, moving the lane down with ext first.
static bool ruleLaneMove(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  unsigned Opc = I.getOpcode();
  unsigned ESize;
  if (Opc == AArch64::UMOVvi32 || Opc == AArch64::UMOVvi32_idx0)
    ESize = 4;
  else if (Opc == AArch64::UMOVvi64 || Opc == AArch64::UMOVvi64_idx0)
    ESize = 8;
  else
    return false;
  MCRegister D = regOp(I, 0), Q = regOp(I, 1);
  int64_t Idx =
      I.getNumOperands() > 2 && isImm(I, 2) ? I.getOperand(2).getImm() : 0;
  MCRegister Src = Q;
  if (Idx != 0) {
    MCRegister T = S.scratchQ();
    if (!T)
      return false;
    Out.push_back(Item::inst(makeInst(
        AArch64::EXTv16i8, {reg(T), reg(Q), reg(Q), imm(Idx * ESize)})));
    Src = T;
  }
  Out.push_back(Item::inst(makeInst(
      ESize == 8 ? AArch64::FMOVDXr : AArch64::FMOVSWr,
      {reg(D), reg(S.RG.MRI.getSubReg(Src, ESize == 8 ? AArch64::dsub
                                                      : AArch64::ssub))})));
  return true;
}

struct LaneInfo {
  unsigned Size; // bytes
  unsigned Umov, InsGPR;
};

static const LaneInfo *getLaneInfo(unsigned Size) {
  static const LaneInfo Table[] = {
      {1, AArch64::UMOVvi8, AArch64::INSvi8gpr},
      {2, AArch64::UMOVvi16, AArch64::INSvi16gpr},
      {4, AArch64::UMOVvi32, AArch64::INSvi32gpr},
      {8, AArch64::UMOVvi64, AArch64::INSvi64gpr},
  };
  for (const LaneInfo &L : Table)
    if (L.Size == Size)
      return &L;
  return nullptr;
}

/// dup b/h/s/d, v.X[i] (mov) through a GPR: umov, then fmov (which zeroes
/// the rest of the destination, as dup does).
static bool ruleDupLane(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  unsigned Size;
  switch (I.getOpcode()) {
  case AArch64::DUPi8:
    Size = 1;
    break;
  case AArch64::DUPi16:
    Size = 2;
    break;
  case AArch64::DUPi32:
    Size = 4;
    break;
  case AArch64::DUPi64:
    Size = 8;
    break;
  default:
    return false;
  }
  const LaneInfo *L = getLaneInfo(Size);
  MCRegister D = regOp(I, 0), Q = regOp(I, 1);
  MCRegister T = S.scratchGPR(Size == 8);
  if (!T)
    return false;
  Out.push_back(Item::inst(
      makeInst(L->Umov, {reg(T), reg(Q), imm(I.getOperand(2).getImm())})));
  if (Size == 8)
    Out.push_back(
        Item::inst(makeInst(AArch64::FMOVXDr, {reg(S.RG.d(D)), reg(T)})));
  else
    Out.push_back(
        Item::inst(makeInst(AArch64::FMOVWSr, {reg(S.RG.s(D)), reg(T)})));
  return true;
}

/// ins v.X[i], r (mov): rebuild the 64-bit half that holds the lane in a GPR
/// with bfi, and write both halves back with fmov.
static bool ruleInsGPR(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  unsigned Size;
  switch (I.getOpcode()) {
  case AArch64::INSvi8gpr:
    Size = 1;
    break;
  case AArch64::INSvi16gpr:
    Size = 2;
    break;
  case AArch64::INSvi32gpr:
    Size = 4;
    break;
  case AArch64::INSvi64gpr:
    Size = 8;
    break;
  default:
    return false;
  }
  // Q, Q(tied), idx, Rn
  MCRegister Q = regOp(I, 0), R = regOp(I, 3);
  unsigned Bit = I.getOperand(2).getImm() * Size * 8;
  unsigned Half = Bit / 64, Pos = Bit % 64, Width = Size * 8;
  MCRegister Lo = S.scratchX(), Hi = S.scratchX();
  if (!Lo || !Hi)
    return false;
  MCRegister DQ = S.RG.MRI.getSubReg(Q, AArch64::dsub);
  Out.push_back(Item::inst(makeInst(AArch64::FMOVDXr, {reg(Lo), reg(DQ)})));
  Out.push_back(
      Item::inst(makeInst(AArch64::FMOVDXHighr, {reg(Hi), reg(Q), imm(1)})));
  MCRegister Target = Half ? Hi : Lo;
  if (Width == 64)
    Out.push_back(Item::inst(copyGPR(S.RG, Target, S.RG.x(R))));
  else
    Out.push_back(Item::inst(
        makeInst(AArch64::BFMXri, {reg(Target), reg(Target), reg(S.RG.x(R)),
                                   imm((64 - Pos) % 64), imm(Width - 1)})));
  Out.push_back(Item::inst(makeInst(AArch64::FMOVXDr, {reg(DQ), reg(Lo)})));
  Out.push_back(
      Item::inst(makeInst(AArch64::FMOVXDHighr, {reg(Q), reg(Hi), imm(1)})));
  return true;
}

/// ins v.X[i], v2.X[j] (mov): through a GPR.
static bool ruleInsLane(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  unsigned Size;
  switch (I.getOpcode()) {
  case AArch64::INSvi8lane:
    Size = 1;
    break;
  case AArch64::INSvi16lane:
    Size = 2;
    break;
  case AArch64::INSvi32lane:
    Size = 4;
    break;
  case AArch64::INSvi64lane:
    Size = 8;
    break;
  default:
    return false;
  }
  const LaneInfo *L = getLaneInfo(Size);
  // Q, Q(tied), idx, Q2, idx2
  MCRegister Q = regOp(I, 0), Q2 = regOp(I, 3);
  MCRegister T = S.scratchGPR(Size == 8);
  if (!T)
    return false;
  Out.push_back(Item::inst(
      makeInst(L->Umov, {reg(T), reg(Q2), imm(I.getOperand(4).getImm())})));
  Out.push_back(Item::inst(makeInst(
      L->InsGPR, {reg(Q), reg(Q), imm(I.getOperand(2).getImm()), reg(T)})));
  return true;
}

//===----------------------------------------------------------------------===//
// Rules: moves of immediates
//===----------------------------------------------------------------------===//

/// Set D (a W or X register) to V using one of several strategies.
static bool movImmStrategy(Search &S, MCRegister D, uint64_t V, bool Is64,
                           unsigned Strategy, Sequence &Out) {
  unsigned BitSize = Is64 ? 64 : 32;
  if (!Is64)
    V &= 0xffffffffULL;
  unsigned NumChunks = BitSize / 16;
  auto Chunk = [&](unsigned C) { return (V >> (C * 16)) & 0xffff; };
  unsigned MOVZ = Is64 ? AArch64::MOVZXi : AArch64::MOVZWi;
  unsigned MOVN = Is64 ? AArch64::MOVNXi : AArch64::MOVNWi;
  unsigned MOVK = Is64 ? AArch64::MOVKXi : AArch64::MOVKWi;
  auto Movk = [&](unsigned C) {
    Out.push_back(Item::inst(
        makeInst(MOVK, {reg(D), reg(D), imm(Chunk(C)), imm(C * 16)})));
  };
  switch (Strategy) {
  case 0: // orr d, zr, #V
    if (!AArch64_AM::isLogicalImmediate(V, BitSize))
      return false;
    Out.push_back(Item::inst(
        makeInst(Is64 ? AArch64::ORRXri : AArch64::ORRWri,
                 {reg(D), reg(S.RG.zr(Is64)),
                  imm(AArch64_AM::encodeLogicalImmediate(V, BitSize))})));
    return true;
  case 1:   // movz of the first nonzero chunk, then movk
  case 2: { // movn of the first non-0xffff chunk, then movk
    bool Inverted = Strategy == 2;
    uint64_t Background = Inverted ? 0xffff : 0;
    unsigned First = 0;
    while (First + 1 < NumChunks && Chunk(First) == Background)
      ++First;
    Out.push_back(Item::inst(makeInst(
        Inverted ? MOVN : MOVZ,
        {reg(D), imm(Inverted ? (~Chunk(First) & 0xffff) : Chunk(First)),
         imm(First * 16)})));
    for (unsigned C = First + 1; C != NumChunks; ++C)
      if (Chunk(C) != Background)
        Movk(C);
    return true;
  }
  case 3: // movz of 0xffff, then movk of every chunk
  case 4: // movn of 0, then movk of every chunk
    Out.push_back(Item::inst(
        makeInst(Strategy == 3 ? MOVZ : MOVN,
                 {reg(D), imm(Strategy == 3 ? 0xffff : 0), imm(0)})));
    for (unsigned C = 0; C != NumChunks; ++C)
      Movk(C);
    return true;
  case 5: // movz of the last chunk, then movk of the others
    Out.push_back(Item::inst(makeInst(
        MOVZ, {reg(D), imm(Chunk(NumChunks - 1)), imm((NumChunks - 1) * 16)})));
    for (unsigned C = 0; C + 1 < NumChunks; ++C)
      if (Chunk(C) != 0)
        Movk(C);
    return true;
  case 6: // (V - 1) + 1
    if (V == 0)
      return false;
    materialize(S.RG, D, V - 1, Out);
    Out.push_back(Item::inst(makeInst(Is64 ? AArch64::ADDXri : AArch64::ADDWri,
                                      {reg(D), reg(D), imm(1), imm(0)})));
    return true;
  case 7: { // the even and the odd bits, combined
    uint64_t A = V & 0x5555555555555555ULL, B = V & ~0x5555555555555555ULL;
    MCRegister T = S.scratchGPR(Is64);
    if (!T)
      return false;
    materialize(S.RG, D, A, Out);
    materialize(S.RG, T, B, Out);
    Out.push_back(Item::inst(logical(LogicalInfo::Orr, Is64, D, D, T)));
    return true;
  }
  }
  return false;
}

/// movz/movn: another way of materializing the same value.
template <unsigned Strategy>
static bool ruleMovImm(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  unsigned Opc = I.getOpcode();
  if ((Opc != AArch64::MOVZWi && Opc != AArch64::MOVZXi &&
       Opc != AArch64::MOVNWi && Opc != AArch64::MOVNXi) ||
      !isImm(I, 1) || !isImm(I, 2))
    return false;
  bool Is64 = Opc == AArch64::MOVZXi || Opc == AArch64::MOVNXi;
  uint64_t V = static_cast<uint64_t>(I.getOperand(1).getImm())
               << I.getOperand(2).getImm();
  if (Opc == AArch64::MOVNWi || Opc == AArch64::MOVNXi)
    V = ~V;
  MCRegister D = regOp(I, 0);
  if (S.RG.isZR(D))
    return Strategy == 0; // Writes nothing.
  return movImmStrategy(S, D, V, Is64, Strategy, Out);
}

/// "orr d, zr, #imm" (mov d, #imm): materialize the value differently.
template <unsigned Strategy>
static bool ruleLogicalImmMov(Search &S, const MCInst &I, unsigned,
                              Sequence &Out) {
  unsigned Opc = I.getOpcode();
  if ((Opc != AArch64::ORRXri && Opc != AArch64::ORRWri) ||
      !S.RG.isZR(regOp(I, 1)) || S.RG.isSP(regOp(I, 0)) || !isImm(I, 2))
    return false;
  bool Is64 = Opc == AArch64::ORRXri;
  uint64_t V = AArch64_AM::decodeLogicalImmediate(I.getOperand(2).getImm(),
                                                  Is64 ? 64 : 32);
  return movImmStrategy(S, regOp(I, 0), V, Is64, Strategy, Out);
}

/// movk d, #imm, lsl #s  ->  and d, d, #~(0xffff << s); orr d, d, T
static bool ruleMovK(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  unsigned Opc = I.getOpcode();
  if ((Opc != AArch64::MOVKWi && Opc != AArch64::MOVKXi) || !isImm(I, 2) ||
      !isImm(I, 3))
    return false;
  bool Is64 = Opc == AArch64::MOVKXi;
  unsigned Size = Is64 ? 64 : 32;
  MCRegister D = regOp(I, 0);
  unsigned Shift = I.getOperand(3).getImm();
  uint64_t Chunk = static_cast<uint64_t>(I.getOperand(2).getImm()) << Shift;
  uint64_t Mask = ~(0xffffULL << Shift);
  if (!Is64)
    Mask &= 0xffffffffULL;
  if (S.RG.isZR(D))
    return true;
  MCRegister T;
  if (Chunk) {
    T = S.scratchGPR(Is64);
    if (!T)
      return false;
    materialize(S.RG, T, Chunk, Out);
  }
  Out.push_back(Item::inst(makeInst(
      Is64 ? AArch64::ANDXri : AArch64::ANDWri,
      {reg(D), reg(D), imm(AArch64_AM::encodeLogicalImmediate(Mask, Size))})));
  if (Chunk)
    Out.push_back(Item::inst(logical(LogicalInfo::Orr, Is64, D, D, T)));
  return true;
}

//===----------------------------------------------------------------------===//
// Rules: shifts and bitfields
//===----------------------------------------------------------------------===//

/// ubfm/sbfm (lsl, lsr, asr, ubfx, sbfx, ubfiz, sbfiz, uxt*, sxt*) as a left
/// shift followed by a right shift.
template <bool UseAdd>
static bool ruleBitfieldShifts(Search &S, const MCInst &I, unsigned,
                               Sequence &Out) {
  unsigned Opc = I.getOpcode();
  bool Signed = Opc == AArch64::SBFMWri || Opc == AArch64::SBFMXri;
  if (!Signed && Opc != AArch64::UBFMWri && Opc != AArch64::UBFMXri)
    return false;
  bool Is64 = Opc == AArch64::SBFMXri || Opc == AArch64::UBFMXri;
  unsigned Size = Is64 ? 64 : 32;
  MCRegister D = regOp(I, 0), N = regOp(I, 1);
  unsigned ImmR = I.getOperand(2).getImm(), ImmS = I.getOperand(3).getImm();
  unsigned L = Size - 1 - ImmS;
  unsigned Rt = ImmS >= ImmR ? L + ImmR : ImmR - 1 - ImmS;
  auto Shift = [&](MCRegister Dst, MCRegister Src,
                   AArch64_AM::ShiftExtendType T, unsigned Amt) {
    if (UseAdd)
      Out.push_back(
          Item::inst(makeInst(Is64 ? AArch64::ADDXrs : AArch64::ADDWrs,
                              {reg(Dst), reg(S.RG.zr(Is64)), reg(Src),
                               imm(AArch64_AM::getShifterImm(T, Amt))})));
    else
      Out.push_back(Item::inst(shiftInst(S.RG, Is64, Dst, Src, T, Amt)));
  };
  if (S.RG.isZR(D))
    return true;
  if (L == 0 && Rt == 0) {
    Out.push_back(Item::inst(copyGPR(S.RG, D, N)));
    return true;
  }
  MCRegister Src = N;
  if (L != 0) {
    Shift(D, Src, AArch64_AM::LSL, L);
    Src = D;
  }
  if (Rt != 0)
    Shift(D, Src, Signed ? AArch64_AM::ASR : AArch64_AM::LSR, Rt);
  return true;
}

/// ubfm with immr == 0 (uxtb, uxth, ubfx #0): an "and" with a mask.
static bool ruleBitfieldMask(Search &S, const MCInst &I, unsigned,
                             Sequence &Out) {
  unsigned Opc = I.getOpcode();
  if ((Opc != AArch64::UBFMWri && Opc != AArch64::UBFMXri) ||
      I.getOperand(2).getImm() != 0)
    return false;
  bool Is64 = Opc == AArch64::UBFMXri;
  unsigned Size = Is64 ? 64 : 32;
  unsigned Width = I.getOperand(3).getImm() + 1;
  if (Width >= Size)
    return false;
  uint64_t Mask = maskTrailingOnes<uint64_t>(Width);
  Out.push_back(Item::inst(
      makeInst(Is64 ? AArch64::ANDXri : AArch64::ANDWri,
               {reg(regOp(I, 0)), reg(regOp(I, 1)),
                imm(AArch64_AM::encodeLogicalImmediate(Mask, Size))})));
  return true;
}

/// bfm (bfi, bfxil, bfc): extract the field with ubfm, then merge it with
/// "and" and "orr".
static bool ruleBitfieldInsert(Search &S, const MCInst &I, unsigned,
                               Sequence &Out) {
  unsigned Opc = I.getOpcode();
  if (Opc != AArch64::BFMWri && Opc != AArch64::BFMXri)
    return false;
  bool Is64 = Opc == AArch64::BFMXri;
  unsigned Size = Is64 ? 64 : 32;
  // d, d(tied), n, immr, imms
  MCRegister D = regOp(I, 0), N = regOp(I, 2);
  unsigned ImmR = I.getOperand(3).getImm(), ImmS = I.getOperand(4).getImm();
  unsigned Width, Pos;
  if (ImmS >= ImmR) {
    Width = ImmS - ImmR + 1;
    Pos = 0;
  } else {
    Width = ImmS + 1;
    Pos = Size - ImmR;
  }
  uint64_t Mask = maskTrailingOnes<uint64_t>(Width) << Pos;
  if (!Is64)
    Mask &= 0xffffffffULL;
  if (S.RG.isZR(D))
    return true;
  MCRegister T = S.scratchGPR(Is64);
  if (!T)
    return false;
  Out.push_back(Item::inst(makeInst(Is64 ? AArch64::UBFMXri : AArch64::UBFMWri,
                                    {reg(T), reg(N), imm(ImmR), imm(ImmS)})));
  uint64_t Keep = ~Mask & (Is64 ? ~0ULL : 0xffffffffULL);
  if (Keep == 0) {
    Out.push_back(Item::inst(copyGPR(S.RG, D, T)));
    return true;
  }
  Out.push_back(Item::inst(makeInst(
      Is64 ? AArch64::ANDXri : AArch64::ANDWri,
      {reg(D), reg(D), imm(AArch64_AM::encodeLogicalImmediate(Keep, Size))})));
  Out.push_back(Item::inst(logical(LogicalInfo::Orr, Is64, D, D, T)));
  return true;
}

/// extr (ror #imm): (m >> lsb) | (n << (size - lsb)).
static bool ruleExtract(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  unsigned Opc = I.getOpcode();
  if (Opc != AArch64::EXTRWrri && Opc != AArch64::EXTRXrri)
    return false;
  bool Is64 = Opc == AArch64::EXTRXrri;
  unsigned Size = Is64 ? 64 : 32;
  MCRegister D = regOp(I, 0), N = regOp(I, 1), M = regOp(I, 2);
  unsigned LSB = I.getOperand(3).getImm();
  if (S.RG.isZR(D))
    return true;
  if (LSB == 0) {
    Out.push_back(Item::inst(copyGPR(S.RG, D, M)));
    return true;
  }
  MCRegister T = S.scratchGPR(Is64);
  if (!T)
    return false;
  Out.push_back(Item::inst(shiftInst(S.RG, Is64, T, M, AArch64_AM::LSR, LSB)));
  Out.push_back(
      Item::inst(makeInst(Is64 ? AArch64::ORRXrs : AArch64::ORRWrs,
                          {reg(D), reg(T), reg(N), imm(lsl(Size - LSB))})));
  return true;
}

/// Variable shifts (lslv, lsrv, asrv, rorv), as a barrel shifter: for each
/// bit k of the shift amount, conditionally shift by 2^k.
static bool ruleVariableShift(Search &S, const MCInst &I, unsigned Needed,
                              Sequence &Out) {
  AArch64_AM::ShiftExtendType T;
  bool Is64;
  switch (I.getOpcode()) {
  case AArch64::LSLVWr:
    T = AArch64_AM::LSL;
    Is64 = false;
    break;
  case AArch64::LSLVXr:
    T = AArch64_AM::LSL;
    Is64 = true;
    break;
  case AArch64::LSRVWr:
    T = AArch64_AM::LSR;
    Is64 = false;
    break;
  case AArch64::LSRVXr:
    T = AArch64_AM::LSR;
    Is64 = true;
    break;
  case AArch64::ASRVWr:
    T = AArch64_AM::ASR;
    Is64 = false;
    break;
  case AArch64::ASRVXr:
    T = AArch64_AM::ASR;
    Is64 = true;
    break;
  case AArch64::RORVWr:
    T = AArch64_AM::ROR;
    Is64 = false;
    break;
  case AArch64::RORVXr:
    T = AArch64_AM::ROR;
    Is64 = true;
    break;
  default:
    return false;
  }
  unsigned Size = Is64 ? 64 : 32;
  MCRegister D = regOp(I, 0), N = regOp(I, 1), M = regOp(I, 2);
  if (S.RG.isZR(D))
    return true;
  MCRegister Acc = S.scratchGPR(Is64), Tmp = S.scratchGPR(Is64);
  if (!Acc || !Tmp)
    return false;
  // The flags are used to test the bits of the shift amount; save and
  // restore them if they are needed.
  MCRegister Saved;
  if (Needed != 0) {
    Saved = S.scratchX();
    if (!Saved)
      return false;
    Out.push_back(
        Item::inst(makeInst(AArch64::MRS, {reg(Saved), imm(NZCVSysReg)})));
  }
  Out.push_back(Item::inst(copyGPR(S.RG, Acc, N)));
  for (unsigned Bit = 1; Bit < Size; Bit <<= 1) {
    Out.push_back(Item::inst(
        makeInst(Is64 ? AArch64::ANDSXri : AArch64::ANDSWri,
                 {reg(S.RG.zr(Is64)), reg(M),
                  imm(AArch64_AM::encodeLogicalImmediate(Bit, Size))})));
    Out.push_back(Item::inst(shiftInst(S.RG, Is64, Tmp, Acc, T, Bit)));
    Out.push_back(Item::inst(
        makeInst(Is64 ? AArch64::CSELXr : AArch64::CSELWr,
                 {reg(Acc), reg(Tmp), reg(Acc), imm(AArch64CC::NE)})));
  }
  Out.push_back(Item::inst(copyGPR(S.RG, D, Acc)));
  if (Saved)
    Out.push_back(
        Item::inst(makeInst(AArch64::MSR, {imm(NZCVSysReg), reg(Saved)})));
  return true;
}

//===----------------------------------------------------------------------===//
// Rules: multiplication
//===----------------------------------------------------------------------===//

/// madd/msub with an addend: multiply, then add/subtract.
static bool ruleMulAddSplit(Search &S, const MCInst &I, unsigned,
                            Sequence &Out) {
  unsigned Opc = I.getOpcode();
  bool Is64 = Opc == AArch64::MADDXrrr || Opc == AArch64::MSUBXrrr;
  bool IsSub = Opc == AArch64::MSUBWrrr || Opc == AArch64::MSUBXrrr;
  if (Opc != AArch64::MADDWrrr && Opc != AArch64::MADDXrrr &&
      Opc != AArch64::MSUBWrrr && Opc != AArch64::MSUBXrrr)
    return false;
  MCRegister D = regOp(I, 0), N = regOp(I, 1), M = regOp(I, 2), A = regOp(I, 3);
  MCRegister ZR = S.RG.zr(Is64);
  if (A == ZR && !IsSub)
    return false;
  if (S.RG.isZR(D))
    return true;
  MCRegister T = S.scratchGPR(Is64);
  if (!T)
    return false;
  Out.push_back(
      Item::inst(makeInst(Is64 ? AArch64::MADDXrrr : AArch64::MADDWrrr,
                          {reg(T), reg(N), reg(M), reg(ZR)})));
  unsigned Rs = IsSub ? (Is64 ? AArch64::SUBXrs : AArch64::SUBWrs)
                      : (Is64 ? AArch64::ADDXrs : AArch64::ADDWrs);
  Out.push_back(Item::inst(makeInst(Rs, {reg(D), reg(A), reg(T), imm(0)})));
  return true;
}

/// 32-bit madd/msub via smaddl/smsubl (the low 32 bits are the same), then
/// zero the upper half.
static bool ruleMul32ViaLong(Search &S, const MCInst &I, unsigned,
                             Sequence &Out) {
  unsigned Opc = I.getOpcode();
  if (Opc != AArch64::MADDWrrr && Opc != AArch64::MSUBWrrr)
    return false;
  MCRegister D = regOp(I, 0), N = regOp(I, 1), M = regOp(I, 2), A = regOp(I, 3);
  if (S.RG.isZR(D))
    return true;
  Out.push_back(Item::inst(makeInst(
      Opc == AArch64::MADDWrrr ? AArch64::SMADDLrrr : AArch64::SMSUBLrrr,
      {reg(S.RG.x(D)), reg(N), reg(M), reg(S.RG.x(A))})));
  Out.push_back(Item::inst(copyGPR(S.RG, D, D))); // mov wd, wd
  return true;
}

/// 64-bit madd/msub via 32x32->64 multiply-adds:
///   n*m = nL*mL + ((nH*mL + nL*mH) << 32)  (mod 2^64)
static bool ruleMul64ViaLong(Search &S, const MCInst &I, unsigned,
                             Sequence &Out) {
  unsigned Opc = I.getOpcode();
  if (Opc != AArch64::MADDXrrr && Opc != AArch64::MSUBXrrr)
    return false;
  MCRegister D = regOp(I, 0), N = regOp(I, 1), M = regOp(I, 2), A = regOp(I, 3);
  if (S.RG.isZR(D))
    return true;
  MCRegister T1 = S.scratchX(), T2 = S.scratchX();
  if (!T1 || !T2)
    return false;
  auto Lsr32 = [&](MCRegister Dst, MCRegister Src) {
    Out.push_back(Item::inst(
        makeInst(AArch64::UBFMXri, {reg(Dst), reg(Src), imm(32), imm(63)})));
  };
  auto Umaddl = [&](MCRegister Dst, MCRegister Lhs, MCRegister Rhs,
                    MCRegister Acc) {
    Out.push_back(
        Item::inst(makeInst(AArch64::UMADDLrrr, {reg(Dst), reg(S.RG.w(Lhs)),
                                                 reg(S.RG.w(Rhs)), reg(Acc)})));
  };
  Lsr32(T1, N);                    // T1 = nH
  Lsr32(T2, M);                    // T2 = mH
  Umaddl(T1, T1, M, AArch64::XZR); // T1 = nH * mL
  Umaddl(T1, N, T2, T1);           // T1 += nL * mH
  Out.push_back(Item::inst(shiftInst(S.RG, true, T1, T1, AArch64_AM::LSL, 32)));
  if (Opc == AArch64::MADDXrrr) {
    Umaddl(T2, N, M, A); // T2 = nL * mL + a
    Out.push_back(Item::inst(
        makeInst(AArch64::ADDXrs, {reg(D), reg(T2), reg(T1), imm(0)})));
  } else {
    Umaddl(T2, N, M, AArch64::XZR);
    Out.push_back(Item::inst(
        makeInst(AArch64::ADDXrs, {reg(T2), reg(T2), reg(T1), imm(0)})));
    Out.push_back(Item::inst(
        makeInst(AArch64::SUBXrs, {reg(D), reg(A), reg(T2), imm(0)})));
  }
  return true;
}

/// smaddl/umaddl/smsubl/umsubl: extend the operands, then madd/msub.
static bool ruleMulLongExtend(Search &S, const MCInst &I, unsigned,
                              Sequence &Out) {
  unsigned Opc = I.getOpcode();
  bool Signed = Opc == AArch64::SMADDLrrr || Opc == AArch64::SMSUBLrrr;
  bool IsSub = Opc == AArch64::SMSUBLrrr || Opc == AArch64::UMSUBLrrr;
  if (!Signed && Opc != AArch64::UMADDLrrr && Opc != AArch64::UMSUBLrrr)
    return false;
  MCRegister D = regOp(I, 0), N = regOp(I, 1), M = regOp(I, 2), A = regOp(I, 3);
  if (S.RG.isZR(D))
    return true;
  MCRegister T1 = S.scratchX(), T2 = S.scratchX();
  if (!T1 || !T2)
    return false;
  for (auto [T, Src] : {std::pair(T1, N), std::pair(T2, M)}) {
    if (Signed)
      Out.push_back(Item::inst(makeInst(
          AArch64::SBFMXri, {reg(T), reg(S.RG.x(Src)), imm(0), imm(31)})));
    else
      Out.push_back(Item::inst(copyGPR(S.RG, S.RG.w(T), Src)));
  }
  Out.push_back(
      Item::inst(makeInst(IsSub ? AArch64::MSUBXrrr : AArch64::MADDXrrr,
                          {reg(D), reg(T1), reg(T2), reg(A)})));
  return true;
}

//===----------------------------------------------------------------------===//
// Rules: conditional select and compare
//===----------------------------------------------------------------------===//

enum class CondSelKind { Sel, Inc, Inv, Neg };

static std::optional<std::pair<CondSelKind, bool>> getCondSel(unsigned Opc) {
  switch (Opc) {
  case AArch64::CSELWr:
    return std::pair(CondSelKind::Sel, false);
  case AArch64::CSELXr:
    return std::pair(CondSelKind::Sel, true);
  case AArch64::CSINCWr:
    return std::pair(CondSelKind::Inc, false);
  case AArch64::CSINCXr:
    return std::pair(CondSelKind::Inc, true);
  case AArch64::CSINVWr:
    return std::pair(CondSelKind::Inv, false);
  case AArch64::CSINVXr:
    return std::pair(CondSelKind::Inv, true);
  case AArch64::CSNEGWr:
    return std::pair(CondSelKind::Neg, false);
  case AArch64::CSNEGXr:
    return std::pair(CondSelKind::Neg, true);
  default:
    return std::nullopt;
  }
}

static unsigned condSelOpc(CondSelKind K, bool Is64) {
  switch (K) {
  case CondSelKind::Sel:
    return Is64 ? AArch64::CSELXr : AArch64::CSELWr;
  case CondSelKind::Inc:
    return Is64 ? AArch64::CSINCXr : AArch64::CSINCWr;
  case CondSelKind::Inv:
    return Is64 ? AArch64::CSINVXr : AArch64::CSINVWr;
  case CondSelKind::Neg:
    return Is64 ? AArch64::CSNEGXr : AArch64::CSNEGWr;
  }
  llvm_unreachable("bad kind");
}

/// T = f(m) for the "else" value of a conditional select of kind K.
static void condSelElse(const Regs &RG, CondSelKind K, bool Is64, MCRegister T,
                        MCRegister M, Sequence &Out) {
  MCRegister ZR = RG.zr(Is64);
  switch (K) {
  case CondSelKind::Sel:
    Out.push_back(Item::inst(copyGPR(RG, T, M)));
    break;
  case CondSelKind::Inc:
    addImmediate(RG, T, M, 1, Out);
    break;
  case CondSelKind::Inv:
    Out.push_back(Item::inst(logical(LogicalInfo::Orn, Is64, T, ZR, M)));
    break;
  case CondSelKind::Neg:
    Out.push_back(Item::inst(makeInst(Is64 ? AArch64::SUBXrs : AArch64::SUBWrs,
                                      {reg(T), reg(ZR), reg(M), imm(0)})));
    break;
  }
}

/// csinc/csinv/csneg -> csel of the computed else value, and the aliases
/// (cset, csetm, cinc, cinv, cneg) -> the same instruction with a copy of an
/// operand, so that it is no longer printed as the alias.
template <unsigned Variant>
static bool ruleCondSelect(Search &S, const MCInst &I, unsigned,
                           Sequence &Out) {
  auto K = getCondSel(I.getOpcode());
  if (!K)
    return false;
  auto [Kind, Is64] = *K;
  MCRegister D = regOp(I, 0), N = regOp(I, 1), M = regOp(I, 2);
  int64_t CC = I.getOperand(3).getImm();
  if (S.RG.isZR(D))
    return true;
  MCRegister T = S.scratchGPR(Is64);
  if (!T)
    return false;
  switch (Variant) {
  case 0: // De-alias: take the else operand from a copy.
    Out.push_back(Item::inst(copyGPR(S.RG, T, M)));
    Out.push_back(
        Item::inst(makeInst(I.getOpcode(), {reg(D), reg(N), reg(T), imm(CC)})));
    return true;
  case 1: // Compute the else value and select.
    if (Kind == CondSelKind::Sel)
      return false;
    condSelElse(S.RG, Kind, Is64, T, M, Out);
    Out.push_back(Item::inst(makeInst(condSelOpc(CondSelKind::Sel, Is64),
                                      {reg(D), reg(N), reg(T), imm(CC)})));
    return true;
  case 2: // csel via csinc/csinv/csneg of a pre-adjusted operand.
  case 3:
  case 4: {
    if (Kind != CondSelKind::Sel)
      return false;
    MCRegister ZR = S.RG.zr(Is64);
    CondSelKind Via = Variant == 2   ? CondSelKind::Inc
                      : Variant == 3 ? CondSelKind::Inv
                                     : CondSelKind::Neg;
    // T = inverse of the else-operation applied to m.
    switch (Via) {
    case CondSelKind::Inc:
      addImmediate(S.RG, T, M, -1, Out);
      break;
    case CondSelKind::Inv:
      Out.push_back(Item::inst(logical(LogicalInfo::Orn, Is64, T, ZR, M)));
      break;
    default:
      Out.push_back(
          Item::inst(makeInst(Is64 ? AArch64::SUBXrs : AArch64::SUBWrs,
                              {reg(T), reg(ZR), reg(M), imm(0)})));
      break;
    }
    Out.push_back(Item::inst(
        makeInst(condSelOpc(Via, Is64), {reg(D), reg(N), reg(T), imm(CC)})));
    return true;
  }
  case 5: { // csel via a mask: d = (n & M) | (m & ~M), M = csetm cc
    if (Kind != CondSelKind::Sel)
      return false;
    MCRegister Mask = T, T2 = S.scratchGPR(Is64);
    if (!T2)
      return false;
    MCRegister ZR = S.RG.zr(Is64);
    Out.push_back(Item::inst(makeInst(
        condSelOpc(CondSelKind::Inv, Is64),
        {reg(Mask), reg(ZR), reg(ZR),
         imm(AArch64CC::getInvertedCondCode(AArch64CC::CondCode(CC)))})));
    Out.push_back(Item::inst(logical(LogicalInfo::And, Is64, T2, N, Mask)));
    Out.push_back(Item::inst(logical(LogicalInfo::Bic, Is64, Mask, M, Mask)));
    Out.push_back(Item::inst(logical(LogicalInfo::Orr, Is64, D, T2, Mask)));
    return true;
  }
  case 6: { // Branches: b.cc 1f; d = else; b 2f; 1: d = n; 2:
    MCSymbol *L1 = S.label(), *L2 = S.label();
    if (!L1 || !L2)
      return false;
    Out.push_back(Item::inst(makeInst(
        AArch64::Bcc, {imm(CC), MCOperand::createExpr(S.labelRef(L1))})));
    condSelElse(S.RG, Kind, Is64, D, M, Out);
    Out.push_back(Item::inst(
        makeInst(AArch64::B, {MCOperand::createExpr(S.labelRef(L2))})));
    Out.push_back(Item::label(L1));
    Out.push_back(Item::inst(copyGPR(S.RG, D, N)));
    Out.push_back(Item::label(L2));
    return true;
  }
  }
  return false;
}

/// ccmp/ccmn: branch around the compare, or set NZCV directly.
static bool ruleCondCompare(Search &S, const MCInst &I, unsigned,
                            Sequence &Out) {
  unsigned Opc = I.getOpcode(), CmpOpc;
  bool Is64;
  switch (Opc) {
  case AArch64::CCMPWi:
    CmpOpc = AArch64::SUBSWri;
    Is64 = false;
    break;
  case AArch64::CCMPXi:
    CmpOpc = AArch64::SUBSXri;
    Is64 = true;
    break;
  case AArch64::CCMNWi:
    CmpOpc = AArch64::ADDSWri;
    Is64 = false;
    break;
  case AArch64::CCMNXi:
    CmpOpc = AArch64::ADDSXri;
    Is64 = true;
    break;
  case AArch64::CCMPWr:
    CmpOpc = AArch64::SUBSWrs;
    Is64 = false;
    break;
  case AArch64::CCMPXr:
    CmpOpc = AArch64::SUBSXrs;
    Is64 = true;
    break;
  case AArch64::CCMNWr:
    CmpOpc = AArch64::ADDSWrs;
    Is64 = false;
    break;
  case AArch64::CCMNXr:
    CmpOpc = AArch64::ADDSXrs;
    Is64 = true;
    break;
  default:
    return false;
  }
  // Rn, imm5/Rm, nzcv, cond
  int64_t NZCV = I.getOperand(2).getImm(), CC = I.getOperand(3).getImm();
  MCSymbol *L1 = S.label(), *L2 = S.label();
  MCRegister T = S.scratchX();
  if (!L1 || !L2 || !T)
    return false;
  MCRegister ZR = S.RG.zr(Is64);
  Out.push_back(Item::inst(makeInst(
      AArch64::Bcc, {imm(CC), MCOperand::createExpr(S.labelRef(L1))})));
  // NZCV = nzcv << 28.
  materialize(S.RG, T, static_cast<uint64_t>(NZCV) << 28, Out);
  Out.push_back(Item::inst(makeInst(AArch64::MSR, {imm(NZCVSysReg), reg(T)})));
  Out.push_back(Item::inst(
      makeInst(AArch64::B, {MCOperand::createExpr(S.labelRef(L2))})));
  Out.push_back(Item::label(L1));
  if (I.getOperand(1).isImm())
    Out.push_back(
        Item::inst(makeInst(CmpOpc, {reg(ZR), reg(regOp(I, 0)),
                                     imm(I.getOperand(1).getImm()), imm(0)})));
  else
    Out.push_back(Item::inst(makeInst(
        CmpOpc, {reg(ZR), reg(regOp(I, 0)), reg(regOp(I, 1)), imm(0)})));
  Out.push_back(Item::label(L2));
  return true;
}

//===----------------------------------------------------------------------===//
// Rules: loads and stores
//===----------------------------------------------------------------------===//

enum class RegKind { W, X, B, H, S, D, Q };

struct LdStFamily {
  unsigned UI, Unscaled, RoX, RoW, Pre, Post, Ordered;
  unsigned Size; // in bytes
  bool IsLoad;
  RegKind Kind;
  /// For sign extending loads: the plain load family and the width.
  int PlainFamily = -1;
  unsigned ExtBits = 0;
};

#define FAM(BASE, UNSC, ORD, SIZE, LOAD, KIND, ...)                            \
  {                                                                            \
    AArch64::BASE##ui, AArch64::UNSC, AArch64::BASE##roX, AArch64::BASE##roW,  \
        AArch64::BASE##pre, AArch64::BASE##post, ORD, SIZE, LOAD,              \
        RegKind::KIND, __VA_ARGS__                                             \
  }

static const LdStFamily Families[] = {
    /* 0*/ FAM(LDRBB, LDURBBi, AArch64::LDARB, 1, true, W, -1, 0),
    /* 1*/ FAM(LDRHH, LDURHHi, AArch64::LDARH, 2, true, W, -1, 0),
    /* 2*/ FAM(LDRW, LDURWi, AArch64::LDARW, 4, true, W, -1, 0),
    /* 3*/ FAM(LDRX, LDURXi, AArch64::LDARX, 8, true, X, -1, 0),
    /* 4*/ FAM(LDRSBW, LDURSBWi, 0, 1, true, W, 0, 8),
    /* 5*/ FAM(LDRSBX, LDURSBXi, 0, 1, true, X, 0, 8),
    /* 6*/ FAM(LDRSHW, LDURSHWi, 0, 2, true, W, 1, 16),
    /* 7*/ FAM(LDRSHX, LDURSHXi, 0, 2, true, X, 1, 16),
    /* 8*/ FAM(LDRSW, LDURSWi, 0, 4, true, X, 2, 32),
    /* 9*/ FAM(LDRB, LDURBi, 0, 1, true, B, -1, 0),
    /*10*/ FAM(LDRH, LDURHi, 0, 2, true, H, -1, 0),
    /*11*/ FAM(LDRS, LDURSi, 0, 4, true, S, -1, 0),
    /*12*/ FAM(LDRD, LDURDi, 0, 8, true, D, -1, 0),
    /*13*/ FAM(LDRQ, LDURQi, 0, 16, true, Q, -1, 0),
    /*14*/ FAM(STRBB, STURBBi, AArch64::STLRB, 1, false, W, -1, 0),
    /*15*/ FAM(STRHH, STURHHi, AArch64::STLRH, 2, false, W, -1, 0),
    /*16*/ FAM(STRW, STURWi, AArch64::STLRW, 4, false, W, -1, 0),
    /*17*/ FAM(STRX, STURXi, AArch64::STLRX, 8, false, X, -1, 0),
    /*18*/ FAM(STRB, STURBi, 0, 1, false, B, -1, 0),
    /*19*/ FAM(STRH, STURHi, 0, 2, false, H, -1, 0),
    /*20*/ FAM(STRS, STURSi, 0, 4, false, S, -1, 0),
    /*21*/ FAM(STRD, STURDi, 0, 8, false, D, -1, 0),
    /*22*/ FAM(STRQ, STURQi, 0, 16, false, Q, -1, 0),
};
#undef FAM

/// The GPR family a FP family's value can be moved through, and back.
static int gprFamilyFor(int F) {
  switch (F) {
  case 9:
    return 0; // ldr b -> ldrb w
  case 10:
    return 1; // ldr h -> ldrh w
  case 11:
    return 2; // ldr s -> ldr w
  case 12:
    return 3; // ldr d -> ldr x
  case 18:
    return 14; // str b -> strb w
  case 19:
    return 15;
  case 20:
    return 16;
  case 21:
    return 17;
  default:
    return -1;
  }
}
static int fpFamilyFor(int F) {
  switch (F) {
  case 0:
    return 9;
  case 1:
    return 10;
  case 2:
    return 11;
  case 3:
    return 12;
  case 14:
    return 18;
  case 15:
    return 19;
  case 16:
    return 20;
  case 17:
    return 21;
  default:
    return -1;
  }
}

enum class AddrMode { UI, Unscaled, RoX, RoW, Pre, Post, Ordered };

struct LdSt {
  int Family;
  AddrMode Mode;
};

static std::optional<LdSt> getLdSt(unsigned Opc) {
  for (int F = 0, E = std::size(Families); F != E; ++F) {
    const LdStFamily &Fam = Families[F];
    if (Opc == Fam.UI)
      return LdSt{F, AddrMode::UI};
    if (Opc == Fam.Unscaled)
      return LdSt{F, AddrMode::Unscaled};
    if (Opc == Fam.RoX)
      return LdSt{F, AddrMode::RoX};
    if (Opc == Fam.RoW)
      return LdSt{F, AddrMode::RoW};
    if (Opc == Fam.Pre)
      return LdSt{F, AddrMode::Pre};
    if (Opc == Fam.Post)
      return LdSt{F, AddrMode::Post};
    if (Fam.Ordered && Opc == Fam.Ordered)
      return LdSt{F, AddrMode::Ordered};
  }
  return std::nullopt;
}

/// A decoded memory access.
struct Access {
  int Family;
  AddrMode Mode;
  MCOperand Rt;
  MCRegister Base;
  /// For UI/Unscaled/Pre/Post: the byte offset, or an expression (UI only).
  int64_t Offset = 0;
  const MCExpr *Expr = nullptr;
  /// For RoX/RoW.
  MCRegister Index;
  bool SignExtend = false, Shift = false;
};

static std::optional<Access> decodeAccess(const MCInst &I) {
  auto L = getLdSt(I.getOpcode());
  if (!L)
    return std::nullopt;
  const LdStFamily &F = Families[L->Family];
  Access A;
  A.Family = L->Family;
  A.Mode = L->Mode;
  switch (L->Mode) {
  case AddrMode::UI:
  case AddrMode::Unscaled:
    A.Rt = I.getOperand(0);
    A.Base = regOp(I, 1);
    if (I.getOperand(2).isExpr()) {
      if (L->Mode != AddrMode::UI)
        return std::nullopt;
      A.Expr = I.getOperand(2).getExpr();
    } else {
      A.Offset = I.getOperand(2).getImm() *
                 (L->Mode == AddrMode::UI ? int64_t(F.Size) : 1);
    }
    return A;
  case AddrMode::RoX:
  case AddrMode::RoW:
    A.Rt = I.getOperand(0);
    A.Base = regOp(I, 1);
    A.Index = regOp(I, 2);
    A.SignExtend = I.getOperand(3).getImm();
    A.Shift = I.getOperand(4).getImm();
    return A;
  case AddrMode::Pre:
  case AddrMode::Post:
    A.Rt = I.getOperand(1);
    A.Base = regOp(I, 2);
    A.Offset = I.getOperand(3).getImm();
    return A;
  case AddrMode::Ordered:
    A.Rt = I.getOperand(0);
    A.Base = regOp(I, 1);
    A.Mode = AddrMode::Ordered;
    return A;
  }
  return std::nullopt;
}

/// Encode a load/store of family F with Rt at [Base, #Offset] (or with the
/// expression), using mode \p Mode, if that mode can express it.
static std::optional<MCInst> encodeImm(int F, AddrMode Mode, MCOperand Rt,
                                       MCRegister Base, int64_t Offset,
                                       const MCExpr *Expr) {
  const LdStFamily &Fam = Families[F];
  if (Mode == AddrMode::UI) {
    if (Expr)
      return makeInst(Fam.UI, {Rt, reg(Base), MCOperand::createExpr(Expr)});
    if (Offset >= 0 && Offset % Fam.Size == 0 &&
        Offset / int64_t(Fam.Size) <= 4095)
      return makeInst(Fam.UI, {Rt, reg(Base), imm(Offset / Fam.Size)});
    return std::nullopt;
  }
  if (Mode == AddrMode::Unscaled && !Expr && Offset >= -256 && Offset <= 255)
    return makeInst(Fam.Unscaled, {Rt, reg(Base), imm(Offset)});
  if (Mode == AddrMode::Ordered && !Expr && Offset == 0 && Fam.Ordered)
    return makeInst(Fam.Ordered, {Rt, reg(Base)});
  return std::nullopt;
}

/// The same access in another addressing mode of the same family.
template <AddrMode Target>
static bool ruleLdStReencode(Search &S, const MCInst &I, unsigned,
                             Sequence &Out) {
  auto A = decodeAccess(I);
  if (!A || A->Mode == Target)
    return false;
  // Load-acquire/store-release require natural alignment.
  if (Target == AddrMode::Ordered && !S.C.AccessesAligned)
    return false;
  if (A->Mode != AddrMode::UI && A->Mode != AddrMode::Unscaled &&
      A->Mode != AddrMode::Ordered)
    return false;
  if (auto New =
          encodeImm(A->Family, Target, A->Rt, A->Base, A->Offset, A->Expr)) {
    Out.push_back(Item::inst(*New));
    return true;
  }
  return false;
}

/// The effective address into a scratch register, then an access with no
/// offset.
static bool ruleLdStBaseRegister(Search &S, const MCInst &I, unsigned,
                                 Sequence &Out) {
  auto A = decodeAccess(I);
  if (!A || A->Mode == AddrMode::Pre || A->Mode == AddrMode::Post)
    return false;
  if (A->Mode != AddrMode::RoX && A->Mode != AddrMode::RoW && !A->Expr &&
      A->Offset == 0)
    return false; // Already just a base register.
  const LdStFamily &F = Families[A->Family];
  // A load's GPR destination can hold the address if it is not the base.
  MCRegister T;
  if (F.IsLoad && A->Rt.isReg() && S.RG.isGPR(A->Rt.getReg()) &&
      !S.RG.isZR(A->Rt.getReg()) &&
      !S.RG.MRI.regsOverlap(A->Rt.getReg(), A->Base) &&
      !(A->Index && S.RG.MRI.regsOverlap(A->Rt.getReg(), A->Index)))
    T = S.RG.x(A->Rt.getReg());
  else
    T = S.scratchX();
  if (!T)
    return false;
  if (A->Mode == AddrMode::RoX || A->Mode == AddrMode::RoW) {
    unsigned Amt = A->Shift ? Log2_32(F.Size) : 0;
    AArch64_AM::ShiftExtendType ET =
        A->Mode == AddrMode::RoX
            ? (A->SignExtend ? AArch64_AM::SXTX : AArch64_AM::UXTX)
            : (A->SignExtend ? AArch64_AM::SXTW : AArch64_AM::UXTW);
    Out.push_back(Item::inst(
        makeInst(A->Mode == AddrMode::RoX ? AArch64::ADDXrx64 : AArch64::ADDXrx,
                 {reg(T), reg(A->Base), reg(A->Index),
                  imm(AArch64_AM::getArithExtendImm(ET, Amt))})));
  } else if (A->Expr) {
    Out.push_back(Item::inst(
        makeInst(AArch64::ADDXri, {reg(T), reg(A->Base),
                                   MCOperand::createExpr(A->Expr), imm(0)})));
  } else if (A->Offset > 0 && A->Offset <= 4095) {
    Out.push_back(Item::inst(makeInst(
        AArch64::ADDXri, {reg(T), reg(A->Base), imm(A->Offset), imm(0)})));
  } else if (A->Offset < 0 && A->Offset >= -4095) {
    Out.push_back(Item::inst(makeInst(
        AArch64::SUBXri, {reg(T), reg(A->Base), imm(-A->Offset), imm(0)})));
  } else {
    materialize(S.RG, T, A->Offset, Out);
    Out.push_back(Item::inst(
        makeInst(AArch64::ADDXrx64,
                 {reg(T), reg(A->Base), reg(T),
                  imm(AArch64_AM::getArithExtendImm(AArch64_AM::UXTX, 0))})));
  }
  Out.push_back(
      Item::inst(*encodeImm(A->Family, AddrMode::UI, A->Rt, T, 0, nullptr)));
  return true;
}

/// An immediate offset as a register offset.
static bool ruleLdStRegOffset(Search &S, const MCInst &I, unsigned,
                              Sequence &Out) {
  auto A = decodeAccess(I);
  if (!A || (A->Mode != AddrMode::UI && A->Mode != AddrMode::Unscaled) ||
      A->Expr)
    return false;
  const LdStFamily &F = Families[A->Family];
  MCRegister T;
  if (F.IsLoad && A->Rt.isReg() && S.RG.isGPR(A->Rt.getReg()) &&
      !S.RG.isZR(A->Rt.getReg()) &&
      !S.RG.MRI.regsOverlap(A->Rt.getReg(), A->Base))
    T = S.RG.x(A->Rt.getReg());
  else
    T = S.scratchX();
  if (!T)
    return false;
  materialize(S.RG, T, A->Offset, Out);
  Out.push_back(Item::inst(
      makeInst(F.RoX, {A->Rt, reg(A->Base), reg(T), imm(0), imm(0)})));
  return true;
}

/// Pre/post-indexed access: update the base register separately.
static bool ruleLdStWriteBack(Search &S, const MCInst &I, unsigned,
                              Sequence &Out) {
  auto A = decodeAccess(I);
  if (!A || (A->Mode != AddrMode::Pre && A->Mode != AddrMode::Post))
    return false;
  MCInst Update =
      A->Offset >= 0
          ? makeInst(AArch64::ADDXri,
                     {reg(A->Base), reg(A->Base), imm(A->Offset), imm(0)})
          : makeInst(AArch64::SUBXri,
                     {reg(A->Base), reg(A->Base), imm(-A->Offset), imm(0)});
  MCInst Mem = *encodeImm(A->Family, AddrMode::UI, A->Rt, A->Base, 0, nullptr);
  if (A->Mode == AddrMode::Pre) {
    Out.push_back(Item::inst(Update));
    Out.push_back(Item::inst(Mem));
  } else {
    Out.push_back(Item::inst(Mem));
    Out.push_back(Item::inst(Update));
  }
  return true;
}

/// Re-encode the same access (any addressing mode) for another family.
static MCInst withFamily(const MCInst &I, const Access &A, int NewFamily,
                         MCOperand NewRt) {
  const LdStFamily &Old = Families[A.Family], &New = Families[NewFamily];
  MCInst R = I;
  unsigned RtIdx =
      (A.Mode == AddrMode::Pre || A.Mode == AddrMode::Post) ? 1 : 0;
  R.getOperand(RtIdx) = NewRt;
  auto Pick = [&](unsigned OldOpc, unsigned NewOpc) {
    if (I.getOpcode() == OldOpc)
      R.setOpcode(NewOpc);
  };
  Pick(Old.UI, New.UI);
  Pick(Old.Unscaled, New.Unscaled);
  Pick(Old.RoX, New.RoX);
  Pick(Old.RoW, New.RoW);
  Pick(Old.Pre, New.Pre);
  Pick(Old.Post, New.Post);
  if (Old.Ordered)
    Pick(Old.Ordered, New.Ordered);
  // A scaled offset must be rescaled if the access size changes.
  if (A.Mode == AddrMode::UI && !A.Expr && New.Size != Old.Size)
    R.getOperand(2).setImm(A.Offset / int64_t(New.Size));
  return R;
}

/// Sign extending load -> plain load, then sign extend.
static bool ruleLdStSignExtend(Search &S, const MCInst &I, unsigned,
                               Sequence &Out) {
  auto A = decodeAccess(I);
  if (!A || Families[A->Family].PlainFamily < 0 || !A->Rt.isReg())
    return false;
  const LdStFamily &F = Families[A->Family];
  if (A->Mode == AddrMode::Ordered)
    return false;
  MCRegister Rt = A->Rt.getReg();
  if (S.RG.isZR(Rt))
    return false;
  Out.push_back(Item::inst(withFamily(I, *A, F.PlainFamily, reg(S.RG.w(Rt)))));
  bool Is64 = F.Kind == RegKind::X;
  Out.push_back(
      Item::inst(makeInst(Is64 ? AArch64::SBFMXri : AArch64::SBFMWri,
                          {reg(Rt), reg(Rt), imm(0), imm(F.ExtBits - 1)})));
  return true;
}

/// FP/SIMD loads and stores through a GPR, and GPR loads and stores through
/// a FP/SIMD register.
static bool ruleLdStOtherBank(Search &S, const MCInst &I, unsigned,
                              Sequence &Out) {
  auto A = decodeAccess(I);
  if (!A || !A->Rt.isReg())
    return false;
  const LdStFamily &F = Families[A->Family];
  MCRegister Rt = A->Rt.getReg();
  if (A->Mode == AddrMode::Ordered)
    return false;
  int GF = gprFamilyFor(A->Family);
  if (GF >= 0) {
    // FP register through a GPR.
    bool Is64 = Families[GF].Kind == RegKind::X;
    MCRegister T = S.scratchGPR(Is64);
    if (!T)
      return false;
    MCRegister FPR = Is64 ? S.RG.d(Rt) : S.RG.s(Rt);
    if (F.IsLoad) {
      Out.push_back(Item::inst(withFamily(I, *A, GF, reg(T))));
      Out.push_back(Item::inst(makeInst(
          Is64 ? AArch64::FMOVXDr : AArch64::FMOVWSr, {reg(FPR), reg(T)})));
    } else {
      Out.push_back(Item::inst(makeInst(
          Is64 ? AArch64::FMOVDXr : AArch64::FMOVSWr, {reg(T), reg(FPR)})));
      Out.push_back(Item::inst(withFamily(I, *A, GF, reg(T))));
    }
    return true;
  }
  int FF = fpFamilyFor(A->Family);
  if (FF >= 0 && !S.RG.isZR(Rt)) {
    // GPR through a FP register.
    bool Is64 = F.Kind == RegKind::X;
    MCRegister Q = S.scratchQ();
    if (!Q)
      return false;
    RegKind K = Families[FF].Kind;
    MCRegister Narrow = K == RegKind::D   ? S.RG.MRI.getSubReg(Q, AArch64::dsub)
                        : K == RegKind::S ? S.RG.MRI.getSubReg(Q, AArch64::ssub)
                        : K == RegKind::H
                            ? S.RG.MRI.getSubReg(Q, AArch64::hsub)
                            : S.RG.MRI.getSubReg(Q, AArch64::bsub);
    MCRegister Wide = Is64 ? S.RG.MRI.getSubReg(Q, AArch64::dsub)
                           : S.RG.MRI.getSubReg(Q, AArch64::ssub);
    if (F.IsLoad) {
      Out.push_back(Item::inst(withFamily(I, *A, FF, reg(Narrow))));
      Out.push_back(Item::inst(makeInst(
          Is64 ? AArch64::FMOVDXr : AArch64::FMOVSWr, {reg(Rt), reg(Wide)})));
    } else {
      Out.push_back(Item::inst(
          makeInst(Is64 ? AArch64::FMOVXDr : AArch64::FMOVWSr,
                   {reg(Wide), reg(Is64 ? S.RG.x(Rt) : S.RG.w(Rt))})));
      Out.push_back(Item::inst(withFamily(I, *A, FF, reg(Narrow))));
    }
    return true;
  }
  return false;
}

/// 64 and 128-bit FP/SIMD loads and stores of a base register as ld1/st1.
static bool ruleLdStVector(Search &S, const MCInst &I, unsigned,
                           Sequence &Out) {
  auto A = decodeAccess(I);
  if (!A || !A->Rt.isReg() || A->Expr || A->Offset != 0 ||
      (A->Mode != AddrMode::UI && A->Mode != AddrMode::Unscaled))
    return false;
  unsigned Opc;
  switch (A->Family) {
  case 12:
    Opc = AArch64::LD1Onev8b;
    break;
  case 13:
    Opc = AArch64::LD1Onev16b;
    break;
  case 21:
    Opc = AArch64::ST1Onev8b;
    break;
  case 22:
    Opc = AArch64::ST1Onev16b;
    break;
  default:
    return false;
  }
  Out.push_back(Item::inst(makeInst(Opc, {A->Rt, reg(A->Base)})));
  return true;
}

/// 128-bit loads/stores as two 64-bit ones through GPRs.
static bool ruleLdStQuadSplit(Search &S, const MCInst &I, unsigned,
                              Sequence &Out) {
  auto A = decodeAccess(I);
  if (!A || (A->Family != 13 && A->Family != 22) || !A->Rt.isReg() || A->Expr ||
      (A->Mode != AddrMode::UI && A->Mode != AddrMode::Unscaled))
    return false;
  bool IsLoad = A->Family == 13;
  MCRegister Q = A->Rt.getReg();
  MCRegister Lo = S.scratchX(), Hi = S.scratchX();
  if (!Lo || !Hi)
    return false;
  auto Mem = [&](MCRegister R, int64_t Off) -> bool {
    for (AddrMode M : {AddrMode::UI, AddrMode::Unscaled})
      if (auto MI =
              encodeImm(IsLoad ? 3 : 17, M, reg(R), A->Base, Off, nullptr)) {
        Out.push_back(Item::inst(*MI));
        return true;
      }
    return false;
  };
  if (IsLoad) {
    if (!Mem(Lo, A->Offset) || !Mem(Hi, A->Offset + 8))
      return false;
    Out.push_back(Item::inst(
        makeInst(AArch64::FMOVXDr,
                 {reg(S.RG.MRI.getSubReg(Q, AArch64::dsub)), reg(Lo)})));
    Out.push_back(Item::inst(
        makeInst(AArch64::INSvi64gpr, {reg(Q), reg(Q), imm(1), reg(Hi)})));
  } else {
    Out.push_back(
        Item::inst(makeInst(AArch64::UMOVvi64, {reg(Lo), reg(Q), imm(0)})));
    Out.push_back(
        Item::inst(makeInst(AArch64::UMOVvi64, {reg(Hi), reg(Q), imm(1)})));
    if (!Mem(Lo, A->Offset) || !Mem(Hi, A->Offset + 8))
      return false;
  }
  return true;
}

/// Prefetches are hints: drop them.
static bool rulePrefetch(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  switch (I.getOpcode()) {
  case AArch64::PRFMui:
  case AArch64::PRFUMi:
  case AArch64::PRFMroW:
  case AArch64::PRFMroX:
  case AArch64::PRFMl:
    return true;
  default:
    return false;
  }
}

/// Loads and stores of a base register through a single SIMD lane:
///   ldr w, [x]  ->  ld1 {vT.s}[0], [x]; fmov w, sT
///   str w, [x]  ->  fmov sT, w; st1 {vT.s}[0], [x]
static bool ruleLdStLane(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  auto A = decodeAccess(I);
  if (!A || !A->Rt.isReg() || A->Expr || A->Offset != 0 ||
      (A->Mode != AddrMode::UI && A->Mode != AddrMode::Unscaled &&
       A->Mode != AddrMode::Ordered))
    return false;
  const LdStFamily &F = Families[A->Family];
  if (F.PlainFamily >= 0 || F.Kind == RegKind::Q)
    return false;
  MCRegister Rt = A->Rt.getReg();
  unsigned LdOpc, StOpc, Umov;
  switch (F.Size) {
  case 1:
    LdOpc = AArch64::LD1i8;
    StOpc = AArch64::ST1i8;
    Umov = AArch64::UMOVvi8;
    break;
  case 2:
    LdOpc = AArch64::LD1i16;
    StOpc = AArch64::ST1i16;
    Umov = AArch64::UMOVvi16;
    break;
  case 4:
    LdOpc = AArch64::LD1i32;
    StOpc = AArch64::ST1i32;
    Umov = AArch64::UMOVvi32;
    break;
  case 8:
    LdOpc = AArch64::LD1i64;
    StOpc = AArch64::ST1i64;
    Umov = AArch64::UMOVvi64;
    break;
  default:
    return false;
  }
  bool IsGPR = F.Kind == RegKind::W || F.Kind == RegKind::X;
  if (IsGPR && S.RG.isZR(Rt) && F.IsLoad)
    return false;
  MCRegister Q = IsGPR ? S.scratchQ() : S.RG.q(Rt);
  if (!Q)
    return false;
  if (F.IsLoad) {
    if (!IsGPR) // ldr zeroes the rest of the register; ld1 does not.
      Out.push_back(Item::inst(
          makeInst(AArch64::MOVID,
                   {reg(S.RG.MRI.getSubReg(Q, AArch64::dsub)), imm(0)})));
    Out.push_back(
        Item::inst(makeInst(LdOpc, {reg(Q), reg(Q), imm(0), reg(A->Base)})));
    if (IsGPR)
      Out.push_back(Item::inst(makeInst(
          Umov, {reg(F.Size == 8 ? S.RG.x(Rt) : S.RG.w(Rt)), reg(Q), imm(0)})));
    return true;
  }
  if (IsGPR)
    Out.push_back(Item::inst(
        makeInst(F.Size == 8 ? AArch64::FMOVXDr : AArch64::FMOVWSr,
                 {reg(F.Size == 8 ? S.RG.MRI.getSubReg(Q, AArch64::dsub)
                                  : S.RG.MRI.getSubReg(Q, AArch64::ssub)),
                  reg(F.Size == 8 ? S.RG.x(Rt) : S.RG.w(Rt))})));
  Out.push_back(Item::inst(makeInst(StOpc, {reg(Q), imm(0), reg(A->Base)})));
  return true;
}

/// Adjusting SP by a multiple of 16 with writeback loads/stores of the zero
/// register (which keep SP aligned):
///   sub sp, sp, #N  ->  str xzr, [sp, #-k]!  ...
///   add sp, sp, #N  ->  ldr xzr, [sp], #k    ...
static bool ruleStackAdjust(Search &S, const MCInst &I, unsigned,
                            Sequence &Out) {
  unsigned Opc = I.getOpcode();
  if ((Opc != AArch64::ADDXri && Opc != AArch64::SUBXri) ||
      regOp(I, 0) != AArch64::SP || regOp(I, 1) != AArch64::SP ||
      !isImm(I, 2) || !isImm(I, 3))
    return false;
  uint64_t V = static_cast<uint64_t>(I.getOperand(2).getImm())
               << AArch64_AM::getShiftValue(I.getOperand(3).getImm());
  if (V % 16 != 0 || V > 16 * 256)
    return false;
  bool IsSub = Opc == AArch64::SUBXri;
  for (uint64_t Rem = V; Rem != 0;) {
    uint64_t K = std::min<uint64_t>(Rem, IsSub ? 256 : 240);
    Rem -= K;
    if (IsSub)
      Out.push_back(Item::inst(
          makeInst(AArch64::STRXpre, {reg(AArch64::SP), reg(AArch64::XZR),
                                      reg(AArch64::SP), imm(-int64_t(K))})));
    else
      Out.push_back(Item::inst(
          makeInst(AArch64::LDRXpost, {reg(AArch64::SP), reg(AArch64::XZR),
                                       reg(AArch64::SP), imm(K)})));
  }
  return true;
}

//===----------------------------------------------------------------------===//
// Rules: load/store pairs
//===----------------------------------------------------------------------===//

struct PairInfo {
  unsigned Offset, Pre, Post;
  int Family; // of the single load/store
};

static const PairInfo *getPairInfo(unsigned Opc) {
  static const PairInfo Table[] = {
      {AArch64::LDPWi, AArch64::LDPWpre, AArch64::LDPWpost, 2},
      {AArch64::LDPXi, AArch64::LDPXpre, AArch64::LDPXpost, 3},
      {AArch64::LDPSWi, AArch64::LDPSWpre, AArch64::LDPSWpost, 8},
      {AArch64::LDPSi, AArch64::LDPSpre, AArch64::LDPSpost, 11},
      {AArch64::LDPDi, AArch64::LDPDpre, AArch64::LDPDpost, 12},
      {AArch64::LDPQi, AArch64::LDPQpre, AArch64::LDPQpost, 13},
      {AArch64::STPWi, AArch64::STPWpre, AArch64::STPWpost, 16},
      {AArch64::STPXi, AArch64::STPXpre, AArch64::STPXpost, 17},
      {AArch64::STPSi, AArch64::STPSpre, AArch64::STPSpost, 20},
      {AArch64::STPDi, AArch64::STPDpre, AArch64::STPDpost, 21},
      {AArch64::STPQi, AArch64::STPQpre, AArch64::STPQpost, 22},
      // Non-temporal pairs: the hint can be dropped.
      {AArch64::LDNPWi, 0, 0, 2},
      {AArch64::LDNPXi, 0, 0, 3},
      {AArch64::LDNPSi, 0, 0, 11},
      {AArch64::LDNPDi, 0, 0, 12},
      {AArch64::LDNPQi, 0, 0, 13},
      {AArch64::STNPWi, 0, 0, 16},
      {AArch64::STNPXi, 0, 0, 17},
      {AArch64::STNPSi, 0, 0, 20},
      {AArch64::STNPDi, 0, 0, 21},
      {AArch64::STNPQi, 0, 0, 22},
  };
  for (const PairInfo &P : Table)
    if (Opc == P.Offset || (P.Pre && Opc == P.Pre) || (P.Post && Opc == P.Post))
      return &P;
  return nullptr;
}

/// A pre/post-indexed pair as a single pre/post-indexed load/store and a
/// plain one.
static bool rulePairSplitWriteBack(Search &S, const MCInst &I, unsigned,
                                   Sequence &Out) {
  const PairInfo *P = getPairInfo(I.getOpcode());
  if (!P || (I.getOpcode() != P->Pre && I.getOpcode() != P->Post))
    return false;
  const LdStFamily &F = Families[P->Family];
  bool IsPre = I.getOpcode() == P->Pre;
  MCOperand Rt = I.getOperand(1), Rt2 = I.getOperand(2);
  MCRegister Rn = regOp(I, 3);
  int64_t Offset = I.getOperand(4).getImm() * F.Size;
  if (Offset < -256 || Offset > 255)
    return false;
  MCInst WB =
      makeInst(IsPre ? F.Pre : F.Post, {reg(Rn), Rt, reg(Rn), imm(Offset)});
  MCInst Second = *encodeImm(P->Family, AddrMode::UI, Rt2, Rn, F.Size, nullptr);
  if (IsPre) {
    Out.push_back(Item::inst(WB));
    Out.push_back(Item::inst(Second));
  } else {
    Out.push_back(Item::inst(Second));
    Out.push_back(Item::inst(WB));
  }
  return true;
}

/// Split a load/store pair into two single loads/stores.
static bool rulePairSplit(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  const PairInfo *P = getPairInfo(I.getOpcode());
  if (!P)
    return false;
  const LdStFamily &F = Families[P->Family];
  bool IsPre = I.getOpcode() == P->Pre, IsPost = I.getOpcode() == P->Post;
  unsigned Base = (IsPre || IsPost) ? 1 : 0;
  MCOperand Rt = I.getOperand(Base), Rt2 = I.getOperand(Base + 1);
  MCRegister Rn = regOp(I, Base + 2);
  if (!I.getOperand(Base + 3).isImm())
    return false;
  int64_t Offset = I.getOperand(Base + 3).getImm() * F.Size;
  auto Single = [&](MCOperand R, int64_t Off) -> bool {
    for (AddrMode M : {AddrMode::UI, AddrMode::Unscaled})
      if (auto MI = encodeImm(P->Family, M, R, Rn, Off, nullptr)) {
        Out.push_back(Item::inst(*MI));
        return true;
      }
    return false;
  };
  auto Update = [&]() {
    Out.push_back(Item::inst(
        Offset >= 0
            ? makeInst(AArch64::ADDXri, {reg(Rn), reg(Rn), imm(Offset), imm(0)})
            : makeInst(AArch64::SUBXri,
                       {reg(Rn), reg(Rn), imm(-Offset), imm(0)})));
  };
  if (IsPre) {
    Update();
    return Single(Rt, 0) && Single(Rt2, F.Size);
  }
  if (IsPost) {
    if (!Single(Rt2, F.Size) || !Single(Rt, 0))
      return false;
    Update();
    return true;
  }
  // Load the register that overwrites the base last.
  if (F.IsLoad && Rt.isReg() && S.RG.MRI.regsOverlap(Rt.getReg(), Rn))
    return Single(Rt2, Offset + F.Size) && Single(Rt, Offset);
  return Single(Rt, Offset) && Single(Rt2, Offset + F.Size);
}

//===----------------------------------------------------------------------===//
// Rules: branches
//===----------------------------------------------------------------------===//

static unsigned invertCompareBranch(unsigned Opc) {
  switch (Opc) {
  case AArch64::CBZW:
    return AArch64::CBNZW;
  case AArch64::CBZX:
    return AArch64::CBNZX;
  case AArch64::CBNZW:
    return AArch64::CBZW;
  case AArch64::CBNZX:
    return AArch64::CBZX;
  case AArch64::TBZW:
    return AArch64::TBNZW;
  case AArch64::TBZX:
    return AArch64::TBNZX;
  case AArch64::TBNZW:
    return AArch64::TBZW;
  case AArch64::TBNZX:
    return AArch64::TBZX;
  default:
    return 0;
  }
}

/// A conditional branch inverted around an unconditional one:
///   b.cc T  ->  b.!cc 1f; b T; 1:
static bool ruleBranchInvert(Search &S, const MCInst &I, unsigned,
                             Sequence &Out) {
  unsigned Opc = I.getOpcode();
  unsigned TargetIdx;
  MCInst Inv = I;
  if (Opc == AArch64::Bcc) {
    TargetIdx = 1;
    Inv.getOperand(0).setImm(AArch64CC::getInvertedCondCode(
        AArch64CC::CondCode(I.getOperand(0).getImm())));
  } else if (unsigned InvOpc = invertCompareBranch(Opc)) {
    TargetIdx = I.getNumOperands() - 1;
    Inv.setOpcode(InvOpc);
  } else {
    return false;
  }
  MCSymbol *L = S.label();
  if (!L)
    return false;
  Inv.getOperand(TargetIdx) = MCOperand::createExpr(S.labelRef(L));
  Out.push_back(Item::inst(Inv));
  Out.push_back(Item::inst(makeInst(AArch64::B, {I.getOperand(TargetIdx)})));
  Out.push_back(Item::label(L));
  return true;
}

/// b.cc T -> cset w, cc; cbnz w, T
static bool ruleBranchCondViaCset(Search &S, const MCInst &I, unsigned,
                                  Sequence &Out) {
  if (I.getOpcode() != AArch64::Bcc)
    return false;
  MCRegister T = S.scratchGPR(false);
  if (!T)
    return false;
  int64_t CC = I.getOperand(0).getImm();
  if (CC == AArch64CC::AL || CC == AArch64CC::NV) {
    Out.push_back(Item::inst(makeInst(AArch64::B, {I.getOperand(1)})));
    return true;
  }
  Out.push_back(Item::inst(makeInst(
      AArch64::CSINCWr,
      {reg(T), reg(AArch64::WZR), reg(AArch64::WZR),
       imm(AArch64CC::getInvertedCondCode(AArch64CC::CondCode(CC)))})));
  Out.push_back(
      Item::inst(makeInst(AArch64::CBNZW, {reg(T), I.getOperand(1)})));
  return true;
}

/// cbz/cbnz/tbz/tbnz with a compare and b.cc (if the flags are free), or
/// tbz/tbnz with a bit extraction and cbz/cbnz.
template <bool UseFlags>
static bool ruleCompareBranch(Search &S, const MCInst &I, unsigned Needed,
                              Sequence &Out) {
  unsigned Opc = I.getOpcode();
  bool IsTB = Opc == AArch64::TBZW || Opc == AArch64::TBZX ||
              Opc == AArch64::TBNZW || Opc == AArch64::TBNZX;
  bool IsNonZero = Opc == AArch64::CBNZW || Opc == AArch64::CBNZX ||
                   Opc == AArch64::TBNZW || Opc == AArch64::TBNZX;
  if (!invertCompareBranch(Opc))
    return false;
  bool Is64 = Opc == AArch64::CBZX || Opc == AArch64::CBNZX ||
              Opc == AArch64::TBZX || Opc == AArch64::TBNZX;
  MCRegister R = regOp(I, 0);
  const MCOperand &Target = I.getOperand(I.getNumOperands() - 1);
  unsigned Size = Is64 ? 64 : 32;
  if (UseFlags) {
    if (Needed != 0)
      return false;
    if (IsTB)
      Out.push_back(
          Item::inst(makeInst(Is64 ? AArch64::ANDSXri : AArch64::ANDSWri,
                              {reg(S.RG.zr(Is64)), reg(R),
                               imm(AArch64_AM::encodeLogicalImmediate(
                                   1ULL << I.getOperand(1).getImm(), Size))})));
    else
      Out.push_back(
          Item::inst(makeInst(Is64 ? AArch64::SUBSXri : AArch64::SUBSWri,
                              {reg(S.RG.zr(Is64)), reg(R), imm(0), imm(0)})));
    Out.push_back(Item::inst(
        makeInst(AArch64::Bcc,
                 {imm(IsNonZero ? AArch64CC::NE : AArch64CC::EQ), Target})));
    return true;
  }
  if (!IsTB)
    return false;
  MCRegister T = S.scratchGPR(Is64);
  if (!T)
    return false;
  int64_t Bit = I.getOperand(1).getImm();
  Out.push_back(Item::inst(makeInst(Is64 ? AArch64::UBFMXri : AArch64::UBFMWri,
                                    {reg(T), reg(R), imm(Bit), imm(Bit)})));
  Out.push_back(
      Item::inst(makeInst(IsNonZero ? (Is64 ? AArch64::CBNZX : AArch64::CBNZW)
                                    : (Is64 ? AArch64::CBZX : AArch64::CBZW),
                          {reg(T), Target})));
  return true;
}

/// Conditional branches as a test of one bit of a computed value:
///   cbz/cbnz r, T  ->  S = (r != 0); tbz/tbnz S, #0, T
///                      (with S = (r | -r) >> (size - 1), which needs no flags)
///   b.cc T         ->  cset S, cc; tbnz S, #0, T
///   tbz/tbnz r, #b, T -> and S, r, #(1 << b); cbz/cbnz S, T
template <unsigned Variant>
static bool ruleBranchViaBit(Search &S, const MCInst &I, unsigned,
                             Sequence &Out) {
  unsigned Opc = I.getOpcode();
  if (Opc != AArch64::Bcc && !invertCompareBranch(Opc))
    return false;
  const MCOperand &Target = I.getOperand(I.getNumOperands() - 1);
  if (Opc == AArch64::Bcc) {
    if (Variant != 0)
      return false;
    MCRegister T = S.scratchGPR(false);
    if (!T)
      return false;
    int64_t CC = I.getOperand(0).getImm();
    Out.push_back(Item::inst(makeInst(
        AArch64::CSINCWr,
        {reg(T), reg(AArch64::WZR), reg(AArch64::WZR),
         imm(AArch64CC::getInvertedCondCode(AArch64CC::CondCode(CC)))})));
    Out.push_back(
        Item::inst(makeInst(AArch64::TBNZW, {reg(T), imm(0), Target})));
    return true;
  }
  bool IsCB = Opc == AArch64::CBZW || Opc == AArch64::CBZX ||
              Opc == AArch64::CBNZW || Opc == AArch64::CBNZX;
  bool IsTB = Opc == AArch64::TBZW || Opc == AArch64::TBZX ||
              Opc == AArch64::TBNZW || Opc == AArch64::TBNZX;
  if (!IsCB && !IsTB)
    return false;
  bool Is64 = Opc == AArch64::CBZX || Opc == AArch64::CBNZX ||
              Opc == AArch64::TBZX || Opc == AArch64::TBNZX;
  bool IsNonZero = Opc == AArch64::CBNZW || Opc == AArch64::CBNZX ||
                   Opc == AArch64::TBNZW || Opc == AArch64::TBNZX;
  unsigned Size = Is64 ? 64 : 32;
  MCRegister R = regOp(I, 0);
  MCRegister T = S.scratchGPR(Is64);
  if (!T)
    return false;
  if (IsCB) {
    if (Variant != 0)
      return false;
    MCRegister ZR = S.RG.zr(Is64);
    Out.push_back(Item::inst(makeInst(Is64 ? AArch64::SUBXrs : AArch64::SUBWrs,
                                      {reg(T), reg(ZR), reg(R), imm(0)})));
    Out.push_back(Item::inst(logical(LogicalInfo::Orr, Is64, T, T, R)));
    Out.push_back(
        Item::inst(shiftInst(S.RG, Is64, T, T, AArch64_AM::LSR, Size - 1)));
    Out.push_back(
        Item::inst(makeInst(IsNonZero ? AArch64::TBNZW : AArch64::TBZW,
                            {reg(S.RG.w(T)), imm(0), Target})));
    return true;
  }
  int64_t Bit = I.getOperand(1).getImm();
  if (Variant == 0) {
    Out.push_back(Item::inst(makeInst(
        Is64 ? AArch64::ANDXri : AArch64::ANDWri,
        {reg(T), reg(R),
         imm(AArch64_AM::encodeLogicalImmediate(1ULL << Bit, Size))})));
    Out.push_back(
        Item::inst(makeInst(IsNonZero ? (Is64 ? AArch64::CBNZX : AArch64::CBNZW)
                                      : (Is64 ? AArch64::CBZX : AArch64::CBZW),
                            {reg(T), Target})));
    return true;
  }
  // Move the bit to bit 0 and test that.
  if (Bit == 0)
    return false;
  Out.push_back(Item::inst(shiftInst(S.RG, Is64, T, R, AArch64_AM::LSR, Bit)));
  // (The X forms of tbz/tbnz only test bits 32-63.)
  Out.push_back(Item::inst(makeInst(IsNonZero ? AArch64::TBNZW : AArch64::TBZW,
                                    {reg(S.RG.w(T)), imm(0), Target})));
  return true;
}

/// Whether a branch target is a label within the function (a temporary
/// symbol), which short-range branches can reach.
/// The symbol reference of a branch target, looking through a relocation
/// specifier without a specific relocation.
static const MCSymbolRefExpr *getTargetSymbol(const MCOperand &Target,
                                              int64_t *Offset = nullptr) {
  if (Offset)
    *Offset = 0;
  if (!Target.isExpr())
    return nullptr;
  const MCExpr *E = Target.getExpr();
  if (const auto *SE = dyn_cast<MCSpecifierExpr>(E)) {
    if (SE->getSpecifier() != AArch64::S_None &&
        SE->getSpecifier() != AArch64::S_CALL)
      return nullptr;
    E = SE->getSubExpr();
  }
  // symbol + constant
  if (const auto *BE = dyn_cast<MCBinaryExpr>(E)) {
    const auto *CE = dyn_cast<MCConstantExpr>(BE->getRHS());
    if (!Offset || BE->getOpcode() != MCBinaryExpr::Add || !CE)
      return nullptr;
    *Offset = CE->getValue();
    E = BE->getLHS();
  }
  return dyn_cast<MCSymbolRefExpr>(E);
}

static bool isLocalTarget(const MCOperand &Target) {
  const MCSymbolRefExpr *SRE = getTargetSymbol(Target);
  return SRE && SRE->getSymbol().isTemporary();
}

/// Load the address of the symbol \p Target into \p R, with full range.
static bool symbolAddress(Search &S, MCRegister R, const MCOperand &Target,
                          Sequence &Out) {
  if (S.C.OpaqueExpressions || !S.C.Ctx)
    return false;
  int64_t Offset;
  const MCSymbolRefExpr *SRE = getTargetSymbol(Target, &Offset);
  if (!SRE)
    return false;
  MCContext &Ctx = *S.C.Ctx;
  bool GOT = S.C.PositionIndependent && !SRE->getSymbol().isTemporary();
  if (Offset && GOT)
    return false;
  const MCExpr *Sym =
      Offset ? MCBinaryExpr::createAdd(SRE, MCConstantExpr::create(Offset, Ctx),
                                       Ctx)
             : static_cast<const MCExpr *>(SRE);
  Out.push_back(Item::inst(makeInst(
      AArch64::ADRP,
      {reg(R),
       MCOperand::createExpr(MCSpecifierExpr::create(
           Sym, GOT ? AArch64::S_GOT_PAGE : AArch64::S_ABS_PAGE, Ctx))})));
  const MCExpr *Lo = MCSpecifierExpr::create(
      Sym, GOT ? AArch64::S_GOT_LO12 : AArch64::S_LO12, Ctx);
  if (GOT)
    Out.push_back(Item::inst(makeInst(
        AArch64::LDRXui, {reg(R), reg(R), MCOperand::createExpr(Lo)})));
  else
    Out.push_back(Item::inst(makeInst(
        AArch64::ADDXri, {reg(R), reg(R), MCOperand::createExpr(Lo), imm(0)})));
  return true;
}

/// A scratch register that is x16 or x17, which an indirect branch may use
/// to reach a "bti c" landing pad.
static MCRegister scratchIP(Search &S) {
  SmallVector<MCRegister, 40> Avoid(S.InUse.begin(), S.InUse.end());
  for (unsigned R = AArch64::X0; R <= AArch64::X28; ++R)
    if (R != AArch64::X16 && R != AArch64::X17)
      Avoid.push_back(R);
  Avoid.append({AArch64::FP, AArch64::LR});
  MCRegister T = S.C.getScratch(AArch64::GPR64RegClassID, Avoid);
  if (T != AArch64::X16 && T != AArch64::X17)
    return MCRegister();
  S.InUse.push_back(T);
  return T;
}

/// b sym / bl sym to a symbol outside the function, with full range:
///   adrp x16, sym; add x16, x16, :lo12:sym; br x16
///   (and for bl: adr x30, 1f; ...; 1:)
static bool ruleFarBranch(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  unsigned Opc = I.getOpcode();
  if ((Opc != AArch64::B && Opc != AArch64::BL) ||
      isLocalTarget(I.getOperand(0)))
    return false;
  MCRegister T = scratchIP(S);
  if (!T || !symbolAddress(S, T, I.getOperand(0), Out))
    return false;
  if (Opc == AArch64::BL) {
    MCSymbol *L = S.label();
    if (!L)
      return false;
    Out.push_back(Item::inst(
        makeInst(AArch64::ADR,
                 {reg(AArch64::LR), MCOperand::createExpr(S.labelRef(L))})));
    Out.push_back(Item::inst(makeInst(AArch64::BR, {reg(T)})));
    Out.push_back(Item::label(L));
  } else {
    Out.push_back(Item::inst(makeInst(AArch64::BR, {reg(T)})));
  }
  return true;
}

/// b T -> cbz xzr, T / tbz wzr, #0, T / adr x, T; ret x
template <unsigned Variant>
static bool ruleBranch(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  if (I.getOpcode() != AArch64::B)
    return false;
  const MCOperand &Target = I.getOperand(0);
  // Other functions may be out of the range of these forms.
  if (!isLocalTarget(Target))
    return false;
  switch (Variant) {
  case 0:
    Out.push_back(
        Item::inst(makeInst(AArch64::CBZX, {reg(AArch64::XZR), Target})));
    return true;
  case 1:
    Out.push_back(Item::inst(
        makeInst(AArch64::TBZW, {reg(AArch64::WZR), imm(0), Target})));
    return true;
  case 2: {
    // "ret" (unlike "br") needs no branch target landing pad.
    if (!Target.isExpr())
      return false;
    MCRegister T = S.scratchX();
    if (!T)
      return false;
    Out.push_back(Item::inst(makeInst(AArch64::ADR, {reg(T), Target})));
    Out.push_back(Item::inst(makeInst(AArch64::RET, {reg(T)})));
    return true;
  }
  }
  return false;
}

/// bl T -> adr x30, 1f; b T; 1:   and   blr x -> adr x30, 1f; br x; 1:
static bool ruleCall(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  unsigned Opc = I.getOpcode();
  if (Opc != AArch64::BL && Opc != AArch64::BLR)
    return false;
  MCSymbol *L = S.label();
  if (!L)
    return false;
  if (Opc == AArch64::BL) {
    // "b" has the same range as "bl" (and the linker can add a veneer).
    Out.push_back(Item::inst(
        makeInst(AArch64::ADR,
                 {reg(AArch64::LR), MCOperand::createExpr(S.labelRef(L))})));
    Out.push_back(Item::inst(makeInst(AArch64::B, {I.getOperand(0)})));
    Out.push_back(Item::label(L));
    return true;
  }
  MCRegister Target = regOp(I, 0);
  // With branch target enforcement, "br" is only compatible with the "bti c"
  // landing pads of functions when it uses x16 or x17.
  bool NeedIP = S.C.BranchTargetEnforcement && Target != AArch64::X16 &&
                Target != AArch64::X17;
  if (NeedIP || Target == AArch64::LR) {
    SmallVector<MCRegister, 32> Avoid(S.InUse.begin(), S.InUse.end());
    if (NeedIP)
      for (unsigned R = AArch64::X0; R <= AArch64::X28; ++R)
        if (R != AArch64::X16 && R != AArch64::X17)
          Avoid.push_back(R);
    MCRegister T = S.C.getScratch(AArch64::GPR64RegClassID, Avoid);
    if (!T || (NeedIP && T != AArch64::X16 && T != AArch64::X17))
      return false;
    S.InUse.push_back(T);
    Out.push_back(Item::inst(copyGPR(S.RG, T, Target)));
    Target = T;
  }
  Out.push_back(Item::inst(makeInst(
      AArch64::ADR, {reg(AArch64::LR), MCOperand::createExpr(S.labelRef(L))})));
  Out.push_back(Item::inst(makeInst(AArch64::BR, {reg(Target)})));
  Out.push_back(Item::label(L));
  return true;
}

/// br x -> ret x;  ret x -> br x (only without branch target enforcement:
/// the return address has no landing pad).
static bool ruleIndirectBranch(Search &S, const MCInst &I, unsigned,
                               Sequence &Out) {
  if (I.getOpcode() == AArch64::BR) {
    Out.push_back(Item::inst(makeInst(AArch64::RET, {I.getOperand(0)})));
    return true;
  }
  if (I.getOpcode() == AArch64::RET && !S.C.BranchTargetEnforcement) {
    Out.push_back(Item::inst(makeInst(AArch64::BR, {I.getOperand(0)})));
    return true;
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Rules: hints, barriers, FP/SIMD moves
//===----------------------------------------------------------------------===//

static bool ruleHint(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  if (I.getOpcode() == AArch64::NOP) {
    Out.push_back(Item::inst(
        makeInst(AArch64::ORRXrs, {reg(AArch64::XZR), reg(AArch64::XZR),
                                   reg(AArch64::XZR), imm(0)})));
    return true;
  }
  if (I.getOpcode() != AArch64::HINT || !isImm(I, 0))
    return false;
  switch (I.getOperand(0).getImm()) {
  case 0: // nop -> orr xzr, xzr, xzr
    Out.push_back(Item::inst(
        makeInst(AArch64::ORRXrs, {reg(AArch64::XZR), reg(AArch64::XZR),
                                   reg(AArch64::XZR), imm(0)})));
    return true;
  case 1: // yield
  case 2: // wfe
  case 3: // wfi: may complete at any time, so a nop is a valid implementation
    Out.push_back(Item::inst(makeInst(AArch64::HINT, {imm(0)})));
    return true;
  case 20: // csdb -> a full barrier
    Out.push_back(Item::inst(makeInst(AArch64::DSB, {imm(15)})));
    Out.push_back(Item::inst(makeInst(AArch64::ISB, {imm(15)})));
    return true;
  default:
    return false;
  }
}

template <unsigned Variant>
static bool ruleBarrier(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  unsigned Opc = I.getOpcode();
  if (Opc != AArch64::DMB && Opc != AArch64::DSB)
    return false;
  if (!isImm(I, 0))
    return false;
  // A stronger barrier: dmb -> dsb of the same domain, anything -> full
  // system.
  switch (Variant) {
  case 0:
    if (Opc != AArch64::DMB)
      return false;
    Out.push_back(Item::inst(makeInst(AArch64::DSB, {I.getOperand(0)})));
    return true;
  case 1:
    if (I.getOperand(0).getImm() == 15)
      return false;
    Out.push_back(Item::inst(makeInst(Opc, {imm(15)})));
    return true;
  case 2:
    Out.push_back(Item::inst(makeInst(AArch64::DSB, {imm(15)})));
    return true;
  }
  return false;
}

static bool ruleFPMove(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  MCRegister D = regOp(I, 0);
  switch (I.getOpcode()) {
  case AArch64::FMOVDr: {
    // mov v.8b; or through a GPR
    MCRegister N = regOp(I, 1);
    Out.push_back(
        Item::inst(makeInst(AArch64::ORRv8i8, {reg(D), reg(N), reg(N)})));
    return true;
  }
  case AArch64::FMOVSr: {
    MCRegister N = regOp(I, 1);
    Out.push_back(Item::inst(
        makeInst(AArch64::DUPi32, {reg(D), reg(S.RG.q(N)), imm(0)})));
    return true;
  }
  case AArch64::ORRv16i8: {
    MCRegister N = regOp(I, 1), M = regOp(I, 2);
    if (N != M)
      return false;
    Out.push_back(Item::inst(
        makeInst(AArch64::EXTv16i8, {reg(D), reg(N), reg(N), imm(0)})));
    return true;
  }
  case AArch64::FMOVDXr: // x <- d
    Out.push_back(Item::inst(makeInst(
        AArch64::UMOVvi64, {reg(D), reg(S.RG.q(regOp(I, 1))), imm(0)})));
    return true;
  case AArch64::FMOVXDr: { // d <- x
    MCRegister Q = S.RG.q(D);
    Out.push_back(Item::inst(makeInst(AArch64::MOVID, {reg(D), imm(0)})));
    Out.push_back(Item::inst(makeInst(
        AArch64::INSvi64gpr, {reg(Q), reg(Q), imm(0), reg(regOp(I, 1))})));
    return true;
  }
  default:
    return false;
  }
}

/// Moves between FP registers through a GPR.
static bool ruleFPMoveViaGPR(Search &S, const MCInst &I, unsigned,
                             Sequence &Out) {
  unsigned Opc = I.getOpcode();
  if (Opc != AArch64::FMOVDr && Opc != AArch64::FMOVSr)
    return false;
  bool Is64 = Opc == AArch64::FMOVDr;
  MCRegister T = S.scratchGPR(Is64);
  if (!T)
    return false;
  Out.push_back(Item::inst(makeInst(Is64 ? AArch64::FMOVDXr : AArch64::FMOVSWr,
                                    {reg(T), reg(regOp(I, 1))})));
  Out.push_back(Item::inst(makeInst(Is64 ? AArch64::FMOVXDr : AArch64::FMOVWSr,
                                    {reg(regOp(I, 0)), reg(T)})));
  return true;
}

/// FP immediates (fmov d, #imm; movi d, #0) through a GPR.
static bool ruleFPImm(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  unsigned Opc = I.getOpcode();
  MCRegister D = regOp(I, 0);
  uint64_t Bits;
  bool Is64;
  switch (Opc) {
  case AArch64::FMOVDi:
    Bits = APFloat(double(AArch64_AM::getFPImmFloat(I.getOperand(1).getImm())))
               .bitcastToAPInt()
               .getZExtValue();
    Is64 = true;
    break;
  case AArch64::FMOVSi:
    Bits = APFloat(AArch64_AM::getFPImmFloat(I.getOperand(1).getImm()))
               .bitcastToAPInt()
               .getZExtValue();
    Is64 = false;
    break;
  case AArch64::MOVID:
    if (I.getOperand(1).getImm() != 0)
      return false;
    Out.push_back(
        Item::inst(makeInst(AArch64::FMOVXDr, {reg(D), reg(AArch64::XZR)})));
    return true;
  default:
    return false;
  }
  MCRegister T = S.scratchGPR(Is64);
  if (!T)
    return false;
  materialize(S.RG, T, Bits, Out);
  Out.push_back(Item::inst(
      makeInst(Is64 ? AArch64::FMOVXDr : AArch64::FMOVWSr, {reg(D), reg(T)})));
  return true;
}

/// adr x, sym -> adrp x, sym; add x, x, :lo12:sym
static bool ruleADR(Search &S, const MCInst &I, unsigned, Sequence &Out) {
  if (I.getOpcode() != AArch64::ADR || !I.getOperand(1).isExpr() ||
      S.C.OpaqueExpressions || !S.C.Ctx)
    return false;
  const MCExpr *E = I.getOperand(1).getExpr();
  if (!isa<MCSymbolRefExpr>(E))
    return false;
  MCRegister D = regOp(I, 0);
  MCContext &Ctx = *S.C.Ctx;
  Out.push_back(Item::inst(makeInst(
      AArch64::ADRP, {reg(D), MCOperand::createExpr(MCSpecifierExpr::create(
                                  E, AArch64::S_ABS_PAGE, Ctx))})));
  Out.push_back(Item::inst(makeInst(
      AArch64::ADDXri,
      {reg(D), reg(D),
       MCOperand::createExpr(MCSpecifierExpr::create(E, AArch64::S_LO12, Ctx)),
       imm(0)})));
  return true;
}

//===----------------------------------------------------------------------===//
// The rule list
//===----------------------------------------------------------------------===//

static const RuleFn Rules[] = {
    // Cheap, local rewrites first.
    ruleZeroDestination,
    ruleFlagSettingSwap,
    rulePrefetch,
    ruleHint,
    ruleLdStReencode<AddrMode::Unscaled>,
    ruleLdStReencode<AddrMode::UI>,
    ruleLdStReencode<AddrMode::Ordered>,
    ruleAddSubShifted,
    ruleLogicalReg<0>,
    ruleLogicalReg<1>,
    ruleLogicalReg<2>,
    ruleLogicalReg<3>,
    ruleMovImm<0>,
    ruleLogicalImmMov<1>,
    ruleLogicalImmMov<2>,
    ruleLogicalImmMov<5>,
    ruleMovImm<1>,
    ruleMovImm<2>,
    ruleMovImm<3>,
    ruleMovImm<4>,
    ruleMovImm<5>,
    ruleMovK,
    ruleShiftIdiom<0>,
    ruleShiftIdiom<1>,
    ruleShiftIdiom<2>,
    ruleBitfieldShifts<false>,
    ruleBitfieldShifts<true>,
    ruleBitfieldMask,
    ruleBitfieldInsert,
    ruleExtract,
    ruleCondSelect<0>,
    ruleCondSelect<1>,
    ruleCondSelect<2>,
    ruleCondSelect<3>,
    ruleCondSelect<4>,
    ruleCondSelect<5>,
    ruleFPMove,
    ruleFPImm,
    ruleBarrier<0>,
    ruleBarrier<1>,
    ruleBarrier<2>,
    ruleIndirectBranch,
    ruleBranch<0>,
    ruleBranch<1>,
    ruleBranchInvert,
    ruleBranchCondViaCset,
    ruleCompareBranch<false>,
    ruleCompareBranch<true>,
    ruleBranchViaBit<0>,
    ruleBranchViaBit<1>,
    ruleCall,
    ruleFarBranch,
    ruleADR,
    // Rewrites that need scratch registers or more instructions.
    ruleForbiddenRegister,
    ruleStackAdjust,
    rulePairSplitWriteBack,
    rulePairSplit,
    ruleLdStWriteBack,
    ruleLdStSignExtend,
    ruleLdStRegOffset,
    ruleLdStBaseRegister,
    ruleLdStVector,
    ruleLdStOtherBank,
    ruleLdStQuadSplit,
    ruleLdStLane,
    ruleLaneMove,
    ruleDupLane,
    ruleInsGPR,
    ruleInsLane,
    ruleLogicalArith,
    ruleShiftIdiom<3>,
    ruleAddSubImmToReg<false>,
    ruleAddSubImmToReg<true>,
    ruleAddSubExtended,
    ruleAddSubNegate,
    ruleAddSubMadd,
    ruleSubViaNot,
    ruleFlagsFromResult,
    ruleCarry,
    ruleLogicalImmToReg,
    ruleMovImm<6>,
    ruleMovImm<7>,
    ruleMulAddSplit,
    ruleMul32ViaLong,
    ruleMul64ViaLong,
    ruleMulLongExtend,
    ruleCondSelect<6>,
    ruleCondCompare,
    ruleFPMoveViaGPR,
    ruleVariableShift,
};

//===----------------------------------------------------------------------===//
// Search implementation
//===----------------------------------------------------------------------===//

static std::string instKey(const MCInst &I) {
  std::string Key;
  raw_string_ostream OS(Key);
  OS << I.getOpcode();
  for (const MCOperand &Op : I) {
    if (Op.isReg())
      OS << ",r" << Op.getReg().id();
    else if (Op.isImm())
      OS << ",i" << Op.getImm();
    else if (Op.isExpr())
      OS << ",e" << static_cast<const void *>(Op.getExpr());
    else
      OS << ",?";
  }
  return Key;
}

/// Returns true if every register operand of I is in the register class of
/// its operand. (This rejects, e.g., the zero register where register 31
/// means SP.)
static bool isWellFormed(const MCInst &I, const MCInstrInfo &MII,
                         const MCRegisterInfo &MRI) {
  const MCInstrDesc &D = MII.get(I.getOpcode());
  if (I.getNumOperands() < D.getNumOperands() && !D.isVariadic())
    return false;
  for (unsigned Idx = 0,
                E = std::min<unsigned>(I.getNumOperands(), D.getNumOperands());
       Idx != E; ++Idx) {
    const MCOperand &Op = I.getOperand(Idx);
    int16_t RC = D.operands()[Idx].RegClass;
    if (Op.isReg()) {
      if (RC >= 0 && Op.getReg() && !MRI.getRegClass(RC).contains(Op.getReg()))
        return false;
    } else if (D.operands()[Idx].OperandType == MCOI::OPERAND_REGISTER) {
      return false;
    }
  }
  return true;
}

bool Search::run(const MCInst &I, unsigned Needed, unsigned Remaining,
                 Sequence &Out) {
  if (RW.isAllowed(I)) {
    Out.push_back(Item::inst(I));
    return true;
  }
  if (Remaining == 0)
    return false;
  std::pair<std::string, unsigned> Key(instKey(I), Needed);
  auto It = FailedWith.find(Key);
  if (It != FailedWith.end() && It->second >= Remaining)
    return false;
  for (RuleFn Rule : Rules) {
    if (Budget == 0)
      return false;
    --Budget;
    size_t Mark = InUse.size();
    Sequence Cand;
    if (Rule(*this, I, Needed, Cand) &&
        tryCandidate(I, Cand, Needed, Remaining, Out))
      return true;
    InUse.resize(Mark);
  }
  if (Budget != 0) {
    unsigned &Failed = FailedWith.try_emplace(Key, Remaining).first->second;
    Failed = std::max(Failed, Remaining);
  }
  return false;
}

bool Search::tryCandidate(const MCInst &Orig, const Sequence &Cand,
                          unsigned Needed, unsigned Remaining, Sequence &Out) {
  // A candidate that is the instruction itself makes no progress.
  if (Cand.size() == 1 && !Cand[0].isLabel() &&
      Cand[0].Inst.getOpcode() == Orig.getOpcode() &&
      Cand[0].Inst.getNumOperands() == Orig.getNumOperands()) {
    bool Same = true;
    for (unsigned Idx = 0, E = Orig.getNumOperands(); Idx != E && Same; ++Idx)
      Same = sameOperand(Cand[0].Inst.getOperand(Idx), Orig.getOperand(Idx));
    if (Same)
      return false;
  }
  if (!C.AllowSizeChange && (Cand.size() != 1 || Cand[0].isLabel()))
    return false;

  // Flags: a candidate may only clobber the flags if the original
  // instruction does not use them and nobody needs them afterwards.
  const MCInstrDesc &OD = desc(Orig);
  bool CandWritesFlags = false;
  for (const Item &It : Cand)
    if (!It.isLabel() && writesFlags(desc(It.Inst)))
      CandWritesFlags = true;
  // A candidate that saves the flags first and restores them last preserves
  // them.
  bool SavesFlags = Cand.size() >= 2 && !Cand.front().isLabel() &&
                    !Cand.back().isLabel() && isSaveFlags(Cand.front().Inst) &&
                    isRestoreFlags(Cand.back().Inst);
  if (CandWritesFlags && !writesFlags(OD) && Needed != 0 && !SavesFlags)
    return false;

  for (const Item &It : Cand)
    if (!It.isLabel() && !isWellFormed(It.Inst, MII, RG.MRI)) {
      LLVM_DEBUG(dbgs() << "  candidate for " << MII.getName(Orig.getOpcode())
                        << " has a malformed "
                        << MII.getName(It.Inst.getOpcode()) << "\n");
      return false;
    }

  Sequence Result;
  for (size_t Idx = 0, E = Cand.size(); Idx != E; ++Idx) {
    const Item &It = Cand[Idx];
    if (It.isLabel()) {
      Result.push_back(It);
      continue;
    }
    // The flags needed after this item.
    unsigned After = Needed;
    for (size_t J = Idx + 1; J != E; ++J) {
      if (Cand[J].isLabel())
        continue;
      const MCInstrDesc &JD = desc(Cand[J].Inst);
      if (readsFlags(JD) || JD.isBranch()) {
        After = AArch64InstrRewriter::AllFlags;
        break;
      }
      if (writesFlags(JD) || isRestoreFlags(Cand[J].Inst)) {
        After = 0;
        break;
      }
    }
    if (!run(It.Inst, After, Remaining - 1, Result)) {
      LLVM_DEBUG(dbgs() << "  candidate for " << MII.getName(Orig.getOpcode())
                        << ": cannot rewrite "
                        << MII.getName(It.Inst.getOpcode()) << "\n");
      return false;
    }
  }
  if (!C.AllowSizeChange && Result.size() != 1)
    return false;
  Out.append(Result.begin(), Result.end());
  return true;
}

} // end anonymous namespace

bool AArch64InstrRewriter::rewrite(const MCInst &Inst, Context &C,
                                   Sequence &Out) const {
  LLVM_DEBUG({
    dbgs() << "Rewriting " << MII.getName(Inst.getOpcode()) << " operands:";
    for (const MCOperand &Op : Inst) {
      dbgs() << " ";
      if (Op.isExpr())
        dbgs() << "expr(kind " << int(Op.getExpr()->getKind()) << ")";
      else
        Op.print(dbgs());
    }
    dbgs() << " size-change " << C.AllowSizeChange << " flags " << C.NeededFlags
           << "\n";
  });
  Search S(*this, C);
  for (const MCOperand &Op : Inst)
    if (Op.isReg() && Op.getReg())
      S.InUse.push_back(Op.getReg());
  // Iterative deepening: prefer the rewrites that need the fewest levels of
  // nested rewriting, which are usually the shortest.
  Sequence Result;
  bool Found = false;
  for (unsigned Levels = 1; Levels <= MaxDepth && !Found && S.Budget;
       ++Levels) {
    Result.clear();
    Found = S.run(Inst, C.NeededFlags, Levels, Result);
  }
  if (!Found)
    return false;
  for (Item &It : Result)
    if (!It.isLabel())
      It.Inst.setLoc(Inst.getLoc());
  Out.append(Result.begin(), Result.end());
  return true;
}
