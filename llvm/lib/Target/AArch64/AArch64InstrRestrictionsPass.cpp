//===- AArch64InstrRestrictionsPass.cpp - Avoid restricted instructions ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass runs late (after register allocation, pseudo expansion and the
// machine outliner, but before branch relaxation) and rewrites instructions
// that violate the user's instruction restrictions (see
// AArch64InstrRestrictions.h) into equivalent sequences that do not:
//
//  * Forbidden registers: the register is copied into a free scratch register
//    before the instruction (for uses) and copied back afterwards (for defs),
//    and the instruction uses the scratch register instead.
//  * Forbidden immediates, and forbidden immediate forms of an instruction:
//      add/sub/adds/subs (immediate) -> materialize + shifted/extended register
//                                       form,
//      and/orr/eor/ands (immediate)  -> materialize + shifted register form,
//      movz/movn                     -> another materialization sequence,
//      movk                          -> and (immediate) + orr,
//      ldr/str (immediate offset)    -> materialize + register offset form,
//      ldr/str (pre/post-indexed)    -> ldr/str [Rn] + add Rn, Rn, Xtmp.
//  * Forbidden load/store pair instructions (ldp/stp/ldnp/stnp/ldpsw), and
//    pairs with a forbidden offset: split into two single loads/stores.
//
// Every candidate replacement sequence is checked against the restrictions
// before it is committed. Anything that cannot be rewritten is left alone and
// reported as an error by the AsmPrinter.
//
//===----------------------------------------------------------------------===//

#include "AArch64.h"
#include "AArch64ExpandImm.h"
#include "AArch64InstrInfo.h"
#include "AArch64InstrRestrictions.h"
#include "AArch64Subtarget.h"
#include "AArch64TargetMachine.h"
#include "MCTargetDesc/AArch64AddressingModes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/LiveRegUnits.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include <functional>

using namespace llvm;

#define DEBUG_TYPE "aarch64-instr-restrictions"
#define PASS_NAME "AArch64 instruction restrictions"

STATISTIC(NumRegRewrites, "Number of instructions rewritten to avoid a "
                          "forbidden register");
STATISTIC(NumImmRewrites, "Number of instructions rewritten to avoid a "
                          "forbidden immediate or immediate form");
STATISTIC(NumPairSplits, "Number of load/store pairs split");

namespace {

/// Maximum number of times the rewrites applied to one original instruction
/// may be chained.
constexpr unsigned MaxRewriteDepth = 4;

class AArch64InstrRestrictionsPass : public MachineFunctionPass {
public:
  static char ID;
  AArch64InstrRestrictionsPass() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override { return PASS_NAME; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

using InstrList = SmallVector<MachineInstr *, 8>;

struct Fixer {
  MachineFunction &MF;
  MachineBasicBlock &MBB;
  const AArch64InstrRestrictions &R;
  const AArch64InstrInfo *TII;
  const TargetRegisterInfo *TRI;
  const MachineRegisterInfo &MRI;
  /// Registers live after the instruction being fixed.
  const LiveRegUnits &LiveAfter;
  /// Whether liveness is known, i.e. whether scratch registers can be used.
  bool CanScavenge;

  /// Try to rewrite \p MI. On success, \p MI has been erased and replaced by
  /// the instructions in \p NewInstrs.
  bool fix(MachineInstr &MI, InstrList &NewInstrs);

private:
  bool fixForbiddenRegisters(MachineInstr &MI, InstrList &NewInstrs);
  bool fixImmediateForm(MachineInstr &MI, InstrList &NewInstrs,
                        AArch64InstrRestrictions::Violation::KindTy Kind);
  bool splitPair(MachineInstr &MI, InstrList &NewInstrs,
                 AArch64InstrRestrictions::Violation::KindTy Kind);

  bool fixAddSubImm(MachineInstr &MI, InstrList &NewInstrs,
                    AArch64InstrRestrictions::Violation::KindTy Kind);
  bool fixLogicalImm(MachineInstr &MI, InstrList &NewInstrs,
                     AArch64InstrRestrictions::Violation::KindTy Kind);
  bool fixMovWide(MachineInstr &MI, InstrList &NewInstrs,
                  AArch64InstrRestrictions::Violation::KindTy Kind);
  bool fixMovK(MachineInstr &MI, InstrList &NewInstrs,
               AArch64InstrRestrictions::Violation::KindTy Kind);
  bool fixLoadStoreImm(MachineInstr &MI, InstrList &NewInstrs,
                       AArch64InstrRestrictions::Violation::KindTy Kind);
  bool fixWriteBackImm(MachineInstr &MI, InstrList &NewInstrs,
                       AArch64InstrRestrictions::Violation::KindTy Kind);

  /// Returns true if \p NewMI is free of violations of kind \p Kind.
  bool isFreeOf(const MachineInstr &NewMI,
                AArch64InstrRestrictions::Violation::KindTy Kind) const {
    SmallVector<AArch64InstrRestrictions::Violation, 2> Vs;
    R.check(NewMI, &Vs);
    return none_of(Vs, [&](const AArch64InstrRestrictions::Violation &V) {
      return V.Kind == Kind;
    });
  }

  /// Returns true if every instruction in \p Helpers is fully allowed (and
  /// is a real instruction).
  bool allAllowed(ArrayRef<MachineInstr *> Helpers) const {
    return all_of(Helpers, [&](MachineInstr *I) {
      return !I->isPseudo() && R.check(*I);
    });
  }

  /// copyPhysReg emits register-register pseudos that are normally expanded
  /// by AArch64ExpandPseudo, which has already run; expand them here.
  void expandCopyPseudos(ArrayRef<MachineInstr *> Instrs) const {
    for (MachineInstr *I : Instrs) {
      unsigned NewOpc;
      switch (I->getOpcode()) {
      case AArch64::ORRWrr:
        NewOpc = AArch64::ORRWrs;
        break;
      case AArch64::ORRXrr:
        NewOpc = AArch64::ORRXrs;
        break;
      default:
        continue;
      }
      // Rebuild the operand list: Rd, Rn, Rm, shift, implicit operands.
      SmallVector<MachineOperand, 6> Ops(I->operands());
      while (I->getNumOperands())
        I->removeOperand(I->getNumOperands() - 1);
      I->setDesc(TII->get(NewOpc));
      MachineFunction &MF = *I->getMF();
      for (unsigned Idx = 0; Idx != Ops.size(); ++Idx) {
        if (Idx == 3)
          I->addOperand(MF, MachineOperand::CreateImm(
                                AArch64_AM::getShifterImm(AArch64_AM::LSL, 0)));
        I->addOperand(MF, Ops[Idx]);
      }
      if (Ops.size() == 3)
        I->addOperand(MF, MachineOperand::CreateImm(
                              AArch64_AM::getShifterImm(AArch64_AM::LSL, 0)));
    }
  }

  static void eraseAll(ArrayRef<MachineInstr *> Instrs) {
    for (MachineInstr *I : Instrs)
      I->eraseFromParent();
  }

  /// Find a free register in \p RC, not live after \p MI, not referenced by
  /// \p MI and not in \p Avoid, for which \p Accept returns true.
  MCRegister findScratch(const MachineInstr &MI, const TargetRegisterClass &RC,
                         ArrayRef<MCRegister> Avoid,
                         function_ref<bool(MCRegister)> Accept) const;

  /// Find a 64-bit GPR scratch register to hold an immediate used by \p MI.
  /// \p ReuseCandidate is a register defined (but not read) by \p MI which may
  /// be clobbered before \p MI.
  MCRegister findGPRScratch(const MachineInstr &MI, unsigned NewOpc,
                            MCRegister ReuseCandidate) const;

  /// Emit instructions before \p Pos that set \p Reg (a W or X register) to
  /// \p Value. Several strategies are tried; the first one whose instructions
  /// are all allowed is kept. Returns false if none is.
  bool materialize(MachineBasicBlock::iterator Pos, const DebugLoc &DL,
                   MCRegister Reg, uint64_t Value, MachineInstr::MIFlag Flags,
                   InstrList &Out);
};

} // end anonymous namespace

char AArch64InstrRestrictionsPass::ID = 0;

INITIALIZE_PASS(AArch64InstrRestrictionsPass, DEBUG_TYPE, PASS_NAME, false,
                false)

FunctionPass *llvm::createAArch64InstrRestrictionsPass() {
  return new AArch64InstrRestrictionsPass();
}

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

static bool isZeroReg(MCRegister Reg) {
  return Reg == AArch64::XZR || Reg == AArch64::WZR;
}

static bool isSPReg(MCRegister Reg) {
  return Reg == AArch64::SP || Reg == AArch64::WSP;
}

static MCRegister getXReg(const TargetRegisterInfo *TRI, MCRegister Reg) {
  if (AArch64::GPR64allRegClass.contains(Reg))
    return Reg;
  if (AArch64::GPR32allRegClass.contains(Reg))
    return TRI->getMatchingSuperReg(Reg, AArch64::sub_32,
                                    &AArch64::GPR64allRegClass);
  return MCRegister();
}

/// Insert instructions before \p Pos with \p Build, and append them to \p Out.
template <typename BuildFn>
static void collectInserted(MachineBasicBlock &MBB,
                            MachineBasicBlock::iterator Pos, InstrList &Out,
                            BuildFn Build) {
  // Use instruction (not bundle) iterators: Pos may follow a bundle.
  MachineBasicBlock::instr_iterator PosI = Pos.getInstrIterator();
  MachineInstr *Prev = PosI == MBB.instr_begin() ? nullptr : &*std::prev(PosI);
  Build();
  for (MachineBasicBlock::instr_iterator It =
           Prev ? std::next(Prev->getIterator()) : MBB.instr_begin();
       It != PosI; ++It)
    Out.push_back(&*It);
}

MCRegister Fixer::findScratch(const MachineInstr &MI,
                              const TargetRegisterClass &RC,
                              ArrayRef<MCRegister> Avoid,
                              function_ref<bool(MCRegister)> Accept) const {
  if (!CanScavenge)
    return MCRegister();
  LiveRegUnits Used = LiveAfter;
  Used.accumulate(MI);
  for (MCPhysReg Reg : TRI->getRawAllocationOrder(RC, MF)) {
    if (MRI.isReserved(Reg) || !Used.available(Reg) || isZeroReg(Reg) ||
        isSPReg(Reg))
      continue;
    if (any_of(Avoid, [&](MCRegister A) { return TRI->regsOverlap(A, Reg); }))
      continue;
    if (Accept(Reg))
      return Reg;
  }
  return MCRegister();
}

MCRegister Fixer::findGPRScratch(const MachineInstr &MI, unsigned NewOpc,
                                 MCRegister ReuseCandidate) const {
  // A register that MI only writes can hold the immediate: it is dead before
  // MI anyway.
  if (MCRegister X = getXReg(TRI, ReuseCandidate)) {
    if (!isZeroReg(X) && !isSPReg(X) && !MRI.isReserved(X) &&
        !MI.readsRegister(X, TRI) && !R.isRegisterForbidden(NewOpc, X))
      return X;
  }
  return findScratch(MI, AArch64::GPR64RegClass, {}, [&](MCRegister Reg) {
    return !R.isRegisterForbidden(NewOpc, Reg) &&
           !R.isRegisterForbidden(NewOpc, TRI->getSubReg(Reg, AArch64::sub_32));
  });
}

bool Fixer::materialize(MachineBasicBlock::iterator Pos, const DebugLoc &DL,
                        MCRegister Reg, uint64_t Value,
                        MachineInstr::MIFlag Flags, InstrList &Out) {
  bool Is64 = AArch64::GPR64allRegClass.contains(Reg);
  unsigned BitSize = Is64 ? 64 : 32;
  if (!Is64)
    Value &= 0xffffffffULL;
  MCRegister ZR = Is64 ? AArch64::XZR : AArch64::WZR;
  unsigned MOVZ = Is64 ? AArch64::MOVZXi : AArch64::MOVZWi;
  unsigned MOVN = Is64 ? AArch64::MOVNXi : AArch64::MOVNWi;
  unsigned MOVK = Is64 ? AArch64::MOVKXi : AArch64::MOVKWi;
  unsigned ORRri = Is64 ? AArch64::ORRXri : AArch64::ORRWri;
  unsigned NumChunks = BitSize / 16;
  auto Chunk = [&](uint64_t V, unsigned I) { return (V >> (I * 16)) & 0xffff; };

  auto Emit = [&](unsigned Opc) {
    return BuildMI(MBB, Pos, DL, TII->get(Opc)).setMIFlag(Flags);
  };

  // Each strategy emits a sequence before Pos.
  SmallVector<std::function<bool()>, 4> Strategies;

  // 1. The sequence normally used to materialize the value.
  Strategies.push_back([&]() {
    SmallVector<AArch64_IMM::ImmInsnModel, 4> Insn;
    AArch64_IMM::expandMOVImm(Value, BitSize, Insn);
    for (const AArch64_IMM::ImmInsnModel &I : Insn) {
      switch (I.Opcode) {
      case AArch64::ORRWri:
      case AArch64::ORRXri:
      case AArch64::ANDXri:
      case AArch64::EORXri:
        Emit(I.Opcode)
            .addReg(Reg, RegState::Define)
            .addReg(*I.Op1 == 0 ? ZR : Reg)
            .addImm(*I.Op2);
        break;
      case AArch64::EONXrs:
      case AArch64::EORXrs:
      case AArch64::ORRWrs:
      case AArch64::ORRXrs:
        Emit(I.Opcode)
            .addReg(Reg, RegState::Define)
            .addReg(Reg)
            .addReg(Reg)
            .addImm(*I.Op2);
        break;
      case AArch64::MOVNWi:
      case AArch64::MOVNXi:
      case AArch64::MOVZWi:
      case AArch64::MOVZXi:
        Emit(I.Opcode)
            .addReg(Reg, RegState::Define)
            .addImm(*I.Op1)
            .addImm(*I.Op2);
        break;
      case AArch64::MOVKWi:
      case AArch64::MOVKXi:
        Emit(I.Opcode)
            .addReg(Reg, RegState::Define)
            .addReg(Reg)
            .addImm(*I.Op1)
            .addImm(*I.Op2);
        break;
      default:
        return false;
      }
    }
    return true;
  });

  // 2. A single orr with a logical immediate.
  Strategies.push_back([&]() {
    if (!AArch64_AM::isLogicalImmediate(Value, BitSize))
      return false;
    Emit(ORRri)
        .addReg(Reg, RegState::Define)
        .addReg(ZR)
        .addImm(AArch64_AM::encodeLogicalImmediate(Value, BitSize));
    return true;
  });

  // 3./4. movz (or movn) of one chunk, then movk of every other chunk that
  // differs from the background (0 for movz, 0xffff for movn).
  for (bool Inverted : {false, true}) {
    Strategies.push_back([&, Inverted]() {
      uint64_t Background = Inverted ? 0xffff : 0;
      unsigned First = 0;
      for (unsigned I = 0; I != NumChunks; ++I)
        if (Chunk(Value, I) != Background) {
          First = I;
          break;
        }
      uint64_t FirstChunk = Chunk(Value, First);
      Emit(Inverted ? MOVN : MOVZ)
          .addReg(Reg, RegState::Define)
          .addImm(Inverted ? (~FirstChunk & 0xffff) : FirstChunk)
          .addImm(First * 16);
      for (unsigned I = First + 1; I != NumChunks; ++I)
        if (Chunk(Value, I) != Background)
          Emit(MOVK)
              .addReg(Reg, RegState::Define)
              .addReg(Reg)
              .addImm(Chunk(Value, I))
              .addImm(I * 16);
      return true;
    });
  }

  // 5./6. As above, but always set every chunk explicitly with movk. This
  // allows avoiding a particular movz/movn immediate (e.g. 0).
  for (bool Inverted : {false, true}) {
    Strategies.push_back([&, Inverted]() {
      // Pick a starting chunk value that is allowed, and fix everything up
      // with movk.
      Emit(Inverted ? MOVN : MOVZ)
          .addReg(Reg, RegState::Define)
          .addImm(Inverted ? 0 : 0xffff)
          .addImm(0);
      for (unsigned I = 0; I != NumChunks; ++I)
        Emit(MOVK)
            .addReg(Reg, RegState::Define)
            .addReg(Reg)
            .addImm(Chunk(Value, I))
            .addImm(I * 16);
      return true;
    });
  }

  for (auto &Strategy : Strategies) {
    InstrList Seq;
    bool Built = false;
    collectInserted(MBB, Pos, Seq, [&]() { Built = Strategy(); });
    if (Built && !Seq.empty() && allAllowed(Seq)) {
      Out.append(Seq.begin(), Seq.end());
      return true;
    }
    eraseAll(Seq);
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Forbidden registers
//===----------------------------------------------------------------------===//

bool Fixer::fixForbiddenRegisters(MachineInstr &MI, InstrList &NewInstrs) {
  unsigned Opc = MI.getOpcode();
  const DebugLoc &DL = MI.getDebugLoc();
  MachineInstr::MIFlag Flags = static_cast<MachineInstr::MIFlag>(
      MI.getFlags() & (MachineInstr::FrameSetup | MachineInstr::FrameDestroy));

  struct Subst {
    MCRegister Bad;
    MCRegister Scratch;
    bool Reads = false;
    bool Writes = false;
    SmallVector<unsigned, 2> OpIdxs;
  };
  SmallVector<Subst, 2> Substs;

  for (auto [Idx, MO] : enumerate(MI.operands())) {
    if (!MO.isReg() || MO.isImplicit() || !MO.getReg())
      continue;
    MCRegister Reg = MO.getReg().asMCReg();
    if (!R.isRegisterForbidden(Opc, Reg))
      continue;
    auto It = find_if(Substs, [&](const Subst &S) { return S.Bad == Reg; });
    if (It == Substs.end()) {
      Substs.push_back({Reg, MCRegister(), false, false, {}});
      It = std::prev(Substs.end());
    }
    It->OpIdxs.push_back(Idx);
    if (MO.readsReg())
      It->Reads = true;
    if (MO.isDef() && !MO.isDead())
      It->Writes = true;
  }
  if (Substs.empty())
    return false;

  SmallVector<MCRegister, 4> Chosen;
  for (Subst &S : Substs) {
    // A value written to a forbidden register can only be copied back after
    // the instruction if there is an "after".
    if (S.Writes && !isZeroReg(S.Bad) && (MI.isTerminator() || MI.isCall()))
      return false;
    const TargetRegisterClass *RC =
        MI.getRegClassConstraint(S.OpIdxs.front(), TII, TRI);
    if (!RC)
      return false;
    S.Scratch = findScratch(MI, *RC, Chosen, [&](MCRegister Reg) {
      if (R.isRegisterForbidden(Opc, Reg))
        return false;
      return all_of(S.OpIdxs, [&](unsigned Idx) {
        const TargetRegisterClass *OpRC =
            MI.getRegClassConstraint(Idx, TII, TRI);
        return OpRC && OpRC->contains(Reg);
      });
    });
    if (!S.Scratch)
      return false;
    Chosen.push_back(S.Scratch);
  }

  // Build: copies in, the rewritten instruction, copies out.
  InstrList Helpers;
  collectInserted(MBB, MI.getIterator(), Helpers, [&]() {
    for (const Subst &S : Substs)
      if (S.Reads)
        TII->copyPhysReg(MBB, MI.getIterator(), DL, S.Scratch, S.Bad,
                         /*KillSrc=*/false);
  });
  expandCopyPseudos(Helpers);
  for (MachineInstr *I : Helpers)
    I->setFlag(Flags);

  MachineInstr *NewMI = MF.CloneMachineInstr(&MI);
  MBB.insert(MI.getIterator(), NewMI);
  for (const Subst &S : Substs) {
    for (unsigned Idx : S.OpIdxs) {
      MachineOperand &MO = NewMI->getOperand(Idx);
      MO.setReg(S.Scratch);
      MO.setIsRenamable(false);
      if (MO.isUse())
        MO.setIsKill(false);
    }
  }

  InstrList After;
  collectInserted(MBB, MI.getIterator(), After, [&]() {
    for (const Subst &S : Substs)
      if (S.Writes && !isZeroReg(S.Bad))
        TII->copyPhysReg(MBB, MI.getIterator(), DL, S.Bad, S.Scratch,
                         /*KillSrc=*/true);
  });
  expandCopyPseudos(After);
  for (MachineInstr *I : After)
    I->setFlag(Flags);

  InstrList AllHelpers(Helpers);
  AllHelpers.append(After.begin(), After.end());
  if (!allAllowed(AllHelpers) ||
      !isFreeOf(*NewMI,
                AArch64InstrRestrictions::Violation::ForbiddenRegister)) {
    eraseAll(AllHelpers);
    NewMI->eraseFromParent();
    return false;
  }

  NewInstrs.append(Helpers.begin(), Helpers.end());
  NewInstrs.push_back(NewMI);
  NewInstrs.append(After.begin(), After.end());
  MI.eraseFromParent();
  ++NumRegRewrites;
  return true;
}

//===----------------------------------------------------------------------===//
// Immediate forms
//===----------------------------------------------------------------------===//

bool Fixer::fixImmediateForm(MachineInstr &MI, InstrList &NewInstrs,
                             AArch64InstrRestrictions::Violation::KindTy Kind) {
  switch (MI.getOpcode()) {
  case AArch64::ADDWri:
  case AArch64::ADDXri:
  case AArch64::ADDSWri:
  case AArch64::ADDSXri:
  case AArch64::SUBWri:
  case AArch64::SUBXri:
  case AArch64::SUBSWri:
  case AArch64::SUBSXri:
    return fixAddSubImm(MI, NewInstrs, Kind);
  case AArch64::ANDWri:
  case AArch64::ANDXri:
  case AArch64::ORRWri:
  case AArch64::ORRXri:
  case AArch64::EORWri:
  case AArch64::EORXri:
  case AArch64::ANDSWri:
  case AArch64::ANDSXri:
    return fixLogicalImm(MI, NewInstrs, Kind);
  case AArch64::MOVZWi:
  case AArch64::MOVZXi:
  case AArch64::MOVNWi:
  case AArch64::MOVNXi:
    return fixMovWide(MI, NewInstrs, Kind);
  case AArch64::MOVKWi:
  case AArch64::MOVKXi:
    return fixMovK(MI, NewInstrs, Kind);
  default:
    return fixLoadStoreImm(MI, NewInstrs, Kind) ||
           fixWriteBackImm(MI, NewInstrs, Kind);
  }
}

static MachineInstr::MIFlag frameFlags(const MachineInstr &MI) {
  return static_cast<MachineInstr::MIFlag>(
      MI.getFlags() & (MachineInstr::FrameSetup | MachineInstr::FrameDestroy));
}

/// Commit or roll back a rewrite: \p Helpers must be fully allowed and \p Main
/// free of violations of \p Kind.
static bool finishRewrite(const AArch64InstrRestrictions &R, MachineInstr &MI,
                          InstrList &Seq, ArrayRef<MachineInstr *> Main,
                          AArch64InstrRestrictions::Violation::KindTy Kind,
                          InstrList &NewInstrs) {
  bool OK = true;
  for (MachineInstr *I : Seq) {
    if (is_contained(Main, I)) {
      SmallVector<AArch64InstrRestrictions::Violation, 2> Vs;
      R.check(*I, &Vs);
      if (any_of(Vs, [&](const AArch64InstrRestrictions::Violation &V) {
            return V.Kind == Kind;
          }))
        OK = false;
    } else if (!R.check(*I)) {
      OK = false;
    }
  }
  if (!OK) {
    for (MachineInstr *I : Seq)
      I->eraseFromParent();
    return false;
  }
  NewInstrs.append(Seq.begin(), Seq.end());
  MI.eraseFromParent();
  return true;
}

bool Fixer::fixAddSubImm(MachineInstr &MI, InstrList &NewInstrs,
                         AArch64InstrRestrictions::Violation::KindTy Kind) {
  unsigned Opc = MI.getOpcode();
  const MachineOperand &Dst = MI.getOperand(0);
  const MachineOperand &Src = MI.getOperand(1);
  if (!MI.getOperand(2).isImm() || !MI.getOperand(3).isImm())
    return false;
  bool Is64 = Opc == AArch64::ADDXri || Opc == AArch64::ADDSXri ||
              Opc == AArch64::SUBXri || Opc == AArch64::SUBSXri;
  uint64_t Value = static_cast<uint64_t>(MI.getOperand(2).getImm())
                   << AArch64_AM::getShiftValue(MI.getOperand(3).getImm());

  bool UsesSP = isSPReg(Dst.getReg()) || isSPReg(Src.getReg());
  unsigned NewOpc;
  // clang-format off
  switch (Opc) {
  case AArch64::ADDWri:  NewOpc = UsesSP ? AArch64::ADDWrx    : AArch64::ADDWrs;  break;
  case AArch64::ADDXri:  NewOpc = UsesSP ? AArch64::ADDXrx64  : AArch64::ADDXrs;  break;
  case AArch64::ADDSWri: NewOpc = UsesSP ? AArch64::ADDSWrx   : AArch64::ADDSWrs; break;
  case AArch64::ADDSXri: NewOpc = UsesSP ? AArch64::ADDSXrx64 : AArch64::ADDSXrs; break;
  case AArch64::SUBWri:  NewOpc = UsesSP ? AArch64::SUBWrx    : AArch64::SUBWrs;  break;
  case AArch64::SUBXri:  NewOpc = UsesSP ? AArch64::SUBXrx64  : AArch64::SUBXrs;  break;
  case AArch64::SUBSWri: NewOpc = UsesSP ? AArch64::SUBSWrx   : AArch64::SUBSWrs; break;
  case AArch64::SUBSXri: NewOpc = UsesSP ? AArch64::SUBSXrx64 : AArch64::SUBSXrs; break;
  default: llvm_unreachable("unexpected opcode");
  }
  // clang-format on

  MCRegister Tmp = findGPRScratch(MI, NewOpc, Dst.getReg().asMCReg());
  if (!Tmp)
    return false;
  MCRegister TmpOp = Is64 ? Tmp : TRI->getSubReg(Tmp, AArch64::sub_32);

  InstrList Seq;
  const DebugLoc &DL = MI.getDebugLoc();
  if (!materialize(MI.getIterator(), DL, TmpOp, Value, frameFlags(MI), Seq))
    return false;
  unsigned ShiftOrExtend =
      UsesSP ? AArch64_AM::getArithExtendImm(
                   Is64 ? AArch64_AM::UXTX : AArch64_AM::UXTW, 0)
             : AArch64_AM::getShifterImm(AArch64_AM::LSL, 0);
  MachineInstr *NewMI =
      BuildMI(MBB, MI.getIterator(), DL, TII->get(NewOpc))
          .addReg(Dst.getReg(),
                  RegState::Define | getDeadRegState(Dst.isDead()))
          .addReg(Src.getReg(), getUndefRegState(Src.isUndef()))
          .addReg(TmpOp, RegState::Kill)
          .addImm(ShiftOrExtend)
          .setMIFlags(MI.getFlags())
          .copyImplicitOps(MI);
  Seq.push_back(NewMI);
  if (!finishRewrite(R, MI, Seq, {NewMI}, Kind, NewInstrs))
    return false;
  ++NumImmRewrites;
  return true;
}

bool Fixer::fixLogicalImm(MachineInstr &MI, InstrList &NewInstrs,
                          AArch64InstrRestrictions::Violation::KindTy Kind) {
  unsigned Opc = MI.getOpcode();
  const MachineOperand &Dst = MI.getOperand(0);
  const MachineOperand &Src = MI.getOperand(1);
  if (!MI.getOperand(2).isImm())
    return false;
  bool Is64 = Opc == AArch64::ANDXri || Opc == AArch64::ORRXri ||
              Opc == AArch64::EORXri || Opc == AArch64::ANDSXri;
  uint64_t Value = AArch64_AM::decodeLogicalImmediate(MI.getOperand(2).getImm(),
                                                      Is64 ? 64 : 32);
  const DebugLoc &DL = MI.getDebugLoc();

  // "orr Rd, zr, #imm" is "mov Rd, #imm": materialize directly into Rd.
  if ((Opc == AArch64::ORRXri || Opc == AArch64::ORRWri) &&
      isZeroReg(Src.getReg()) && !isSPReg(Dst.getReg()) &&
      !isZeroReg(Dst.getReg())) {
    InstrList Seq;
    if (materialize(MI.getIterator(), DL, Dst.getReg().asMCReg(), Value,
                    frameFlags(MI), Seq)) {
      // Materialization only emits fully allowed instructions.
      NewInstrs.append(Seq.begin(), Seq.end());
      MI.eraseFromParent();
      ++NumImmRewrites;
      return true;
    }
  }

  unsigned NewOpc;
  // clang-format off
  switch (Opc) {
  case AArch64::ANDWri:  NewOpc = AArch64::ANDWrs;  break;
  case AArch64::ANDXri:  NewOpc = AArch64::ANDXrs;  break;
  case AArch64::ORRWri:  NewOpc = AArch64::ORRWrs;  break;
  case AArch64::ORRXri:  NewOpc = AArch64::ORRXrs;  break;
  case AArch64::EORWri:  NewOpc = AArch64::EORWrs;  break;
  case AArch64::EORXri:  NewOpc = AArch64::EORXrs;  break;
  case AArch64::ANDSWri: NewOpc = AArch64::ANDSWrs; break;
  case AArch64::ANDSXri: NewOpc = AArch64::ANDSXrs; break;
  default: llvm_unreachable("unexpected opcode");
  }
  // clang-format on

  // The register forms cannot write SP; compute into the scratch register and
  // copy it to SP afterwards.
  bool DstIsSP = isSPReg(Dst.getReg());
  MCRegister Tmp = findGPRScratch(
      MI, NewOpc, DstIsSP ? MCRegister() : Dst.getReg().asMCReg());
  if (!Tmp)
    return false;
  MCRegister TmpOp = Is64 ? Tmp : TRI->getSubReg(Tmp, AArch64::sub_32);

  InstrList Seq;
  if (!materialize(MI.getIterator(), DL, TmpOp, Value, frameFlags(MI), Seq))
    return false;
  MachineInstr *NewMI =
      BuildMI(MBB, MI.getIterator(), DL, TII->get(NewOpc))
          .addReg(DstIsSP ? Register(TmpOp) : Dst.getReg(),
                  RegState::Define | getDeadRegState(!DstIsSP && Dst.isDead()))
          .addReg(Src.getReg(), getUndefRegState(Src.isUndef()))
          .addReg(TmpOp, DstIsSP ? RegState::NoFlags : RegState::Kill)
          .addImm(AArch64_AM::getShifterImm(AArch64_AM::LSL, 0))
          .setMIFlags(MI.getFlags())
          .copyImplicitOps(MI);
  Seq.push_back(NewMI);
  if (DstIsSP)
    Seq.push_back(BuildMI(MBB, MI.getIterator(), DL,
                          TII->get(Is64 ? AArch64::ADDXri : AArch64::ADDWri))
                      .addReg(Dst.getReg(), RegState::Define)
                      .addReg(TmpOp, RegState::Kill)
                      .addImm(0)
                      .addImm(0)
                      .setMIFlag(frameFlags(MI)));
  if (!finishRewrite(R, MI, Seq, {NewMI}, Kind, NewInstrs))
    return false;
  ++NumImmRewrites;
  return true;
}

bool Fixer::fixMovWide(MachineInstr &MI, InstrList &NewInstrs,
                       AArch64InstrRestrictions::Violation::KindTy Kind) {
  unsigned Opc = MI.getOpcode();
  MCRegister Dst = MI.getOperand(0).getReg().asMCReg();
  if (!MI.getOperand(1).isImm() || !MI.getOperand(2).isImm() || isZeroReg(Dst))
    return false;
  bool Is64 = Opc == AArch64::MOVZXi || Opc == AArch64::MOVNXi;
  uint64_t Value = static_cast<uint64_t>(MI.getOperand(1).getImm())
                   << MI.getOperand(2).getImm();
  if (Opc == AArch64::MOVNXi || Opc == AArch64::MOVNWi)
    Value = ~Value;
  if (!Is64)
    Value &= 0xffffffffULL;

  InstrList Seq;
  if (!materialize(MI.getIterator(), MI.getDebugLoc(), Dst, Value,
                   frameFlags(MI), Seq))
    return false;
  // Keep any implicit operands (e.g. an implicit-def of the super-register).
  for (const MachineOperand &MO : MI.implicit_operands())
    Seq.back()->addOperand(MF, MO);
  (void)Kind;
  NewInstrs.append(Seq.begin(), Seq.end());
  MI.eraseFromParent();
  ++NumImmRewrites;
  return true;
}

bool Fixer::fixMovK(MachineInstr &MI, InstrList &NewInstrs,
                    AArch64InstrRestrictions::Violation::KindTy Kind) {
  unsigned Opc = MI.getOpcode();
  MCRegister Dst = MI.getOperand(0).getReg().asMCReg();
  if (!MI.getOperand(2).isImm() || !MI.getOperand(3).isImm() || isZeroReg(Dst))
    return false;
  bool Is64 = Opc == AArch64::MOVKXi;
  unsigned BitSize = Is64 ? 64 : 32;
  unsigned Shift = MI.getOperand(3).getImm();
  uint64_t Chunk = static_cast<uint64_t>(MI.getOperand(2).getImm()) << Shift;
  uint64_t Mask = ~(0xffffULL << Shift);
  if (!Is64)
    Mask &= 0xffffffffULL;
  const DebugLoc &DL = MI.getDebugLoc();

  // Dst = (Dst & ~(0xffff << Shift)) | (Imm << Shift)
  InstrList Seq;
  MCRegister Tmp;
  if (Chunk != 0) {
    Tmp = findGPRScratch(MI, Is64 ? AArch64::ORRXrs : AArch64::ORRWrs,
                         MCRegister());
    if (!Tmp)
      return false;
    if (!Is64)
      Tmp = TRI->getSubReg(Tmp, AArch64::sub_32);
    if (!materialize(MI.getIterator(), DL, Tmp, Chunk, frameFlags(MI), Seq))
      return false;
  }
  Seq.push_back(BuildMI(MBB, MI.getIterator(), DL,
                        TII->get(Is64 ? AArch64::ANDXri : AArch64::ANDWri))
                    .addReg(Dst, RegState::Define)
                    .addReg(Dst)
                    .addImm(AArch64_AM::encodeLogicalImmediate(Mask, BitSize))
                    .setMIFlags(MI.getFlags()));
  if (Chunk != 0)
    Seq.push_back(BuildMI(MBB, MI.getIterator(), DL,
                          TII->get(Is64 ? AArch64::ORRXrs : AArch64::ORRWrs))
                      .addReg(Dst, RegState::Define)
                      .addReg(Dst)
                      .addReg(Tmp, RegState::Kill)
                      .addImm(0)
                      .setMIFlags(MI.getFlags()));
  for (const MachineOperand &MO : MI.implicit_operands())
    Seq.back()->addOperand(MF, MO);
  // All the instructions are helpers here: none may violate anything.
  if (!finishRewrite(R, MI, Seq, {}, Kind, NewInstrs))
    return false;
  ++NumImmRewrites;
  return true;
}

/// Returns the register offset ([Xn, Xm]) form of a load/store with an
/// unsigned scaled or signed unscaled immediate offset, or 0.
static unsigned getRegOffsetOpcode(unsigned Opc) {
  switch (Opc) {
  default:
    return 0;
#define LDST(BASE)                                                             \
  case AArch64::BASE##ui:                                                      \
    return AArch64::BASE##roX;
#define LDST_UNSCALED(UNSCALED, BASE)                                          \
  case AArch64::UNSCALED##i:                                                   \
    return AArch64::BASE##roX;
    LDST(LDRB)
    LDST(LDRH)
    LDST(LDRS)
    LDST(LDRD)
    LDST(LDRQ)
    LDST(LDRW)
    LDST(LDRX)
    LDST(LDRBB)
    LDST(LDRHH)
    LDST(LDRSBW)
    LDST(LDRSBX)
    LDST(LDRSHW)
    LDST(LDRSHX)
    LDST(LDRSW)
    LDST(STRB)
    LDST(STRH)
    LDST(STRS)
    LDST(STRD)
    LDST(STRQ)
    LDST(STRW)
    LDST(STRX)
    LDST(STRBB)
    LDST(STRHH)
    LDST(PRFM)
    LDST_UNSCALED(LDURB, LDRB)
    LDST_UNSCALED(LDURH, LDRH)
    LDST_UNSCALED(LDURS, LDRS)
    LDST_UNSCALED(LDURD, LDRD)
    LDST_UNSCALED(LDURQ, LDRQ)
    LDST_UNSCALED(LDURW, LDRW)
    LDST_UNSCALED(LDURX, LDRX)
    LDST_UNSCALED(LDURBB, LDRBB)
    LDST_UNSCALED(LDURHH, LDRHH)
    LDST_UNSCALED(LDURSBW, LDRSBW)
    LDST_UNSCALED(LDURSBX, LDRSBX)
    LDST_UNSCALED(LDURSHW, LDRSHW)
    LDST_UNSCALED(LDURSHX, LDRSHX)
    LDST_UNSCALED(LDURSW, LDRSW)
    LDST_UNSCALED(STURB, STRB)
    LDST_UNSCALED(STURH, STRH)
    LDST_UNSCALED(STURS, STRS)
    LDST_UNSCALED(STURD, STRD)
    LDST_UNSCALED(STURQ, STRQ)
    LDST_UNSCALED(STURW, STRW)
    LDST_UNSCALED(STURX, STRX)
    LDST_UNSCALED(STURBB, STRBB)
    LDST_UNSCALED(STURHH, STRHH)
    LDST_UNSCALED(PRFUM, PRFM)
#undef LDST
#undef LDST_UNSCALED
  }
}

bool Fixer::fixLoadStoreImm(MachineInstr &MI, InstrList &NewInstrs,
                            AArch64InstrRestrictions::Violation::KindTy Kind) {
  unsigned Opc = MI.getOpcode();
  unsigned NewOpc = getRegOffsetOpcode(Opc);
  if (!NewOpc || MI.getNumExplicitOperands() != 3 ||
      !MI.getOperand(2).isImm() || !MI.getOperand(1).isReg())
    return false;
  // Rt (or prfop), Rn, imm
  const MachineOperand &Rt = MI.getOperand(0);
  const MachineOperand &Rn = MI.getOperand(1);
  TypeSize Scale = TypeSize::getFixed(0), Width = TypeSize::getFixed(0);
  int64_t MinOffset, MaxOffset;
  if (!AArch64InstrInfo::getMemOpInfo(Opc, Scale, Width, MinOffset,
                                      MaxOffset) ||
      Scale.isScalable())
    return false;
  int64_t Offset =
      MI.getOperand(2).getImm() * static_cast<int64_t>(Scale.getFixedValue());

  // A load's destination may hold the offset if it is a GPR that is not also
  // the base register.
  MCRegister Reuse;
  if (MI.mayLoad() && !MI.mayStore() && Rt.isReg() && Rt.isDef())
    Reuse = Rt.getReg().asMCReg();
  MCRegister Tmp = findGPRScratch(MI, NewOpc, Reuse);
  if (!Tmp)
    return false;

  InstrList Seq;
  const DebugLoc &DL = MI.getDebugLoc();
  if (!materialize(MI.getIterator(), DL, Tmp, static_cast<uint64_t>(Offset),
                   frameFlags(MI), Seq))
    return false;
  MachineInstrBuilder MIB =
      BuildMI(MBB, MI.getIterator(), DL, TII->get(NewOpc));
  MIB.add(Rt).add(Rn).addReg(Tmp, RegState::Kill).addImm(0).addImm(0);
  MIB.setMIFlags(MI.getFlags()).cloneMemRefs(MI).copyImplicitOps(MI);
  MachineInstr *NewMI = MIB;
  Seq.push_back(NewMI);
  if (!finishRewrite(R, MI, Seq, {NewMI}, Kind, NewInstrs))
    return false;
  ++NumImmRewrites;
  return true;
}

/// Returns the unsigned offset form of a pre/post-indexed load/store, or 0.
static unsigned getWriteBackBaseOpcode(unsigned Opc, bool &IsPre) {
  switch (Opc) {
  default:
    return 0;
#define WB(BASE)                                                               \
  case AArch64::BASE##pre:                                                     \
    IsPre = true;                                                              \
    return AArch64::BASE##ui;                                                  \
  case AArch64::BASE##post:                                                    \
    IsPre = false;                                                             \
    return AArch64::BASE##ui;
    WB(LDRB)
    WB(LDRH)
    WB(LDRS)
    WB(LDRD)
    WB(LDRQ)
    WB(LDRW)
    WB(LDRX)
    WB(LDRBB)
    WB(LDRHH)
    WB(LDRSBW)
    WB(LDRSBX)
    WB(LDRSHW)
    WB(LDRSHX)
    WB(LDRSW)
    WB(STRB)
    WB(STRH)
    WB(STRS)
    WB(STRD)
    WB(STRQ)
    WB(STRW)
    WB(STRX)
    WB(STRBB)
    WB(STRHH)
#undef WB
  }
}

bool Fixer::fixWriteBackImm(MachineInstr &MI, InstrList &NewInstrs,
                            AArch64InstrRestrictions::Violation::KindTy Kind) {
  bool IsPre;
  unsigned NewOpc = getWriteBackBaseOpcode(MI.getOpcode(), IsPre);
  // wback, Rt, Rn, offset
  if (!NewOpc || MI.getNumExplicitOperands() != 4 || !MI.getOperand(3).isImm())
    return false;
  const MachineOperand &Rt = MI.getOperand(1);
  MCRegister Rn = MI.getOperand(2).getReg().asMCReg();
  int64_t Offset = MI.getOperand(3).getImm();
  bool BaseIsSP = isSPReg(Rn);
  unsigned AddOpc = BaseIsSP ? AArch64::ADDXrx64 : AArch64::ADDXrs;
  const DebugLoc &DL = MI.getDebugLoc();

  // pre:  Rn = Rn + Offset; access [Rn]
  // post: access [Rn]; Rn = Rn + Offset
  MCRegister Tmp = findGPRScratch(MI, AddOpc, MCRegister());
  if (!Tmp)
    return false;
  InstrList Seq;
  if (!materialize(MI.getIterator(), DL, Tmp, static_cast<uint64_t>(Offset),
                   frameFlags(MI), Seq))
    return false;
  auto EmitAdd = [&]() -> MachineInstr * {
    return BuildMI(MBB, MI.getIterator(), DL, TII->get(AddOpc))
        .addReg(Rn, RegState::Define)
        .addReg(Rn)
        .addReg(Tmp, RegState::Kill)
        .addImm(BaseIsSP ? AArch64_AM::getArithExtendImm(AArch64_AM::UXTX, 0)
                         : AArch64_AM::getShifterImm(AArch64_AM::LSL, 0))
        .setMIFlags(MI.getFlags());
  };
  if (IsPre)
    Seq.push_back(EmitAdd());
  MachineInstr *Access = BuildMI(MBB, MI.getIterator(), DL, TII->get(NewOpc))
                             .add(Rt)
                             .addReg(Rn)
                             .addImm(0)
                             .setMIFlags(MI.getFlags())
                             .cloneMemRefs(MI);
  Seq.push_back(Access);
  if (!IsPre)
    Seq.push_back(EmitAdd());
  for (const MachineOperand &MO : MI.implicit_operands())
    Seq.back()->addOperand(MF, MO);
  if (!finishRewrite(R, MI, Seq, {Access}, Kind, NewInstrs))
    return false;
  ++NumImmRewrites;
  return true;
}

//===----------------------------------------------------------------------===//
// Load/store pairs
//===----------------------------------------------------------------------===//

namespace {
struct PairInfo {
  unsigned PairOffset, PairPre, PairPost;
  unsigned Scaled, Unscaled, Pre, Post;
  int Scale;
};
} // end anonymous namespace

static const PairInfo *getPairInfo(unsigned Opc) {
  static const PairInfo Table[] = {
      {AArch64::LDPWi, AArch64::LDPWpre, AArch64::LDPWpost, AArch64::LDRWui,
       AArch64::LDURWi, AArch64::LDRWpre, AArch64::LDRWpost, 4},
      {AArch64::LDPXi, AArch64::LDPXpre, AArch64::LDPXpost, AArch64::LDRXui,
       AArch64::LDURXi, AArch64::LDRXpre, AArch64::LDRXpost, 8},
      {AArch64::LDPSi, AArch64::LDPSpre, AArch64::LDPSpost, AArch64::LDRSui,
       AArch64::LDURSi, AArch64::LDRSpre, AArch64::LDRSpost, 4},
      {AArch64::LDPDi, AArch64::LDPDpre, AArch64::LDPDpost, AArch64::LDRDui,
       AArch64::LDURDi, AArch64::LDRDpre, AArch64::LDRDpost, 8},
      {AArch64::LDPQi, AArch64::LDPQpre, AArch64::LDPQpost, AArch64::LDRQui,
       AArch64::LDURQi, AArch64::LDRQpre, AArch64::LDRQpost, 16},
      {AArch64::LDPSWi, AArch64::LDPSWpre, AArch64::LDPSWpost, AArch64::LDRSWui,
       AArch64::LDURSWi, AArch64::LDRSWpre, AArch64::LDRSWpost, 4},
      {AArch64::STPWi, AArch64::STPWpre, AArch64::STPWpost, AArch64::STRWui,
       AArch64::STURWi, AArch64::STRWpre, AArch64::STRWpost, 4},
      {AArch64::STPXi, AArch64::STPXpre, AArch64::STPXpost, AArch64::STRXui,
       AArch64::STURXi, AArch64::STRXpre, AArch64::STRXpost, 8},
      {AArch64::STPSi, AArch64::STPSpre, AArch64::STPSpost, AArch64::STRSui,
       AArch64::STURSi, AArch64::STRSpre, AArch64::STRSpost, 4},
      {AArch64::STPDi, AArch64::STPDpre, AArch64::STPDpost, AArch64::STRDui,
       AArch64::STURDi, AArch64::STRDpre, AArch64::STRDpost, 8},
      {AArch64::STPQi, AArch64::STPQpre, AArch64::STPQpost, AArch64::STRQui,
       AArch64::STURQi, AArch64::STRQpre, AArch64::STRQpost, 16},
      // Non-temporal pairs have no writeback forms; a non-temporal hint is
      // only a hint, so plain single loads/stores are equivalent.
      {AArch64::LDNPWi, 0, 0, AArch64::LDRWui, AArch64::LDURWi, 0, 0, 4},
      {AArch64::LDNPXi, 0, 0, AArch64::LDRXui, AArch64::LDURXi, 0, 0, 8},
      {AArch64::LDNPSi, 0, 0, AArch64::LDRSui, AArch64::LDURSi, 0, 0, 4},
      {AArch64::LDNPDi, 0, 0, AArch64::LDRDui, AArch64::LDURDi, 0, 0, 8},
      {AArch64::LDNPQi, 0, 0, AArch64::LDRQui, AArch64::LDURQi, 0, 0, 16},
      {AArch64::STNPWi, 0, 0, AArch64::STRWui, AArch64::STURWi, 0, 0, 4},
      {AArch64::STNPXi, 0, 0, AArch64::STRXui, AArch64::STURXi, 0, 0, 8},
      {AArch64::STNPSi, 0, 0, AArch64::STRSui, AArch64::STURSi, 0, 0, 4},
      {AArch64::STNPDi, 0, 0, AArch64::STRDui, AArch64::STURDi, 0, 0, 8},
      {AArch64::STNPQi, 0, 0, AArch64::STRQui, AArch64::STURQi, 0, 0, 16},
  };
  for (const PairInfo &P : Table)
    if (Opc == P.PairOffset || (P.PairPre && Opc == P.PairPre) ||
        (P.PairPost && Opc == P.PairPost))
      return &P;
  return nullptr;
}

bool Fixer::splitPair(MachineInstr &MI, InstrList &NewInstrs,
                      AArch64InstrRestrictions::Violation::KindTy Kind) {
  unsigned Opc = MI.getOpcode();
  const PairInfo *P = getPairInfo(Opc);
  if (!P)
    return false;
  bool IsLoad = MI.mayLoad();
  bool IsPre = Opc == P->PairPre, IsPost = Opc == P->PairPost;
  bool WriteBack = IsPre || IsPost;
  unsigned Base = WriteBack ? 1 : 0;
  const MachineOperand &Rt = MI.getOperand(Base);
  const MachineOperand &Rt2 = MI.getOperand(Base + 1);
  const MachineOperand &Rn = MI.getOperand(Base + 2);
  if (!MI.getOperand(Base + 3).isImm())
    return false;
  int64_t Offset = MI.getOperand(Base + 3).getImm() * P->Scale;
  const DebugLoc &DL = MI.getDebugLoc();
  auto Pos = MI.getIterator();

  // Emit a single load/store of Reg at [Rn, #ByteOffset].
  auto EmitSingle = [&](const MachineOperand &Reg,
                        int64_t ByteOffset) -> MachineInstr * {
    unsigned NewOpc;
    int64_t Imm;
    if (ByteOffset >= 0 && ByteOffset % P->Scale == 0 &&
        ByteOffset / P->Scale <= 4095) {
      NewOpc = P->Scaled;
      Imm = ByteOffset / P->Scale;
    } else if (ByteOffset >= -256 && ByteOffset <= 255) {
      NewOpc = P->Unscaled;
      Imm = ByteOffset;
    } else {
      return nullptr;
    }
    return BuildMI(MBB, Pos, DL, TII->get(NewOpc))
        .add(Reg)
        .addReg(Rn.getReg())
        .addImm(Imm)
        .setMIFlags(MI.getFlags())
        .cloneMemRefs(MI);
  };
  // Emit a single pre/post-indexed load/store of Reg.
  auto EmitWriteBack = [&](unsigned NewOpc,
                           const MachineOperand &Reg) -> MachineInstr * {
    if (Offset < -256 || Offset > 255)
      return nullptr;
    return BuildMI(MBB, Pos, DL, TII->get(NewOpc))
        .add(MI.getOperand(0)) // wback
        .add(Reg)
        .addReg(Rn.getReg())
        .addImm(Offset)
        .setMIFlags(MI.getFlags())
        .cloneMemRefs(MI);
  };

  InstrList Seq;
  bool OK = true;
  auto Add = [&](MachineInstr *I) {
    if (I)
      Seq.push_back(I);
    else
      OK = false;
  };
  // Rn += Offset with an add/sub (immediate), for offsets that do not fit a
  // single pre/post-indexed instruction.
  auto EmitBaseUpdate = [&]() -> MachineInstr * {
    uint64_t Abs = Offset < 0 ? -static_cast<uint64_t>(Offset) : Offset;
    if (Abs > 4095)
      return nullptr;
    return BuildMI(MBB, Pos, DL,
                   TII->get(Offset < 0 ? AArch64::SUBXri : AArch64::ADDXri))
        .addReg(Rn.getReg(), RegState::Define)
        .addReg(Rn.getReg())
        .addImm(Abs)
        .addImm(0)
        .setMIFlags(MI.getFlags());
  };
  bool FitsSimm9 = Offset >= -256 && Offset <= 255;
  if (IsPre && FitsSimm9) {
    // Rn += Offset; [Rn] = Rt; [Rn + Scale] = Rt2
    Add(EmitWriteBack(P->Pre, Rt));
    Add(EmitSingle(Rt2, P->Scale));
  } else if (IsPre) {
    Add(EmitBaseUpdate());
    Add(EmitSingle(Rt, 0));
    Add(EmitSingle(Rt2, P->Scale));
  } else if (IsPost && FitsSimm9) {
    // [Rn + Scale] = Rt2; [Rn] = Rt; Rn += Offset
    Add(EmitSingle(Rt2, P->Scale));
    Add(EmitWriteBack(P->Post, Rt));
  } else if (IsPost) {
    Add(EmitSingle(Rt2, P->Scale));
    Add(EmitSingle(Rt, 0));
    Add(EmitBaseUpdate());
  } else if (IsLoad && TRI->regsOverlap(Rt.getReg(), Rn.getReg())) {
    // Load the register that overwrites the base last.
    Add(EmitSingle(Rt2, Offset + P->Scale));
    Add(EmitSingle(Rt, Offset));
  } else {
    Add(EmitSingle(Rt, Offset));
    Add(EmitSingle(Rt2, Offset + P->Scale));
  }
  if (!OK) {
    eraseAll(Seq);
    return false;
  }
  // The new instructions are still load/stores; any of their own violations
  // (other than the one fixed here) are handled when they are revisited.
  for (MachineInstr *I : Seq)
    for (MachineOperand &MO : I->operands())
      if (MO.isReg() && MO.isUse())
        MO.setIsKill(false);
  for (const MachineOperand &MO : MI.implicit_operands())
    Seq.back()->addOperand(MF, MO);
  if (!finishRewrite(R, MI, Seq, Seq, Kind, NewInstrs))
    return false;
  ++NumPairSplits;
  return true;
}

//===----------------------------------------------------------------------===//
// Driver
//===----------------------------------------------------------------------===//

bool Fixer::fix(MachineInstr &MI, InstrList &NewInstrs) {
  using Violation = AArch64InstrRestrictions::Violation;
  SmallVector<Violation, 4> Vs;
  if (R.check(MI, &Vs))
    return false;
  // Windows unwind codes describe the exact prologue and epilogue
  // instructions, so those cannot be replaced.
  if (MF.hasWinCFI() &&
      MI.getFlags() & (MachineInstr::FrameSetup | MachineInstr::FrameDestroy))
    return false;
  auto Has = [&](Violation::KindTy K) {
    return any_of(Vs, [&](const Violation &V) { return V.Kind == K; });
  };

  if (Has(Violation::ForbiddenInstruction)) {
    if (getPairInfo(MI.getOpcode()))
      return splitPair(MI, NewInstrs, Violation::ForbiddenInstruction);
    return fixImmediateForm(MI, NewInstrs, Violation::ForbiddenInstruction);
  }
  if (Has(Violation::ForbiddenImmediate)) {
    bool Fixed =
        getPairInfo(MI.getOpcode())
            ? splitPair(MI, NewInstrs, Violation::ForbiddenImmediate)
            : fixImmediateForm(MI, NewInstrs, Violation::ForbiddenImmediate);
    if (Fixed)
      return true;
  }
  if (Has(Violation::ForbiddenRegister))
    return fixForbiddenRegisters(MI, NewInstrs);
  return false;
}

bool AArch64InstrRestrictionsPass::runOnMachineFunction(MachineFunction &MF) {
  const auto &TM = static_cast<const AArch64TargetMachine &>(MF.getTarget());
  const AArch64InstrRestrictions *R = TM.getInstrRestrictions();
  if (!R)
    return false;

  const auto &ST = MF.getSubtarget<AArch64Subtarget>();
  const AArch64InstrInfo *TII = ST.getInstrInfo();
  const TargetRegisterInfo *TRI = ST.getRegisterInfo();
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  bool CanScavenge = MRI.tracksLiveness();

  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    LiveRegUnits Live(*TRI);
    if (CanScavenge)
      Live.addLiveOuts(MBB);
    // How many rewrites produced each instruction.
    DenseMap<const MachineInstr *, unsigned> Depth;

    // Walk the block backwards so that `Live` holds the registers live after
    // the current instruction.
    auto It = MBB.instr_end();
    while (It != MBB.instr_begin()) {
      MachineInstr &MI = *std::prev(It);
      if (!MI.isBundled() && !MI.isDebugInstr() && !MI.isMetaInstruction() &&
          !MI.isInlineAsm()) {
        unsigned D = Depth.lookup(&MI);
        InstrList NewInstrs;
        Fixer F{MF, MBB, *R, TII, TRI, MRI, Live, CanScavenge};
        if (D < MaxRewriteDepth && F.fix(MI, NewInstrs)) {
          LLVM_DEBUG(dbgs() << "Rewrote restricted instruction into:\n";
                     for (MachineInstr *I
                          : NewInstrs) dbgs()
                     << "  " << *I;);
          Changed = true;
          Depth.erase(&MI);
          for (MachineInstr *I : NewInstrs)
            Depth[I] = D + 1;
          // Revisit the new instructions; liveness after the last one is the
          // liveness after the original instruction.
          continue;
        }
      }
      if (CanScavenge && !MI.isDebugInstr())
        Live.stepBackward(MI);
      It = std::prev(It);
    }
  }
  return Changed;
}
