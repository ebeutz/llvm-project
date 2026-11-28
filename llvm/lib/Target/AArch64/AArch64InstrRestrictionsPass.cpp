//===- AArch64InstrRestrictionsPass.cpp - Avoid restricted instructions ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass runs late (after register allocation, pseudo expansion and the
// machine outliner, but before branch relaxation) and rewrites every
// instruction that violates the user's instruction restrictions (see
// AArch64InstrRestrictions.h) with AArch64InstrRewriter.
//
// Each MachineInstr is converted to an MCInst (operands that are not
// registers or immediates, such as symbols, become opaque placeholder
// expressions), rewritten, and the result converted back. Branches, calls
// and returns are left to the AsmPrinter, which rewrites them after branch
// relaxation, where new labels can be created; so are pseudo instructions,
// which the AsmPrinter expands.
//
//===----------------------------------------------------------------------===//

#include "AArch64.h"
#include "AArch64InstrInfo.h"
#include "AArch64InstrRestrictions.h"
#include "AArch64InstrRewriter.h"
#include "AArch64MachineFunctionInfo.h"
#include "AArch64MachineRewriteContext.h"
#include "AArch64Subtarget.h"
#include "AArch64TargetMachine.h"
#include "Utils/AArch64BaseInfo.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"

using namespace llvm;

#define DEBUG_TYPE "aarch64-instr-restrictions"
#define PASS_NAME "AArch64 instruction restrictions"

STATISTIC(NumRewritten, "Number of restricted instructions rewritten");
STATISTIC(NumNotRewritten,
          "Number of restricted instructions left for the AsmPrinter");

//===----------------------------------------------------------------------===//
// AArch64MachineRewriteContext
//===----------------------------------------------------------------------===//

LiveRegUnits
AArch64MachineRewriteContext::computeLiveAfter(const MachineInstr &MI) {
  const MachineBasicBlock &MBB = *MI.getParent();
  LiveRegUnits Live(*MBB.getParent()->getSubtarget().getRegisterInfo());
  Live.addLiveOuts(MBB);
  for (auto It = MBB.instr_rbegin(); &*It != &MI; ++It)
    if (!It->isDebugInstr())
      Live.stepBackward(*It);
  return Live;
}

AArch64MachineRewriteContext::AArch64MachineRewriteContext(
    const MachineInstr &MI, const LiveRegUnits *LiveAfter)
    : MI(MI), TRI(*MI.getMF()->getSubtarget().getRegisterInfo()), Used(TRI),
      HaveLiveness(MI.getMF()->getRegInfo().tracksLiveness()) {
  if (HaveLiveness) {
    Used = LiveAfter ? *LiveAfter : computeLiveAfter(MI);
    // The registers MI uses or defines. (Registers that a call clobbers are
    // free before the call unless they are live after it or used by it.)
    for (const MachineOperand &MO : MI.operands())
      if (MO.isReg() && MO.getReg().isPhysical())
        Used.addReg(MO.getReg().asMCReg());
  }
  NeededFlags = getNeededFlagsAfter(MI);
  BranchTargetEnforcement = isBranchTargetEnforced(*MI.getMF());
  AccessesAligned = areAccessesAligned(MI);
  PositionIndependent = MI.getMF()->getTarget().isPositionIndependent();
}

bool AArch64MachineRewriteContext::areAccessesAligned(const MachineInstr &MI) {
  if (!MI.mayLoadOrStore() || MI.memoperands_empty())
    return false;
  return all_of(MI.memoperands(), [](const MachineMemOperand *MMO) {
    return MMO->getSize().hasValue() && !MMO->getSize().isScalable() &&
           MMO->getAlign().value() >= MMO->getSize().getValue();
  });
}

void AArch64MachineRewriteContext::avoid(MCRegister R) {
  if (R)
    Used.addReg(R);
}

MCSymbol *AArch64MachineRewriteContext::createLabel() {
  return LabelsEnabled ? Ctx->createTempSymbol() : nullptr;
}

MCRegister
AArch64MachineRewriteContext::getScratch(unsigned RCID,
                                         ArrayRef<MCRegister> Avoid) {
  if (!HaveLiveness)
    return MCRegister();
  const MachineFunction &MF = *MI.getMF();
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  const TargetRegisterClass *RC = TRI.getRegClass(RCID);
  for (MCPhysReg R : TRI.getRawAllocationOrder(*RC, MF)) {
    if (MRI.isReserved(R) || !Used.available(R))
      continue;
    if (R == AArch64::XZR || R == AArch64::WZR || R == AArch64::SP ||
        R == AArch64::WSP)
      continue;
    if (any_of(Avoid, [&](MCRegister A) { return TRI.regsOverlap(A, R); }))
      continue;
    return R;
  }
  return MCRegister();
}

static unsigned flagsForCondCode(int64_t CC) {
  using RW = AArch64InstrRewriter;
  switch (CC) {
  case AArch64CC::EQ:
  case AArch64CC::NE:
    return RW::FlagZ;
  case AArch64CC::HS:
  case AArch64CC::LO:
    return RW::FlagC;
  case AArch64CC::MI:
  case AArch64CC::PL:
    return RW::FlagN;
  case AArch64CC::VS:
  case AArch64CC::VC:
    return RW::FlagV;
  case AArch64CC::HI:
  case AArch64CC::LS:
    return RW::FlagC | RW::FlagZ;
  case AArch64CC::GE:
  case AArch64CC::LT:
    return RW::FlagN | RW::FlagV;
  case AArch64CC::GT:
  case AArch64CC::LE:
    return RW::FlagN | RW::FlagZ | RW::FlagV;
  default:
    return 0;
  }
}

/// The index of the condition code operand of an instruction that reads only
/// the flags its condition code tests, or -1.
static int getCondCodeOperand(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case AArch64::Bcc:
    return 0;
  case AArch64::CSELWr:
  case AArch64::CSELXr:
  case AArch64::CSINCWr:
  case AArch64::CSINCXr:
  case AArch64::CSINVWr:
  case AArch64::CSINVXr:
  case AArch64::CSNEGWr:
  case AArch64::CSNEGXr:
  case AArch64::FCSELSrrr:
  case AArch64::FCSELDrrr:
  case AArch64::CCMPWi:
  case AArch64::CCMPXi:
  case AArch64::CCMPWr:
  case AArch64::CCMPXr:
  case AArch64::CCMNWi:
  case AArch64::CCMNXi:
  case AArch64::CCMNWr:
  case AArch64::CCMNXr:
  case AArch64::FCCMPSrr:
  case AArch64::FCCMPDrr:
  case AArch64::FCCMPESrr:
  case AArch64::FCCMPEDrr:
    return 3;
  default:
    return -1;
  }
}

unsigned
AArch64MachineRewriteContext::getNeededFlagsAfter(const MachineInstr &MI) {
  using RW = AArch64InstrRewriter;
  const MachineBasicBlock &MBB = *MI.getParent();
  const MachineFunction &MF = *MBB.getParent();
  const TargetRegisterInfo *TRI = MF.getSubtarget().getRegisterInfo();
  if (!MF.getRegInfo().tracksLiveness())
    return RW::AllFlags;
  unsigned Needed = 0;
  for (auto It = std::next(MachineBasicBlock::const_instr_iterator(MI)),
            E = MBB.instr_end();
       It != E; ++It) {
    if (It->isDebugInstr())
      continue;
    if (It->readsRegister(AArch64::NZCV, TRI)) {
      int CCIdx = getCondCodeOperand(*It);
      if (CCIdx < 0 || !It->getOperand(CCIdx).isImm())
        return RW::AllFlags;
      Needed |= flagsForCondCode(It->getOperand(CCIdx).getImm());
    }
    if (It->modifiesRegister(AArch64::NZCV, TRI))
      return Needed;
  }
  for (const MachineBasicBlock *Succ : MBB.successors())
    if (Succ->isLiveIn(AArch64::NZCV))
      return RW::AllFlags;
  return Needed;
}

bool AArch64MachineRewriteContext::isBranchTargetEnforced(
    const MachineFunction &MF) {
  if (MF.getInfo<AArch64FunctionInfo>()->branchTargetEnforcement())
    return true;
  const Module *M = MF.getFunction().getParent();
  if (const auto *BTE = mdconst::extract_or_null<ConstantInt>(
          M->getModuleFlag("branch-target-enforcement")))
    if (BTE->getZExtValue())
      return true;
  return false;
}

//===----------------------------------------------------------------------===//
// The pass
//===----------------------------------------------------------------------===//

namespace {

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

/// Converts between MachineInstrs and MCInsts for rewriting.
class Converter {
public:
  Converter(MachineFunction &MF, const AArch64InstrInfo &TII)
      : MF(MF), TII(TII) {}

  /// The MCInst for \p MI. Operands that are neither registers nor
  /// immediates become placeholder expressions that toMachineInstrs maps back.
  MCInst toMCInst(const MachineInstr &MI) {
    MCInst Inst;
    Inst.setOpcode(MI.getOpcode());
    for (const MachineOperand &MO : MI.explicit_operands()) {
      if (MO.isReg()) {
        Inst.addOperand(MCOperand::createReg(MO.getReg().asMCReg()));
      } else if (MO.isImm()) {
        Inst.addOperand(MCOperand::createImm(MO.getImm()));
      } else {
        const MCExpr *Placeholder =
            MCConstantExpr::create(Placeholders.size(), MF.getContext());
        Placeholders[Placeholder] = &MO;
        Inst.addOperand(MCOperand::createExpr(Placeholder));
      }
    }
    return Inst;
  }

  /// Insert machine instructions for \p Seq before \p MI. Returns false (and
  /// inserts nothing) if that is not possible.
  bool toMachineInstrs(const AArch64InstrRewriter::Sequence &Seq,
                       MachineInstr &MI) {
    MachineBasicBlock &MBB = *MI.getParent();
    SmallVector<MachineInstr *, 8> New;
    auto Fail = [&]() {
      for (MachineInstr *I : New)
        I->eraseFromParent();
      return false;
    };
    unsigned FrameFlags =
        MI.getFlags() & (MachineInstr::FrameSetup | MachineInstr::FrameDestroy);
    // Registers MI reads as undefined values remain undefined until the new
    // instructions define them.
    const TargetRegisterInfo &TRI = *MF.getSubtarget().getRegisterInfo();
    SmallVector<MCRegister, 2> Undef;
    for (const MachineOperand &MO : MI.uses())
      if (MO.isReg() && MO.isUndef() && MO.getReg())
        Undef.push_back(MO.getReg().asMCReg());
    for (const AArch64InstrRewriter::Item &It : Seq) {
      if (It.isLabel())
        return Fail();
      const MCInstrDesc &D = TII.get(It.Inst.getOpcode());
      MachineInstrBuilder MIB =
          BuildMI(MBB, MI.getIterator(), MI.getDebugLoc(), D);
      New.push_back(MIB);
      for (unsigned Idx = 0, E = It.Inst.getNumOperands(); Idx != E; ++Idx) {
        const MCOperand &Op = It.Inst.getOperand(Idx);
        if (Op.isReg()) {
          bool IsUndef = Idx >= D.getNumDefs() && Op.getReg() &&
                         any_of(Undef, [&](MCRegister R) {
                           return TRI.regsOverlap(R, Op.getReg());
                         });
          MIB.addReg(Op.getReg(), Idx < D.getNumDefs()
                                      ? RegState::Define
                                      : getUndefRegState(IsUndef));
        } else if (Op.isImm()) {
          MIB.addImm(Op.getImm());
        } else if (Op.isExpr() && Placeholders.count(Op.getExpr())) {
          MachineOperand MO = *Placeholders[Op.getExpr()];
          MIB.add(MO);
        } else {
          return Fail();
        }
      }
      // Registers defined here are no longer undefined.
      for (unsigned Idx = 0, E = std::min<unsigned>(D.getNumDefs(),
                                                    It.Inst.getNumOperands());
           Idx != E; ++Idx)
        if (It.Inst.getOperand(Idx).isReg())
          erase_if(Undef, [&](MCRegister R) {
            return TRI.regsOverlap(R, It.Inst.getOperand(Idx).getReg());
          });
      MIB.setMIFlags(FrameFlags);
      if (D.mayLoad() || D.mayStore())
        MIB.cloneMemRefs(MI);
      // Reading and writing the NZCV system register reads and writes the
      // flags.
      if (It.Inst.getOpcode() == AArch64::MSR &&
          It.Inst.getOperand(0).getImm() == AArch64SysReg::NZCV)
        MIB.addReg(AArch64::NZCV, RegState::ImplicitDefine);
      if (It.Inst.getOpcode() == AArch64::MRS &&
          It.Inst.getOperand(1).getImm() == AArch64SysReg::NZCV)
        MIB.addReg(AArch64::NZCV, RegState::Implicit);
    }
    // Keep any extra implicit operands (e.g. an implicit-def of a super
    // register) on the last instruction.
    if (!New.empty()) {
      const MCInstrDesc &OD = MI.getDesc();
      for (const MachineOperand &MO : MI.implicit_operands()) {
        bool FromDesc = MO.isDef()
                            ? is_contained(OD.implicit_defs(), MO.getReg())
                            : is_contained(OD.implicit_uses(), MO.getReg());
        if (!FromDesc)
          New.back()->addOperand(MF, MO);
      }
    }
    return true;
  }

private:
  MachineFunction &MF;
  const AArch64InstrInfo &TII;
  DenseMap<const MCExpr *, const MachineOperand *> Placeholders;
};

} // end anonymous namespace

char AArch64InstrRestrictionsPass::ID = 0;

INITIALIZE_PASS(AArch64InstrRestrictionsPass, DEBUG_TYPE, PASS_NAME, false,
                false)

FunctionPass *llvm::createAArch64InstrRestrictionsPass() {
  return new AArch64InstrRestrictionsPass();
}

bool AArch64InstrRestrictionsPass::runOnMachineFunction(MachineFunction &MF) {
  const auto &TM = static_cast<const AArch64TargetMachine &>(MF.getTarget());
  const AArch64InstrRestrictions *R = TM.getInstrRestrictions();
  if (!R)
    return false;

  const auto &ST = MF.getSubtarget<AArch64Subtarget>();
  const AArch64InstrInfo &TII = *ST.getInstrInfo();
  const TargetRegisterInfo &TRI = *ST.getRegisterInfo();
  bool HaveLiveness = MF.getRegInfo().tracksLiveness();
  AArch64InstrRewriter Rewriter(*R, TII, TRI, ST);

  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    LiveRegUnits Live(TRI);
    if (HaveLiveness)
      Live.addLiveOuts(MBB);
    // Walk the block backwards so that Live holds the registers live after
    // the current instruction.
    for (auto It = MBB.instr_end(); It != MBB.instr_begin();) {
      MachineInstr &MI = *std::prev(It);
      bool Candidate = !MI.isBundled() && !MI.isDebugInstr() &&
                       !MI.isMetaInstruction() && !MI.isInlineAsm() &&
                       !MI.isPseudo() && !MI.isTerminator() && !MI.isCall() &&
                       !MI.isReturn() && !MI.isBranch() &&
                       !MI.getPreInstrSymbol() && !MI.getPostInstrSymbol() &&
                       !MI.getHeapAllocMarker() && !MI.getPCSections();
      if (Candidate) {
        Converter Conv(MF, TII);
        MCInst Inst = Conv.toMCInst(MI);
        if (!Rewriter.isAllowed(Inst)) {
          // Windows unwind codes describe the exact prologue and epilogue
          // instructions; the AsmPrinter reports those.
          bool WinFrame =
              MF.hasWinCFI() && (MI.getFlags() & (MachineInstr::FrameSetup |
                                                  MachineInstr::FrameDestroy));
          AArch64MachineRewriteContext Ctx(MI, HaveLiveness ? &Live : nullptr);
          Ctx.Ctx = &MF.getContext();
          Ctx.OpaqueExpressions = true;
          AArch64InstrRewriter::Sequence Seq;
          if (!WinFrame && Rewriter.rewrite(Inst, Ctx, Seq) &&
              Conv.toMachineInstrs(Seq, MI)) {
            LLVM_DEBUG(dbgs() << "Rewrote restricted " << MI);
            MI.eraseFromParent();
            ++NumRewritten;
            Changed = true;
            // Continue with the new instructions, which are allowed; the
            // liveness after the last of them is Live.
            continue;
          }
          ++NumNotRewritten;
        }
      }
      if (HaveLiveness && !MI.isDebugInstr())
        Live.stepBackward(MI);
      It = std::prev(It);
    }
  }
  return Changed;
}
