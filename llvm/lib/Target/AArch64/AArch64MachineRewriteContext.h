//===- AArch64MachineRewriteContext.h - Rewriting at a MachineInstr -*- C++
//-*-//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// An AArch64InstrRewriter::Context for rewriting an instruction at (or
// emitted for) a MachineInstr after register allocation: scratch registers
// are registers that are not live after the MachineInstr and not used by it,
// and the needed condition flags are found by scanning the uses that follow.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AARCH64_AARCH64MACHINEREWRITECONTEXT_H
#define LLVM_LIB_TARGET_AARCH64_AARCH64MACHINEREWRITECONTEXT_H

#include "AArch64InstrRewriter.h"
#include "llvm/CodeGen/LiveRegUnits.h"

namespace llvm {

class AArch64InstrRestrictions;
class MachineFunction;
class MachineInstr;
class TargetRegisterInfo;

class AArch64MachineRewriteContext : public AArch64InstrRewriter::Context {
public:
  /// A context at \p MI. If \p LiveAfter is given, it holds the registers
  /// live after \p MI; otherwise it is computed. If liveness is not known,
  /// no scratch registers are handed out.
  AArch64MachineRewriteContext(const MachineInstr &MI,
                               const LiveRegUnits *LiveAfter = nullptr);

  MCRegister getScratch(unsigned RCID, ArrayRef<MCRegister> Avoid) override;
  MCSymbol *createLabel() override;

  /// Never hand out \p R (or a register overlapping it) as a scratch
  /// register.
  void avoid(MCRegister R);

  /// Allow labels, created in \p Ctx.
  void enableLabels(MCContext &Ctx) {
    this->Ctx = &Ctx;
    LabelsEnabled = true;
  }

  /// The condition flags (AArch64InstrRewriter::Flag*) whose values may be
  /// read after \p MI.
  static unsigned getNeededFlagsAfter(const MachineInstr &MI);

  /// Whether branch target enforcement may apply to code in \p MF.
  static bool isBranchTargetEnforced(const MachineFunction &MF);

  /// Whether all memory accessed by \p MI is known to be naturally aligned.
  static bool areAccessesAligned(const MachineInstr &MI);

  /// The registers live after \p MI (requires tracked liveness).
  static LiveRegUnits computeLiveAfter(const MachineInstr &MI);

private:
  const MachineInstr &MI;
  const TargetRegisterInfo &TRI;
  LiveRegUnits Used;
  bool HaveLiveness;
  bool LabelsEnabled = false;
};

} // end namespace llvm

#endif // LLVM_LIB_TARGET_AARCH64_AARCH64MACHINEREWRITECONTEXT_H
