//===- AArch64InstrRewriter.h - Rewrite restricted instructions -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Rewrites an MCInst that violates the user's instruction restrictions (see
// AArch64InstrRestrictions.h) into an equivalent sequence of allowed
// instructions.
//
// The rewriter knows a catalog of equivalences (see the rules in
// AArch64InstrRewriter.cpp), for example:
//   ldp x0, x1, [x2]      -> ldr x0, [x2]; ldr x1, [x2, #8]
//   add x0, x1, #16       -> mov x9, #16; add x0, x1, x9
//   lsl x0, x1, #3        -> orr x0, xzr, x1, lsl #3
//   mul x0, x1, x2        -> a sequence of umaddl
//   cmp x0, x1 (alias)    -> subs x9, x0, x1
//   b.eq L                -> b.ne 1f; b L; 1:
// and searches, recursively, for a combination of rewrites that produces only
// allowed instructions. Every candidate is checked against all restrictions,
// including restrictions on assembler aliases.
//
// The rewriter works on MCInsts so that it can be used for compiler generated
// machine instructions, for instructions the AsmPrinter emits directly, and
// for inline assembly. What it may do is controlled by a Context: where
// scratch registers come from, which condition flags must be preserved,
// whether new labels (and so new control flow) may be created, and whether
// the code size may change.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AARCH64_AARCH64INSTRREWRITER_H
#define LLVM_LIB_TARGET_AARCH64_AARCH64INSTRREWRITER_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCRegister.h"

namespace llvm {

class AArch64InstrRestrictions;
class MCContext;
class MCInstrInfo;
class MCRegisterInfo;
class MCSubtargetInfo;
class MCSymbol;

class AArch64InstrRewriter {
public:
  /// One element of a rewritten sequence: an instruction, or a label.
  struct Item {
    MCInst Inst;
    MCSymbol *Label = nullptr;

    static Item label(MCSymbol *S) {
      Item I;
      I.Label = S;
      return I;
    }
    static Item inst(const MCInst &MI) {
      Item I;
      I.Inst = MI;
      return I;
    }
    bool isLabel() const { return Label != nullptr; }
  };
  using Sequence = SmallVector<Item, 8>;

  /// Condition flags.
  enum : unsigned { FlagV = 1, FlagC = 2, FlagZ = 4, FlagN = 8, AllFlags = 15 };

  /// Describes the point at which an instruction is rewritten.
  class Context {
  public:
    virtual ~Context();

    /// Returns a register of register class \p RCID that may be clobbered at
    /// this point and does not overlap any register in \p Avoid, or no
    /// register if there is none.
    virtual MCRegister getScratch(unsigned RCID, ArrayRef<MCRegister> Avoid) {
      return MCRegister();
    }

    /// Returns a new label, or null if no labels (and so no new control flow)
    /// may be created here.
    virtual MCSymbol *createLabel() { return nullptr; }

    /// The MCContext, needed to create expressions for labels.
    MCContext *Ctx = nullptr;
    /// The condition flags whose values must be the same after the rewritten
    /// sequence as after the original instruction.
    unsigned NeededFlags = AllFlags;
    /// Whether the rewritten sequence may differ in size from the original.
    bool AllowSizeChange = true;
    /// Whether branch target enforcement may be in effect: indirect branches
    /// must not be turned into a kind that requires a landing pad.
    bool BranchTargetEnforcement = true;
    /// Whether expression operands are opaque placeholders that must be kept
    /// as they are (and not, e.g., wrapped in a relocation specifier).
    bool OpaqueExpressions = false;
    /// Whether the memory accessed by the instruction is known to be
    /// naturally aligned (load-acquire/store-release forms require that).
    bool AccessesAligned = false;
    /// Whether code is position independent (affects how a symbol's address
    /// may be formed).
    bool PositionIndependent = true;
  };

  AArch64InstrRewriter(const AArch64InstrRestrictions &R,
                       const MCInstrInfo &MII, const MCRegisterInfo &MRI,
                       const MCSubtargetInfo &STI);

  /// Returns true if \p Inst is allowed by the restrictions.
  bool isAllowed(const MCInst &Inst) const;

  /// Rewrite \p Inst into a sequence of allowed instructions, appended to
  /// \p Out. Returns false (leaving \p Out unchanged) if no rewrite is known.
  bool rewrite(const MCInst &Inst, Context &C, Sequence &Out) const;

  const AArch64InstrRestrictions &getRestrictions() const { return R; }
  const MCInstrInfo &getInstrInfo() const { return MII; }
  const MCRegisterInfo &getRegisterInfo() const { return MRI; }
  const MCSubtargetInfo &getSubtargetInfo() const { return STI; }

private:
  const AArch64InstrRestrictions &R;
  const MCInstrInfo &MII;
  const MCRegisterInfo &MRI;
  const MCSubtargetInfo &STI;
};

} // end namespace llvm

#endif // LLVM_LIB_TARGET_AARCH64_AARCH64INSTRREWRITER_H
