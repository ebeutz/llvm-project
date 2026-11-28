//===- AArch64InstrRestrictions.h - User instruction restrictions -*- C++ -*-=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Support for user-supplied instruction restrictions, read from a JSON file
// given with -aarch64-instruction-restrictions=<file> (or, from clang,
// -minstruction-restrictions=<file>). A restrictions file can:
//
//  * forbid instructions altogether,
//  * forbid particular immediate values (or ranges of values) for an
//    instruction,
//  * forbid particular registers from being used by an instruction.
//
// Example:
//
//   {
//     "forbidden-instructions": ["ldp", "stp", "UDIVWr"],
//     "forbidden-immediates": [
//       { "instruction": "add", "values": [4096], "ranges": [[256, 511]] },
//       { "instruction": ["ldr", "str"], "ranges": [[-256, -1]] }
//     ],
//     "forbidden-registers": [
//       { "instruction": "blr", "registers": ["x16", "x17"] },
//       { "instruction": "*", "registers": ["x18"] }
//     ]
//   }
//
// An instruction is named either by its assembly mnemonic (case-insensitive,
// e.g. "ldp", which matches every LDP variant) or by its exact LLVM opcode
// name (e.g. "LDPXi"). "*" matches every instruction. A name can also be an
// assembler alias such as "mov", "cmp", "lsl", "mul" or "cset": it then
// matches every instruction that is printed as that alias (e.g. "cmp" matches
// "subs xzr, ..." but not "subs x0, ..."). Forbidding the underlying
// instruction ("subs") forbids its aliases as well.
//
// Forbidding a register also forbids every register that overlaps it, so
// "x18" covers "w18" as well, and "q0" covers "d0", "s0", etc.
//
// See AArch64InstrRestrictions::getCheckedImmediates for which immediate
// operand value a restriction is compared against.
//
// The restrictions are enforced in these places:
//  * Instruction selection lowers operations whose instructions are all
//    forbidden (integer division and multiplication, scalar floating point
//    arithmetic) to runtime library calls or other operations. GlobalISel and
//    FastISel leave such functions to SelectionDAG.
//  * Registers forbidden for every instruction ("*") are reserved, so the
//    register allocator never uses them.
//  * AArch64InstrRewriter rewrites any instruction that violates a
//    restriction into an equivalent sequence of allowed instructions, using
//    a catalog of equivalences and a search over combinations of them. It is
//    used by AArch64InstrRestrictionsPass (late machine code), by the
//    AsmPrinter (for the instructions it emits itself, branches and calls
//    after branch relaxation, and the instructions of inline assembly).
//  * The AsmPrinter checks every emitted instruction, including those of
//    inline assembly, and reports an error for anything that could not be
//    rewritten, so a violation is never emitted silently.
//
// Some instructions have no equivalent at all (for example "svc", "rbit",
// or a return when branch target enforcement is in effect), and the
// catalog does not cover SVE/SME instructions or most Advanced SIMD
// arithmetic; instructions of raw ".inst" directives are not checked.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AARCH64_AARCH64INSTRRESTRICTIONS_H
#define LLVM_LIB_TARGET_AARCH64_AARCH64INSTRRESTRICTIONS_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/MC/MCRegister.h"
#include "llvm/Support/Error.h"
#include <memory>
#include <optional>
#include <string>

namespace llvm {

class AArch64InstPrinter;
class MCAsmInfo;
class MCInst;
class MCInstrInfo;
class MCRegisterInfo;
class MCSubtargetInfo;

class AArch64InstrRestrictions {
public:
  /// A target-independent view of one explicit operand of an instruction,
  /// built from either an MCInst or a MachineInstr.
  struct Operand {
    enum KindTy { RegOp, ImmOp, OtherOp } Kind = OtherOp;
    int64_t Imm = 0;
    MCRegister R;

    static Operand reg(MCRegister R) {
      Operand Op;
      Op.Kind = RegOp;
      Op.R = R;
      return Op;
    }
    static Operand imm(int64_t V) {
      Operand Op;
      Op.Kind = ImmOp;
      Op.Imm = V;
      return Op;
    }
  };
  using OperandList = SmallVector<Operand, 8>;

  /// An immediate operand value that restrictions are checked against.
  struct CheckedImm {
    unsigned OpIdx; ///< Operand holding the immediate.
    int64_t Value;  ///< Value the restriction is compared against.
  };

  struct Violation {
    enum KindTy { ForbiddenInstruction, ForbiddenImmediate, ForbiddenRegister };
    KindTy Kind;
    unsigned OpIdx = 0;
    int64_t Value = 0;
    MCRegister R;
  };

  /// Parse the restrictions in \p Buffer (JSON). Instruction and register
  /// names are resolved using the given MC layer objects.
  static Expected<std::unique_ptr<AArch64InstrRestrictions>>
  parse(StringRef Buffer, StringRef Path, const MCInstrInfo &MII,
        const MCRegisterInfo &MRI, const MCAsmInfo &MAI);

  /// Read and parse the restrictions file at \p Path.
  static Expected<std::unique_ptr<AArch64InstrRestrictions>>
  loadFromFile(StringRef Path, const MCInstrInfo &MII,
               const MCRegisterInfo &MRI, const MCAsmInfo &MAI);

  /// The path of the file the restrictions were read from.
  StringRef getPath() const { return Path; }

  /// Returns true if \p Opcode may not be emitted at all.
  bool isForbidden(unsigned Opcode) const;

  /// Returns true if \p Opcode may not use register \p R.
  bool isRegisterForbidden(unsigned Opcode, MCRegister R) const;

  /// Returns true if \p Opcode may not use immediate value \p Value at operand
  /// \p OpIdx.
  bool isImmediateForbidden(unsigned Opcode, unsigned OpIdx,
                            int64_t Value) const;

  /// Registers no instruction may use ("*" restrictions), including every
  /// register overlapping one that was named.
  ArrayRef<MCRegister> getRegistersForbiddenEverywhere() const {
    return Wildcard.Regs;
  }

  /// Returns true if there are immediate restrictions that apply to
  /// \p Opcode.
  bool hasImmediateRestrictions(unsigned Opcode) const;

  /// Check an instruction with opcode \p Opcode and explicit operands \p Ops,
  /// appending every violation found to \p Violations. Returns true if the
  /// instruction is allowed.
  bool check(unsigned Opcode, ArrayRef<Operand> Ops,
             SmallVectorImpl<Violation> *Violations = nullptr) const;

  /// Check an MCInst. When \p STI is given, restrictions on assembler aliases
  /// (e.g. "mov", "cmp", "lsl") are checked against the printed form of the
  /// instruction too.
  bool check(const MCInst &Inst, const MCSubtargetInfo *STI,
             SmallVectorImpl<Violation> *Violations = nullptr) const;

  /// Returns true if any restriction names an assembler alias, i.e. checking
  /// an instruction requires printing it.
  bool hasAliasRestrictions() const { return !AliasRules.empty(); }

  /// Returns the mnemonic \p Inst is printed with, which is an alias's
  /// mnemonic if the instruction is printed as an alias.
  std::string getPrintedMnemonic(const MCInst &Inst,
                                 const MCSubtargetInfo &STI) const;

  /// Returns the names of the assembler aliases restrictions may refer to.
  static ArrayRef<const char *> getKnownAliases();

  /// Returns a human readable description of \p V for instruction \p Opcode.
  std::string describe(unsigned Opcode, const Violation &V) const;

  /// Returns the immediate values of an instruction that immediate
  /// restrictions are checked against:
  ///  * add/sub (immediate): the value added, i.e. imm12 << shift,
  ///  * logical (immediate): the decoded bitmask value,
  ///  * movz/movn/movk: imm16 << shift,
  ///  * loads/stores with an immediate offset: the offset in bytes (for SVE
  ///    "mul vl" forms, the unscaled immediate),
  ///  * shifted/extended register and register-offset forms: none (the
  ///    shift/extend amount is not considered an immediate value),
  ///  * any other instruction: every explicit immediate operand, as encoded.
  /// A restriction with an explicit "operand" index is instead compared
  /// against that raw operand value.
  static SmallVector<CheckedImm, 2>
  getCheckedImmediates(unsigned Opcode, ArrayRef<Operand> Ops,
                       const MCInstrInfo &MII);

  /// Build the operand view of an MCInst.
  static OperandList getOperands(const MCInst &Inst);

  /// Returns the assembly mnemonic of \p Opcode, or the opcode name if it has
  /// none.
  StringRef getMnemonic(unsigned Opcode) const;

  ~AArch64InstrRestrictions();

private:
  struct ImmRule {
    std::optional<unsigned> OpIdx;
    SmallVector<int64_t, 4> Values;
    SmallVector<std::pair<int64_t, int64_t>, 2> Ranges;

    bool matches(int64_t V) const;
  };

  struct OpcodeRules {
    bool Forbidden = false;
    SmallVector<ImmRule, 1> Imms;
    SmallVector<MCRegister, 4> Regs;
  };

  AArch64InstrRestrictions(StringRef Path, const MCInstrInfo &MII,
                           const MCRegisterInfo &MRI, const MCAsmInfo &MAI);

  Error parseImpl(StringRef Buffer);

  const OpcodeRules *getRules(unsigned Opcode) const {
    auto It = Rules.find(Opcode);
    return It == Rules.end() ? nullptr : &It->second;
  }

  /// Check \p Ops against one set of rules.
  void checkRules(const OpcodeRules &Rules, unsigned Opcode,
                  ArrayRef<Operand> Ops, ArrayRef<CheckedImm> Semantic,
                  SmallVectorImpl<Violation> &Violations) const;

  std::string Path;
  const MCInstrInfo &MII;
  const MCRegisterInfo &MRI;
  const MCAsmInfo &MAI;

  /// Mnemonic for each opcode, indexed by opcode.
  std::vector<std::string> Mnemonics;
  DenseMap<unsigned, OpcodeRules> Rules;
  /// Rules that apply to every instruction ("*").
  OpcodeRules Wildcard;
  /// Rules for instructions printed as an assembler alias, by alias mnemonic.
  StringMap<OpcodeRules> AliasRules;
  /// Prints instructions to find the alias they are printed as.
  std::unique_ptr<AArch64InstPrinter> Printer;
};

} // end namespace llvm

#endif // LLVM_LIB_TARGET_AARCH64_AARCH64INSTRRESTRICTIONS_H
