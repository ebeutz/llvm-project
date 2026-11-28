//===- AArch64InstrRestrictions.cpp - User instruction restrictions -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AArch64InstrRestrictions.h"
#include "AArch64InstrInfo.h"
#include "MCTargetDesc/AArch64AddressingModes.h"
#include "MCTargetDesc/AArch64InstPrinter.h"
#include "MCTargetDesc/AArch64MCTargetDesc.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/IOSandbox.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

AArch64InstrRestrictions::AArch64InstrRestrictions(StringRef Path,
                                                   const MCInstrInfo &MII,
                                                   const MCRegisterInfo &MRI,
                                                   const MCAsmInfo &MAI)
    : Path(Path.str()), MII(MII), MRI(MRI), MAI(MAI) {}

AArch64InstrRestrictions::~AArch64InstrRestrictions() = default;

Expected<std::unique_ptr<AArch64InstrRestrictions>>
AArch64InstrRestrictions::loadFromFile(StringRef Path, const MCInstrInfo &MII,
                                       const MCRegisterInfo &MRI,
                                       const MCAsmInfo &MAI) {
  // FIXME(sandboxing): The file is named by a backend option, so it is read
  // directly rather than through the frontend's virtual file system.
  auto BypassSandbox = sys::sandbox::scopedDisable();
  ErrorOr<std::unique_ptr<MemoryBuffer>> BufOrErr =
      MemoryBuffer::getFile(Path, /*IsText=*/true);
  if (std::error_code EC = BufOrErr.getError())
    return createStringError(EC, "cannot open instruction restrictions file '" +
                                     Path + "': " + EC.message());
  return parse((*BufOrErr)->getBuffer(), Path, MII, MRI, MAI);
}

Expected<std::unique_ptr<AArch64InstrRestrictions>>
AArch64InstrRestrictions::parse(StringRef Buffer, StringRef Path,
                                const MCInstrInfo &MII,
                                const MCRegisterInfo &MRI,
                                const MCAsmInfo &MAI) {
  std::unique_ptr<AArch64InstrRestrictions> R(
      new AArch64InstrRestrictions(Path, MII, MRI, MAI));
  if (Error E = R->parseImpl(Buffer))
    return createStringError(inconvertibleErrorCode(),
                             "invalid instruction restrictions file '" + Path +
                                 "': " + toString(std::move(E)));
  return std::move(R);
}

//===----------------------------------------------------------------------===//
// Parsing
//===----------------------------------------------------------------------===//

static Error makeError(const Twine &Msg) {
  return createStringError(inconvertibleErrorCode(), Msg);
}

/// Parse an integer given either as a JSON number or as a string (which may
/// use a 0x/0b/0 prefix). Values above INT64_MAX are accepted and treated as
/// their two's complement bit pattern.
static Expected<int64_t> parseInteger(const json::Value &V,
                                      const Twine &Context) {
  if (std::optional<int64_t> I = V.getAsInteger())
    return *I;
  if (std::optional<uint64_t> U = V.getAsUINT64())
    return static_cast<int64_t>(*U);
  if (std::optional<StringRef> S = V.getAsString()) {
    StringRef Str = S->trim();
    bool Neg = Str.consume_front("-");
    uint64_t U;
    if (!Str.empty() && !Str.getAsInteger(0, U)) {
      if (Neg && U > static_cast<uint64_t>(INT64_MAX) + 1)
        return makeError(Context + ": integer '" + *S + "' is out of range");
      return Neg ? static_cast<int64_t>(0 - U) : static_cast<int64_t>(U);
    }
    return makeError(Context + ": '" + *S + "' is not an integer");
  }
  return makeError(Context + ": expected an integer");
}

/// Returns the strings in \p V, which may be a string or an array of strings.
static Expected<SmallVector<StringRef, 4>>
parseStringOrList(const json::Value &V, const Twine &Context) {
  SmallVector<StringRef, 4> Result;
  if (std::optional<StringRef> S = V.getAsString()) {
    Result.push_back(*S);
    return Result;
  }
  const json::Array *A = V.getAsArray();
  if (!A)
    return makeError(Context + ": expected a string or an array of strings");
  for (const json::Value &E : *A) {
    std::optional<StringRef> S = E.getAsString();
    if (!S)
      return makeError(Context + ": expected a string");
    Result.push_back(*S);
  }
  return Result;
}

static Error checkKeys(const json::Object &O, ArrayRef<StringRef> Allowed,
                       const Twine &Context) {
  for (const auto &KV : O) {
    StringRef Key = KV.first;
    if (!is_contained(Allowed, Key)) {
      std::string AllowedStr;
      for (StringRef A : Allowed)
        AllowedStr += (AllowedStr.empty() ? "'" : ", '") + A.str() + "'";
      return makeError(Context + ": unknown key '" + Key + "' (expected " +
                       AllowedStr + ")");
    }
  }
  return Error::success();
}

static std::string canonicalMnemonic(StringRef Asm) {
  // The mnemonic is the text up to the first operand.
  StringRef M = Asm.take_until([](char C) { return isSpace(C); });
  std::string Result = M.lower();
  // "b.$cond" and "bc.$cond" print the condition as an operand.
  if (StringRef(Result).ends_with("."))
    Result += "cond";
  return Result;
}

Error AArch64InstrRestrictions::parseImpl(StringRef Buffer) {
  // Compute the mnemonic of every opcode once.
  unsigned NumOpcodes = MII.getNumOpcodes();
  Mnemonics.resize(NumOpcodes);
  {
    AArch64InstPrinter Printer(MAI, MII, MRI);
    for (unsigned Opc = 0; Opc != NumOpcodes; ++Opc) {
      if (MII.get(Opc).isPseudo())
        continue;
      MCInst I;
      I.setOpcode(Opc);
      std::pair<const char *, uint64_t> M = Printer.getMnemonic(I);
      if (M.first)
        Mnemonics[Opc] = canonicalMnemonic(M.first);
    }
  }

  // Register names: both the assembly name (e.g. "x29") and the LLVM name
  // (e.g. "FP"), case-insensitively.
  StringMap<MCRegister> RegNames;
  for (unsigned Reg = 1, E = MRI.getNumRegs(); Reg != E; ++Reg) {
    StringRef AsmName = AArch64InstPrinter::getRegisterName(Reg);
    if (!AsmName.empty())
      RegNames.try_emplace(AsmName.lower(), Reg);
  }
  for (unsigned Reg = 1, E = MRI.getNumRegs(); Reg != E; ++Reg)
    RegNames.try_emplace(StringRef(MRI.getName(Reg)).lower(), Reg);
  RegNames.try_emplace("ip0", AArch64::X16);
  RegNames.try_emplace("ip1", AArch64::X17);

  auto ResolveInstruction = [&](StringRef Name, const Twine &Context,
                                SmallVectorImpl<unsigned> &Opcodes) -> Error {
    Name = Name.trim();
    std::string Lower = Name.lower();
    for (unsigned Opc = 0; Opc != NumOpcodes; ++Opc) {
      if (MII.get(Opc).isPseudo())
        continue;
      if (MII.getName(Opc) == Name ||
          (!Mnemonics[Opc].empty() && Mnemonics[Opc] == Lower))
        Opcodes.push_back(Opc);
    }
    if (Opcodes.empty())
      return makeError(Context + ": unknown instruction '" + Name +
                       "' (expected an assembly mnemonic such as 'ldp' or an "
                       "LLVM opcode name such as 'LDPXi'; assembler aliases "
                       "such as 'mov' or 'cmp' must be given as the "
                       "underlying instruction)");
    return Error::success();
  };

  // Returns the opcodes an "instruction" entry refers to; -1 stands for "*".
  // (Pointers into Rules would be invalidated by later insertions.)
  auto ResolveInstructionList = [&](const json::Value *V, const Twine &Context,
                                    SmallVectorImpl<int> &Targets) -> Error {
    if (!V)
      return makeError(Context + ": missing key 'instruction'");
    Expected<SmallVector<StringRef, 4>> Names =
        parseStringOrList(*V, Context + ": 'instruction'");
    if (!Names)
      return Names.takeError();
    for (StringRef Name : *Names) {
      if (Name.trim() == "*") {
        Targets.push_back(-1);
        continue;
      }
      SmallVector<unsigned, 8> Opcodes;
      if (Error E = ResolveInstruction(Name, Context, Opcodes))
        return E;
      append_range(Targets, Opcodes);
    }
    return Error::success();
  };
  auto GetRules = [&](int Target) -> OpcodeRules & {
    return Target < 0 ? Wildcard : Rules[Target];
  };

  Expected<json::Value> Root = json::parse(Buffer);
  if (!Root)
    return Root.takeError();
  const json::Object *Top = Root->getAsObject();
  if (!Top)
    return makeError("expected a JSON object at the top level");
  if (Error E = checkKeys(*Top,
                          {"version", "forbidden-instructions",
                           "forbidden-immediates", "forbidden-registers"},
                          "top level"))
    return E;

  if (const json::Value *V = Top->get("version")) {
    std::optional<int64_t> Version = V->getAsInteger();
    if (!Version || *Version != 1)
      return makeError("unsupported 'version' (only version 1 is supported)");
  }

  // "forbidden-instructions": [ "name", ... ]
  if (const json::Value *V = Top->get("forbidden-instructions")) {
    Expected<SmallVector<StringRef, 4>> Names =
        parseStringOrList(*V, "'forbidden-instructions'");
    if (!Names)
      return Names.takeError();
    for (StringRef Name : *Names) {
      if (Name.trim() == "*")
        return makeError("'forbidden-instructions': '*' would forbid every "
                         "instruction");
      SmallVector<unsigned, 8> Opcodes;
      if (Error E =
              ResolveInstruction(Name, "'forbidden-instructions'", Opcodes))
        return E;
      for (unsigned Opc : Opcodes)
        Rules[Opc].Forbidden = true;
    }
  }

  // "forbidden-immediates": [ { "instruction": ..., "operand": N,
  //                             "values": [...], "ranges": [[lo, hi], ...] } ]
  if (const json::Value *V = Top->get("forbidden-immediates")) {
    const json::Array *A = V->getAsArray();
    if (!A)
      return makeError("'forbidden-immediates': expected an array");
    for (auto [Idx, Entry] : enumerate(*A)) {
      std::string Context = "'forbidden-immediates'[" + utostr(Idx) + "]";
      const json::Object *O = Entry.getAsObject();
      if (!O)
        return makeError(Context + ": expected an object");
      if (Error E = checkKeys(
              *O, {"instruction", "operand", "values", "ranges"}, Context))
        return E;

      ImmRule Rule;
      if (const json::Value *Op = O->get("operand")) {
        std::optional<int64_t> I = Op->getAsInteger();
        if (!I || *I < 0)
          return makeError(Context +
                           ": 'operand' must be a non-negative integer");
        Rule.OpIdx = *I;
      }
      if (const json::Value *Vals = O->get("values")) {
        const json::Array *VA = Vals->getAsArray();
        if (!VA)
          return makeError(Context + ": 'values' must be an array");
        for (const json::Value &Val : *VA) {
          Expected<int64_t> I = parseInteger(Val, Context + ": 'values'");
          if (!I)
            return I.takeError();
          Rule.Values.push_back(*I);
        }
      }
      if (const json::Value *Rs = O->get("ranges")) {
        const json::Array *RA = Rs->getAsArray();
        if (!RA)
          return makeError(Context + ": 'ranges' must be an array");
        for (const json::Value &Range : *RA) {
          const json::Array *Pair = Range.getAsArray();
          if (!Pair || Pair->size() != 2)
            return makeError(Context +
                             ": each range must be an array [min, max]");
          Expected<int64_t> Lo =
              parseInteger((*Pair)[0], Context + ": 'ranges'");
          if (!Lo)
            return Lo.takeError();
          Expected<int64_t> Hi =
              parseInteger((*Pair)[1], Context + ": 'ranges'");
          if (!Hi)
            return Hi.takeError();
          if (*Lo > *Hi)
            return makeError(Context + ": range [" + Twine(*Lo) + ", " +
                             Twine(*Hi) + "] is empty");
          Rule.Ranges.push_back({*Lo, *Hi});
        }
      }
      if (Rule.Values.empty() && Rule.Ranges.empty())
        return makeError(Context + ": expected 'values' and/or 'ranges'");

      SmallVector<int, 8> Targets;
      if (Error E =
              ResolveInstructionList(O->get("instruction"), Context, Targets))
        return E;
      for (int T : Targets)
        GetRules(T).Imms.push_back(Rule);
    }
  }

  // "forbidden-registers": [ { "instruction": ..., "registers": [...] } ]
  if (const json::Value *V = Top->get("forbidden-registers")) {
    const json::Array *A = V->getAsArray();
    if (!A)
      return makeError("'forbidden-registers': expected an array");
    for (auto [Idx, Entry] : enumerate(*A)) {
      std::string Context = "'forbidden-registers'[" + utostr(Idx) + "]";
      const json::Object *O = Entry.getAsObject();
      if (!O)
        return makeError(Context + ": expected an object");
      if (Error E = checkKeys(*O, {"instruction", "registers"}, Context))
        return E;
      const json::Value *RV = O->get("registers");
      if (!RV)
        return makeError(Context + ": missing key 'registers'");
      Expected<SmallVector<StringRef, 4>> Names =
          parseStringOrList(*RV, Context + ": 'registers'");
      if (!Names)
        return Names.takeError();
      SmallVector<MCRegister, 4> Regs;
      for (StringRef Name : *Names) {
        auto It = RegNames.find(Name.trim().lower());
        if (It == RegNames.end())
          return makeError(Context + ": unknown register '" + Name + "'");
        // Forbidding a register forbids every register that overlaps it,
        // e.g. "x9" also forbids "w9", and "q0" forbids "d0" and "s0".
        for (MCRegAliasIterator AI(It->second, &MRI, /*IncludeSelf=*/true);
             AI.isValid(); ++AI)
          if (!is_contained(Regs, MCRegister(*AI)))
            Regs.push_back(*AI);
      }

      SmallVector<int, 8> Targets;
      if (Error E =
              ResolveInstructionList(O->get("instruction"), Context, Targets))
        return E;
      for (int T : Targets) {
        OpcodeRules &Rules = GetRules(T);
        for (MCRegister R : Regs)
          if (!is_contained(Rules.Regs, R))
            Rules.Regs.push_back(R);
      }
    }
  }

  return Error::success();
}

//===----------------------------------------------------------------------===//
// Queries
//===----------------------------------------------------------------------===//

bool AArch64InstrRestrictions::ImmRule::matches(int64_t V) const {
  if (is_contained(Values, V))
    return true;
  return any_of(Ranges, [V](const std::pair<int64_t, int64_t> &R) {
    return R.first <= V && V <= R.second;
  });
}

StringRef AArch64InstrRestrictions::getMnemonic(unsigned Opcode) const {
  if (Opcode < Mnemonics.size() && !Mnemonics[Opcode].empty())
    return Mnemonics[Opcode];
  return MII.getName(Opcode);
}

bool AArch64InstrRestrictions::isForbidden(unsigned Opcode) const {
  const OpcodeRules *R = getRules(Opcode);
  return R && R->Forbidden;
}

bool AArch64InstrRestrictions::isRegisterForbidden(unsigned Opcode,
                                                   MCRegister Reg) const {
  if (!Reg)
    return false;
  if (is_contained(Wildcard.Regs, Reg))
    return true;
  const OpcodeRules *R = getRules(Opcode);
  return R && is_contained(R->Regs, Reg);
}

bool AArch64InstrRestrictions::hasImmediateRestrictions(unsigned Opcode) const {
  if (!Wildcard.Imms.empty())
    return true;
  const OpcodeRules *R = getRules(Opcode);
  return R && !R->Imms.empty();
}

bool AArch64InstrRestrictions::isImmediateForbidden(unsigned Opcode,
                                                    unsigned OpIdx,
                                                    int64_t Value) const {
  auto Matches = [&](const OpcodeRules &R) {
    return any_of(R.Imms, [&](const ImmRule &Rule) {
      return (!Rule.OpIdx || *Rule.OpIdx == OpIdx) && Rule.matches(Value);
    });
  };
  if (Matches(Wildcard))
    return true;
  const OpcodeRules *R = getRules(Opcode);
  return R && Matches(*R);
}

/// Returns true for the register-operand forms of instructions whose
/// remaining immediate operands are shift or extend amounts.
static bool isRegisterForm(StringRef Name) {
  return Name.ends_with("rs") || Name.ends_with("rx") ||
         Name.ends_with("rx64") || Name.ends_with("roW") ||
         Name.ends_with("roX");
}

SmallVector<AArch64InstrRestrictions::CheckedImm, 2>
AArch64InstrRestrictions::getCheckedImmediates(unsigned Opcode,
                                               ArrayRef<Operand> Ops,
                                               const MCInstrInfo &MII) {
  SmallVector<CheckedImm, 2> Result;
  auto IsImm = [&](unsigned I) {
    return I < Ops.size() && Ops[I].Kind == Operand::ImmOp;
  };

  switch (Opcode) {
  // Add/subtract (immediate): Rd, Rn, imm12, shift.
  case AArch64::ADDWri:
  case AArch64::ADDXri:
  case AArch64::ADDSWri:
  case AArch64::ADDSXri:
  case AArch64::SUBWri:
  case AArch64::SUBXri:
  case AArch64::SUBSWri:
  case AArch64::SUBSXri:
    if (IsImm(2) && IsImm(3))
      Result.push_back(
          {2, Ops[2].Imm << AArch64_AM::getShiftValue(Ops[3].Imm)});
    return Result;

  // Logical (immediate): Rd, Rn, encoded bitmask.
  case AArch64::ANDWri:
  case AArch64::ORRWri:
  case AArch64::EORWri:
  case AArch64::ANDSWri:
    if (IsImm(2))
      Result.push_back(
          {2, static_cast<int64_t>(
                  AArch64_AM::decodeLogicalImmediate(Ops[2].Imm, 32))});
    return Result;
  case AArch64::ANDXri:
  case AArch64::ORRXri:
  case AArch64::EORXri:
  case AArch64::ANDSXri:
    if (IsImm(2))
      Result.push_back(
          {2, static_cast<int64_t>(
                  AArch64_AM::decodeLogicalImmediate(Ops[2].Imm, 64))});
    return Result;

  // Move wide: Rd, imm16, shift / Rd, Rd, imm16, shift.
  case AArch64::MOVZWi:
  case AArch64::MOVZXi:
  case AArch64::MOVNWi:
  case AArch64::MOVNXi:
    if (IsImm(1) && IsImm(2))
      Result.push_back(
          {1, static_cast<int64_t>(static_cast<uint64_t>(Ops[1].Imm)
                                   << Ops[2].Imm)});
    return Result;
  case AArch64::MOVKWi:
  case AArch64::MOVKXi:
    if (IsImm(2) && IsImm(3))
      Result.push_back(
          {2, static_cast<int64_t>(static_cast<uint64_t>(Ops[2].Imm)
                                   << Ops[3].Imm)});
    return Result;
  default:
    break;
  }

  // Loads and stores with an immediate offset: the offset is the last
  // operand, compared in bytes.
  TypeSize Scale = TypeSize::getFixed(0), Width = TypeSize::getFixed(0);
  int64_t MinOffset, MaxOffset;
  if (AArch64InstrInfo::getMemOpInfo(Opcode, Scale, Width, MinOffset,
                                     MaxOffset)) {
    if (!Ops.empty() && IsImm(Ops.size() - 1)) {
      int64_t Imm = Ops.back().Imm;
      int64_t Value =
          Scale.isScalable() ? Imm : Imm * (int64_t)Scale.getFixedValue();
      Result.push_back({static_cast<unsigned>(Ops.size() - 1), Value});
    }
    return Result;
  }

  if (isRegisterForm(MII.getName(Opcode)))
    return Result;

  for (auto [Idx, Op] : enumerate(Ops))
    if (Op.Kind == Operand::ImmOp)
      Result.push_back({static_cast<unsigned>(Idx), Op.Imm});
  return Result;
}

bool AArch64InstrRestrictions::check(
    unsigned Opcode, ArrayRef<Operand> Ops,
    SmallVectorImpl<Violation> *Violations) const {
  bool OK = true;
  auto Report = [&](Violation V) {
    OK = false;
    if (Violations)
      Violations->push_back(V);
  };

  const OpcodeRules *R = getRules(Opcode);
  if (R && R->Forbidden)
    Report({Violation::ForbiddenInstruction, 0, 0, MCRegister()});

  if ((R && !R->Imms.empty()) || !Wildcard.Imms.empty()) {
    auto CheckRules = [&](const OpcodeRules &Rules,
                          ArrayRef<CheckedImm> Semantic) {
      for (const ImmRule &Rule : Rules.Imms) {
        if (Rule.OpIdx) {
          unsigned I = *Rule.OpIdx;
          if (I < Ops.size() && Ops[I].Kind == Operand::ImmOp &&
              Rule.matches(Ops[I].Imm))
            Report(
                {Violation::ForbiddenImmediate, I, Ops[I].Imm, MCRegister()});
          continue;
        }
        for (const CheckedImm &CI : Semantic)
          if (Rule.matches(CI.Value))
            Report({Violation::ForbiddenImmediate, CI.OpIdx, CI.Value,
                    MCRegister()});
      }
    };
    SmallVector<CheckedImm, 2> Semantic =
        getCheckedImmediates(Opcode, Ops, MII);
    if (R)
      CheckRules(*R, Semantic);
    CheckRules(Wildcard, Semantic);
  }

  if ((R && !R->Regs.empty()) || !Wildcard.Regs.empty()) {
    for (auto [Idx, Op] : enumerate(Ops)) {
      if (Op.Kind != Operand::RegOp || !Op.R)
        continue;
      if (isRegisterForbidden(Opcode, Op.R))
        Report({Violation::ForbiddenRegister, static_cast<unsigned>(Idx), 0,
                Op.R});
    }
  }
  return OK;
}

AArch64InstrRestrictions::OperandList
AArch64InstrRestrictions::getOperands(const MCInst &Inst) {
  OperandList Ops;
  for (const MCOperand &MO : Inst) {
    if (MO.isReg())
      Ops.push_back(Operand::reg(MO.getReg()));
    else if (MO.isImm())
      Ops.push_back(Operand::imm(MO.getImm()));
    else
      Ops.push_back(Operand());
  }
  return Ops;
}

AArch64InstrRestrictions::OperandList
AArch64InstrRestrictions::getOperands(const MachineInstr &MI) {
  OperandList Ops;
  for (const MachineOperand &MO : MI.explicit_operands()) {
    if (MO.isReg())
      Ops.push_back(Operand::reg(MO.getReg().asMCReg()));
    else if (MO.isImm())
      Ops.push_back(Operand::imm(MO.getImm()));
    else
      Ops.push_back(Operand());
  }
  return Ops;
}

bool AArch64InstrRestrictions::check(
    const MCInst &Inst, SmallVectorImpl<Violation> *Violations) const {
  return check(Inst.getOpcode(), getOperands(Inst), Violations);
}

bool AArch64InstrRestrictions::check(
    const MachineInstr &MI, SmallVectorImpl<Violation> *Violations) const {
  return check(MI.getOpcode(), getOperands(MI), Violations);
}

std::string AArch64InstrRestrictions::describe(unsigned Opcode,
                                               const Violation &V) const {
  std::string S;
  raw_string_ostream OS(S);
  StringRef Mnemonic = getMnemonic(Opcode);
  StringRef Name = MII.getName(Opcode);
  switch (V.Kind) {
  case Violation::ForbiddenInstruction:
    OS << "instruction '" << Mnemonic << "' (" << Name << ") is forbidden";
    break;
  case Violation::ForbiddenImmediate:
    OS << "immediate value " << V.Value;
    if (V.Value < 0 || V.Value > 9)
      OS << " (" << format_hex(static_cast<uint64_t>(V.Value), 1) << ")";
    OS << " is not allowed for instruction '" << Mnemonic << "' (" << Name
       << ")";
    break;
  case Violation::ForbiddenRegister:
    OS << "register '" << AArch64InstPrinter::getRegisterName(V.R)
       << "' is not allowed for instruction '" << Mnemonic << "' (" << Name
       << ")";
    break;
  }
  OS << " by the instruction restrictions in '" << Path << "'";
  return S;
}
